"""Spatially magnified spoon-head refinement with context-preserving reinsertion."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation,distance_transform_edt,gaussian_filter


def prepare_reference(folder,out):
    source_rgb=np.asarray(Image.open(folder/'source.png').convert('RGB'))
    h,w=source_rgb.shape[:2]
    source_mask=np.asarray(Image.open(folder/'source_mask.png'))>127
    sy,sx=np.where(source_mask);pad=max(8,int(.2*max(np.ptp(sx),np.ptp(sy))))
    reference_box=(max(0,sx.min()-pad),max(0,sy.min()-pad),min(w,sx.max()+pad+1),min(h,sy.max()+pad+1))
    reference_alpha=np.clip(distance_transform_edt(source_mask)/1.5,0,1)[...,None]
    reference=np.uint8(source_rgb*reference_alpha+127*(1-reference_alpha))
    Image.fromarray(reference).crop(reference_box).save(out/'appearance_reference.png')
    root=folder.parents[1]
    category=json.loads((root/'policy.json').read_text())['category']
    category_mask=np.asarray(Image.open(root/'context'/folder.name/(category+'.png')))>127
    sy,sx=np.where(category_mask)
    box=(max(0,sx.min()-8),max(0,sy.min()-8),min(w,sx.max()+9),min(h,sy.max()+9))
    alpha=np.clip(distance_transform_edt(category_mask)/1.5,0,1)[...,None]
    Image.fromarray(np.uint8(source_rgb*alpha+127*(1-alpha))).crop(box).save(out/'category_reference.png')

def prepare(root,cases,size=768,tree='detail',from_variant=None,from_sigma=.85,from_seed=11,from_tree='detail_final',depth_focus=False):
    for case in cases:
        folder=root/'cases'/case;out=root/tree/case;out.mkdir(parents=True,exist_ok=True)
        base_path=folder/'final/qwen_category_sigma0.9_seed11/final.png'
        if from_variant:base_path=root/from_tree/case/from_variant/f'sigma{from_sigma:g}_seed{from_seed}/final.png'
        base=Image.open(base_path).convert('RGB');w,h=base.size
        food=np.asarray(Image.open(folder/'food_mask.png'))>127;yy,xx=np.where(food)
        side=min(w,h,int(np.ceil(max(3.2*max(np.ptp(xx),np.ptp(yy)),.24*min(w,h))/16)*16))
        left=int(np.clip((xx.min()+xx.max()-side)/2,0,w-side));top=int(np.clip((yy.min()+yy.max()-side)/2,0,h-side))
        box=(left,top,left+side,top+side)
        crop=base.crop(box).resize((size,size),Image.Resampling.LANCZOS)
        for name in ['source','proxy']:crop.save(out/(name+'.png'))
        prepare_reference(folder,out)
        for name in ['food_mask','spoon_mask','observed_food_mask','depth']:
            image=Image.open(folder/(name+'.png')).convert('L').crop(box)
            image.resize((size,size),Image.Resampling.NEAREST if 'mask' in name else Image.Resampling.BILINEAR).save(out/(name+'.png'))
        depth_record=None
        if depth_focus:
            metric=np.load(root/'geometry'/case/'geometry.npz')['depth'][top:top+side,left:left+side]
            local_food=food[top:top+side,left:left+side]
            local_spoon=np.asarray(Image.open(folder/'spoon_mask.png'))[top:top+side,left:left+side]>127
            head=binary_dilation(local_food,iterations=max(4,round(.18*side)))&(local_food|local_spoon)
            near,far=np.quantile(metric[head],[.005,.995])
            spread=max(far-near,abs(float(near))*.015)
            # Head relief gets a useful depth range without the clipped 255
            # plateau of the whole-image percentile encoding. Order is retained.
            knots=[near-spread*.35,near,far,far+spread*3]
            coded=np.interp(metric,knots,[255,225,100,0])
            Image.fromarray(np.uint8(coded)).resize((size,size),Image.Resampling.BILINEAR).save(out/'depth.png')
            depth_record=dict(method='Monotone head-focused metric depth encoding',depth_knots=list(map(float,knots)),values=[255,225,100,0])
        fg=(np.asarray(Image.open(out/'food_mask.png'))>127)|(np.asarray(Image.open(out/'spoon_mask.png'))>127)
        Image.fromarray(np.uint8(binary_dilation(fg,iterations=18))*255).save(out/'domain.png')
        for name in ['old_region','shadow']:Image.new('L',(size,size)).save(out/(name+'.png'))
        geo=json.loads((folder/'geometry.json').read_text());(out/'geometry.json').write_text(json.dumps(geo,indent=2))
        side_name='right' if geo['handle_heading_degrees']<90 else 'left'
        prompt=('A close photograph crop of a real stainless steel teaspoon carrying one cooked sausage piece above a plate. '
            'Preserve the same sausage shape, browned casing, cut surface, orientation and size. The food rests in direct contact with the concave spoon bowl. '
            'Give the steel physically coherent smooth reflections of the surrounding scene, a thin rim, and soft contact shading directly under the food. '
            'Preserve the exact spoon outline and its diagonal handle continuing outside this crop toward the lower '+side_name+'. '
            'Match the natural camera texture, focus, exposure and light direction of the surrounding real photograph. '
            'The same food is still on the spoon. No extra food, no hand, no fingers, no face, no person, no second utensil.')
        if geo.get('material'):
            prompt=('A real close photograph of a diagonal stainless steel spoon carrying '+geo['food_name']+'. '+geo.get('appearance_hint','')+' Preserve the observed ingredient texture and cooking state, with a compact physically supported spoonful. Preserve the exact depth-guided food silhouette and utensil pose. Newly exposed surfaces: '+geo.get('interior_hint','')+'. Match the camera focus and lighting. No hand, no additional food, no change to the remaining meal.')
        (out/'prompt.txt').write_text(prompt);(out/'negative_prompt.txt').write_text('CGI, plastic, floating food, extra food, hand, fingers, face, extra spoon, melted steel, blurry food')
        (out/'crop.json').write_text(json.dumps(dict(base=str(base_path),base_relative=base_path.relative_to(root).as_posix(),box=list(box),size=size,
            scale=size/side,case=case,depth_encoding=depth_record,method='Shared automatic crop from projected food extent; no manual crop'),indent=2))
        print(case,'detail crop',box,size,flush=True)


def compose(root,cases,variant,tree='detail',metal_only=False):
    for case in cases:
        folder=root/'cases'/case;detail=root/tree/case;record=json.loads((detail/'crop.json').read_text())
        base_path=root/record.get('base_relative',f'cases/{case}/final/qwen_category_sigma0.9_seed11/final.png')
        base=np.asarray(Image.open(base_path).convert('RGB')).astype(float)
        x0,y0,x1,y1=record['box'];original=base[y0:y1,x0:x1];size=(x1-x0,y1-y0)
        food=np.asarray(Image.open(folder/'food_mask.png'))>127;spoon=np.asarray(Image.open(folder/'spoon_mask.png'))>127
        fg=(food|spoon)[y0:y1,x0:x1];visible=~binary_dilation(fg,iterations=5)
        support=binary_dilation(fg,iterations=4);alpha=np.clip(distance_transform_edt(support)/2,0,1)
        if metal_only:
            local_food=food[y0:y1,x0:x1];local_spoon=spoon[y0:y1,x0:x1]
            support=binary_dilation(local_spoon,iterations=2)&~local_food
            alpha=np.clip(distance_transform_edt(support)/1.5,0,1)
        yy,xx=np.indices(fg.shape);edge_distance=np.full(fg.shape,np.inf)
        for active,distance in [(x0>0,xx),(x1<base.shape[1],fg.shape[1]-1-xx),
                                (y0>0,yy),(y1<base.shape[0],fg.shape[0]-1-yy)]:
            if active:edge_distance=np.minimum(edge_distance,distance)
        window=np.clip(edge_distance/max(6,.06*(x1-x0)),0,1)
        alpha*=window*window*(3-2*window)
        for candidate in sorted((detail/variant).glob('*/raw.png')):
            generated=np.asarray(Image.open(candidate).convert('RGB').resize(size,Image.Resampling.LANCZOS)).astype(float)
            # Remove only slow background exposure drift. Local food/steel detail stays free.
            weights=gaussian_filter(visible.astype(float),16)+1e-6
            drift=gaussian_filter((generated-original)*visible[...,None],(16,16,0))/weights[...,None]
            corrected=generated-np.clip(drift,-24,24)
            result=base.copy();result[y0:y1,x0:x1]=original*(1-alpha[...,None])+corrected*alpha[...,None]
            dest=root/(tree+'_final')/case/variant/candidate.parent.name;dest.mkdir(parents=True,exist_ok=True)
            Image.fromarray(np.uint8(np.clip(np.rint(result),0,255))).save(dest/'final.png')
            (dest/'result.json').write_text(json.dumps(dict(case=case,base=record['base'],detail=str(candidate),
                crop=record['box'],render_size=record['size'],affected_pixels=int(support.sum()),
                crop_boundary='Smoothstep taper across the outer 6% of interior crop edges; continuation matches the full-frame handle',
                background_drift_bound=24,scope='Only automatically selected spoon-head neighborhood; original source exposure and distant context retained'),indent=2))
        print(case,variant,'detail composited',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--cases',nargs='+',required=True)
    p.add_argument('--stage',choices=['prepare','compose','reference'],required=True);p.add_argument('--variant',default='qwen_detail');p.add_argument('--size',type=int,default=768)
    p.add_argument('--tree',default='detail');p.add_argument('--from-variant');p.add_argument('--metal-only',action='store_true')
    p.add_argument('--from-sigma',type=float,default=.85);p.add_argument('--from-seed',type=int,default=11)
    p.add_argument('--from-tree',default='detail_final')
    p.add_argument('--depth-focus',action='store_true')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.root,a.cases,a.size,a.tree,a.from_variant,a.from_sigma,a.from_seed,a.from_tree,a.depth_focus)
    elif a.stage=='reference':
        for case in a.cases:prepare_reference(a.root/'cases'/case,a.root/a.tree/case)
    else:compose(a.root,a.cases,a.variant,a.tree,a.metal_only)


if __name__=='__main__':main()
