"""Complete an ingredient-supported removal using its visible underlying material."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation,binary_erosion,distance_transform_edt


def prepare(root,cases):
    if json.loads((root/'policy.json').read_text()).get('material'):
        from material_source_exposure import prepare as material_prepare
        return material_prepare(root,cases)
    rows=[]
    for case in cases:
        folder=root/'context'/case;out=root/'source_exposure'/case;out.mkdir(parents=True,exist_ok=True)
        rgb=np.asarray(Image.open(root/'inputs'/case/'before.png').convert('RGB'));h,w=rgb.shape[:2]
        read=lambda n:np.asarray(Image.open(folder/(n+'.png')))>127
        selected=read('selected');food=read('food');category=read('sausage');plate=read('plate')
        ring=binary_dilation(selected,iterations=12)&~category
        green=(rgb[...,1].astype(float)>1.04*rgb[...,0])&(rgb[...,1].astype(float)>1.1*rgb[...,2])&food&~category
        plate_fraction=float((plate&~food&ring).sum()/max(1,ring.sum()))
        eligible=plate_fraction<.15 and (green&ring).sum()>=128
        row=dict(case=case,ingredient_supported=bool(eligible),visible_plate_fraction=plate_fraction,
            green_support_pixels=int((green&ring).sum()),rule='Less than 15% visible plate and at least 128 adjacent non-category green-food pixels')
        rows.append(row)
        if not eligible:continue
        y,x=np.where(selected);side=min(h,w,max(192,int(np.ceil(2.8*max(np.ptp(x),np.ptp(y))/16)*16)))
        x0=int(np.clip((x.min()+x.max()-side)/2,0,w-side));y0=int(np.clip((y.min()+y.max()-side)/2,0,h-side));box=[x0,y0,x0+side,y0+side]
        donors=green&binary_dilation(selected,iterations=64)
        # Use an actual nearby texture patch, not nearest-colour propagation,
        # which creates a smooth leaf-shaped placeholder in the missing region.
        radius=max(24,round(.65*np.sqrt(selected.sum())))
        centers=np.argwhere(green)[::8];best=None
        for cy,cx in centers:
            if np.hypot(cx-x.mean(),cy-y.mean())>160:continue
            ax=int(np.clip(cx-radius,0,w-2*radius));ay=int(np.clip(cy-radius,0,h-2*radius))
            sl=np.s_[ay:ay+2*radius,ax:ax+2*radius]
            if category[sl].mean()>.01:continue
            score=float(green[sl].mean()-.25*(plate&~food)[sl].mean()-.001*np.hypot(cx-x.mean(),cy-y.mean()))
            if best is None or score>best[0]:best=(score,ax,ay)
        _,ax,ay=best;texture=rgb[ay:ay+2*radius,ax:ax+2*radius]
        Image.fromarray(texture).save(out/'background_reference.png')
        yy,xx=np.indices((h,w));proxy=rgb.copy()
        proxy[selected]=texture[(yy[selected]-y.min())%texture.shape[0],(xx[selected]-x.min())%texture.shape[1]]
        other=food&~binary_dilation(selected,iterations=3)
        domain=binary_dilation(selected,iterations=8)&~binary_erosion(other,iterations=1)
        proxy[domain]=texture[(yy[domain]-y.min())%texture.shape[0],(xx[domain]-x.min())%texture.shape[1]]
        size=768
        def save(name,array,nearest=False):
            Image.fromarray(np.uint8(array)).crop(box).resize((size,size),Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS).save(out/(name+'.png'))
        save('source',rgb);save('proxy',proxy);save('domain',domain*255,True);save('old_region',selected*255,True)
        for name in ['food_mask','spoon_mask','observed_food_mask','shadow']:Image.new('L',(size,size)).save(out/(name+'.png'))
        depth=np.load(root/'geometry'/case/'maps.npz')['depth'].copy();depth[domain]=np.median(depth[donors])
        near,far=np.quantile(depth[np.isfinite(depth)&(depth>0)],[.01,.99]);save('depth',np.clip(1-(depth-near)/(far-near),0,1)*255)
        Image.fromarray(np.uint8(domain)*255).save(out/'native_domain.png')
        (out/'crop.json').write_text(json.dumps(dict(box=box,size=size,case=case,exposure='Adjacent cooked green vegetables; a material hypothesis from visible support, not an observed after-photo'),indent=2))
        (out/'geometry.json').write_text(json.dumps(dict(operation='source_exposure')))
        (out/'prompt.txt').write_text('The selected sausage has been completely taken away from this ordinary meal photograph. The edited region now reveals a dense irregular mixture of the small cooked vegetable fragments, thin stems and wilted spinach visible in the reference and immediately around the removed item. Continue their photographed size, texture, soft light and irregular layering seamlessly across the missing region. Do not replace the removed item with one large intact leaf or a new oval object. There is no sausage, brown meat disk or meat fragment in the removed region. Preserve every surrounding egg, bacon piece, other food, plate and background. Match the original low-resolution camera focus and exposure. No spoon, no hand, no added object.')
        (out/'negative_prompt.txt').write_text('single large leaf, intact raw leaf, circular leaf, oval boundary, sausage in edited region, brown meat disk, replacement meat, hand, spoon, extra object, plastic vegetables, smooth green paint, cartoon, CGI')
    (root/'source_exposure/plan.json').write_text(json.dumps(rows,indent=2));print(json.dumps([r for r in rows if r['ingredient_supported']]),flush=True)


def compose(root,cases,input_tree='layered_final',output_tree='source_final'):
    policy=json.loads((root/'policy.json').read_text());detail=policy['detail']
    plans={r['case']:r for r in json.loads((root/'source_exposure/plan.json').read_text())}
    for case in cases:
        folder=root/'source_exposure'/case
        for seed in policy['detail_seeds']:
            source_seed=policy['scene_seed'] if policy.get('share_scene_appearance') else seed
            src=root/input_tree/case/detail['variant']/f'sigma{detail["sigma"]:g}_seed{seed}'/'final.png'
            rgb=np.asarray(Image.open(src).convert('RGB')).astype(float)
            if plans[case]['ingredient_supported']:
                x0,y0,x1,y1=json.loads((folder/'crop.json').read_text())['box']
                patch=np.asarray(Image.open(folder/'qwen_source_exposure'/f'sigma0.85_seed{source_seed}/final.png').convert('RGB').resize((x1-x0,y1-y0),Image.Resampling.LANCZOS)).astype(float)
                domain=np.asarray(Image.open(folder/'native_domain.png'))>127
                selected=np.asarray(Image.open(root/'context'/case/'selected.png'))>127
                fg=(np.asarray(Image.open(root/'cases'/case/'food_mask.png'))>127)|(np.asarray(Image.open(root/'cases'/case/'spoon_mask.png'))>127)
                alpha=np.clip(distance_transform_edt(domain)/2,0,1);alpha[selected]=1;alpha[binary_dilation(fg,iterations=3)]=0
                alpha=alpha[y0:y1,x0:x1,None];rgb[y0:y1,x0:x1]=rgb[y0:y1,x0:x1]*(1-alpha)+patch*alpha
            dst=root/output_tree/case/detail['variant']/src.parent.name;dst.mkdir(parents=True,exist_ok=True)
            Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(dst/'final.png')
            (dst/'result.json').write_text(json.dumps(dict(input=str(src),seed=seed,source_seed=source_seed,source_exposure=plans[case],method='Shared support-conditioned source exposure; raised food and steel are preserved'),indent=2))
        print(case,'source exposure composed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--cases',nargs='+',required=True)
    p.add_argument('--stage',choices=['prepare','compose'],required=True);p.add_argument('--input-tree',default='layered_final');p.add_argument('--output-tree',default='source_final')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.root,a.cases)
    else:compose(a.root,a.cases,a.input_tree,a.output_tree)
