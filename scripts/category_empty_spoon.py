"""Separate steel appearance from food occupancy before composing the shared mesh."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation,gaussian_filter,distance_transform_edt


def prepare(root,cases):
    import trimesh
    from mld2_real_spoon_v3 import metal_pass
    for case in cases:
        folder=root/'cases'/case;geometry=root/'geometry'/case;out=root/'empty_detail'/case;out.mkdir(parents=True,exist_ok=True)
        record=json.loads((root/'detail'/case/'crop.json').read_text());box=record['box'];size=record['size']
        source=np.asarray(Image.open(folder/'source.png').convert('RGB'));base=np.asarray(Image.open(folder/'final/qwen_category_sigma0.9_seed11/final.png').convert('RGB')).copy()
        food=np.asarray(Image.open(folder/'food_mask.png'))>127;spoon=np.asarray(Image.open(folder/'spoon_mask.png'))>127
        meta=json.loads((folder/'geometry.json').read_text());data=np.load(geometry/'geometry.npz');h,w=food.shape
        mesh=trimesh.load(geometry/'spoon.ply',process=False)
        metal,depth=metal_pass(mesh,meta['spoon'],source,data['intrinsics'],w,h,samples=3)
        full_spoon=depth>0
        # Clear the entire generated food neighbourhood before presenting an
        # empty bowl. Keep the already generated handle outside the head crop.
        clearing=binary_dilation(food,iterations=10)
        background=source.copy();old=np.asarray(Image.open(folder/'old_region.png'))>127
        background[old]=np.asarray(Image.open(folder/'proxy.png'))[old]
        base[clearing]=background[clearing]
        x0,y0,x1,y1=box;local=np.zeros_like(food);local[y0:y1,x0:x1]=True
        base[full_spoon&local]=metal[full_spoon&local]
        Image.fromarray(base).save(out/'canvas.png')
        crop=Image.fromarray(base).crop(box).resize((size,size),Image.Resampling.LANCZOS)
        for name in ['proxy','source']:crop.save(out/(name+'.png'))
        mask=Image.fromarray(np.uint8(full_spoon)*255).crop(box).resize((size,size),Image.Resampling.NEAREST)
        mask.save(out/'spoon_mask.png');m=np.asarray(mask)>127
        Image.fromarray(np.uint8(binary_dilation(m,iterations=18))*255).save(out/'domain.png')
        for name in ['food_mask','observed_food_mask','old_region','shadow']:Image.new('L',(size,size)).save(out/(name+'.png'))
        metric=np.load(geometry/'maps.npz')['depth'].copy();metric[full_spoon]=depth[full_spoon]
        head=binary_dilation(food,iterations=max(4,round(.18*(x1-x0))))&full_spoon
        near,far=np.quantile(metric[head],[.005,.995]);spread=max(far-near,abs(float(near))*.015)
        coded=np.interp(metric,[near-.35*spread,near,far,far+3*spread],[255,225,100,0])
        Image.fromarray(np.uint8(coded)).crop(box).resize((size,size),Image.Resampling.BILINEAR).save(out/'depth.png')
        (out/'crop.json').write_text(json.dumps(record,indent=2));(out/'geometry.json').write_text(json.dumps(meta))
        (out/'prompt.txt').write_text('A close crop of the same ordinary food photograph with an EMPTY stainless steel teaspoon above the plate. The spoon bowl is completely empty, smooth and concave. Preserve the exact spoon outline, pose, thin rim and diagonal handle. Match the existing photo exposure, soft room reflections and natural camera focus. Subdued silver metal, realistic contact-free bowl interior. Leave the surrounding plate and its other foods unchanged. No food inside the spoon, no hand, no person, no extra utensil.')
        (out/'negative_prompt.txt').write_text('food in spoon, sausage in spoon, object inside spoon, extra spoon, hand, person, melted metal, plastic, chrome studio lighting')
        print(case,'empty metal conditions prepared',flush=True)


def compose(root,cases,food_variant='qwen_surface',food_sigma=.95,food_tree='material_final',output_tree='layered_final'):
    policy=json.loads((root/'policy.json').read_text())
    from spoon_reflection_prior import constrain_chroma
    from category_scene_response import steel_highlight_response
    from bite_camera_response import match_camera
    for case in cases:
        folder=root/'cases'/case;empty=root/'empty_detail'/case
        record=json.loads((empty/'crop.json').read_text());x0,y0,x1,y1=record['box'];side=x1-x0
        food=np.asarray(Image.open(folder/'food_mask.png'))>127;spoon=np.asarray(Image.open(folder/'spoon_mask.png'))>127
        fg=food|spoon;support=binary_dilation(fg[y0:y1,x0:x1],iterations=5)
        alpha=np.clip(distance_transform_edt(support)/2,0,1)
        yy,xx=np.indices(alpha.shape);edge=np.full(alpha.shape,np.inf)
        for active,dist in [(x0>0,xx),(x1<food.shape[1],side-1-xx),(y0>0,yy),(y1<food.shape[0],side-1-yy)]:
            if active:edge=np.minimum(edge,dist)
        taper=np.clip(edge/max(6,.06*side),0,1);alpha*=taper*taper*(3-2*taper)
        food_alpha=gaussian_filter(food.astype(float),.55)[...,None]
        source=np.asarray(Image.open(folder/'source.png').convert('RGB')).astype(float)
        full_base=np.asarray(Image.open(folder/'final/qwen_category_sigma0.9_seed11/final.png').convert('RGB')).astype(float)
        readmask=lambda p:np.asarray(Image.open(p))>127
        prior=np.asarray(Image.open(folder/'metal_color_prior.png')).astype(float)
        occlusion=np.asarray(Image.open(folder/'contact_shadow.png')).astype(float)/255
        steel=spoon&~food
        for seed in policy['detail_seeds']:
            steel_seed=policy['scene_seed'] if policy.get('share_scene_appearance') else seed
            f=empty/'qwen_empty'/f'sigma0.95_seed{steel_seed}'/'raw.png'
            payload=np.asarray(Image.open(root/food_tree/case/food_variant/f'sigma{food_sigma:g}_seed{seed}/final.png').convert('RGB')).astype(float)
            canvas=np.asarray(Image.open(empty/'canvas.png').convert('RGB')).astype(float)
            generated=np.asarray(Image.open(f).convert('RGB').resize((side,side),Image.Resampling.LANCZOS)).astype(float)
            # The empty-bowl canvas contains rendered steel inside this crop.
            # Join that canvas to the full-frame handle before blending the
            # generated crop, otherwise its hard rectangle survives the taper.
            join=(taper*taper*(3-2*taper))[...,None]
            canvas[y0:y1,x0:x1]=full_base[y0:y1,x0:x1]*(1-join)+canvas[y0:y1,x0:x1]*join
            patch=canvas[y0:y1,x0:x1];canvas[y0:y1,x0:x1]=patch*(1-alpha[...,None])+generated*alpha[...,None]
            canvas*=1-.60*occlusion[...,None]
            canvas,colour=constrain_chroma(canvas,prior,steel)
            canvas,exposure=steel_highlight_response(source,canvas,steel,readmask(root/'context'/case/'plate.png'),readmask(root/'context'/case/'food.png'))
            # The food payload already received its camera response in the
            # material stage. Match only the new empty-steel layer here;
            # blurring the combined image would soften that food a second time.
            adjusted,camera=match_camera(source,readmask(folder/'source_mask.png'),canvas,spoon,
                scene_mask=readmask(root/'context'/case/'plate.png'))
            steel_support=binary_dilation(spoon,iterations=5)
            coverage=np.clip(distance_transform_edt(steel_support)/3,0,1)[...,None]
            canvas=canvas*(1-coverage)+adjusted*coverage
            result=canvas*(1-food_alpha)+payload*food_alpha
            # The foreground-only ownership rule excludes food hallucinated
            # outside its projected shape; source exposure stays from payload.
            edit=binary_dilation(fg,iterations=5);result[~edit]=payload[~edit]
            dest=root/output_tree/case/food_variant/f'sigma{food_sigma:g}_seed{seed}';dest.mkdir(parents=True,exist_ok=True)
            Image.fromarray(np.uint8(np.clip(result,0,255))).save(dest/'final.png')
            (dest/'result.json').write_text(json.dumps(dict(seed=seed,steel_seed=steel_seed,food=str(root/food_tree/case/food_variant),metal=str(f),
                food_ownership='Projected mesh mask with 0.55-pixel coverage transition',food_shadow_strength=.60,
                steel_colour=colour,steel_exposure=exposure,camera=camera,camera_application='Empty steel only; food payload retains its already matched response',method='Empty-bowl steel generation plus separately constrained food radiance; no food pixels from empty-bowl generation'),indent=2))
        print(case,'separate surface layers composed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--cases',nargs='+',required=True)
    p.add_argument('--stage',choices=['prepare','compose'],required=True);p.add_argument('--food-variant',default='qwen_surface');p.add_argument('--food-sigma',type=float,default=.95)
    p.add_argument('--food-tree',default='material_final');p.add_argument('--output-tree',default='layered_final')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.root,a.cases)
    else:compose(a.root,a.cases,a.food_variant,a.food_sigma,a.food_tree,a.output_tree)
