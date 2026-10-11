"""Source exposure from visible support, including shallow scooped materials."""
import json
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter


def prepare(root, cases):
    policy=json.loads((root/'policy.json').read_text());rows=[]
    for case in cases:
        folder=root/'context'/case;out=root/'source_exposure'/case;out.mkdir(parents=True,exist_ok=True)
        rgb=np.asarray(Image.open(root/'inputs'/case/'before.png').convert('RGB'));h,w=rgb.shape[:2]
        read=lambda n:np.asarray(Image.open(folder/(n+'.png')))>127
        selected=read('selected');food=read('food');target=read('target_food');plate=read('plate')
        selection=json.loads((folder/'selection.json').read_text());scooped=selection['action']=='scoop'
        plan=policy['source_plan'];ring=binary_dilation(selected,iterations=12)&~selected
        plate_fraction=float((ring&plate&~food).sum()/max(1,ring.sum()))
        support_food=scooped or (plan['support']=='food' and plate_fraction<.3)
        donors=(target if scooped else food&~target)&~binary_dilation(selected,iterations=5)
        donors &= binary_dilation(selected,iterations=100)
        eligible=bool(support_food and donors.sum()>=128)
        row=dict(case=case,ingredient_supported=eligible,action=selection['action'],material=policy['material'],
                 visible_plate_fraction=plate_fraction,donor_pixels=int(donors.sum()),
                 rule='RGB-only observed adjacent material; scoop exposes a depressed surface of the same material')
        rows.append(row)
        if not eligible:continue
        y,x=np.where(selected);side=min(h,w,max(192,int(np.ceil(2.8*max(np.ptp(x),np.ptp(y))/16)*16)))
        x0=int(np.clip((x.min()+x.max()-side)/2,0,w-side));y0=int(np.clip((y.min()+y.max()-side)/2,0,h-side));box=[x0,y0,x0+side,y0+side]
        # A contiguous visible donor preserves grain/strand scale. Pixel ownership
        # excludes the selected bite, so it cannot simply be pasted back in place.
        radius=max(12,min(round(.6*np.sqrt(selected.sum())),min(h,w)//4))
        centers=np.argwhere(donors)[::max(1,int(donors.sum())//160)]
        candidates=[]
        for cy,cx in centers:
            ax=int(np.clip(cx-radius,0,w-2*radius));ay=int(np.clip(cy-radius,0,h-2*radius))
            sl=np.s_[ay:ay+2*radius,ax:ax+2*radius]
            score=float(donors[sl].mean()-2*selected[sl].mean()-.001*np.hypot(cx-x.mean(),cy-y.mean()))
            candidates.append((score,ax,ay))
        _,ax,ay=max(candidates);texture=rgb[ay:ay+2*radius,ax:ax+2*radius]
        Image.fromarray(texture).save(out/'background_reference.png')
        yy,xx=np.indices((h,w));proxy=rgb.copy().astype(float)
        other=food&~target if scooped else food&~binary_dilation(selected,iterations=3)
        domain=binary_dilation(selected,iterations=8)&~binary_erosion(other,iterations=1)
        proxy[domain]=texture[(yy[domain]-y.min())%texture.shape[0],(xx[domain]-x.min())%texture.shape[1]]
        depth=np.load(root/'geometry'/case/'maps.npz')['depth'].copy()
        if scooped:
            # A bounded shallow depression. Depth is only a monocular proxy;
            # do not interpret its magnitude as a measured removed volume.
            inside=distance_transform_edt(selected);profile=gaussian_filter(inside/max(1,inside.max()),1)
            support=float(np.median(depth[donors&np.isfinite(depth)]))
            depression=.025*support*profile
            depth[selected]=support+depression[selected]
            shade=1-.12*profile+.05*np.gradient(profile)[0]
            proxy[domain]*=shade[domain,None]
            exposure='A shallow spoon-shaped depression in the same '+policy['food_name']
            instruction=('One small spoonful was scooped out. The source is a visibly shallow concavity, with remaining '+
                         policy['food_name']+' covering its bottom and irregular rim. Preserve the observed material texture and avoid an empty clean plate hole. ')
        else:
            depth[domain]=np.median(depth[donors&np.isfinite(depth)])
            exposure=plan['support_description'];instruction=('The selected '+policy['food_name']+' was removed, revealing '+exposure+'. ')
        size=768
        def save(name,array,nearest=False):
            Image.fromarray(np.uint8(np.clip(array,0,255))).crop(box).resize((size,size),Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS).save(out/(name+'.png'))
        save('source',rgb);save('proxy',proxy);save('domain',domain*255,True);save('old_region',selected*255,True)
        for name in ['food_mask','spoon_mask','observed_food_mask','shadow']:Image.new('L',(size,size)).save(out/(name+'.png'))
        valid=depth[np.isfinite(depth)&(depth>0)];near,far=np.quantile(valid,[.01,.99]);save('depth',np.clip(1-(depth-near)/max(1e-6,far-near),0,1)*255)
        Image.fromarray(np.uint8(domain)*255).save(out/'native_domain.png')
        (out/'crop.json').write_text(json.dumps(dict(box=box,size=size,case=case,exposure=exposure,observed_after=False),indent=2))
        (out/'geometry.json').write_text(json.dumps(dict(operation='source_exposure',material=policy['material'],food_name=policy['food_name'])))
        (out/'prompt.txt').write_text(instruction+'Continue only the photographed adjacent material using the reference. Match its texture, lighting, focus and scale. Preserve all surrounding food and background. No new object, no hand, no spoon in this local region.')
        (out/'negative_prompt.txt').write_text('replacement intact object, smooth painted patch, plastic, CGI, flat polygon, tiled texture, duplicated bite, hand, spoon')
        # Keep initial RGB and all later depth conditions in the same edited
        # state; a scoop must not be controlled as a clean, empty plate hole.
        condition=root/'cases'/case
        if (condition/'proxy.png').exists():
            fg=(np.asarray(Image.open(condition/'food_mask.png'))>127)|(np.asarray(Image.open(condition/'spoon_mask.png'))>127)
            region=domain&~binary_dilation(fg,iterations=2)
            canvas=np.asarray(Image.open(condition/'proxy.png').convert('RGB')).copy();canvas[region]=np.uint8(np.clip(proxy[region],0,255))
            Image.fromarray(canvas).save(condition/'proxy.png')
            data=dict(np.load(condition/'geometry.npz'));data['depth'][region]=depth[region]
            np.savez_compressed(condition/'geometry.npz',**data)
            d=data['depth'];lo,hi=np.quantile(d[np.isfinite(d)&(d>0)],[.01,.99])
            Image.fromarray(np.uint8(np.clip(1-(d-lo)/max(1e-6,hi-lo),0,1)*255)).save(condition/'depth.png')
            from prepare_whole_bite_condition import write_geoedit
            write_geoedit(condition)
    (root/'source_exposure/plan.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
