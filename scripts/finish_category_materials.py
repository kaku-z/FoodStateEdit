"""Apply scene-derived steel chromaticity and camera response after magnified fusion."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt
from bite_camera_response import match_camera
from spoon_reflection_prior import constrain_chroma
from category_scene_response import steel_highlight_response
from category_observed_surface import transport_observed_surface


def recenter_food_chroma(image,source,category_mask,food_mask):
    lab=cv2.cvtColor(np.float32(np.clip(image/255,0,1)),cv2.COLOR_RGB2LAB)
    observed=cv2.cvtColor(np.float32(source/255),cv2.COLOR_RGB2LAB)
    source_center=np.median(observed[...,1:][distance_transform_edt(category_mask)>2],axis=0)
    target_center=np.median(lab[...,1:][distance_transform_edt(food_mask)>2],axis=0)
    delta=np.clip(source_center-target_center,-20,20)
    chroma=np.linalg.norm(lab[...,1:],axis=-1)
    weight=np.clip(distance_transform_edt(food_mask)/3,0,1)*np.clip((chroma-8)/8,0,1)
    lab[...,1:]+=weight[...,None]*delta
    changed=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)*255
    result=image.copy();result[food_mask]=changed[food_mask]
    return result,dict(source_center_ab=source_center.tolist(),generated_center_ab=target_center.tolist(),
        shift_ab=delta.tolist(),max_component_shift=20,
        method='Median a/b centre from same-photo category pixels; generated luminance and texture retained; neutral reflections tapered out',
        limitation='A photographed colour prior, not a measurement of hidden material or illumination')


def finish(root,cases,tree,variant,output,food_colour=False,scene_exposure=False,observed_transport=False):
    read=lambda p:np.asarray(Image.open(p).convert('RGB')).astype(float)
    mask=lambda p:np.asarray(Image.open(p).convert('L'))>127
    for case in cases:
        folder=root/'cases'/case
        source=read(folder/'source.png');selected=mask(folder/'source_mask.png')
        plate=binary_fill_holes(mask(root/'context'/case/'plate.png'))
        food=mask(folder/'food_mask.png');spoon=mask(folder/'spoon_mask.png')
        foreground=food|spoon
        steel=spoon&~binary_dilation(food,iterations=1)
        prior=read(folder/'metal_color_prior.png')
        if food_colour:
            category=json.loads((root/'policy.json').read_text())['category']
            category_mask=mask(root/'context'/case/(category+'.png'))
        support=binary_dilation(foreground,iterations=3)
        alpha=np.clip(distance_transform_edt(support)/3,0,1)[...,None]
        for f in sorted((root/tree/case/variant).glob('*/final.png')):
            image=read(f)
            food_response=None
            if food_colour:image,food_response=recenter_food_chroma(image,source,category_mask,food)
            transport=None
            if observed_transport:
                image,transport=transport_observed_surface(image,read(folder/'proxy.png'),mask(folder/'observed_food_mask.png'),food)
            material,colour=constrain_chroma(image,prior,steel)
            exposure=None
            if scene_exposure:
                material,exposure=steel_highlight_response(source,material,steel,plate,mask(root/'context'/case/'food.png'))
            adjusted,camera=match_camera(source,selected,material,foreground,scene_mask=plate)
            result=image*(1-alpha)+adjusted*alpha
            dest=root/output/case/variant/f.parent.name;dest.mkdir(parents=True,exist_ok=True)
            Image.fromarray(np.uint8(np.clip(np.rint(result),0,255))).save(dest/'final.png')
            (dest/'result.json').write_text(json.dumps(dict(input=f.relative_to(root).as_posix(),
                camera=camera,steel=colour,steel_exposure=exposure,food_colour=food_response,observed_transport=transport,method='Shared scene-derived material and camera response after the last generation stage'),indent=2))
        print(case,'material and camera finished',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--cases',nargs='+',required=True);p.add_argument('--tree',default='detail_final')
    p.add_argument('--variant',required=True);p.add_argument('--output',default='material_final')
    p.add_argument('--food-colour',action='store_true')
    p.add_argument('--scene-exposure',action='store_true')
    p.add_argument('--observed-transport',action='store_true')
    a=p.parse_args();finish(a.root,a.cases,a.tree,a.variant,a.output,a.food_colour,a.scene_exposure,a.observed_transport)
