"""Fuse generated foreground with continuous illumination on preserved materials."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--context',type=Path,required=True)
    p.add_argument('--match-camera',action='store_true');p.add_argument('--variants',nargs='+')
    p.add_argument('--cases',nargs='+')
    p.add_argument('--metal-colour',action='store_true');p.add_argument('--geometry-coverage',action='store_true')
    p.add_argument('--output-folder',default='photometric');a=p.parse_args()
    read=lambda path:np.asarray(Image.open(path).convert('RGB')).astype(float)
    mask=lambda path:np.asarray(Image.open(path).convert('L'))>127
    for folder in sorted(a.root.iterdir()):
        if a.cases and folder.name not in a.cases:continue
        if not (folder/'plate_lama_wide.png').exists():continue
        source=read(folder/'source.png');plate=read(folder/'plate_lama_wide.png')
        old=mask(folder/'plate_lama_mask_wide.png');alpha=np.clip(distance_transform_edt(old)/7,0,1)
        background=source*(1-alpha[...,None])+plate*alpha[...,None]
        foreground=mask(folder/'food_mask.png')|mask(folder/'spoon_mask.png')
        selected=mask(folder/'source_mask.png');food=mask(a.context/folder.name/'food.png')
        retained=food&~binary_dilation(selected,iterations=3)
        support=binary_dilation(foreground,iterations=8)
        support &= ~(binary_dilation(retained,iterations=3)&~binary_dilation(foreground,iterations=2))
        fg_alpha=np.clip(distance_transform_edt(support)/5,0,1)
        shadow=np.asarray(Image.open(folder/'shadow.png').convert('L'))>0
        shadow_alpha=gaussian_filter(shadow.astype(float),10)
        visible=~binary_dilation(foreground,iterations=10)
        weight=gaussian_filter(visible.astype(float),16)+1e-6
        bg_luma=background.mean(-1)
        reference=gaussian_filter(bg_luma*visible,16)/weight
        Image.fromarray(np.uint8(np.rint(background))).save(folder/'background_clean.png')
        candidates=[*folder.glob('qwen*/*/raw.png'),*folder.glob('vace*/raw.png')]
        if a.variants:candidates=[f for f in candidates if f.parent.parent.name in a.variants]
        for candidate in sorted(candidates):
            generated=read(candidate)
            metal_response=None
            if a.metal_colour:
                from spoon_reflection_prior import constrain_chroma
                generated,metal_response=constrain_chroma(generated,read(folder/'metal_color_prior.png'),mask(folder/'spoon_mask.png'))
            camera_response=None
            if a.match_camera:
                from bite_camera_response import match_camera
                generated,camera_response=match_camera(source,selected,generated,foreground)
            illumination=gaussian_filter(generated.mean(-1)*visible,16)/weight
            gain=np.clip(illumination/np.maximum(reference,1),.72,1.04)
            gain=1+shadow_alpha*(gain-1)
            shaded=background*gain[...,None]
            blend=fg_alpha
            if a.geometry_coverage:
                blend=np.asarray(Image.open(folder/'foreground_alpha.png').convert('L')).astype(float)/255
                if camera_response is not None:
                    sigma=np.sqrt(max(0,camera_response['source']['sigma_pixels']**2-.45**2))
                    blend=gaussian_filter(blend,sigma)
            final=np.clip(shaded*(1-blend[...,None])+generated*blend[...,None],0,255)
            if candidate.parent.parent==folder:name=candidate.parent.name
            else:name=candidate.parent.name if candidate.parent.parent.name=='qwen_depth' else candidate.parent.parent.name+'_'+candidate.parent.name
            out=folder/a.output_folder/name;out.mkdir(parents=True,exist_ok=True)
            Image.fromarray(np.uint8(np.rint(final))).save(out/'final.png')
            Image.fromarray(np.uint8(np.clip((gain-.7)/.35,0,1)*255)).save(out/'illumination.png')
            (out/'result.json').write_text(json.dumps(dict(case=folder.name,generator_output=str(candidate),
                background='Original photograph with Big-LaMa source exposure',foreground='Generated food and spoon; no rendered food RGB pasted back',
                unchanged_materials='Original reflectance, bounded smooth scalar illumination in the projected shadow support',
                gain_bounds=[.72,1.04],illumination_blur_pixels=16,foreground_blend_width=None if a.geometry_coverage else 5,
                coverage_source='Supersampled geometry coverage with matched camera spread' if a.geometry_coverage else 'Dilated edit support with a five-pixel feather',
                geometry_coverage=a.geometry_coverage,metal_response=metal_response,camera_response=camera_response,after_photograph_used=False),indent=2))
        print(folder.name,'photometric layers composed',flush=True)


if __name__=='__main__':main()
