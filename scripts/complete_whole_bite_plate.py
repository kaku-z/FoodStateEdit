"""Complete vacated plate and its old shadow independently of utensil fusion."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label, distance_transform_edt, gaussian_filter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_mld4_lama_source import load_model


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--cases',nargs='+',default=['s10','r08','pair_000'])
    p.add_argument('--radius-scale',type=float,default=1.05);p.add_argument('--tag',default='wide')
    p.add_argument('--compose-only',action='store_true');p.add_argument('--constructed-cuts',action='store_true');a=p.parse_args()
    if not a.compose_only:
        import torch
        model,_=load_model(Path('/host/space0/guo-z/tf-ufi/material_lineage_reform_20261004/vendor'))
    read=lambda path: np.asarray(Image.open(path).convert('L'))>127
    for case in a.cases:
        folder=a.root/case;source=np.asarray(Image.open(folder/'source.png').convert('RGB'))
        selected=read(folder/'source_mask.png');food=read(a.context/case/'food.png')
        other=binary_dilation(food&~binary_dilation(selected,iterations=3),iterations=2)
        plate=read(a.context/case/'plate.png')
        radius=int(max(32,min(100,np.sqrt(selected.sum())*a.radius_scale)))
        operation=binary_dilation(selected,iterations=radius)&~other&(plate|binary_dilation(selected,iterations=8))
        foreground=read(folder/'food_mask.png')|read(folder/'spoon_mask.png')
        alpha=np.clip(distance_transform_edt(operation)/7,0,1);alpha[foreground]=0
        geometry=json.loads((folder/'geometry.json').read_text())
        cut=a.constructed_cuts and geometry.get('operation')=='edge_cut'
        if a.constructed_cuts:alpha[selected&~foreground]=1.
        if not a.compose_only:
            rgb=torch.from_numpy(source.transpose(2,0,1).astype('float32')/255)[None].cuda()
            mask=torch.from_numpy(operation.astype('float32'))[None,None].cuda()
            with torch.inference_mode():raw=model(torch.cat([rgb*(1-mask),mask],dim=1))[0].permute(1,2,0).cpu().numpy()*255
            if cut:
                Image.fromarray(np.uint8(np.clip(raw,0,255))).save(folder/f'plate_lama_unconstrained_{a.tag}.png')
                construction=np.asarray(Image.open(folder/'background.png').convert('RGB')).astype(float)
                residual=np.clip((raw-gaussian_filter(raw,(3,3,0))).mean(-1),-4,4)
                core=distance_transform_edt(selected)>2
                seed=source.astype(float).copy();seed[core]=np.clip(construction[core]+residual[core,None],0,255)
                seam=operation&~core
                tensor=torch.from_numpy(seed.transpose(2,0,1).astype('float32')/255)[None].cuda()
                seam_tensor=torch.from_numpy(seam.astype('float32'))[None,None].cuda()
                with torch.inference_mode():refined=model(torch.cat([tensor*(1-seam_tensor),seam_tensor],dim=1))[0].permute(1,2,0).cpu().numpy()*255
                raw=np.where(core[...,None],seed,refined)
                Image.fromarray(np.uint8(np.clip(seed,0,255))).save(folder/'cut_exposure_seed.png')
                Image.fromarray(np.uint8(seam)*255).save(folder/'cut_exposure_seam.png')
            Image.fromarray(np.uint8(np.clip(raw,0,255))).save(folder/f'plate_lama_{a.tag}.png')
            Image.fromarray(operation.astype('uint8')*255).save(folder/f'plate_lama_mask_{a.tag}.png')
        raw=np.asarray(Image.open(folder/f'plate_lama_{a.tag}.png').convert('RGB'))
        if cut:Image.fromarray(raw).save(folder/'cut_exposure.png')
        for candidate in [folder/'proxy.png',*sorted(folder.glob('qwen*/*/final.png'))]:
            rgb=np.asarray(Image.open(candidate).convert('RGB'))
            combined=np.uint8(np.clip(np.rint(rgb*(1-alpha[...,None])+raw*alpha[...,None]),0,255))
            out=folder/f'completed_{a.tag}'/('proxy' if candidate.name=='proxy.png' else candidate.parent.name)
            out.mkdir(parents=True,exist_ok=True);Image.fromarray(combined).save(out/'final.png')
            (out/'result.json').write_text(json.dumps(dict(case=case,food_and_spoon_source=str(candidate),
                plate_source='Explicit plate core with bounded +/-4 luminance detail; second Big-LaMa pass sees the cleared core and repairs boundary/old shadow' if cut else 'Official Big-LaMa prediction from the original photograph',
                source_mask='Selected connected instance plus expanded old-shadow region, excluding other food instances',
                source_mask_radius=radius,source_pixels=int(operation.sum()),full_removal_opacity_inside_selected=a.constructed_cuts,
                cut_exposure_constructed=cut,after_photo_used=False),indent=2))
        print(case,'plate and available candidates completed',flush=True)


if __name__=='__main__':main()
