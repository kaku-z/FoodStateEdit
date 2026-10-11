"""Carry completed source exposure into every target-state conditioning channel."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


def write_geoedit(folder):
    geo=folder/'geoedit';geo.mkdir(exist_ok=True)
    for src,dst in [('proxy','first_frame'),('proxy','motion_signal'),('depth','depth'),('old_region','mask_old')]:
        mode=Image.Resampling.LANCZOS if src=='proxy' else Image.Resampling.NEAREST
        Image.open(folder/(src+'.png')).resize((768,576),mode).convert('RGB').save(geo/(dst+'.png'))
    foreground=(np.asarray(Image.open(folder/'food_mask.png'))>127)|(np.asarray(Image.open(folder/'spoon_mask.png'))>127)
    Image.fromarray(np.uint8(foreground)*255).resize((768,576),Image.Resampling.NEAREST).convert('RGB').save(geo/'mask.png')
    for name in ['prompt.txt','negative_prompt.txt']:shutil.copy2(folder/name,geo/name)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',nargs='+');a=p.parse_args()
    for folder in sorted(a.source.iterdir()):
        if a.cases and folder.name not in a.cases:continue
        if not (folder/'plate_lama_wide.png').exists():continue
        out=a.output/folder.name;out.mkdir(parents=True,exist_ok=True)
        for file in folder.iterdir():
            if file.is_file() and file.suffix in ['.png','.json','.txt','.npz']:shutil.copy2(file,out/file.name)
        shutil.copy2(folder/'completed_wide/proxy/final.png',out/'proxy.png')
        shutil.copy2(folder/'plate_lama_mask_wide.png',out/'old_region.png')
        old=np.asarray(Image.open(out/'old_region.png'))>127
        domain=np.asarray(Image.open(out/'domain.png'))>127
        Image.fromarray(np.uint8(domain|old)*255).save(out/'domain.png')
        data=dict(np.load(out/'geometry.npz'));depth=data['depth'];h,w=depth.shape
        yy,xx=np.indices((h,w));rays=np.stack([xx,yy,np.ones((h,w))],-1)@np.linalg.inv(data['intrinsics']).T
        normal=data['plate_axes'][:,2];floor=data['plate_point']@normal;plane=floor/(rays@normal)
        fg=(np.asarray(Image.open(out/'food_mask.png'))>127)|(np.asarray(Image.open(out/'spoon_mask.png'))>127)
        depth[old&~fg]=plane[old&~fg];data['depth']=depth;np.savez_compressed(out/'geometry.npz',**data)
        lo,hi=np.quantile(depth[np.isfinite(depth)],[.01,.99])
        Image.fromarray(np.uint8(np.clip(1-(depth-lo)/(hi-lo),0,1)*255)).save(out/'depth.png')
        write_geoedit(out)
        (out/'conditioning.json').write_text(json.dumps(dict(source=str(folder),
            source_exposure='Big-LaMa on the selected whole-instance and expanded shadow mask',
            states='RGB initial latent, depth control and unmasked context all describe the food already lifted and the plate already cleared',
            after_photograph_used=False),indent=2))
        print(folder.name,'target-state conditions prepared')


if __name__=='__main__':main()
