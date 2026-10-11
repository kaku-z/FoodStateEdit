"""Create the same manifest interface for a directory of new category photos."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image,ImageOps


def main():
    p=argparse.ArgumentParser();p.add_argument('--images',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--policy',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    policy=json.loads(a.policy.read_text());cases=[]
    for f in sorted(a.images.iterdir()):
        if f.suffix.lower() not in ['.png','.jpg','.jpeg','.webp']:continue
        data=f.read_bytes();identity=hashlib.sha256(data).hexdigest()[:16]
        folder=a.output/'inputs'/identity;folder.mkdir(parents=True,exist_ok=True)
        photo=ImageOps.exif_transpose(Image.open(f)).convert('RGB')
        # Keep comparable pixel scale and dimensions accepted by the image VAE.
        scale=min(1,1024/max(photo.size));size=tuple(max(32,round(v*scale/32)*32) for v in photo.size)
        photo.resize(size,Image.Resampling.LANCZOS).save(folder/'before.png')
        cases.append(dict(id=identity,input='inputs/'+identity+'/before.png',category=policy['category'],split='evaluation',original=str(f.resolve())))
    (a.output/'manifest.json').write_text(json.dumps(dict(category=policy['category'],cases=cases,after_images_used=False,
        dataset='User image directory',independence='Not established automatically'),indent=2))
    if a.policy.resolve()!=(a.output/'policy.json').resolve():shutil.copy2(a.policy,a.output/'policy.json')
    (a.output/'logs').mkdir(exist_ok=True)
    print(len(cases),'category images prepared')


if __name__=='__main__':main()
