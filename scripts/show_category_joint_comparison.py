"""Keep both input seeds and both harmonization strengths side by side."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--trees',nargs=3,default=['source_final','joint_028','joint_045']);p.add_argument('--output',default='joint_comparison')
    a=p.parse_args();r=a.root
    policy=json.loads((r/'policy.json').read_text());d=policy['detail'];out=r/a.output;out.mkdir(exist_ok=True)
    for row in json.loads((r/'manifest.json').read_text())['cases']:
        c=row['id'];mask=np.asarray(Image.open(r/'cases'/c/'food_mask.png'))>127
        y,x=np.where(mask);pad=38;box=(max(0,int(x.min()-pad)),max(0,int(y.min()-pad)),min(640,int(x.max()+pad)),min(480,int(y.max()+pad)))
        for seed in policy['detail_seeds']:
            paths=[r/t/c/d['variant']/f'sigma{d["sigma"]:g}_seed{seed}/final.png' for t in a.trees]
            if not all(f.exists() for f in paths):continue
            sheet=Image.new('RGB',(1280,740),'white');draw=ImageDraw.Draw(sheet)
            for i,(f,label) in enumerate(zip(paths,a.trees)):
                im=Image.open(f).convert('RGB');view=im.copy();view.thumbnail((420,315));sheet.paste(view,(i*426,30))
                crop=im.crop(box);crop.thumbnail((410,355));sheet.paste(crop,(i*426,370));draw.text((i*426+5,6),c+f' / {seed} / '+label,fill='black')
            sheet.save(out/f'{c}_seed{seed}.png')


if __name__=='__main__':main()
