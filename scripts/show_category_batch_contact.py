"""Native-scene, both-seed head and source-change sheets for every input."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def box(mask,pad=22):
    y,x=np.where(mask)
    return max(0,int(x.min())-pad),max(0,int(y.min())-pad),min(mask.shape[1],int(x.max())+pad+1),min(mask.shape[0],int(y.max())+pad+1)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--tree');a=p.parse_args()
    root=a.root;policy=json.loads((root/'policy.json').read_text());detail=policy['detail'];tree=a.tree or policy['final_tree']
    tiles=[];native=[]
    for item in json.loads((root/'manifest.json').read_text())['cases']:
        c=item['id'];folder=root/'cases'/c
        paths=[root/tree/c/detail['variant']/f'sigma{detail["sigma"]:g}_seed{s}/final.png' for s in policy['detail_seeds']]
        if not all(f.exists() for f in paths):continue
        source=Image.open(root/item['input']).convert('RGB');images=[Image.open(f).convert('RGB') for f in paths]
        w,h=source.size
        pair=Image.new('RGB',(w*len(images),h+28),'white');pd=ImageDraw.Draw(pair)
        for i,(im,seed) in enumerate(zip(images,policy['detail_seeds'])):
            pair.paste(im,(i*w,28));pd.text((i*w+5,6),f'{c} / seed {seed}',fill='black')
        native.append(pair)
        food=np.asarray(Image.open(folder/'food_mask.png'))>127;selected=np.asarray(Image.open(root/'context'/c/'selected.png'))>127
        tile=Image.new('RGB',(1120,300),'#ededed');d=ImageDraw.Draw(tile)
        panels=[images[0],images[0].crop(box(food)),images[1].crop(box(food)),source.crop(box(selected)),images[0].crop(box(selected))]
        slots=[(0,320),(320,200),(520,200),(720,200),(920,200)]
        for im,(x,width),label in zip(panels,slots,['scene / seed 11','head / seed 11','head / seed 23','source before','source after']):
            im=im.copy();im.thumbnail((width-8,265));tile.paste(im,(x+4,30));d.text((x+4,10),label,fill='black')
        d.text((4,280),c,fill='black');tiles.append(tile)
    out=root/'batch_visual';out.mkdir(exist_ok=True)
    for start in range(0,len(tiles),6):
        group=tiles[start:start+6];sheet=Image.new('RGB',(1120,300*len(group)),'white')
        for i,tile in enumerate(group):sheet.paste(tile,(0,300*i))
        sheet.save(out/f'{tree}_{start//6}.jpg',quality=96)
    pairs=root/'native_pairs';pairs.mkdir(exist_ok=True)
    for start in range(0,len(native),2):
        group=native[start:start+2];sheet=Image.new('RGB',(max(t.width for t in group),sum(t.height for t in group)),'white')
        y=0
        for tile in group:sheet.paste(tile,(0,y));y+=tile.height
        sheet.save(pairs/f'{tree}_{start//2:02d}.png')
    print('Complete case pairs displayed:',len(tiles))


if __name__=='__main__':main()
