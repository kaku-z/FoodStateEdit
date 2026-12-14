"""Dump decoded-frame strips, indexed by common motion phase. No generation or metric reads these JPEGs."""
from paper_crossmodel14 import *
from PIL import Image,ImageDraw,ImageFont
import os
from pathlib import Path
import json

def pad_image(a,w,h):
    return Image.fromarray(a).resize((w,h),Image.Resampling.LANCZOS)

def strip(folder,tag,w):
    source=folder/'trace.json'
    out=folder/tag
    out.mkdir()
    rows=read(source)['details']
    models=[m for m in MODELS if any(x['task']['model']==m for x in rows.values())]
    h=w*3//4
    times=[0,23,28,35,44,55,64]
    assert len(times)==7
    for name in models:
        for key in FIXED_ORDER:
            entries=sorted((r for r in rows.values() if r['task']['model']==name and r['task']['key']==key),
                           key=lambda r:bool(r['task']['control']))
            assert len(entries)==(1 if name=='h3fl' else 2)
            sheet=Image.new('RGB',(w*7+6,(h+24)*len(entries)),(15,35,47))
            draw=ImageDraw.Draw(sheet)
            font=ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts/arial.ttf'),16)
            for i,r in enumerate(entries):
                q=r['task']
                assert sha(ROOT/r['raw'])==r['sha']
                rgb=frames(ROOT/r['raw'],name)
                steps=read_indices(name)
                for j,t in enumerate(times):
                    x,y=j*(w+1),i*(h+24)
                    txt=(name+' / '+key+' / '+q['arm']) if j==0 else 'f'+str(steps[t])
                    draw.text((x+2,y+2),txt,font=font,fill=(253,208,138) if i else 'white')
                    sheet.paste(pad_image(rgb[t],w,h),(x,y+23))
            sheet.save(out/(name+'_'+key+'.jpg'),quality=95,subsampling=0)
    print(out,len(models)*13)

if __name__=='__main__':
    cv2.setNumThreads(1)
    strip(P/'cross'/sys.argv[1],sys.argv[2],int(sys.argv[3]))
