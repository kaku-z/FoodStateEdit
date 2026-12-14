"""Summarize selected frames without spatial replacements or temporal resampling."""
from build_transfer_gallery import BASE,OUT,read,TYPE,NAMES,TOOLS,sha
from PIL import Image,ImageDraw,ImageFont
import cv2
import numpy as np
import sys


def strip(file,ids,w):
    a=cv2.VideoCapture(str(file))
    assert a.isOpened() and a.get(5)==24
    keep=[]
    for i in range(65):
        ok,im=a.read()
        assert ok and im.shape==(576,768,3)
        if i in ids:
            keep.append(cv2.resize(im,(w,w*3//4),interpolation=cv2.INTER_AREA)[...,::-1])
    assert len(keep)==len(ids) and not a.read()[0]
    a.release()
    return Image.fromarray(np.hstack(keep))


def render(job,tag):
    output=BASE/tag
    output.mkdir()
    plans=read(OUT/job/'finished.json')
    cases=read(OUT/'ltx_transfer_input'/'requests.json')['requests']
    assert len(cases)==18
    ids=(0,17,25,32,44,56,64)
    width=200
    label=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',16)
    for scene in NAMES:
        lines=[]
        for tool in TOOLS:
            k=scene+'_'+tool
            q,=[q for q in cases if q['id']==k]
            for item in [x for x in plans if x['case']==k]:
                raw=OUT/job/item['arm']/k/'11'/'raw.mp4'
                assert sha(raw)==item['raw_sha256'] and item['prompt']==q['prompt']
                s=strip(raw,ids,width)
                lines.append((TYPE[tool],item['arm'],s))
        assert len(lines)>0
        canvas=Image.new('RGB',(7*width+106,55+156*len(lines)),'#f7f7f3')
        pen=ImageDraw.Draw(canvas)
        pen.text((9,17),NAMES[scene],font=label,fill='#143f36')
        for i,j in enumerate(ids):
            pen.text((106+i*width+width//2,25),f'f{j:02d}',font=label,fill='#364d48',anchor='mm')
        for i,(tool,arm,s) in enumerate(lines):
            name={'image_only':'无布局','planned':'有布局'}[arm]
            y=49+156*i
            pen.text((10,y+45),tool,font=label,fill='#132f30')
            pen.text((10,y+72),name,font=label,fill='#046952' if arm=='planned' else '#535c57')
            canvas.paste(s,(106,y))
        canvas.save(output/(scene+'.jpg'),quality=93,subsampling=0)
        print(scene,len(lines))


if __name__=='__main__':
    cv2.setNumThreads(1)
    assert __debug__ and len(sys.argv)==3
    render(sys.argv[1],sys.argv[2])
