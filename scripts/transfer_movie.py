"""Labeled display reel. Uses all successful pairs and leaves the archived raw movies alone."""
from PIL import Image,ImageDraw,ImageFont
import cv2
import numpy as np
import subprocess
import sys
from build_transfer_gallery import BASE,TYPE,NAMES,read


def movie(p,dest):
    data=read(p/'matrix.json')
    pairs=[q for q in data['rows'] if q['ok']]
    assert len(pairs)==data['n']>0 and len(data['rows'])==18
    w,h=768,576
    canvas=Image.new('RGB',(1576,718),'#0f2929')
    ink='#f6f7f0'
    accent='#b4f1d5'
    def font(n,bold=True):
        return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',n)
    assert not dest.exists()
    cmd=['ffmpeg','-loglevel','error','-nostdin','-n','-f','rawvideo','-pixel_format','rgb24',
        '-video_size','%sx%s'%canvas.size,'-framerate','24','-i','pipe:0','-an','-threads','3',
        '-c:v','libx264','-crf','14','-preset','fast','-movflags','+faststart','-pix_fmt','yuv420p',str(dest)]
    encoder=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for n,row in enumerate(pairs,1):
        left,right=[cv2.VideoCapture(str(p/row['files'][key])) for key in ('image_only','planned')]
        assert left.isOpened() and right.isOpened()
        card=canvas.copy()
        draw=ImageDraw.Draw(card)
        draw.text((20,19),'只给原图和取食指令',fill=ink,font=font(26))
        draw.text((795,19),'同一输入，增加三维规划序列',fill=accent,font=font(26))
        draw.text((1555,24),'LTX-2.5    /    24 fps    /    seed 11',anchor='ra',fill=ink,font=font(17,False))
        draw.text((21,666),'%02d / %02d     %s   ·   %s'%(n,len(pairs),NAMES[row['scene']],TYPE[row['tool']]),font=font(24),fill=ink)
        draw.text((1555,669),'开发照片   ·   展示 18 项中可规划的 %d 对   ·   全部未生成原因见结果页'%len(pairs),anchor='ra',font=font(18,False),fill='#c4d8d1')
        base=np.asarray(card)
        for i in range(65):
            buf=base.copy()
            for cap,x in ((left,14),(right,794)):
                ok,frame=cap.read()
                assert ok and frame.shape==(h,w,3)
                buf[66:66+h,x:x+w]=frame[...,::-1]
            buf[-5:,:int((i+1)*canvas.width/65)]=[151,230,182]
            encoder.stdin.write(buf.tobytes())
        assert not left.read()[0] and not right.read()[0]
        left.release()
        right.release()
    encoder.stdin.close()
    assert encoder.wait()==0
    cap=cv2.VideoCapture(str(dest))
    assert cap.get(5)==24.
    n=0
    while cap.read()[0]:
        n+=1
    cap.release()
    assert n==65*len(pairs)
    print(n,canvas.size,dest,dest.stat().st_size,flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    assert __debug__ and len(sys.argv)==3
    movie(BASE/sys.argv[1],BASE/sys.argv[2])
