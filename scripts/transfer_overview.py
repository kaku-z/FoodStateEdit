"""Display the exact requested matrix. Boundaries and captions are inspection aids only."""
from PIL import Image,ImageDraw,ImageFont
import cv2
import numpy as np
from build_transfer_gallery import BASE,OUT,TOOLS,TYPE,NAMES,measurements,sha,read
import sys

W,H=288,216
margin,pad=42,12
X=[margin+i*(W+pad) for i in range(4)]
pitch=H+40
paper='#f7f7f3'
ink='#132f30'
teal='#046952'
dim='#4a615e'


def panel(grid,raw):
    log=read(grid/'all_attempts.json')
    n=sum(q['exit_code']==0 for q in log['rows'])
    assert n==log['controls']
    canvas=Image.new('RGB',(X[-1]+W+margin,198+6*pitch+68),paper)
    pen=ImageDraw.Draw(canvas)
    def line(x,y,s,color=ink,pt=19,bold=False):
        font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',pt)
        pen.text((x,y),s,font=font,fill=color,anchor='lt')
    def put(im,i,y):
        assert im.size[0]*3==im.size[1]*4
        canvas.paste(im.resize((W,H),Image.Resampling.LANCZOS),(X[i],y))
    line(margin,28,'FOODSTATEEDIT    /    06  张开发照片    ×    03  种餐具',teal,18,True)
    line(margin,69,'换餐具后，能不能拿起指定的那一块？',ink,35,True)
    line(margin,124,'首列标出输入目标。其余列显示'+(' LTX-2.5 有布局组的原始成片末帧。' if raw else '三维动作控制的末帧，未通过视频模型。')+'空格注明未生成的原因。',dim,20)
    line(X[0],170,'原图与选定的整件食物',teal,19,True)
    for j,t in enumerate(TOOLS,1):
        count=sum(q['exit_code']==0 and q['tool']==t for q in log['rows'])
        line(X[j],170,TYPE[t]+'      %d / 6 可规划'%count,teal,19,True)
    for i,q in enumerate(log['rows']):
        a,j=divmod(i,3)
        y=208+pitch*a
        k=q['id']
        assert q['tool']==TOOLS[j]
        if j==0:
            sc=np.load(BASE/q['group']/'inputs'/q['name']/'scene.npz')
            im=sc['photo'].copy()
            paths=cv2.findContours(sc['target'].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            assert paths
            cv2.drawContours(im,paths,-1,(10,40,31),7,cv2.LINE_AA)
            cv2.drawContours(im,paths,-1,(117,255,213),3,cv2.LINE_AA)
            put(Image.fromarray(im),0,y)
            line(X[0],y+H+7,NAMES[q['name']],ink,17,True)
        if q['exit_code']==0:
            if raw:
                root=OUT/raw/'planned'/k/'11'
                clip=root/'raw.mp4'
                assert sha(clip)==read(root/'complete.json')['raw_sha256']
            else:
                root=OUT/'ltx_transfer_input'
                spec=read(root/'protocol.json')['cases'][i]
                assert spec['key']==k
                clip=root/k/spec['control']['file']
                assert sha(clip)==spec['control']['sha256']
            cap=cv2.VideoCapture(str(clip))
            assert cap.isOpened() and cap.get(5)==24
            for _ in range(65):
                ok,c=cap.read()
                assert ok and c.shape==(576,768,3)
            assert not cap.read()[0]
            cap.release()
            put(Image.fromarray(c[...,::-1]),j+1,y)
        else:
            entry={}
            measurements(grid,q,entry)
            xx=X[j+1]
            pen.rounded_rectangle((xx,y,xx+W,y+H),radius=7,fill='#efece4')
            line(xx+18,y+78,'未生成',dim,18)
            line(xx+18,y+112,entry['reason'],'#944420',21,True)
    pen.line((margin,canvas.height-82,canvas.width-margin,canvas.height-82),fill='#c7d3d0',width=2)
    line(margin,canvas.height-61,'共 %d / 18 项得到控制序列。这个计数仅描述规划覆盖，无法据此判断视频中的食物身份或动作自然度。'%n,ink,19,True)
    return canvas


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    src,mode=sys.argv[1:]
    cv2.setNumThreads(1)
    dest=BASE/('control_grid.png' if mode=='controls' else 'generated_grid.png')
    assert not dest.exists()
    pic=panel(BASE/src,'' if mode=='controls' else mode)
    pic.save(dest)
    pic.resize((640,round(640*pic.height/pic.width)),Image.Resampling.LANCZOS).save(dest.with_suffix('.jpg'),quality=90)
    print(dest,pic.size)
