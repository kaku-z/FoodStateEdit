"""Aligned stills for comparing motion controls with raw generated clips."""
from build_transfer_gallery import BASE,OUT,sha,NAMES,TYPE,read,cv2,np
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from ray_batch import prior
import sys

INK='#102e33'
ACCENT='#00675c'
SOFT='#4a676a'
BG='#f5f6f1'
FONT='C:/Windows/Fonts/msyh'


def row_data(tag):
    prev,curr=[read(BASE/'flux'/(n+'.json')) for n in ('baseline',tag)]
    assert prev['inputs']==curr['inputs'] and prev['script_sha256']==curr['script_sha256']
    out=BASE/tag
    rows=[]
    for item in prior():
        key=item['key']
        old=Path(item['base'])
        a=read(out/key/'orientation.json')
        x=prev['cases'][key]
        y=curr['cases'][key]
        assert sha(old/'motion.npz')==x['motion_sha256']==a['old_sha256']
        assert sha(out/key/'motion.npz')==y['motion_sha256']==a['new_sha256']
        data=dict(key=key,scene=key.split('_')[0],tool=key.split('_')[1],old=old,new=out/key,
                  old_flux=x,new_flux=y,theta=a['angle_deg'],before=a['pre']['rms_px'],after=a['post']['rms_px'])
        rows.append(data)
    return rows


def pair_files(key,job='ltx_ray'):
    first='ltx_extra' if key.endswith('_spoon') else 'ltx_transfer'
    files=[OUT/d/'planned'/key/'11' for d in [first,job]]
    a,b=[read(p/'complete.json') for p in files]
    assert all(a[k]==b[k] for k in ['case','first_sha256','prompt','seed','width','height','frames','fps','arm'])
    assert a['case']==key and a['seed']==11
    assert a['layout_sha256']!=b['layout_sha256']
    for folder,m,tag in zip(files,[a,b],[first,job],strict=True):
        assert sha(folder/'raw.mp4')==m['raw_sha256']
        path=OUT/(tag+'_input')/key
        assert m['layout_sha256']==[sha(path/'planned.mp4')]
        assert sha(path/'first.png')==m['first_sha256']
    return [p/'raw.mp4' for p in files]


def clips(row,kind):
    control=[np.load(row[d]/'control.npz') for d in ['old','new']]
    masks=[d['labels'] for d in control]
    if kind=='geometry':
        imgs=[np.bitwise_xor.accumulate(d['xor'],axis=0) for d in control]
        assert np.array_equal(imgs[0][:31],imgs[1][:31])
    else:
        assert kind in ('video','vace')
        if kind=='vace':
            files=[OUT/'vace_ray'/tag/row['key']/'11/raw.mp4' for tag in ['old','ray']]
            shape=(480,640,3)
        else:
            files=pair_files(row['key'])
            shape=(576,768,3)
        imgs=[]
        for p in files:
            assert sha(p)==read(p.with_name('complete.json'))['raw_sha256']
            cap=cv2.VideoCapture(str(p))
            assert cap.get(5)==24
            frames=[]
            for _ in range(65):
                ok,x=cap.read()
                assert ok and x.shape==shape
                frames.append(x[...,::-1])
            assert not cap.read()[0]
            cap.release()
            imgs.append(np.stack(frames))
    return imgs,masks


def box0(mask):
    y,x=np.nonzero(mask==1)
    assert len(y)>100
    return np.array([x.min(),y.min(),x.max()+1,y.max()+1])


def viewport(masks,i):
    boxes=np.stack([box0(m[i]) for m in masks])
    a=boxes[:,:2].min(0)
    b=boxes[:,2:].max(0)
    w,h=b-a
    assert 0<w<=640 and 0<h<=480
    width=min(640,20*int(np.ceil(max(155,w*1.44,h*1.9)/20)))
    height=width*3//4
    left,top=np.clip(np.round(((a+b)/2-[width/2,height/2])/5).astype(int)*5,[0,0],[640-width,480-height])
    assert 0<=left<=a[0] and 0<=top<=a[1] and b[0]<=left+width<=640 and b[1]<=top+height<=480
    return np.array([left,top,left+width,top+height])


def crop(img,b,w):
    coords=tuple(np.round(b*img.shape[1]/640).astype(int))
    return Image.fromarray(img).crop(coords).resize((w,w*3//4),Image.Resampling.LANCZOS)


def label(d,x,y,text,n=18,col=INK,bold=False):
    font=ImageFont.truetype(FONT+('bd' if bold else '')+'.ttc',n)
    d.text((x,y),text,font=font,fill=col,anchor='lt')

def render(tag,kind):
    out=BASE/tag/(kind+'_sheets')
    out.mkdir()
    rows=row_data(tag)
    width=248
    H=width*3//4
    h=H+9
    ht=h*len(rows)+211
    canvas=Image.new('RGB',(150+4*(width+10)+215,ht),BG)
    draw=ImageDraw.Draw(canvas)
    title={'geometry':'控制画面','video':'LTX-2.5 原始视频','vace':'Wan2.1 VACE 1.3B 原始视频'}[kind]
    label(draw,29,21,'FOODSTATEEDIT    /    6 张开发图   ·   11 条配对   ·   '+title,18,ACCENT,True)
    label(draw,29,60,'转动手腕，保留原照片里认得出的那一面',34,INK,True)
    label(draw,29,114,'同一实体、质心轨迹和绑定时刻。框选范围由三维计划给出，两组末帧使用同一裁剪范围。右侧数值只描述输入几何。',17,SOFT)
    for j,title in enumerate(['输入照片','夹稳  /  旧轨迹 f30','原轨迹  /  f64','新轨迹  /  f64','原面可见占比']):
        label(draw,150+j*(width+10),151,title,18,ACCENT if j>=3 else INK,True)
    for line,r in enumerate(rows):
        y=185+h*line
        label(draw,29,y+52,NAMES[r['scene']],20,INK,True)
        label(draw,29,y+89,TYPE[r['tool']],18,SOFT)
        delta=r['theta']
        label(draw,29,y+128,f'转 {delta:.1f}°',15,SOFT)
        clips2,masks=clips(r,kind)
        photo=np.load(r['old']/'control.npz')['xor'][0]
        cells=[(photo,0),(clips2[0][30],30),(clips2[0][64],64),(clips2[1][64],64)]
        for j,(img,i) in enumerate(cells):
            canvas.paste(crop(img,viewport(masks,i),width),(150+j*(width+10),y))
        old,new=[r[n+'_flux']['frames'][-1] for n in ['old','new']]
        x=150+4*(width+10)
        label(draw,x,y+44,"%.1f%% → %.1f%%"%(100*old['photo'],100*new['photo']),21,ACCENT,True)
        label(draw,x,y+91,'可见的原图边缘',15,SOFT)
        label(draw,x,y+119,"%.1f%% → %.1f%%"%(100*old['edge_visible'],100*new['edge_visible']),18,INK)
        ids=[24,30,36,40,44,49,54,60,64]
        board=Image.new('RGB',(9*172+72,324),BG)
        d=ImageDraw.Draw(board)
        for j,i in enumerate(ids):
            label(d,82+j*172,10,'f'+str(i),16,SOFT)
            rect=viewport(masks,i)
            for l,k in enumerate(clips2):
                board.paste(crop(k[i],rect,168),(72+j*172,42+l*137))
        for k,t in enumerate(['原','新']):
            label(d,23,90+k*137,t,21,ACCENT,True)
        board.save(out/(r['key']+'.jpg'),quality=95,subsampling=0)
        print(r['key'],flush=True)
    canvas.save(out/'all.jpg',quality=96,subsampling=0)
    canvas.resize((900,int(ht*900/canvas.width)),Image.Resampling.LANCZOS).save(out/'preview.jpg',quality=93)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    cv2.setNumThreads(1)
    render(sys.argv[1],sys.argv[2])
