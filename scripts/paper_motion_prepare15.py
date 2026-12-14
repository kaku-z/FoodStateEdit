"""CPU only. Separate the given 2D observation from the future 3D video."""
from pathlib import Path
import sys,os,subprocess,json,cv2,numpy as np
from PIL import Image
from types import ModuleType
from hashlib import sha256
from paper_ltx14 import sha,save

root=Path.cwd()
assert __debug__ and root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
assert Path(os.environ['TMPDIR']).resolve()==root/'runtime_cache/tmp' and os.environ['CUDA_VISIBLE_DEVICES']==''
src=root.parents[1]/'VACE/vace'
assert sha(src/'annotators/layout.py')=='c3e4a2e81c1ede20bae5f13ca8fc6a7bd29826692579761412ae41d67071cf60'
for name,directory in [('vace',src),('vace.annotators',src/'annotators')]:
    pkg=ModuleType(name)
    pkg.__path__=[str(directory)]
    sys.modules[name]=pkg
from vace.annotators.layout import LayoutBboxAnnotator
cv2.setNumThreads(1)
W,H=768,576



def rgb_layout(path,x):
    assert x.shape==(65,H,W,3) and x.dtype==np.uint8 and not path.exists()
    run=['ffmpeg','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
         '-video_size',f'{W}x{H}','-framerate','24','-i','pipe:0','-an','-threads','4',
         '-c:v','libx264rgb','-crf','0','-preset','fast','-movflags','+faststart',str(path)]
    subprocess.run(run,input=x.tobytes(),check=True)
    back=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(path),
           '-map','0:v:0','-threads','1','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    assert len(back)==x.nbytes,(path,len(back),x.nbytes)
    assert sha256(back).digest()==sha256(x.tobytes()).digest(),(path,sha256(back).hexdigest(),sha256(x.tobytes()).hexdigest())
    return dict(file=path.name,sha256=sha(path),rgb_sha256=sha256(back).hexdigest())


def scale(x):
    return cv2.resize(x,(W,H),interpolation=cv2.INTER_LANCZOS4)



def ease(x):
    u=min(1.,max(0.,x))
    return u**3*(10+u*(-15+6*u))

def tool2d(tool,x,y,w,h,t):
    # Head along the screen x-axis. +x points back toward the grip.
    a=np.zeros((480,640,4),np.uint8)
    cx=x+(710-x)*(1-ease(t/20))
    cy=y-64*(1-ease(t/20))
    s=float(np.clip((w+h)/168,.72,1.35))
    def pt(i,j):
        return (int(round(cx+s*i)),int(round(cy+s*(.21*i+j))))
    def bar(u,v,b,col):
        cv2.line(a,pt(*u),pt(*v),(*col,255),max(1,round(s*b)),cv2.LINE_AA)
    if tool=='chopsticks':
        gap=(.48-.27*ease((t-19)/9))*h/s
        for sign in (-1,1):
            bar((-6,sign*gap),(980,sign*(gap+72)),10,(99,57,33))
            bar((-6,sign*gap-2),(980,sign*(gap+72)-2),4,(191,131,76))
    else:
        bar((24,0),(980,0),14,(115,113,111))
        bar((24,-4),(980,-4),4,(222,223,219))
        if tool=='spoon':
            for b,col in [(1.,(232,231,226)),(.91,(104,98,91)),(.78,(157,154,149))]:
                cv2.ellipse(a,pt(0,0),(round(s*55*b),round(s*40*b)),12,0,360,(*col,255),-1,cv2.LINE_AA)
        else:
            assert tool=='fork'
            for j in (-18,-6,6,18):
                bar((10,j),(39,0),10,(165,160,156))
                bar((-12,j),(14,j),6,(213,215,209))
    return a

def sprite(photo,m,tool):
    assert m.any() and photo.shape==(480,640,3) and photo.dtype==np.uint8
    x,y,w,h=cv2.boundingRect(m.astype(np.uint8))
    cx=x+.5*w;cy=y+.5*h
    dx=int(min(640-x-w-14,max(86,1.07*w)))
    dy=-int(min(y-14,max(101,1.1*h)))
    assert dx>0 and dy<0
    bg=cv2.inpaint(photo,m.astype(np.uint8),5,cv2.INPAINT_TELEA)
    rgba=np.dstack((photo*m[...,None],m.astype(np.uint8)*255))
    video=np.empty((65,480,640,3),np.uint8)
    mask=np.empty((65,480,640),np.uint8)
    for t in range(65):
        u=ease((t-28)/32)
        p,r=dx*u,dy*u
        patch=cv2.warpAffine(rgba,np.float32([[1,0,p],[0,1,r]]),(640,480))
        cut=patch[...,3:]/255.
        utensil=tool2d(tool,cx+p,cy+r,w,h,t)
        alpha=utensil[...,3:]/255.
        # OpenCV produces premultiplied AA boundaries on the zero canvas.
        if tool=='spoon':
            im=patch[...,:3]+(1-cut)*(utensil[...,:3]+(1-alpha)*bg)
        else:
            im=utensil[...,:3]+(1-alpha)*(patch[...,:3]+(1-cut)*bg)
        video[t]=np.rint(im).clip(0,255).astype(np.uint8)
        mask[t]=np.maximum(patch[...,3],utensil[...,3])>127
    assert np.array_equal(video[0],photo) and np.array_equal(mask[0],m)
    assert mask.reshape(65,-1).any(1).all() and np.any(video[64]!=photo)
    return video,mask,[[x,y,x+w-1,y+h-1],[x+dx,y+dy,x+w-1+dx,y+h-1+dy]]

def data(d,k,clip,mask):
    assert clip.shape==(65,480,640,3) and mask.shape==clip.shape[:3]
    delta=float(np.abs(clip[1:].astype(np.int16)-clip[:1]).mean())
    assert delta>0 and mask.any()
    p=d/(k+'.npz')
    with p.open('xb') as f:
        a=clip.copy()
        a[1:]=clip[1:]^clip[:-1]
        np.savez_compressed(f,xor=a,mask=mask)
    return dict(file=str(p.relative_to(root)),control_sha256=sha(p),rgb0=sha256(clip[0]).hexdigest(),delta_l1=delta)

def prepare():
    proto=root/'p14v/protocol.json'
    assert sha(proto)=='3fc97b8bbd8b6d330ec5cd4e911e13daede1dba517c01701a82de13c729d8e93'
    original=json.loads(proto.read_bytes())
    lock=root/'p14v/lock.json'
    assert sha(lock)==original['lock']=='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4'
    table=json.loads(lock.read_bytes())['table']
    scope=[r for r in table if r['arm'] in ('full','locate3d') and r['model']=='vace' and r['seed']==11]
    assert len(scope)==13
    d=root/'p15v';l=root/'p15l'
    d.mkdir();l.mkdir()
    a={};b={};tv=[];tl=[];meta=[];panels=[]
    for row in scope:
        k=row['key']
        slot=row['photo_path']+'|'
        orig=original['assets'][slot+row['control']]
        path=root/orig['file']
        assert sha(path)==orig['control_sha256']
        with np.load(path,allow_pickle=False) as z:
            photo=z['xor'][0].copy()
            m=z['labels'][0]==1
        assert sha256(photo).hexdigest()==orig['rgb0']
        tool='fork' if row['part']=='choice' else k.split('_')[1]
        clip,mask,boxes=sprite(photo,m,tool)
        ref=data(d,k+'_sprite',clip,mask)
        a[slot+'sprite']=ref
        a[slot+'ttm_sprite']=ref
        box=np.stack(LayoutBboxAnnotator({}).forward(boxes,frame_size=[480,640],num_frames=65))
        box[0]=photo
        a[slot+'box']=data(d,k+'_box',box,(box[...,0]!=255).astype(np.uint8))
        with np.load(path,allow_pickle=False) as z:
            plan=np.bitwise_xor.accumulate(z['xor'],axis=0)
            labels=z['labels']
        assert np.array_equal(plan[0],photo) and labels.shape==mask.shape
        a[slot+'ttm_plan']=data(d,k+'_plan',plan,(labels>0).astype(np.uint8))
        for arm in ('sprite','box','ttm_sprite','ttm_plan'):
            tv.append(dict(row,group='compare15',arm=arm,control=arm,prior=''))
        old,=[r for r in table if r['arm']==row['arm'] and r['model']=='ltx' and r['seed']==11 and r['key']==k]
        assert old['prompt']==row['prompt'] and old['photo_path']==row['photo_path']
        tl.append(dict(old,group='compare15',arm='sprite',control='sprite',prior=''))
        first=root/old['photo_path']/'first.png'
        hi=np.stack([scale(f) for f in clip])
        assert np.array_equal(hi[0],np.asarray(Image.open(first))),(k,sha(first))
        p=l/(k+'.mp4')
        enc=rgb_layout(p,hi)
        b[slot+'sprite']=dict(enc,file=str(p.relative_to(root)),first=sha(first),delta_l1=ref['delta_l1'],changed=int((hi[1:]!=hi[0]).sum()))
        panels.append(np.hstack([cv2.resize(v,(200,150),interpolation=cv2.INTER_AREA) for v in [photo,clip[23],clip[45],clip[62],box[62],plan[62]]]))
        meta.append(dict(key=k,source=orig['control_sha256'],mask=sha256(m).hexdigest(),boxes=boxes,tool=tool))
        print(k,tool,boxes,ref['delta_l1'],flush=True)
    Image.fromarray(np.vstack(panels)).save(d/'inputs.jpg',quality=94)
    for target,model,tasks,assets in [(d,'vace',tv,a),(l,'ltx',tl,b)]:
        save(target/'protocol.json',dict(tag=target.name,model=model,lock=sha(lock),assets=assets,tasks=tasks,inputs=meta,
           policy=sha(root/'PICKUP_MOTION_COMPARATORS_20261214.md'),preparer=sha(Path(__file__))))
        print(target.name,len(tasks),sha(target/'protocol.json'),flush=True)
if __name__=='__main__':
    prepare()
