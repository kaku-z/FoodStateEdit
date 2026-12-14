"""Development-only LTX input hashes, labels for case selection, and raw frame decoding."""
import os
import sys
assert __debug__
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
          'OPENCV_FOR_THREADS_NUM','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import json
from hashlib import file_digest,sha256
from datetime import datetime,timezone
import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'outputs/pickup_transfer_20261213'
OUT=ROOT/'outputs/pickup_contact_20261213'
DEST=T/'rhythm'
HW=(576,768)
CLOCKS=(28,30)
LOCK=DEST/'decoded_protocol.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    with p.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text('utf8'))


def save(p,obj):
    with p.open('x',encoding='utf8') as f:
        json.dump(obj,f,allow_nan=False,ensure_ascii=False,indent=2)


def roster():
    plan=read(T/'beat2/plan.json')['cases']
    assert len(plan)==len(set(k['key'] for k in plan))==8
    rows=[]
    for item in plan:
        key=item['key']
        name,kind=key.split('_')
        assert kind in ('chopsticks','fork') and name in ('potato','pineapple','broccoli','chicken','roast','sausage')
        ref=T/('ray1' if kind=='fork' else 'jaw_ray1')/key
        assert ref==Path(item['reference'])
        src=Path(item['src'])
        assert src==T/('new_geometry' if name in ('roast','sausage','chicken') else 'cross')/'inputs'/name
        identity=read(src/'identity.json')
        assert identity=={k:sha(src/k) for k in ('scene.npz','surface.npz')}
        assert read(ref/'request.json')==read(T/'beat2'/key/'request.json')==dict(kind=kind,input_sha256=identity)
        rows.append(dict(key=key,src=src.relative_to(T).as_posix(),kind=kind,identity=identity,
                         ref=ref.relative_to(T).as_posix(),old_tag='ltx_ray' if kind=='fork' else 'ltx_coupled'))
    assert sum(k['kind']=='fork' for k in rows)==6
    return rows


def manifest(row,arm):
    assert arm in ('old','beat')
    key=row['key']
    tag=row['old_tag'] if arm=='old' else 'ltx_beat'
    src=OUT/(tag+'_input')
    layout=src/key/'planned.mp4'
    first=src/key/'first.png'
    p=OUT/tag/'planned'/key/'11'/'raw.mp4'
    meta=read(p.with_name('complete.json'))
    item,=[r for r in read(src/'protocol.json')['cases'] if r['key']==key]
    assert item['from_dir']==(row['ref'] if arm=='old' else 'beat2/'+key)
    assert meta['case']==key and meta['arm']=='planned' and meta['seed']==11
    assert (meta['frames'],meta['fps'],meta['height'],meta['width'])==(65,24,*HW)
    assert meta['raw_sha256']==sha(p) and meta['reference_videos']==1
    assert meta['first_sha256']==item['first_sha256']==sha(first)
    assert meta['layout_sha256']==[item['control']['sha256']]==[sha(layout)]
    assert meta['prompt']==item['prompt']
    control=T/item['from_dir']
    report=read(control/'complete.json')
    assert item['condition_sha']==report['control_sha256']==sha(control/'control.npz')
    assert report['request']==row['identity'] and report['tool']==row['kind']
    return dict(raw=p.relative_to(OUT).as_posix(),raw_sha256=sha(p),receipt=sha(p.with_name('complete.json')),
                first=meta['first_sha256'],prompt=meta['prompt'],condition=item['condition_sha'],
                protocol=sha(src/'protocol.json'),folder=item['from_dir'],
                layout=layout.relative_to(OUT).as_posix(),layout_sha256=sha(layout))


def target(row):
    with np.load(T/row['src']/'scene.npz',allow_pickle=False) as d:
        y=d['target']
        assert y.shape==(480,640) and y.dtype==bool and 150<y.sum()<.09*y.size
        mask=cv2.resize(y.astype('uint8'),HW[::-1],interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        radius=float(np.sqrt(y.sum()/np.pi)*1.2)
        assert abs(mask.sum()/np.pi/radius**2-1)<.05
    return mask,radius


def decode(receipt,stream):
    assert stream in ('raw','layout')
    path=OUT/receipt[stream]
    assert sha(path)==receipt[stream+'_sha256']
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT)==65 and cap.get(cv2.CAP_PROP_FPS)==24.
    assert (cap.get(cv2.CAP_PROP_FRAME_HEIGHT),cap.get(cv2.CAP_PROP_FRAME_WIDTH))==HW
    video=np.empty((65,*HW,3),np.uint8)
    for i in range(65):
        ok,frame=cap.read()
        assert ok and frame.dtype==np.uint8 and frame.shape==(*HW,3)
        assert round(cap.get(cv2.CAP_PROP_POS_FRAMES))==i+1
        video[i]=frame
    ok,frame=cap.read()
    assert not ok and frame is None
    cap.release()
    return video


def pane(video,mask,radius,key,overlay=None):
    y,x=np.nonzero(mask)
    center=np.array([x.mean(),y.mean()])
    scale=19./radius
    mat=np.c_[np.eye(2)*scale,[82.,91.]-scale*center]
    left=np.full((160,184,3),32,np.uint8)
    cv2.putText(left,key,(4,60),0,.45,(238,238,238),1,cv2.LINE_AA)
    cv2.putText(left,f'R {radius:.1f}px',(4,89),0,.43,(238,238,238),1,cv2.LINE_AA)
    cells=[left]
    for t in [0,24,28,30,33,35,38,42,44]:
        v=cv2.warpAffine(video[t],mat,(164,160))
        if overlay is not None:
            for a,b in overlay[t]*scale+mat[:,2]:
                if 0<=a<164 and 0<=b<160:
                    cv2.circle(v,(round(a),round(b)),1,(61,238,115),-1,cv2.LINE_AA)
        v[:16]=31
        cv2.putText(v,'f'+str(t),(4,12),0,.37,(240,240,240),1,cv2.LINE_AA)
        cells.append(v)
    return np.hstack(cells)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isidentifier()
    folder=DEST/('decoded_'+sys.argv[1])
    folder.mkdir(parents=True)
    panels=[]; hashes=[]
    for row in roster():
        m=manifest(row,'old')
        mask,radius=target(row)
        v=decode(m,'raw')
        hashes.append(m)
        panels.append(pane(v,mask,radius,row['key']))
    save(folder/'sources.json',hashes)
    assert cv2.imwrite(str(folder/'inputs.jpg'),np.vstack(panels),[cv2.IMWRITE_JPEG_QUALITY,94])

