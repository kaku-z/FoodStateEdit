"""Observed-only measurements on exactly the archived pickup clock windows."""
import os
import sys
assert __debug__
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'OPENCV_FOR_THREADS_NUM'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import json
import hashlib
import numpy as np
import cv2
from ray_batch import T, ROOT, output

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
cv2.setRNGSeed(0)
SOURCE=ROOT/'outputs/event_primitives_real20_20261205'
CLOCK=ROOT/'outputs/pickup_contact_20261213/clock'
DEST=T/'rhythm'
HORIZONS=(.10,.20,.40,.60)


def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def sha(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def records():
    used=read(SOURCE/'used_sources.json')
    windows=read(CLOCK/'windows.json')
    assert len(used)==len(windows)==12 and len(set(w['key'] for w in windows))==12
    assert [r['case_id'] for r in used]==[w['key'] for w in windows]
    for r,w in zip(used,windows,strict=True):
        key=w['key']
        p=SOURCE/'real_exports'/key
        prov=read(p/'provenance.json')
        video=SOURCE/'source'/(key.split('_')[1]+'.mp4')
        assert r['source']==w['source']==prov['source']
        assert r['source_frames']==prov['source_frames']
        assert sha(video)==r['video_source_sha256']==w['sha256']==prov['source_sha256']
        # Use the same crop as pickup_real_clock.py and verify against the hashed video.
        cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        assert cap.isOpened()
        dims=[cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)]
        assert abs(cap.get(cv2.CAP_PROP_FPS)-w['fps'])<1.e-3
        cap.release()
        x0,y0,x1,y1=np.rint(np.array(r['crop'])*(dims*2)).astype(int)
        assert [y1-y0,x1-x0]==prov['native_hw']
        assert r['record']['source_type']=='real'
        with np.load(p/'event_primitives.npz',allow_pickle=False) as a:
            assert a['case_id']==key and a['source_type']=='real' and a['schema_version']=='v1.0'
            kind=str(a['utensil_type'])
            assert kind==prov['kind']==key.split('_')[0] and kind in ('chopsticks','fork')
            assert a['event_names'].tolist()==['enter','contact','attach','lift']
            events=a['event_frames']
            assert events.dtype==np.int32 and events.tolist()==r['record']['event_frames']
            ts=a['timestamps_sec']
            count=int(a['num_frames'])
            begin,end=r['source_frames']
            assert ts.shape==(count,) and count==end-begin+1 and ts.dtype==np.float32
            assert np.all(np.diff(ts)>0.) and np.array_equal(ts[events],a['event_times_sec'])
            fps=float(a['fps'])
            assert abs(fps-w['fps'])<1.e-3 and np.max(abs(np.diff(ts)*fps-1))<.01
            assert begin+events[2]==w['attach']
            ix=np.array(w['frames'])-begin
            assert ix.shape==(12,) and np.array_equal(ix-events[2],w['offsets'])
            assert np.array_equal(ix-events[2],np.rint(w['fps']*np.arange(-2,10)*.08))
            assert ix.min()>=0 and ix.max()<count
            hw=a['image_hw']
            assert hw.tolist()==prov['native_hw']
            cavity=a['source_cavity_mask']
            assert cavity.dtype==bool and cavity.shape==tuple(hw)
            y,x=np.nonzero(cavity)
            center=np.array([x.mean(),y.mean()])
            assert np.max(abs(center+[x0,y0]-w['source_center']))<1.e-8
            radius=float(np.sqrt(len(y)/np.pi))
            assert abs(radius-w['source_radius'])<1.e-8 and abs(radius*w['scale']-16)<1.e-8
            entity=a['food_entity_id']
            assert entity.dtype==np.int32 and np.array_equal(entity,np.repeat([1,0],[24,18]))
            xy=a['food_tracks_xy']
            vis=a['food_vis']
            conf=a['food_conf']
            assert xy.shape==(count,42,2) and xy.dtype==np.float32 and np.isfinite(xy).all()
            assert vis.shape==conf.shape==(count,42) and vis.dtype==bool and conf.dtype==np.float32
            assert np.array_equal(vis,conf>0.) and np.all((conf>=0.)&(conf<=1.))
            observed=vis&(conf>.20)
            # Original sparse registration in the annotation working resolution (pixel centres).
            # Require both valid observations and a majority of fit inliers for the background.
            scale=(hw/np.array(prov['working_hw']))[::-1]
            work=(xy/scale-.5).astype(np.float32)
            registered=np.full((count,24,2),np.nan)
            support=np.zeros((count,2),np.int32)
            noise=np.full(count,np.nan)
            for i in range(count):
                use=observed[i]&observed[0]&(entity==0)
                q=work[i,use]
                z=work[0,use]
                support[i,0]=len(z)
                if len(z)<4:
                    continue
                A,inliers=cv2.estimateAffinePartial2D(q,z,method=cv2.RANSAC,ransacReprojThreshold=2.)
                if A is None:
                    continue
                sel=inliers[:,0].astype(bool)
                support[i,1]=sel.sum()
                if sel.sum()<max(4,len(z)/2.):
                    continue
                residual=(q[sel]@A[:,:2].T+A[:,2]-z[sel])*scale
                noise[i]=np.median(np.linalg.norm(residual,axis=1))/radius
                ok=observed[i,:24]
                registered[i,ok]=((work[i,:24][ok]@A[:,:2].T+A[:,2]+.5)*scale)/radius
            assert np.isfinite(noise[0]) and np.max(abs(registered[0]-xy[0,:24]/radius))<1.e-4
            patches=np.load(CLOCK/(key+'.npy'),allow_pickle=False)
            assert patches.shape==(12,140,140,3) and patches.dtype==np.uint8
            overlay=(xy[ix,:24]-.5-center)*w['scale']+[70.,76.]
            sources={str(f.relative_to(ROOT).as_posix()):sha(f) for f in
                     [p/'event_primitives.npz',p/'provenance.json',CLOCK/(key+'.npy')]}
            sources[video.relative_to(ROOT).as_posix()]=w['sha256']
            yield dict(key=key,kind=kind,ts=ts.astype(float),xy=registered,
                       events=events,begin=begin,fps=fps,radius=radius,source=sources,
                       support=support,noise=noise,fg_valid=observed[:,:24],
                       overlay=overlay,patches=patches,ix=ix)


def evidence(rec):
    """Plot only individually observed points. Colour marks continued support, never identity."""
    k=rec['key']
    b=rec['events'][2]
    header=np.zeros((140,182,3),np.uint8)+27
    cv2.putText(header,k,(6,48),0,.42,(245,245,245),1,cv2.LINE_AA)
    cv2.putText(header,'time from attach',(6,72),0,.38,(210,210,210),1,cv2.LINE_AA)
    cv2.putText(header,'visible / 24',(6,92),0,.38,(210,210,210),1,cv2.LINE_AA)
    panels=[header]
    for j in (2,3,4,5,7,9,10):
        idx=rec['ix'][j]
        t=rec['ts'][idx]-rec['ts'][b]
        a=rec['patches'][j].copy()
        valid=rec['fg_valid'][idx]
        for x,y in rec['overlay'][j,valid]:
            if 0<=x<140 and 0<=y<140:
                cv2.circle(a,tuple(np.rint([x,y]).astype(int)),1,(38,255,35),-1,cv2.LINE_AA)
        a[:17]=24
        cv2.putText(a,f'{t:.2f}s    {valid.sum()}/24',(5,12),0,.37,(237,237,237),1,cv2.LINE_AA)
        panels.append(a)
    return np.hstack(panels)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isidentifier()
    work=DEST/sys.argv[1]
    work.mkdir(parents=True)
    data=[]; views=[]
    for a in records():
        views.append(evidence(a))
        e,c,b,l=a['events']
        t=a['ts']-a['ts'][b]
        info=dict(key=a['key'],sources=a['source'],times=a['ts'][a['events']].tolist(),
                  radius=a['radius'],point_counts=[],diagnostics=[])
        for dt in HORIZONS:
            h=int(np.argmin(abs(t-dt)))
            z=a['xy'][b:h+1]
            good=np.isfinite(z).all(axis=(0,2))
            info['point_counts'].append(int(good.sum()))
            if good.any():
                delta=z[-1,good]-z[0,good]
                centre=np.median(delta,axis=0)
                spread=np.linalg.norm(delta-centre,axis=1)
                info['diagnostics'].append([round(float(v),3) for v in
                        (np.linalg.norm(centre),np.median(spread),np.quantile(spread,.75))])
            else:
                info['diagnostics'].append(None)
        print(a['key'],info['point_counts'],info['diagnostics'])
        data.append(info)
    output(work/'support.json',data)
    assert cv2.imwrite(str(work/'observations.jpg'),np.vstack(views),[cv2.IMWRITE_JPEG_QUALITY,94])

