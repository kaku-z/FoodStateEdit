"""Automatic paired exports after supplemental stages. No inference or resampling of saved movies."""
from pathlib import Path
import numpy as np,cv2,csv,shutil,sys,json,os,zipfile
from functools import lru_cache
from paper_tracker14 import ROOT,read,sha,frames,save,LOCK
P=ROOT
CHOICE=['lower_left','upper','lower_right']
SPEC=read(P/'p14v/lock.json')
assert sha(P/'p14v/lock.json')==LOCK
ACTIONS=[r['key'] for r in SPEC['table'] if r['model']=='vace' and r['seed']==11 and r['arm']=='full']
assert len(set(ACTIONS))==len(ACTIONS)==10
SITES=SPEC['measure']['sites']
PATHS='02e4cfd0c834c6ce99793d3740388fd660ac052936a7c10f7e128923063488ef'
WINDOW=np.arange(30,55)

def geometry_id(key): return ('motion_' if key in CHOICE else 'full_')+key

@lru_cache(maxsize=13)
def plan(key):
    d=P/'motion15_rays'
    assert key in CHOICE+ACTIONS and sha(d/'complete.json')==PATHS
    s=geometry_id(key)
    p=d/(s+'.npz')
    assert sha(p)==read(d/'complete.json')['positions'][s]
    with np.load(p,allow_pickle=False) as z:
        m=(z['frames']>=30)&(z['frames']<=54)
        assert np.array_equal(z['frames'][m],WINDOW)
        q=z['xy']; f=z['uv'][m]-q; g=z['active'][m]
    assert f.shape==(25,9,2) and g.shape==(25,9) and g.dtype==bool and g.sum()>0
    return q,f,g

def alignment(key,track):
    q,a,g=plan(key)
    k=CHOICE.index(key) if key in CHOICE else 0
    s=slice(9*k,9*(k+1))
    with np.load(track,allow_pickle=False) as z:
        assert z['tracks'].shape==(65,75,2) and z['visible'].shape==(65,75)
        v=z['visible'][WINDOW,s]
        loc=z['tracks'][:,s].astype(float)
        assert np.array_equal(z['xy'][s],q) and np.max(np.abs(loc[0]-q))<.001
    assert v.dtype==bool and np.isfinite(loc).all()
    b=loc[WINDOW]-loc[0]
    joint=v&g
    A=np.sum(a*a,axis=2)
    B=np.sum(b*b,axis=2)
    G=A[g].sum()
    U=B[joint].sum()
    cross=(a*b)[joint].sum()
    assert G>0
    score=2*cross/(G+U)
    delta=g[...,None]*(a-v[...,None]*b)
    assert -1.<=score<=1. and abs(1-score-np.sum(delta*delta)/(G+U))<1.e-10
    rate=A[joint].sum()/G
    assert abs(score)<=np.sqrt(rate)+1.e-10
    epe=float(np.mean(np.linalg.norm(b[joint]-a[joint],axis=1))) if joint.any() else None
    values=dict(S=float(score),visible=float(joint.sum()/g.sum()),energy_coverage=float(rate),
        mean_error=epe,joint=int(joint.sum()),planned=int(g.sum()),plan_energy=float(G),
        tracked_energy=float(U),dot=float(cross),track_digest=sha(track))
    return values


def measure(r,group):
    q=r['task']; k=q['key']; name=q['model']
    dish='broccoli' if k in CHOICE else k.split('_')[0]
    i=CHOICE.index(k) if k in CHOICE else 0
    raw=P/r['raw'];track=P/group/r['file']
    assert sha(raw)==r['raw_sha256'] and sha(track)==r['sha']
    rgb=frames(raw,name)
    yy,xx=np.ogrid[:480,:640]
    color=[]
    for x,y in SITES[dish]:
        reg=(xx-x)**2+(yy-y)**2<=100
        assert reg.sum()==317
        color.append(np.abs(rgb[55:,reg].astype(np.int16)-rgb[0,reg]).mean((1,2)).mean())
    with np.load(track,allow_pickle=False) as z:
        assert np.array_equal(z['xy'][[4,13,22]],SITES[dish])
        vis=z['visible'][55:,:27].reshape(10,3,9)
        delta=(z['tracks'][55:,:27].astype(float)-z['xy'][:27]).reshape(10,3,9,2)
    motion=(np.linalg.norm(delta,axis=3)*vis).mean((0,2))
    a=q['arm']
    if a in ('locate','image'): a='text'
    if a in ('full','locate3d'): a='plan'
    assert q['seed']==11
    f=dict(key=k,photo=dish,model=name,arm=a,target=i,seed=11,part=q['part'],file='streams/'+name+'_'+k+'_'+a+'.mp4',sha=r['raw_sha256'],prompt=q['prompt'])
    for code,v in [('D',color),('M',motion)]:
        other=np.delete(v,i)
        f.update({code:float(v[i]-other.mean()),code+'_top':int(v[i]>other.max()),code+'_target':float(v[i]),code+'_refs':float(other.mean())})
    f['visible_late']=float(vis[:,i].mean())
    f.update(alignment(k,track))
    return f

def table(path,rows):
    assert len(rows)>0
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def emit():
    dest=P/'motion15_export'
    dest.mkdir()
    (dest/'streams').mkdir()
    records=[]
    for group in ('ct14s','ct14v','ct14e','ct15motion'):
        for r in read(P/group/'finished.json'):
            q=r['task']
            if q['seed']!=11 or q['arm'] not in ('image','full','locate','locate3d','sprite','box','ttm_sprite','ttm_plan','end','end_plan'):
                continue
            assert q['model'] in ('ltx','vace') and q['key'] in CHOICE+ACTIONS
            f=measure(r,group)
            path=dest/f['file']
            assert not path.exists()
            shutil.copyfile(P/r['raw'],path)
            assert sha(path)==f['sha']
            records.append(f)
            print('decoded',len(records),f['file'],flush=True)
    arms={'ltx':['text','end','sprite','plan','end_plan'],'vace':['text','box','sprite','ttm_sprite','plan','ttm_plan']}
    mapping={(f['model'],f['key'],f['arm']):f for f in records}
    assert len(mapping)==len(records)==143
    summary=[];pairs=[]
    for k in CHOICE+ACTIONS:
        assert len({r['prompt'] for r in records if r['key']==k})==1
    for name,selected in arms.items():
        tests=[('plan','text'),('plan','sprite')]
        tests+=([('end_plan','end'),('end','text'),('end_plan','plan')] if name=='ltx' else [('plan','box'),('ttm_sprite','sprite'),('ttm_plan','plan'),('ttm_plan','ttm_sprite')])
        for part,keys in [('choice',CHOICE),('actions',ACTIONS)]:
            for left,right in [(x,'') for x in selected]+tests:
                batch=[mapping[name,k,left] for k in keys]
                photos=sorted({r['photo'] for r in batch})
                row=dict(model=name,part=part,condition=left,subtract=right,n=len(keys),photos=len(photos))
                for field in ['D','M','D_top','M_top','S','visible_late','energy_coverage']:
                    diffs=[f[field]-(mapping[name,f['key'],right][field] if right else 0) for f in batch]
                    row[field]=float(np.mean([np.mean([v for v,r in zip(diffs,batch) if r['photo']==photo]) for photo in photos]))
                    if field.endswith('_top'):
                        row[field+'_count']=sum(diffs)
                (pairs if right else summary).append(row)
    table(dest/'clips.csv',records)
    table(dest/'summary.csv',summary)
    table(dest/'paired.csv',pairs)
    shutil.copyfile(P/'PICKUP_MOTION_COMPARATORS_20261214.md',dest/'protocol.md')
    shutil.copyfile(P/'p15v2/inputs.jpg',dest/'inputs.jpg')
    for k in CHOICE+ACTIONS:
        for a in ('ttm_sprite','ttm_plan'):
            shutil.copyfile(P/'p15v2_out'/a/k/'11/telemetry.json',dest/(a+'_'+k+'.json'))
    order=CHOICE+ACTIONS
    payload=json.dumps(dict(arms=arms,keys=order,records=records),allow_nan=False).replace('<',r'\u003c')
    template=(P/'paper_motion15.html').read_text(encoding='utf8')
    assert template.count('@@DATA@@')==1
    with (dest/'index.html').open('x',encoding='utf8') as f:f.write(template.replace('@@DATA@@',payload))
    package=P/'motion15_export.zip'
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(P).as_posix())
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None and len([n for n in z.namelist() if n.endswith('.mp4')])==143
    print('export verified',sha(package),flush=True)

if __name__=='__main__':
    cv2.setNumThreads(1)
    assert __debug__ and Path.cwd()==ROOT and os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1]=='input':
        for key in CHOICE+ACTIONS:plan(key)
        old=read(P/'ct14s/finished.json')
        r,=[x for x in old if x['task']['key']=='upper' and x['task']['arm']=='locate3d' and x['task']['seed']==11]
        print('real baseline readout',measure(r,'ct14s'),flush=True)
    else:
        assert sys.argv[1]=='export'
        emit()
