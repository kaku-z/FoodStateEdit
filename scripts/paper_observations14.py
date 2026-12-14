"""Measure the locked source-site contrasts in decoded videos. One input, one file, one immutable record."""
from paper_freeze14 import *
import cv2,sys
from collections import defaultdict
from paper_pack14 import LOCK

def spec():
    assert __debug__ and sha(P/'lock.json')==LOCK
    q=read(P/'lock.json')
    assert q['measure']['sites']==SITES and sha(P/'anchor_placement.jpg')==q['placement']
    return q

def uid(q):
    return '_'.join([q['model'],q['part'],q['arm'],q['key'],str(q['seed'])])

def seq(group):
    locked=spec()
    if group=='archive':
        rows=[x for x in locked['table'] if x['prior']]
        for i,(x,saved) in enumerate(zip(rows,locked['archive'],strict=True)):
            pp=ROOT/saved['file']
            assert pp==R/x['prior']/x['key']/'11/raw.mp4' and sha(pp)==saved['sha']
            c=read(pp.parent/'complete.json')
            assert c['arm']==x['prior'].split('/')[1] and c['case']==x['key'] and c['seed']==x['seed']
            assert c['raw_sha256']==saved['sha'] and c['prompt']==x['prompt']
            yield x,pp,c
        return
    inputs=P/group
    m=read(inputs/'protocol.json')
    rows=[x for x in locked['table'] if x['group'] in m['groups'] and not x['prior']]
    assert rows==m['tasks'] and len(rows)>0 and sha(inputs/'lock.json')==LOCK
    assert '\nexit=0 ' in (P/(group+'.log')).read_text('utf8')
    out=P/(group+'_out')
    cfg=read(out/'settings.json')
    if m['model']=='ltx':
        assert cfg['protocol_sha256']==sha(inputs/'protocol.json') and cfg['script_sha256']==sha(ROOT/'scripts/paper_ltx14.py')
        ref=read(R/'ltx_carry/settings.json')
        for k in ('torch','sdk_sha256','quantization','offload','sigmas','layout_stages','guide_strength','guide_frames',
                  'reference_scale','reference_temporal_scale','project_hooks','frame_rate','num_frames','width','height','extra_event_references'):
            assert cfg[k]==ref[k],k
    else:
        assert m['model']=='vace' and cfg['protocol']==sha(inputs/'protocol.json') and cfg['script']==sha(ROOT/'scripts/paper_vace14.py')
        ref=read(R/'vace_carry/settings.json')
        assert cfg['backend']==ref['backend'] and cfg['reference_11']==ref['settings']
    for x,c in zip(rows,read(out/'finished.json'),strict=True):
        pp=out/x['arm']/x['key']/str(x['seed'])/'raw.mp4'
        assert c==read(pp.parent/'complete.json')
        assert (c['arm'],c['case'],c['prompt'],c['seed'])==(x['arm'],x['key'],x['prompt'],x['seed'])
        asset=m['assets'][x['photo_path']+'|'+x['control']]
        assert c['frames']==65 and c['fps']==24 and c['raw_sha256']==sha(pp)
        if x['model']=='ltx':
            assert c['first_sha256']==asset['first'] and c['layout_sha256']==([asset['sha256']] if x['control'] else [])
        else:
            assert c['source_sha256']==asset['rgb0'] and c['control_sha256']==(asset['control_sha256'] if x['control'] else None)
        yield x,pp,c

def info(q):
    if q['part']=='paired':
        dish,tool=q['key'].split('_')
        k=0
    else:
        assert q['part']=='choice'
        dish,tool='broccoli','fork'
        k=None if q['arm']=='neutral' else CHOICE.index(q['key'])
    return dish,tool,k

def decode(path,model,resize=True):
    h,w={'ltx':(576,768),'vace':(480,640)}[model]
    v=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    assert v.isOpened() and v.get(cv2.CAP_PROP_FRAME_COUNT)==65 and v.get(cv2.CAP_PROP_FPS)==24,path
    arr=np.empty((65,480,640,3) if resize else (65,h,w,3),np.uint8)
    for t in range(65):
        ok,im=v.read()
        assert ok and im.shape==(h,w,3) and im.dtype==np.uint8,(path,t)
        arr[t]=(cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA) if resize else im)[...,::-1]
    assert not v.read()[0]
    v.release()
    return arr

def vector(values,k):
    s=np.asarray(values,float)
    assert s.shape==(3,) and np.isfinite(s).all()
    if k is None:
        return dict(scores=s.tolist(),assigned=False)
    target=float(s[k])
    alt=np.delete(s,k)
    d=float(alt.mean())
    return dict(scores=s.tolist(),assigned=True,target=target,other=d,diff=target-d,
                margin=target-float(alt.max()),largest=int(target>alt.max()))

def site_metrics(rgb,q):
    dish,tool,k=info(q)
    out={}
    v,u=np.mgrid[:480,:640]
    for r in [6,10,14]:
        traces=[]
        for x,y in SITES[dish]:
            area=(v-y)**2+(u-x)**2<=r*r
            assert area.sum()=={6:113,10:317,14:613}[r]
            values=rgb[:,area].astype(np.int16)
            d=np.abs(values-values[:1]).mean((1,2))
            assert d.shape==(65,) and d[0]==0
            traces.append(d)
        t=np.stack(traces,1)
        out[str(r)]=dict(curves=t.tolist(),late=vector(t[55:65].mean(0),k),early=vector(t[1:11].mean(0),k))
    return out

def measure_sources(group,dest):
    assert not dest.exists()
    dest.mkdir()
    receipts=[]
    for q,p,c in seq(group):
        arr=decode(p,q['model'])
        s=site_metrics(arr,q)
        identifier=uid(q)
        path=dest/(identifier+'.json')
        first=sha256(arr[0].tobytes()).hexdigest()
        save(path,dict(task=q,raw=p.relative_to(ROOT).as_posix(),source=c['raw_sha256'],first=first,readings=s))
        receipts.append(dict(id=identifier,sha=sha(path),raw_sha=c['raw_sha256'],elapsed=c['elapsed']))
    assert receipts and len(set(v['id'] for v in receipts))==len(receipts)
    save(dest/'finished.json',dict(lock=LOCK,codec=cv2.__version__,method=sha(Path(__file__)),group=group,rows=receipts))
    print(group,'decoded',len(receipts),sum(1 for q in receipts if 'neutral' in q['id']),flush=True)

def track_metrics(a,q):
    xy,tr,v=(a[key] for key in ('xy','tracks','visible'))
    assert tr.shape==(65,75,2) and v.shape==(65,75) and v.dtype==bool and xy.shape==(75,2)
    assert tr.dtype==xy.dtype==np.float32 and np.max(abs(tr[0]-xy))<.001 and v[0].all()
    dish,tool,k=info(q)
    assert np.array_equal(xy[[4,13,22]],np.array(SITES[dish]))
    delta=tr.astype(float)-xy
    slots=v[:,:27].reshape(65,3,9)
    view=delta[:,:27].reshape(65,3,9,2)
    dist=np.linalg.norm(view,axis=-1)
    weighted=dist*slots
    vv=slots[55:].sum((0,2))
    gross=weighted[55:].sum((0,2))
    mean=vector(gross/90,k)
    raw_visible=[float(x/n) if n else None for x,n in zip(gross,vv,strict=True)]
    grid=v[:,27:]
    ok=(grid.sum(1)>0)
    corrected=None
    shifts=[]
    for j in range(65):
        if ok[j]:
            shifts.append(np.median(delta[j,27:][grid[j]],axis=0).tolist())
        else:
            shifts.append(None)
    if np.all(ok[55:]):
        z=np.array(shifts[55:])[:,None,None,:]
        corrected=vector((np.linalg.norm(view[55:]-z,axis=-1)*slots[55:]).mean((0,2)),k)
    timed=[]
    for i in range(3):
        times=[]
        for j in range(28,65):
            mask=slots[28,i]&slots[j,i]
            times.append(float(np.median(np.linalg.norm((view[j,i]-view[28,i])[mask],axis=-1))) if mask.sum()>=5 else None)
        timed.append(times)
    return dict(motion=mean,visible=(vv/90).tolist(),visible_only=raw_visible,corrected=corrected,
                unmeasured_grid_frames=np.where(~ok)[0].tolist(),grid_delta=shifts,
                early=vector(weighted[1:11].mean((0,2)),k),curves=weighted.mean(-1).tolist(),
                visibility_by_frame=slots.mean(-1).tolist(),from28=timed)


def measure_tracks(group,dest):
    assert not dest.exists()
    source=P/group
    s=read(source/'settings.json')
    assert s['lock']==LOCK and s['predictor']=='783536d6c77790fa6c8e005f2df1d6bd4f0d8955c2c67d464bfb4e64d366375f'
    assert s['weights']=='2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834'
    assert s['script']==sha(ROOT/'scripts/paper_tracker14.py')
    assert '\nexit=0 ' in (P/(group+'.log')).read_text('utf8')
    entries=read(source/'finished.json')
    records=[raw for g in s['groups'] for raw in seq(g)]
    dest.mkdir()
    receipts=[]
    for (q,p,c),e in zip(records,entries,strict=True):
        assert e['task']==q and e['raw_sha256']==c['raw_sha256'] and p.as_posix().endswith('/'+e['raw'])
        fp=source/e['file']
        assert e['sha']==sha(fp)
        with np.load(fp,allow_pickle=False) as a:
            assert int(a['visible'][55:,:27].sum())==e['visible_items']
            b=track_metrics(a,q)
        identifier=uid(q)
        path=dest/(identifier+'.json')
        save(path,dict(task=q,source=e['raw_sha256'],file=fp.relative_to(ROOT).as_posix(),tracks=e['sha'],readings=b))
        receipts.append(dict(id=identifier,sha=sha(path),raw_sha=e['raw_sha256'],elapsed=e['elapsed']))
    assert len(set(z['id'] for z in receipts))==len(receipts)>0
    save(dest/'finished.json',dict(lock=LOCK,method=sha(Path(__file__)),group=group,rows=receipts))
    print(group,'tracking measurements',len(receipts),flush=True)

def collect(groups):
    complete={}
    data=defaultdict(dict)
    for group in groups:
        dest=P/'measure'/group
        receipt=read(dest/'finished.json')
        assert receipt['lock']==LOCK and receipt['group']==group and receipt['method']==sha(Path(__file__))
        mode='motion' if group.startswith('ct') else 'source'
        for r in receipt['rows']:
            ident=r['id']
            path=dest/(ident+'.json')
            assert sha(path)==r['sha']
            q=read(path);x=q['task']
            assert uid(x)==ident and q['source']==r['raw_sha']
            if ident in complete:
                assert complete[ident]==x and data[ident]['sha']==r['raw_sha']
            else:
                complete[ident]=x
                data[ident].update(task=x,sha=r['raw_sha'])
            assert mode not in data[ident]
            data[ident][mode]=q['readings']
            data[ident][mode+'_elapsed']=r['elapsed']
            if mode=='source':
                data[ident].update(raw=q['raw'],first=q['first'])
            else:
                data[ident].update(tracker=q['file'])
    assert all('source' in r for r in data.values())
    locked=spec()['table']
    assert len(data)==sum(uid(t) in data for t in locked)
    return [data[uid(t)] for t in locked if uid(t) in data]

if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        assert name=='archive' or name.startswith(('ct14','p14')) and name.isalnum()
        f=P/'measure'/name
        f.parent.mkdir(exist_ok=True)
        if name.startswith('ct14'):
            measure_tracks(name,f)
        else:
            measure_sources(name,f)
