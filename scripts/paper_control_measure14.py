"""Compare the 9 target traces with the render's projected material points only on control clips."""
from paper_control_projection14 import *
from paper_observations14 import track_metrics

def rates(uv,ok,v,p,xy):
    assert ok.shape==v.shape and uv.shape==p.shape and ok.shape==p.shape[:2]
    error=np.linalg.norm(p-uv,axis=-1)
    a=np.linalg.norm(uv-xy,axis=-1)
    b=np.linalg.norm(p-xy,axis=-1)
    joint=ok&v
    geom=float((a*ok).mean())
    mix=float((a*v).mean())
    pred=float((b*v).mean())
    npos=int(ok.sum())
    nneg=int((~ok).sum())
    n=int(joint.sum())
    r=dict(n=ok.size,geom_visible=npos,tracker_visible=int(v.sum()),both=n,
           tracker_only=int((~ok&v).sum()),geom_only=int((ok&~v).sum()),
           recall=n/npos if npos else None,
           visible_when_hidden=float((~ok&v).sum()/nneg) if nneg else None,
           epe_mean=float(error[joint].mean()) if n else None,
           epe_median=float(np.median(error[joint])) if n else None,
           geometric_motion=geom,with_tracker_visibility=mix,tracked_motion=pred,
           visibility_bias=mix-geom,position_bias=pred-mix)
    for threshold in [2,5,10]:
        hits=int(((error<=threshold)&joint).sum())
        r['within'+str(threshold)]=hits
        r['recall'+str(threshold)]=hits/npos if npos else None
    return r

def score(root,tag,dest):
    info=read(root/'complete.json')
    assert sha(root/'conditions.json')==info['conditions']
    cfg=read(root/'conditions.json')
    assert cfg['source']==sha(ROOT/'scripts/paper_control_projection14.py') and sha(POLICY)==cfg['protocol']
    track=P/tag
    run=read(track/'settings.json')
    prev=read(P/'ct14s/settings.json')
    for k in ['lock','weights','torch','opencv','predictor','resize']:
        assert run[k]==prev[k]
    assert run['script']==sha(ROOT/'scripts/paper_tracker_control14.py')
    assert '\nexit=0 ' in (P/(tag+'.log')).read_text('utf8')
    rows=[];frames=[];stimuli={}
    for q,job in zip(cfg['tasks'],read(track/'finished.json'),strict=True):
        assert job['task']==q and job['raw_sha256']==q['sha'] and job['raw']==q['file']
        a=root/(q['id']+'.npz');b=track/job['file']
        assert sha(a)==info['positions'][q['id']] and sha(b)==job['sha']
        with np.load(a,allow_pickle=False) as z:
            ts=z['frames'];uv=z['uv'];ok=z['active'];xy=z['xy']
        with np.load(b,allow_pickle=False) as z:
            u=q['disk']*9
            assert np.array_equal(xy,z['xy'][u:u+9])
            v=z['visible'][ts,u:u+9];p=z['tracks'][ts,u:u+9]
            data=dict(part='paired',key=q['key']) if q['key'] in ACTIONS else dict(part='choice',key=q['key'],arm=q['arm'])
            stimuli[q['id']]=track_metrics(z,data)
        base=dict(id=q['id'],key=q['key'],arm=q['arm'],photo=q['dish'])
        for i,t in enumerate(ts):
            ix=slice(i,i+1)
            frames.append(dict(**base,frame=int(t),**rates(uv[ix],ok[ix],v[ix],p[ix],xy)))
        intervals=[(30,64),(55,64)]
        if q['key'] in CHOICE:
            intervals+=[(19,28)]
        for l,h in intervals:
            ix=(ts>=l)&(ts<=h)
            assert ix.sum()==h-l+1
            rows.append(dict(**base,first=l,last=h,**rates(uv[ix],ok[ix],v[ix],p[ix],xy)))
    assert len(rows)==78 and len(frames)==1440 and len(stimuli)==36
    dest.mkdir()
    dumpcsv(dest/'clips.csv',rows)
    dumpcsv(dest/'frames.csv',frames)
    overall=[]
    for arm in ('motion','balanced','full','flat','a0t0'):
        for l in ([19,30,55] if arm in ('motion','balanced') else [30,55]):
            subset=[r for r in rows if r['arm']==arm and r['first']==l]
            g={k:sum(e[k] for e in subset) for k in ['n','geom_visible','tracker_visible','both','tracker_only','geom_only','within2','within5','within10']}
            n=g['geom_visible'];m=g['n']-n
            rr=dict(arm=arm,first=l,count=len(subset),**g,pooled_recall=g['both']/n if n else None,
                    pooled_recall5=g['within5']/n if n else None,pooled_overreport=g['tracker_only']/m if m else None)
            for k in ['geometric_motion','with_tracker_visibility','tracked_motion','visibility_bias','position_bias']:
                rr[k]=float(np.mean([e[k] for e in subset]))
            overall.append(rr)
    dumpcsv(dest/'pooled.csv',overall)
    save(dest/'control_only.json',dict(inputs=info['conditions'],tracker=sha(track/'finished.json'),code=sha(Path(__file__)),
          conditions=stimuli,artifacts={p.name:sha(p) for p in dest.iterdir()}))
    print('input-only observer measurements',len(stimuli),len(frames),flush=True)

if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    score(P/'observer/rays1','ct14q',P/'observer'/sys.argv[1])
