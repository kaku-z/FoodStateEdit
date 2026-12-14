"""Mid-transport agreement. One fixed geometric path per requested movement."""
from paper_switch14 import extension,FAMILY
from paper_effects14 import *
from functools import lru_cache

POLICY='f1a0b19faa47bd3c49987de9a09d1f2c08fd1480b1b9a8897f453802c503ec49'
PATHS='02e4cfd0c834c6ce99793d3740388fd660ac052936a7c10f7e128923063488ef'
WINDOW=np.arange(30,55)

def geometry_id(key): return ('motion_' if key in CHOICE else 'full_')+key

@lru_cache(maxsize=13)
def plan(key):
    d=P/'observer/rays1'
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

def controls():
    known=read(P/'ct14q/finished.json')
    assert len(known)==36
    out={}
    for key in CHOICE+ACTIONS:
        k=geometry_id(key)
        r,=[row for row in known if row['task']['id']==k]
        p=P/'ct14q'/r['file']
        assert sha(p)==r['sha'] and r['raw_sha256']==sha(ROOT/r['task']['src'])
        out[key]=dict(id=k,model='control',seed=0,part='choice' if key in CHOICE else 'paired',photo=r['task']['dish'],
            arm='control',key=key,**alignment(key,p))
    return out

def taps(record,ident):
    q=record['task']
    p=ROOT/record['tracker']
    k=q['key']
    rows=ledger(p.parent)
    assert sha(p)==rows[p.name]['sha'] and record['sha']==rows[p.name]['raw_sha256']==sha(ROOT/record['raw'])
    assert q['part'] in ['paired','choice'] and k in CHOICE+ACTIONS
    dish=info(q)[0]
    arm=q['arm']
    if q['model'] in ('h3fl','ltxstock'):
        arm='native'
    elif arm in ('image','locate'):
        arm='photo'
    elif arm in ('full','locate3d'):
        arm='planned'
    assert arm in ('photo','planned','native','end','end_plan')
    return dict(id=ident,model=FAMILY[q['model']],seed=q['seed'],part=q['part'],photo=dish,arm=arm,key=k,
                source_hash=record['sha'],**alignment(k,p))

@lru_cache(maxsize=15)
def ledger(parent):
    config=read(parent/'settings.json')
    assert config['lock']==LOCK
    assert config['weights']==read(P/'ct14s/settings.json')['weights']
    rows=read(parent/'finished.json')
    book={x['file']:x for x in rows}
    assert len(rows)==len(book)
    return book

def summary(rows):
    stats=[]
    for model in sorted(set(q['model'] for q in rows)):
        for part in ('choice','paired'):
            values=[r for r in rows if r['model']==model and r['part']==part]
            z={(r['key'],r['seed'],r['arm']):r for r in values}
            seeds=sorted(set(r['seed'] for r in values))
            keys=CHOICE if part=='choice' else ACTIONS
            arms={r['arm'] for r in values}
            assert len(z)==len(values)==len(seeds)*len(keys)*len(arms)>0
            ways=[(a,None) for a in ('control','native','photo','planned','end','end_plan') if a in arms]
            if model!='control':
                ways.append(('planned','photo'))
            if 'end' in arms:
                assert seeds==[11] and 'end_plan' in arms
                ways.extend([('end_plan','end'),('end','photo'),('end_plan','planned')])
            for x,y in ways:
                name=x if y is None else x+'-'+y
                for field in ('S','visible','energy_coverage','mean_error'):
                    data=[]
                    for k in keys:
                        for seed in seeds:
                            a=z[k,seed,x]
                            u=a[field];v=0. if y is None else z[k,seed,y][field]
                            data.append((a['photo'],k,None if u is None or v is None else u-v))
                    s,bykey,byphoto=estimate(data,resample=y is not None)
                    stats.append(dict(model=model,part=part,compare=name,measure=field,**s,**byphoto,**bykey))
    return stats

def expose(rows,dest):
    assert __debug__ and sha(ROOT/'docs/PICKUP_ENDPOINT_20261214.md')==POLICY
    assert len(rows)==len({r['id'] for r in rows})
    levels=summary(rows)
    dest.mkdir(parents=True)
    dumpcsv(dest/'clips.csv',rows)
    dumpcsv(dest/'summary.csv',levels)
    save(dest/'manifest.json',dict(script=sha(Path(__file__)),formula=POLICY,paths=PATHS,middle=WINDOW.tolist(),clips=len(rows),
       files={f.name:sha(f) for f in dest.glob('*.csv')}))
    for v in levels:
        if v['measure']=='S':
            print(v['model'],v['part'],v['compare'],v['n'],'%+.4f'%v['photo_mean'],v['positive_rows'],flush=True)

if __name__=='__main__':
    cv2.setNumThreads(1)
    task,folder=sys.argv[1:3]
    assert task in ('control','pilot','all') and folder.isalnum()
    rows=list(controls().values())
    if task=='pilot':
        data=read(P/'cross/ltx1/trace.json')['details']
        assert len(data)==26
        rows+=[taps(r,k) for k,r in data.items()]
    if task=='all':
        traces=extension(P/'cross'/sys.argv[3],P/'cross'/sys.argv[4])
        rows+=[taps(r,k) for k,r in traces.items()]
        assert len(rows)==221
    expose(rows,P/'travel'/folder)
