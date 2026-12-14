"""Exploratory evidence from local brightness order at jointly moving tracks, independent of future planned poses."""
from paper_effects14 import *
from functools import lru_cache
ii,jj=np.triu_indices(9,1)

def values(im,pos):
    assert im.shape==(480,640,3) and pos.shape[-1]==2 and np.isfinite(pos).all()
    blur=cv2.blur(im.astype(np.float32),(3,3))
    ok=np.all((pos>=[1,1])&(pos<=[638,478]),axis=-1)
    uv=np.where(ok[...,None],pos,0)
    x,y=np.floor(uv).astype(np.int32).T
    dx,dy=(uv-np.stack([x,y],1)).T
    f=dx[:,None];g=dy[:,None]
    a=(1-f)*blur[y,x]+f*blur[y,x+1]
    b=(1-f)*blur[y+1,x]+f*blur[y+1,x+1]
    lum=((1-g)*a+g*b)@np.array([.299,.587,.114])
    return lum,ok

def signorder(luma):
    z=luma[...,ii]-luma[...,jj]
    return z/np.sqrt(z*z+64.)

@lru_cache(maxsize=13)
def inputs(key):
    d=read(P/'disk_audit.json')['cases'][key]
    p=ROOT/d['source']
    assert sha(p)==d['sha']
    with np.load(p,allow_pickle=False) as z: im=z['xor'][0]
    grid=np.stack(np.meshgrid([-5,0,5],[-5,0,5]),-1).reshape(9,2)
    points=np.array(SITES[d['photo']])[:,None,:]+grid[None]
    v,ok=values(im,points.reshape(-1,2))
    assert ok.all() and v.shape==(27,)
    return d['slot'],points,signorder(v.reshape(3,9))

def evidence(rec):
    q=rec['task']
    key=q['key']
    k,queries,ref=inputs(key)
    assert k==info(q)[-1] and sha(ROOT/rec['raw'])==rec['sha']
    movie=decode(ROOT/rec['raw'],q['model'])
    track=ROOT/rec['tracker']
    sl=slice(k*9,(k+1)*9)
    with np.load(track,allow_pickle=False) as a:
        assert a['xy'].shape==(75,2) and np.array_equal(a['xy'][:27].reshape(3,9,2),queries)
        xy=a['tracks'][:,sl];visible=a['visible'][:,sl]
    frames=[]
    for t in [0,*range(55,65)]:
        lum,ok=values(movie[t],xy[t])
        keep=visible[t]&ok
        anchor=rec['motion']['grid_delta'][t]
        v=keep[ii]*keep[jj]
        z=signorder(lum)*ref
        u=vector((v*z).mean(1),k)
        row=dict(frame=t,unweighted=u['diff'],P=float(v.mean()),pixels=int(keep.sum()))
        if anchor is not None:
            r=np.linalg.norm(xy[t]-queries[k]-anchor,axis=1)
            w=keep*np.minimum(r/10.,1.)
            both=w[ii]*w[jj]
            m=vector((both*z).mean(1),k)
            row.update(H=m['diff'],W=float(both.mean()),pos=m['target'],neg=m['other'])
            assert abs(m['diff'])<=2*row['W']+1.e-8
        else:
            row.update(H=None,W=None,pos=None,neg=None)
        frames.append(row)
    assert frames[0]['W']<1.e-6 and frames[0]['P']==1
    summary=dict(id=uid(q),model=q['model'],part=q['part'],arm=q['arm'],photo=info(q)[0],key=key,seed=q['seed'],
                 H0=frames[0]['unweighted'],grid_miss=sum(f['W'] is None for f in frames[1:]))
    for field in ('H','W','unweighted','P','pos','neg'):
        s=[row[field] for row in frames[1:]]
        summary[field]=float(np.mean(s)) if None not in s else None
    return summary,frames

def mobile(tags,dest):
    data=collect(tags)
    assert all('tracker' in x for x in data)
    dest.mkdir(parents=True)
    rows=[];records={}
    for rec in data:
        q=rec['task']
        if q['arm']=='neutral':
            assert q['part']=='choice' and q['key']=='unassigned'
            continue
        s,t=evidence(rec)
        records[uid(q)]=t
        rows.append(s)
    assert len(records)==len(rows)>0
    dumpcsv(dest/'clips.csv',rows)
    save(dest/'measurements.json',dict(tags=tags,lock=LOCK,script=sha(Path(__file__)),
        protocol=sha(ROOT/'docs/PICKUP_MOVING_POINTS_20261214.md'),rows=rows,frames=records))
    print(len(rows),sum(s['grid_miss']>0 for s in rows),'N and unmeasurable',flush=True)

def merge(paths,dest):
    variants=[]
    for folder in paths:
        x=read(P/'order'/folder/'measurements.json')
        assert x['lock']==LOCK and sha(Path(__file__))==x['script']
        assert sha(ROOT/'docs/PICKUP_MOVING_POINTS_20261214.md')==x['protocol']
        variants.extend(x['rows'])
    assert len(variants)==len({q['id'] for q in variants})==258
    out=[];by_photo=[]
    for model in SETS:
        for part in ('choice','paired'):
            book=lookup(variants,part,model)
            if part=='paired':
                plan=groups(model)
            else:
                modes={a:{a:1} for a in ['locate','locate3d','click','turn']}
                modes.update({'locate3d-locate':minus('locate3d','locate'),'turn-click':minus('turn','click')})
                plan=[('choice',SEEDS if model=='ltx' else [11],modes)]
            for test,seeds,contrasts in plan:
                keys=CHOICE if test=='choice' else ACTIONS
                for name,coeff in contrasts.items():
                    for field in ['H','W','H0','pos','neg','P','unweighted']:
                        items=[(book[k,s,next(iter(coeff))]['photo'],k,one(book,k,s,coeff,field)) for k in keys for s in seeds]
                        summary,actions,photos=estimate(items,resample=len(coeff)>1)
                        a=dict(model=model,part=test,contrast=name,metric=field)
                        out.append(dict(**a,**summary))
                        by_photo.append(dict(**a,**photos,**actions))
    dest.mkdir()
    dumpcsv(dest/'clips.csv',variants)
    dumpcsv(dest/'effects.csv',out)
    dumpcsv(dest/'detail.csv',by_photo)
    save(dest/'receipt.json',dict(script=sha(Path(__file__)),groups=paths,rows=len(variants),hashes={p.name:sha(p) for p in dest.iterdir()}))

def one(book,key,seed,weights,metric):
    if any(book[key,seed,a][metric] is None for a in weights):
        return None
    return sum(w*book[key,seed,a][metric] for a,w in weights.items())

if __name__=='__main__':
    assert __debug__ and sys.argv[2].isalnum()
    cv2.setNumThreads(1)
    dest=P/'order'/sys.argv[2]
    if sys.argv[1]=='read':
        mobile(sys.argv[3:],dest)
    else:
        assert sys.argv[1]=='merge'
        merge(sys.argv[3:],dest)
