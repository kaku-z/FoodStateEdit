"""Search both branches of the contact assignment without changing physical limits."""
from pinch_floor import (OUT,np,read,save,sha,qmc,argparse,prepare,LO,HI,STEP,
                         pinch_approach,run_batch,perf_counter)
from scipy.special import ndtri


def seeds(rows,branch):
    if branch=='fixed':
        pool = [r for r in rows if r['margin_px'][0]>0.]
    elif branch=='moving':
        pool = [r for r in rows if r['margin_px'][1]>0.]
    else:
        assert branch=='joint'
        pool = rows
    assert pool
    def score(r):
        weakest = min(r['margin_px'])
        area = min(p[1] for p in r['area_px2'])
        return r['beta']+.048*min(weakest,2.)+.025*min(area,2.)
    chosen = []
    for r in sorted(pool,key=score,reverse=True):
        q = np.array(r['q'])
        if all(np.linalg.norm((q-w)/STEP)>.6 for w in chosen):
            chosen.append(q)
            if len(chosen)==12:
                break
    return np.array(chosen)


def local(args):
    folder,keys,x,d,distance = prepare(args.scene,args.tag,vars(args))
    assert args.source.isidentifier()
    src = OUT/args.source/folder.name
    assert read(src/'settings.json')['inputs']==keys
    rows = read(src/'ranked.json')
    anchors = seeds(rows,args.branch)
    u = qmc.Sobol(10,seed=args.seed).random_base2(args.level)
    assert ((u>0.)&(u<1.)).all()
    base = anchors[(u[:,0]**2.1*len(anchors)).astype(int)]
    q = base+args.scale*STEP*ndtri(u[:,1:8])*(.24+1.16*u[:,8:9])
    q[u[:,9]<.2,1] = HI[1]
    q = np.clip(q,LO,HI)
    save(folder/'neighbourhood.json',dict(anchors=anchors.tolist(),source=sha(src/'ranked.json')))
    pool,trace = pinch_approach.dense(d,q)
    save(folder/'counts.json',trace)
    assert pool is not None
    np.savez_compressed(folder/'dense.npz',**pool)
    order = np.argsort(pool['score'])
    if len(order)>args.quota:
        n = int(.7*args.quota)
        pick = np.r_[order[:n],np.random.default_rng(args.seed).choice(order[n:],args.quota-n,replace=False)]
    else:
        pick = order
    run_batch(folder,d,{k:v[pick] for k,v in pool.items()})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('branch',choices=('fixed','moving','joint'))
    p.add_argument('--level',type=int,default=14)
    p.add_argument('--seed',type=int,default=150)
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--quota',type=int,default=260)
    local(p.parse_args())
