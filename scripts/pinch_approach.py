"""CPU-only staggered gripper search on the three specified development inputs."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from time import perf_counter

if not __debug__:
    raise RuntimeError('Assertions are required')
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'outputs/pickup_transfer_20261213'
OUT = DATA/'pinch_approach'
sys.dont_write_bytecode = True
sys.path.insert(0,str(ROOT))
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['NUMBA_CACHE_DIR'] = '\\\\?\\'+str(OUT/'numba')

import force_grip
from force_grip import np,cv2,sha,read,save,prepare_case
from force_balance import H,MU,BUDGET,evaluate
from foodstateedit.utensils.equilibrium_pinch import PRESS,OPENING
from scipy.stats import qmc
from scipy.special import ndtri
from pinch_approach_geometry import screen,candidate,LO,HI,MAX_SLIDE,MAX_SKEW

force_grip.T = OUT
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
assert (H,MU,BUDGET,PRESS,OPENING)==(.0005,.4,5.,.08,.252)
assert cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()


def prepare(scene,tag):
    assert scene in ('potato','broccoli','pineapple') and tag.isidentifier()
    src = DATA/'cross/inputs'/scene
    folder,keys,x,d,distance = prepare_case(src,tag)
    d.raw[13] = (d.cloud-d.base)/d.W
    assert np.linalg.norm(d.raw[13],axis=1).max()<.45
    print('shell sizes',[len(d.raw[i]) for i in (2,9,13)],'neighbours',len(d.Q))
    assert keys=={k:sha(src/k) for k in ('scene.npz','surface.npz')}
    modules = sorted((ROOT/'scripts').glob('pinch_approach*.py'))
    save(folder/'settings.json',dict(inputs=keys,mu=MU,budget_mg=BUDGET,h_W=H,press=PRESS,
         max_slide_W=MAX_SLIDE,max_skew_W=MAX_SKEW,bounds=[LO.tolist(),HI.tolist()],
         code={p.name:sha(p) for p in modules},native=force_grip.provenance()))
    return folder,keys,x,d,distance


def propose(level,seed):
    u = qmc.Sobol(11,seed=seed).random_base2(level)
    q = LO+u[:,:7]*(HI-LO)
    q[u[:,7]<.36,1] = HI[1]
    q[:,5:7] = LO[5:7]+u[:,5:7]**2.45*(HI[5:7]-LO[5:7])
    h = u[:,8]<.72
    q[h,5:7] = LO[5:7]+u[h,5:7]**1.5*(HI[5:7]-LO[5:7])*.32
    m = u[:,9]<.70
    s = q[m,3:5]
    mid = .5*s.sum(1)
    q[m,3:5] -= .68*mid[:,None]
    q[u[:,10]<.35,2] = 0.
    assert np.all((q>=LO)&(q<=HI))
    return q


def dense(d,q):
    counts = Counter()
    collected = []
    for part in np.array_split(q,(len(q)+8191)//8192):
        pool,stats = screen(d,part)
        counts.update(stats)
        if pool is not None:
            collected.append(pool['q'])
    print('coarse',dict(counts),'elapsed',perf_counter()-d.start)
    trace = {'2':dict(counts)}
    if not collected:
        return None,trace
    for level in (9,13):
        pool,stats = screen(d,np.vstack(collected),level)
        print('dense',level,stats,'elapsed',perf_counter()-d.start)
        trace[str(level)] = stats
        if pool is None:
            return None,trace
        collected = [pool['q']]
    return pool,trace


STEP = np.array([5.,4.,6.,.005,.006,.002,.0035])


def neighbourhood(rows,level,seed,scale):
    anchors = []
    for row in rows:
        q = np.array(row['q'])
        if all(np.linalg.norm((q-p)/STEP)>.40*scale for p in anchors):
            anchors.append(q)
            if len(anchors)>=8:
                break
    assert anchors
    u = qmc.Sobol(9,seed=seed).random_base2(level)
    assert ((u>0.)&(u<1.)).all()
    ids = (u[:,0]**2.1*len(anchors)).astype(int)
    delta = ndtri(u[:,1:8])*STEP*scale
    delta[u[:,8]<.24] *= .27
    q = np.clip(np.array(anchors)[ids]+delta,LO,HI)
    return q


def previous(folder,keys,parent):
    assert parent.isidentifier()
    p = OUT/parent/folder.name
    config = read(p/'settings.json')
    assert config['inputs']==keys and config['native']==force_grip.provenance()
    assert config['code']['pinch_approach_geometry.py']==sha(ROOT/'scripts/pinch_approach_geometry.py')
    rows = read(p/'ranked.json')
    assert rows and all('rejected' not in row for row in rows)
    return rows


def run(scene,tag,level,seed,quota,parent,scale):
    folder,keys,x,d,distance = prepare(scene,tag)
    if parent is None:
        q = propose(level,seed)
    else:
        q = neighbourhood(previous(folder,keys,parent),level,seed,scale)
    pool,trace = dense(d,q)
    save(folder/'counts.json',dict(level=level,seed=seed,quota=quota,parent=parent,scale=scale,trace=trace))
    if pool is None:
        save(folder/'result.json',dict(status='rejected',reason='no_geometry'))
        return
    np.savez_compressed(folder/'dense.npz',**pool)
    order = np.argsort(pool['score'])
    if len(order)>quota:
        n = int(.66*quota)
        pick = np.r_[order[:n],np.random.default_rng(seed).choice(order[n:],quota-n,replace=False)]
    else:
        pick = order
    print('guide',np.column_stack([pool['q'][pick],pool['score'][pick],pool['torsion'][pick],pool['slip'][pick]])[:8])
    rows = []
    stats = Counter()
    with (folder/'static.jsonl').open('x',encoding='utf-8') as log:
        for j,i in enumerate(pick):
            geometry = candidate(d,pool,i)
            row = dict(id=f'p{j}',q=pool['q'][i].tolist(),**evaluate(d,geometry))
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if 'rejected' in row:
                stats[row['rejected']] += 1
            else:
                stats['pass' if 'radius_W' in row else 'over_budget'] += 1
                rows.append(row)
            if j%20==0 or ('radius_W' in row and stats['pass']==1):
                print('evaluated',j+1,dict(stats),'elapsed',perf_counter()-d.start)
    rows.sort(key=lambda r:-r['score'])
    save(folder/'ranked.json',rows)
    save(folder/'search.json',dict(elapsed=perf_counter()-d.start,counts=dict(stats)))
    print('static',dict(stats),'elapsed',perf_counter()-d.start,'best',rows[:2])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=('potato','broccoli','pineapple'))
    parser.add_argument('tag')
    parser.add_argument('--level',type=int,default=15)
    parser.add_argument('--seed',type=int,default=1421)
    parser.add_argument('--quota',type=int,default=48)
    parser.add_argument('--parent')
    parser.add_argument('--scale',type=float,default=1.)
    a = parser.parse_args()
    run(a.scene,a.tag,a.level,a.seed,a.quota,a.parent,a.scale)
