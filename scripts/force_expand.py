"""For searches with no static pass, explore active pose bounds using pressure dual cuts."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from time import perf_counter

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    root = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(root))
    for key in ('OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS',
                'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ['NUMBA_CACHE_DIR']=str(root/'outputs/pickup_transfer_20261213/force_grip/numba')

from scipy.stats import qmc
from force_grip import T, prepare_case, read, save, sha, cv2, np, provenance
from force_geometry import LOW, HIGH
from force_optimizer import separated, _jitter
from force_balance import H, BUDGET, MU, compressed, cone_for_grasp, evaluate
from com_margin import SCALE, _ray


def active_faces(d, level):
    points = qmc.Sobol(7, seed=741).random_base2(level)
    q = points[:,:5]
    # Uniform interior, one active angle and intersections of angle limits.
    for k in (1,2):
        active = points[:,k+4]<.68
        q[active,k] = (q[active,k]>=.5)
    pool = []
    counts = Counter()
    for part in np.array_split(q,2**(level-15)):
        seeds,data = d.screen(LOW+(HIGH-LOW)*part)
        pool.extend(seeds)
        counts.update(data)
    assert counts['input']==2**level
    print('active face sweep',dict(counts),'elapsed',perf_counter()-d.start,flush=True)
    return pool


def stronger(d, candidate, planes, floor):
    held, stats = compressed(d,candidate)
    if held is None:
        return stats
    C,patches,G = cone_for_grasp(d,held)
    b = np.r_[held[1][:3,:3].T@d.n,np.zeros(3)]
    if planes:
        Y = np.array(planes[-32:])
        valid = (Y@b) > 1.e-6
        if valid.any():
            Y = Y[valid]
            # Fresh upper bounds under the new G, not reusing old wrench limits.
            upper = np.maximum(0.,(Y@G).max(1))/(Y@b)
            if upper.min()<floor-1.e-7:
                return dict(stats,rejected='separating_plane',upper_beta=float(upper.min()),
                            threshold=floor)
    beta,y,price,_ = _ray(G,np.c_[G.T*SCALE,-np.ones(G.shape[1])],np.zeros(6),b,1.)
    assert abs(price-beta)<1.e-7 and abs(y@b-1.)<1.e-7
    if beta*BUDGET>=1.:
        row = evaluate(d,candidate)
        assert abs(row['beta']-beta)<1.e-8
    else:
        row = dict(stats,beta=beta,score=beta,contact_samples=[len(p) for p,n in patches])
    row['separating_normal'] = y.tolist()
    planes.append(row['separating_normal'])
    return row


def expand(src,version,initial):
    assert initial.isidentifier()
    folder,keys,_,d,_ = prepare_case(src,version)
    previous = T/initial/folder.name
    meta = read(previous/'search.json')
    assert meta['source']==provenance() and meta['inputs']==keys
    assert meta['archive_sha256']==sha(previous/'ranked.json')
    assert meta['static_pass']==0, 'Additional search applies only if the budget failed'
    assert (meta['budget_mg'], meta['mu'], meta['h_W'])==(BUDGET,MU,H)
    rows = read(previous/'ranked.json')
    assert len(rows)==meta['ranked'] and all(r['beta']*BUDGET<1. for r in rows)
    rows.sort(key=lambda r:-r['beta'])
    known = {tuple(np.round(row['q'],10)) for row in rows}
    planes = []
    with (folder/'expansion.jsonl').open('x',encoding='utf-8') as logfile:
        for t in range(5):
            if t==0:
                seeds = active_faces(d,20)
                limit = 900
            else:
                width = .60*.50**(t-1)
                centres = separated(rows,18,max(width*.64,.045))
                q = _jitter(centres,12,width,t+74)
                seeds,counts = d.screen(q)
                print('local search',t,counts,flush=True)
                limit = 330
            seeds = [z for z in seeds if tuple(z[1].round(10)) not in known]
            if len(seeds)>limit:
                take = np.random.default_rng(73+t).choice(len(seeds),limit,replace=False)
                seeds = [seeds[i] for i in take]
            assert seeds
            dense = d.refine(seeds)
            floor = min(1./BUDGET,rows[min(40,len(rows)-1)]['beta'])
            reasons = Counter()
            for i,(q,candidate) in enumerate(dense):
                known.add(tuple(q.round(10)))
                row = dict(id=f'e{t}_{i}',q=q.tolist(),**stronger(d,candidate,planes,floor))
                print(json.dumps(row,allow_nan=False),file=logfile,flush=True)
                if 'rejected' in row:
                    reasons[row['rejected']] += 1
                else:
                    rows.append(row)
                    reasons['qualified' if 'radius_W' in row else 'over_budget'] += 1
            rows.sort(key=lambda r:(-int('radius_W' in r),-r['beta']))
            print('expand round',t,dict(reasons),'best',rows[0]['id'],rows[0]['beta'],
                  'elapsed',perf_counter()-d.start,flush=True)
            if sum('radius_W' in r for r in rows)>=16:
                break
    save(folder/'ranked.json',rows)
    save(folder/'search.json',dict(inputs=keys,source=provenance(),budget_mg=BUDGET,mu=MU,h_W=H,
         expansion_sha256=sha(Path(__file__)),parent_version=initial,parent_search=meta,
         archive_sha256=sha(folder/'ranked.json'),ranked=len(rows),level=20,rounds=t,
         static_pass=sum('radius_W' in k for k in rows),elapsed_s=perf_counter()-d.start))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('version')
    p.add_argument('--initial',required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    expand(a.src,a.version,a.initial)

