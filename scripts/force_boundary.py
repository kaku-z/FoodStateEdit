"""Search the thin feasible region close to the lower tip and image-edge constraints."""
import argparse
import json
from pathlib import Path
import os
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

from collections import Counter
from scipy.stats import qmc
from force_grip import T, read, sha, save, prepare_case, provenance, cv2, np
from force_geometry import LOW, HIGH, frames, _contacts
from force_expand import stronger
from force_balance import BUDGET, MU, H, pressure_clear
from force_optimizer import separated, _jitter


def edge(d,X,x):
    a = X@d.K.T
    b = x@d.K.T
    u,v = (a[:,:2]/a[:,2:]).T
    return v+(640.-u)*(b[:,1]-b[:,2]*v)/(b[:,0]-b[:,2]*u)


def propose(d,u):
    # Oversample grazing angles and the vertical line under the mass centre.
    q = LOW + (HIGH-LOW)*u[:,:5]
    q[u[:,5]<.50,1] = HIGH[1]
    q[u[:,6]<.40,2] = np.sign(q[u[:,6]<.40,2])*HIGH[2]
    q[:,3] *= .25+.75*np.abs(q[:,3])/HIGH[3]
    choose_edge = u[:,7]<.45
    ref = np.where(u[:,0]>.5,443.-32.*u[:,8]**2,42.+32.*u[:,8]**2)
    delta = .000005+.009*u[:,4]**3
    q[:,4] = np.clip(.015+delta,LOW[4],HIGH[4])
    # Solve the active floor equation using the lateral centre from the previous
    # closure. Correct the yaw for an edge ray with one Newton step at a time.
    for _ in range(4):
        R,origin = frames(d.n,q)
        z = _contacts(d.raw[2],R,origin)
        ok = z[:,0]>.037
        origin[ok,1] = z[ok,1]
        v = R[:,:,1]@d.n
        support = .010+delta+.5*(z[:,0]+.018)*np.abs(v)
        height = (support-z[:,1]*v)/(1.-v*v)
        q[ok,4] = np.clip(height[ok],LOW[4],HIGH[4])
        X = d.base+d.W*np.einsum('nij,nj->ni',R,origin)
        y = edge(d,X,R[:,:,0])
        perturb = q.copy()
        perturb[:,0] += .01
        x2 = frames(d.n,perturb)[0][:,:,0]
        slope = (edge(d,X,x2)-y)/.01
        assert np.isfinite(slope).all()
        active = choose_edge & (np.abs(slope)>.01)
        step = np.clip((ref[active]-y[active])/slope[active],-20.,20.)
        q[active,0] = np.clip(q[active,0]+step,LOW[0],HIGH[0])
    return q


def boundary(src,version,initial):
    folder,keys,_,d,_ = prepare_case(src,version)
    assert initial.isidentifier()
    parent = T/initial/folder.name
    meta = read(parent/'search.json')
    assert not meta['static_pass'] and meta['source']==provenance() and meta['inputs']==keys
    assert meta['archive_sha256']==sha(parent/'ranked.json')
    assert (meta['budget_mg'],meta['mu'],meta['h_W'])==(BUDGET,MU,H)
    rows = read(parent/'ranked.json')
    assert rows and all(r['beta']*BUDGET<1. for r in rows)
    rows.sort(key=lambda r:-r['beta'])
    planes = []
    seen = {tuple(np.round(r['q'],10)) for r in rows}
    with (folder/'search.jsonl').open('x',encoding='utf-8') as log:
        for t in range(4):
            if t==0:
                counts = Counter()
                seeds = []
                for part in np.array_split(qmc.Sobol(9,seed=922).random_base2(18),16):
                    pool,c = d.screen(propose(d,part))
                    counts.update(c)
                    seeds.extend(pool)
                quota = 800
            else:
                anchors = separated(rows,16,.08*.5**(t-1))
                query = _jitter(anchors,12,.15*.5**(t-1),t+129)
                seeds,counts = d.screen(query)
                quota = 300
            print('boundaries',t,dict(counts),perf_counter()-d.start,flush=True)
            active = [s for s in seeds if tuple(s[1].round(10)) not in seen]
            if len(active)>quota:
                use = np.random.default_rng(808+t).choice(len(active),quota,replace=False)
                active = [active[k] for k in use]
            assert active
            dense = d.refine(active)
            reasons = Counter()
            threshold = min(1./BUDGET,rows[min(len(rows)-1,60)]['beta'])
            for i,(q,candidate) in enumerate(dense):
                seen.add(tuple(q.round(10)))
                rec = dict(id=f'b{t}_{i}',q=q.tolist(),**stronger(d,candidate,planes,threshold))
                if 'rejected' not in rec and rec['beta']>=threshold:
                    safety = pressure_clear(d,candidate,rec['pressure_angle'])
                    rec.update(closing_clearance_W=safety)
                    if safety<.001:
                        rec.update(rejected='neighbour_during_press')
                print(json.dumps(rec,allow_nan=False),file=log,flush=True)
                if 'rejected' in rec:
                    reasons[rec['rejected']] += 1
                else:
                    rows.append(rec)
                    reasons['static_pass' if 'radius_W' in rec else 'static_failed'] += 1
            rows.sort(key=lambda r:(-int('radius_W' in r),-r['beta']))
            print('boundary rank',t,dict(reasons),rows[0]['id'],rows[0]['beta'],
                  'elapsed',perf_counter()-d.start,flush=True)
    save(folder/'ranked.json',rows)
    save(folder/'search.json',dict(inputs=keys,source=provenance(),budget_mg=BUDGET,mu=MU,h_W=H,
         boundary_sha256=sha(Path(__file__)),parent_version=initial,parent_search=meta,
         archive_sha256=sha(folder/'ranked.json'),ranked=len(rows),level=18,rounds=t,
         static_pass=sum('radius_W' in k for k in rows),elapsed_s=perf_counter()-d.start))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('version')
    p.add_argument('--initial',required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    boundary(a.src,a.version,a.initial)

