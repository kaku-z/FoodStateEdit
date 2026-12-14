"""Seek narrow, centrally loaded contact regions from both sides of the collision constraints."""
import argparse
from collections import Counter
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

from numba import njit
from scipy.stats import qmc
from force_grip import T, read, sha, save, prepare_case, provenance, cv2, np
from force_geometry import LOW,HIGH,LIMIT,frames,_contacts,_rods,_normals,_right_margin,column_gap
from force_boundary import edge
from force_expand import stronger
from force_balance import BUDGET,MU,H,pressure_clear
from force_optimizer import _jitter


@njit(cache=True)
def margins(points,rods):
    out = np.empty(len(rods))
    for k in range(len(rods)):
        a,b,c,d = rods[k]
        out[k] = min(column_gap(points,a,b),column_gap(points,c,d))
    return out


def phase(d,q):
    """A signed, coarse ranking for proposals only. The hard geometry is evaluated separately."""
    R,origin = frames(d.n,q)
    data = _contacts(d.raw[2],R,origin)
    idx = (data[:,0]>.037)&(data[:,0]<LIMIT-.007)
    q,R,origin,data = q[idx],R[idx],origin[idx],data[idx]
    origin[:,1] = data[:,1]
    X = d.base+np.einsum('nij,nj->ni',R,origin)*d.W
    rods = _rods(data[:,0])
    world = rods.reshape(-1,4,3)@R.transpose(0,2,1)*d.W+X[:,None]
    plate = (world-d.cam['origin'])@d.cam['axes']/d.W
    floor = plate[:,::2,2].min(1)
    edge_px = edge(d,X,R[:,:,0])
    exit_px = _right_margin(d.K,world)
    pair = data[:,2:].reshape(-1,2,3)
    sec = pair-origin[:,None]
    axis = pair[:,1]-pair[:,0]
    axis /= np.linalg.norm(axis,axis=1,keepdims=True)
    nm = _normals(sec,rods)
    agreement = np.minimum((axis*nm[:,0]).sum(1),-(axis*nm[:,1]).sum(1))
    C = (d.center-d.base)/d.W@R
    torsion = np.abs((axis*np.cross(C-pair[:,0],d.n@R)).sum(1))
    deficit = np.maximum.reduce([.010-floor,-.052-sec[:,:,0].min(1),sec[:,:,0].max(1)-.004,
                                 (.70-agreement)*.012,(42.-edge_px)*.001,
                                 (edge_px-443.)*.001,-exit_px*.001])
    # Keep one frontier per yaw, roll sign and axial location. Do not concentrate
    # on the widest collision-free branch while a narrow branch is still hidden.
    near = deficit<.009
    q,plate,deficit,torsion = q[near],plate[near],deficit[near],torsion[near]
    short = margins(d.Q[::12],plate)
    bound = np.maximum(deficit,.001-short)
    near = bound<.012
    q,plate,deficit,torsion = q[near],plate[near],deficit[near],torsion[near]
    violation = np.maximum(deficit,.001-margins(d.Q,plate))
    assert np.isfinite(violation).all()
    score = np.maximum(violation,0.)+.20*torsion+.05*np.abs(q[:,3])
    return q,score,violation,torsion


def explore(d,folder):
    rng = qmc.Sobol(7,seed=1271).random_base2(17)
    q = LOW + rng[:,:5]*(HIGH-LOW)
    q[:,3] *= .36
    q[rng[:,5]<.45,1] = HIGH[1]
    q[rng[:,6]<.40,2] = np.sign(q[rng[:,6]<.40,2])*HIGH[2]
    candidates = []
    elites = {}
    for t in range(7):
        cell,score,violation,torsion = phase(d,q)
        assert len(cell)>0
        for i in np.argsort(score):
            p = cell[i]
            key = (int(np.floor(p[0]/8.)),int(p[2]>=0),int(np.floor(p[3]/.004)))
            if key not in elites or score[i]<elites[key][0]:
                elites[key] = (score[i],p)
        keep = np.flatnonzero(violation<.0018)
        if len(keep)>2200:
            keep = keep[np.argsort(score[keep])[:2200]]
        assert len(keep)>0
        seeds,counts = d.screen(cell[keep])
        candidates.extend(seeds)
        print('corridor',t,len(q),'frontier',len(elites),'near',len(cell),
              'near centre',int((np.abs(cell[:,3])<.010).sum()),'legal',len(seeds),
              'elapsed',perf_counter()-d.start,flush=True)
        anchors = [dict(q=k[1]) for k in sorted(elites.values(),key=lambda v:v[0])[:60]]
        if t<6:
            q = _jitter(anchors,13,.55*.70**t,t+271)
            q = q[np.abs(q[:,3])<.021]
    np.savez_compressed(folder/'frontier.npz',q=np.array([p for _,p in elites.values()]),
                        loss=np.array([v for v,_ in elites.values()]))
    return list({tuple(s[1].round(10)):s for s in candidates}.values())


def run(src,version,initial):
    folder,keys,_,d,_ = prepare_case(src,version)
    assert initial.isidentifier()
    parent = T/initial/folder.name
    meta = read(parent/'search.json')
    assert not meta['static_pass'] and meta['source']==provenance() and meta['inputs']==keys
    assert meta['archive_sha256']==sha(parent/'ranked.json')
    assert (meta['budget_mg'],meta['mu'],meta['h_W'])==(BUDGET,MU,H)
    rows = read(parent/'ranked.json')
    assert rows and all(r['beta']*BUDGET<1. for r in rows)
    seeds = explore(d,folder)
    assert seeds
    seeds.sort(key=lambda k:abs(k[1][3]))
    print('min legal axial offset',seeds[0][1], 'distinct',len(seeds),flush=True)
    if len(seeds)>900:
        idx = np.random.default_rng(457).choice(len(seeds)-400,500,replace=False)+400
        seeds = seeds[:400]+[seeds[j] for j in idx]
    pressure = d.refine(seeds)
    planes = []
    best = max(k['beta'] for k in rows)
    counts = Counter()
    with (folder/'corridor.jsonl').open('x',encoding='utf-8') as log:
        for i,(q,candidate) in enumerate(pressure):
            trial = dict(id=f'c_{i}',q=q.tolist(),**stronger(d,candidate,planes,min(best,1./BUDGET)))
            if 'rejected' not in trial and trial['beta']>best:
                safe = pressure_clear(d,candidate,trial['pressure_angle'])
                trial.update(closing_clearance_W=safe)
                if safe<.001:
                    trial['rejected']='neighbour_during_press'
            print(json.dumps(trial,allow_nan=False),file=log,flush=True)
            if 'rejected' in trial:
                counts[trial['rejected']] += 1
            else:
                rows.append(trial)
                best = max(best,trial['beta'])
                counts['accepted_static' if 'radius_W' in trial else 'over_budget'] += 1
    rows.sort(key=lambda r:-r['beta'])
    print(dict(counts),'best',rows[0]['id'],rows[0]['beta'],perf_counter()-d.start,flush=True)
    save(folder/'ranked.json',rows)
    save(folder/'search.json',dict(inputs=keys,source=provenance(),budget_mg=BUDGET,mu=MU,h_W=H,
         corridor_sha256=sha(Path(__file__)),parent_version=initial,parent_search=meta,
         archive_sha256=sha(folder/'ranked.json'),ranked=len(rows),level=17,rounds=6,
         static_pass=sum('radius_W' in k for k in rows),elapsed_s=perf_counter()-d.start))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('version')
    p.add_argument('--initial',required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    run(a.src,a.version,a.initial)

