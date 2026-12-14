"""Convert an infeasible load's separating planes into new, physically reclosed jaw poses."""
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
from force_grip import T, prepare_case, read, save, sha, provenance, np, cv2
from force_geometry import frames, LOW, HIGH
from force_expand import stronger
from force_balance import MU, H, BUDGET, pressure_clear
from foodstateedit.utensils.natural_motion import apply


def inverse(d,u,q0,center,delta,shift):
    # Match the desired line in the two free translation coordinates. The third
    # coordinate is determined by contact. Translation parallel to gravity is free.
    q = LOW+(HIGH-LOW)*u[:,:5]
    local = u[:,5]<.55
    q[local,:3] = np.clip(q0[:3]+(2*u[local,:3]-1.)*[14.,8.,9.],LOW[:3],HIGH[:3])
    q[u[:,6]<.35,1] = HIGH[1]
    q[u[:,7]<.35,2] = np.sign(q[u[:,7]<.35,2])*HIGH[2]
    R,_ = frames(d.n,q)
    n = d.n@R
    forward = R[:,:,0]-(R[:,:,0]@d.n)[:,None]*d.n
    forward /= np.linalg.norm(forward,axis=1,keepdims=True)
    along = R[:,:,1]-(R[:,:,1]@d.n)[:,None]*d.n
    along /= np.linalg.norm(along,axis=1,keepdims=True)
    horizon = np.einsum('ni,nij->nj',forward,R)
    press = np.einsum('ni,nij->nj',along,R)
    A = np.stack([horizon,n],axis=2)[:,[0,2]]
    moved_center = (d.center-d.base)/d.W@R+shift*press
    fraction = .2+1.1*u[:,8:9]
    offset = moved_center-center-fraction*delta
    ah = np.linalg.solve(A,offset[:,[0,2],None])[:,:,0]
    q[:,3] = ah[:,0]+.003*(2*u[:,3]-1.)
    q[:,4] = np.clip(ah[:,1]+.014*(u[:,4]-.15),LOW[4],HIGH[4])
    return q[(q[:,3]>=LOW[3])&(q[:,3]<=HIGH[3])]


def run(src,version,source,explanation):
    assert source.isidentifier() and explanation.isidentifier()
    dest,keys,_,d,_ = prepare_case(src,version)
    motion = T/source/dest.name
    meta = read(motion/'result.json')
    proof = read(T/explanation/dest.name/'explanation.json')
    assert meta['status']==proof['status']=='rejected' and meta['reason']=='wrench_budget'
    assert read(motion/'request.json')['input_sha256']==keys
    assert proof['sha256']==sha(motion/'rejected_transfer.npz')
    witness = proof['hypothetical_common_shift']
    assert witness['status']=='offset_exists' and witness['distance_W']>0.
    delta = np.array(witness['delta_W'])
    winner = meta['best_geometry']
    q0 = np.array(winner['q'])
    with np.load(motion/'rejected_transfer.npz') as tr:
        P,M = tr['poses_camera'][0],tr['material_poses_camera'][0]
    C = apply(np.linalg.solve(P,M),d.center)/d.W
    moved = (apply(M,d.center)-d.center)/d.W
    shift = -np.linalg.norm(moved)
    assert -.04<=shift<0 and C.shape==delta.shape==(3,)
    counts = Counter()
    pool = []
    for u in np.array_split(qmc.Sobol(9,seed=914).random_base2(18),16):
        q = inverse(d,u,q0,C,delta,shift)
        seeds,report = d.screen(q)
        counts.update(report)
        pool.extend(seeds)
    print('inverse proposal counts',dict(counts),perf_counter()-d.start,flush=True)
    save(dest/'inverse.json',dict(parent=source,proof=proof,inputs=keys,
         geometry=winner,tool_center=C.tolist(),counts=counts,pressure_shift_W=shift))
    if not pool:
        save(dest/'result.json',dict(status='rejected',reason='no_admissible_inverse_proposal'))
        return
    if len(pool)>1152:
        idx = np.random.default_rng(619).choice(len(pool),1152,replace=False)
        pool = [pool[i] for i in idx]
    dense = d.refine(pool)
    curves = []
    planes = []
    stats = Counter()
    with (dest/'pressure_candidates.jsonl').open('x',encoding='utf-8') as log:
        for i,(q,geometry) in enumerate(dense):
            row = dict(id=f'i_{i}',q=q.tolist(),**stronger(d,geometry,planes,winner['beta']*.98))
            if 'rejected' not in row:
                safety = pressure_clear(d,geometry,row['pressure_angle'])
                row.update(closing_clearance_W=safety)
                if safety<.001:
                    row['rejected']='neighbour_during_press'
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if 'rejected' in row:
                stats[row['rejected']]+=1
            else:
                stats['within_budget' if 'radius_W' in row else 'over_budget']+=1
                curves.append(row)
    curves.sort(key=lambda k:-k['beta'])
    print('pressure candidates',dict(stats),'elapsed',perf_counter()-d.start,flush=True)
    save(dest/'ranked.json',curves)
    save(dest/'search.json',dict(inputs=keys,source=provenance(),budget_mg=BUDGET,mu=MU,h_W=H,
         inverse_sha256=sha(Path(__file__)),parent_version=source,stats=stats,
         archive_sha256=sha(dest/'ranked.json'),ranked=len(curves),level=18,
         static_pass=sum('radius_W' in k for k in curves),elapsed_s=perf_counter()-d.start))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('version')
    p.add_argument('--source',required=True)
    p.add_argument('--explanation',required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    run(a.src,a.version,a.source,a.explanation)

