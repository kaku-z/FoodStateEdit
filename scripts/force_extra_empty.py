"""Explicit handling of an empty first search. Audit rejections and use the original global sweeps.

No historical candidates are supplied to the optimizer. This stage is valid only
after an empty force_optimizer.optimize initial pool with the same input hashes.
"""
from force_extra import (run, prepare, DEST, read, save, sha, np, argparse, Path,
                         BUDGET, H, MU, force_grip)
from force_geometry import (initial_grid, frames, _contacts, _rods, _right_margin,
                            _normals, LIMIT)
from force_expand import active_faces
from force_boundary import propose, edge
from force_corridor import margins
from force_balance import evaluate
from foodstateedit.utensils.balanced_pinch import closing
from foodstateedit.utensils.shaft_obstacles import column_gap
from scipy.stats import qmc
from collections import Counter
from time import perf_counter
import json


def maximum_clearance(d, columns):
    """Exact on the discrete input pool. A subsample of obstacles gives an upper bound."""
    assert columns.ndim == 3 and columns.shape[1:]==(4,3) and len(columns)
    high = margins(d.Q[::19],columns)
    assert np.isfinite(high).all()
    need = np.flatnonzero(high>=.001)
    exact = margins(d.Q,columns[need])
    assert np.all(exact<=high[need]+1.e-12)
    passed = need[exact>=.001]
    # The highest failing gap is also useful. Stop only when the upper bound proves it.
    ix = np.argsort(-high)
    best, where = -np.inf, None
    for start in range(0,len(ix),32):
        sub = ix[start:start+32]
        if high[sub[0]]<=best:
            break
        values = margins(d.Q,columns[sub])
        j = int(values.argmax())
        if values[j]>best:
            best,where = float(values[j]),int(sub[j])
    assert where is not None and np.isfinite(best) and ((best>=.001)==bool(len(passed)))
    return passed,where,best


def examine(d, q):
    R,origin = frames(d.n,q[None])
    R=R[0]
    evidence = dict(q=q.tolist())
    for level in [2,9]:
        pts = d.raw[level] @ R
        x,z = origin[0,0],origin[0,2]
        i,j,mid,width = closing(pts,x,z)
        assert min(i,j)>=0
        middle=np.array([x,mid,z])
        sec=pts[[i,j]]-middle
        rods = _rods(np.array([width]))
        normals = _normals(sec[None],rods)[0]
        axis = sec[1]-sec[0]
        axis /= np.linalg.norm(axis)
        agreement = np.array([normals[0]@axis,-normals[1]@axis])
        X = d.base+d.W*R@middle
        world = (rods.reshape(4,3)@R.T)*d.W+X
        cols=(world-d.cam['origin'])@d.cam['axes']/d.W
        gaps = [float(column_gap(d.Q,a,b)) for a,b in cols.reshape(2,2,3)]
        margin = float(_right_margin(d.K,world[None])[0])
        reasons=[]
        if not .037<width<(LIMIT-.007 if level==2 else LIMIT):
            reasons.append('opening')
        if sec[:,0].max()>.004 or (level==2 and sec[:,0].min()<-.052):
            reasons.append('axial_section')
        if level==9 and agreement.min()<.70:
            reasons.append('normal_alignment')
        if margin <= (-15. if level==2 else 0.):
            reasons.append('right_exit')
        if min(gaps)<.001:
            reasons.append('neighbour')
        evidence[str(level)] = dict(gap_W=float(width),axial_W=sec[:,0].tolist(),alignment=agreement.tolist(),
                                    neighbour_W=gaps,exit_margin_px=margin,failed=reasons)
    return evidence


def audit(d,folder):
    params = initial_grid(17)
    grid_count = len(params)-2**17
    assert grid_count==105840
    R,origin = frames(d.n,params)
    data = _contacts(d.raw[2],R,origin)
    width = data[:,0]
    origin[:,1] = data[:,1]
    dx = data[:,[2,5]]-origin[:,0,None]
    use = (width>.037)&(width<LIMIT-.007)&(dx.min(1)>=-.052)&(dx.max(1)<=.004)
    ids = np.flatnonzero(use)
    X = d.base+d.W*np.einsum('nij,nj->ni',R[ids],origin[ids])
    crossing=edge(d,X,R[ids,:,0])
    world = _rods(width[ids]).reshape(-1,4,3) @ R[ids].transpose(0,2,1)*d.W+X[:,None]
    cols = (world-d.cam['origin']) @ d.cam['axes']/d.W
    keep = (cols[:,::2,2].min(1)>=.010)&(crossing>42)&(crossing<443)
    idx,world,cols = ids[keep],world[keep],cols[keep]
    eligible = _right_margin(d.K,world)>-15.
    report = dict(input=len(params),section=int(use.sum()),angle_floor=len(idx),approx_exit=int(eligible.sum()),
                  obstacle_points=len(d.Q),shell_samples=[len(d.raw[2]),len(d.raw[9]),len(d.cloud)],
                  max_opening_W=.252,minimum_reserve_W=.027,dense_limit_W=LIMIT,
                  neighbour_limit_W=.001,dense_contact_max_x_W=.004)
    for key, take in [('original_grid',idx<grid_count),('force_initial',eligible)]:
        subset=idx[take]
        ok,best,gap=maximum_clearance(d,cols[take])
        witnesses=[examine(d,params[j]) for j in subset[ok]]
        if key=='force_initial':
            assert all(not item['2']['failed'] and item['9']['failed'] for item in witnesses)
        report[key]=dict(count=len(subset),meeting_neighbour=len(ok),best_clearance_W=gap,
                         maximin=examine(d,params[subset[best]]),survivors=witnesses)
    save(folder/'audit.json',report)
    print(report,flush=True)


def empty_stage(src,name,tag,prev):
    old = DEST/prev/(src.name+'_chopsticks')
    traces = DEST/'records'/prev/old.name
    fail = read(traces/'failure.json')
    assert 'empty local candidate set' in fail['traceback']
    assert (old/'candidates.jsonl').stat().st_size==0 and not (old/'ranked.json').exists()
    folder,keys,_,d,_ = prepare(src,tag)
    assert keys==read(old/'request.json')['input_sha256']==read(traces/'start.json')['inputs']
    if name=='audit':
        audit(d,folder)
        return
    if name=='faces':
        seeds = active_faces(d,20)
        quota, seed, level = 900,73,20
    else:
        assert name=='edge'
        counts = Counter()
        seeds = []
        for u in np.array_split(qmc.Sobol(9,seed=922).random_base2(18),16):
            pool,stats=d.screen(propose(d,u))
            seeds.extend(pool)
            counts.update(stats)
        assert counts['input']==2**18
        print('edge sweep',dict(counts),'elapsed',perf_counter()-d.start,flush=True)
        quota, seed, level = 800,808,18
    total=len(seeds)
    if total > quota:
        ids=np.random.default_rng(seed).choice(total,quota,replace=False)
        seeds=[seeds[i] for i in ids]
    print('dense seeds',total,'selected',len(seeds),flush=True)
    rows=[]
    counts=Counter()
    with (folder/'sweep.jsonl').open('x',encoding='utf8') as f:
        if seeds:
            dense=d.refine(seeds)
            for i,(q,candidate) in enumerate(dense):
                row=dict(id=f'{name}_{i}',q=q.tolist(),**evaluate(d,candidate))
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                if 'rejected' in row:
                    counts[row['rejected']]+=1
                else:
                    rows.append(row)
                    counts['static_pass' if 'radius_W' in row else 'over_budget']+=1
    rows.sort(key=lambda r:-r['score'])
    save(folder/'ranked.json',rows)
    meta=dict(inputs=keys,source=force_grip.provenance(),budget_mg=BUDGET,mu=MU,h_W=H,
              empty_parent=prev,level=level,rounds=0,dense_seeds=total,counts=dict(counts),
              archive_sha256=sha(folder/'ranked.json'),ranked=len(rows),
              static_pass=sum('radius_W' in r for r in rows),elapsed_s=perf_counter()-d.start)
    save(folder/'search.json',meta)
    if not rows:
        reason='no_dense_seed' if not seeds else 'no_admissible_compression'
        save(folder/'result.json',dict(status='rejected',reason=reason,stage=name))
    print(meta,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=['s07','s08'])
    parser.add_argument('name',choices=['audit','faces','edge'])
    parser.add_argument('tag')
    parser.add_argument('--previous',required=True)
    a=parser.parse_args()
    run(a.scene,a.name,a.tag,a.previous,action=empty_stage)

