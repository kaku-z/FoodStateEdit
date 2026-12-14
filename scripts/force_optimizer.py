"""Multi-start geometry search with a hard load budget and contact-margin objective."""
from collections import Counter
import json
from time import perf_counter
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from force_balance import evaluate
from force_geometry import initial_grid, LOW, HIGH

STEP = np.array([6., 4., 4., .004, .003])


def separated(rows, count, distance):
    selected = []
    for row in rows:
        if all(np.linalg.norm((np.array(row['q'])-k['q'])/STEP)>=distance for k in selected):
            selected.append(row)
            if len(selected)==count:
                break
    return selected


def _jitter(centres, level, scale, round_id):
    u = qmc.Sobol(6, seed=641+round_id).random_base2(level)
    assert np.all((u>0.)&(u<1.))
    anchors = np.array([row['q'] for row in centres])
    idx = (u[:,0]*len(anchors)).astype(int)
    # Include coordinate moves and coupled perturbations at active bounds.
    delta = ndtri(u[:,1:]) * (STEP*scale)
    ids = np.arange(len(delta))
    delta[ids%5==0] *= np.eye(5)[(ids[ids%5==0]//5)%5]
    samples = np.clip(anchors[idx]+delta, LOW, HIGH)
    return np.unique(samples,axis=0)


def optimize(domain, out, *, level=17, rounds=5):
    archive = []
    known = set()
    sparse = False
    with (out/'candidates.jsonl').open('x',encoding='utf-8') as log:
        for t in range(rounds+1):
            if t==0:
                trials = initial_grid(level)
                quota = 256
            else:
                feasible = [row for row in archive if row['score']>=1.]
                scarce = len(feasible)<5
                width = (.85 if scarce else .52) * .59**(t-1)
                centres = separated(archive, 12 if scarce else 8, max(width*.65,.075))
                trials = _jitter(centres, 14 if sparse and t==1 else 11 if scarce else 9, width, t)
                quota = 225 if scarce else 76
            seeds,counts = domain.screen(trials)
            seeds = [z for z in seeds if tuple(z[1].round(10)) not in known]
            if t==0:
                sparse = len(seeds)<quota
            ranked = sorted(seeds,key=lambda z:z[0])
            if len(ranked)>quota:
                n = quota//2
                chosen = np.random.default_rng(191+t).choice(len(ranked)-n,quota-n,replace=False)+n
                ranked = ranked[:n]+[ranked[i] for i in chosen]
            assert ranked, ('empty local candidate set',counts)
            dense = domain.refine(ranked)
            counts.update(shortlist=len(ranked),refined=len(dense))
            reasons = Counter()
            for index,(q, candidate) in enumerate(dense):
                known.add(tuple(q.round(10)))
                result = evaluate(domain,candidate)
                key = f'{t}_{index}'
                row = dict(id=key,q=q.tolist(),**result)
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                if 'rejected' in result:
                    reasons[row['rejected']] += 1
                else:
                    assert result['score']>=0 and result['beta']>=0
                    reasons['nominal_5mg' if 'radius_W' in result else 'nominal_failed'] += 1
                    archive.append(row)
            assert archive, (counts,reasons)
            archive.sort(key=lambda x:-x['score'])
            print('round',t,counts,dict(reasons),'elapsed',round(perf_counter()-domain.start,2),
                  'best',archive[0],flush=True)
    with (out/'ranked.json').open('x',encoding='utf-8') as f:
        json.dump(archive,f,allow_nan=False)
    return archive

