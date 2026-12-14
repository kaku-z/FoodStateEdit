"""Refine the weakest-side clearance throughout the transfer, retaining smooth starts."""
import json
from collections import Counter
from pinch_floor import np,OUT,save,read,sha,prepare,argparse,footprint,perf_counter,qmc
from pinch_floor_endpoints import source,recover
from pinch_floor_metrics import visual
from pinch_floor_ray import Flight,preview
from pinch_floor_swing import grid,improve


def merit(t):
    a = np.array(t['margin_px'])
    early = a[:12].min(1)
    plateau = float(a[9:].min())
    return (float((early>0.).sum())+.35*float(np.minimum(2.,early).sum())
            +.9*min(4.,plateau)+.55*float(np.minimum(4.,a[9:].min(1)).mean())
            +.4*min(2.,float(a.max(1).min()))+3.*t['shape_min'][0]
            -.6*t['endpoint']['record']['cost']-.005*t['jerk']-.3*t['peak_speed'])


def run(a):
    folder,keys,x,d,_ = prepare(a.scene,a.tag,vars(a))
    assert a.routes.isidentifier()
    src = OUT/a.routes/folder.name
    conf = read(src/'settings.json')
    assert conf['inputs']==keys and conf['parameters']['source']==a.source
    proposals = read(src/'proposals.json')
    rows = source(d,keys,a.source,folder)
    rows = [r for r in rows if r['id'] in {p['id'] for p in proposals}]
    assert rows
    ref = visual(d,np.eye(4),None,None)
    accepted = []
    counts = Counter()
    u = qmc.Sobol(3,seed=129).random_base2(a.level)-.5
    with (folder/'scanned.jsonl').open('x',encoding='utf-8') as log:
        for row in rows:
            geom,held,data,_,G,c,evidence = recover(d,row)
            assert evidence['minimum']>0.
            priors = [p for p in proposals if p['id']==row['id']]
            used = set()
            for prior in sorted(priors,key=merit,reverse=True):
                e = prior['endpoint']
                idx = e['record']['endpoint_id']
                if idx in used:
                    continue
                used.add(idx)
                f = Flight(d,data,e)
                hb = grid(f)
                t,_,_,_,_,r,s = prior['controls']
                anchor = np.arctan2(s,r)
                modulus = np.hypot(r,s)
                for dt,dr,da in u:
                    ang = float(anchor+da*.50)
                    T = float(np.clip(np.round(4.*(t+.30+dt*3.))/4.,10.,17.))
                    a0 = float((modulus+.32*dr)*np.cos(ang))
                    a1 = float((modulus+.32*dr)*np.sin(ang))
                    params,J,X,R,P,M = improve(f,hb,T,a0,a1)
                    if J>500.:
                        counts['jerk'] += 1
                        continue
                    middle = footprint(d,(f.mesh,P[30],M[30]),c)[0].min()
                    if middle<min(1.,np.min(prior['margin_px'][9:13])):
                        counts['weak_transition'] += 1
                        continue
                    early = footprint(d,(f.mesh,P[26],M[26]),c)[0].min()
                    if early<=0. and middle<2.:
                        counts['early_frame'] += 1
                        continue
                    trial,reason = preview(d,f,c,params,ref,held)
                    if reason is not None:
                        counts[reason] += 1
                        continue
                    assert abs(trial['jerk']-J)<1.e-6
                    row_out = dict(id=row['id'],endpoint=e,**trial)
                    row_out['merit'] = merit(row_out)+.004*J
                    accepted.append(row_out)
                    print(json.dumps(row_out,allow_nan=False),file=log,flush=True)
                print(row['id'],idx,'total',len(accepted),'exclusions',dict(counts),'elapsed',perf_counter()-d.start)
                if len(used)==a.count:
                    break
    save(folder/'proposals.json',sorted(accepted,key=merit,reverse=True))
    save(folder/'summary.json',dict(passed=len(accepted),counts=dict(counts),source_sha256=sha(src/'proposals.json')))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('routes')
    p.add_argument('--count',type=int,default=5)
    p.add_argument('--level',type=int,default=6)
    run(p.parse_args())

