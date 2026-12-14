"""Minimise ray swing when the closure already has useful two-sided overlap."""
import json
from collections import Counter
from pinch_floor import np,OUT,save,read,sha,prepare,argparse,footprint,perf_counter,_beta,project
from pinch_floor_endpoints import source,recover
from pinch_floor_ray import Flight,preview
from pinch_floor_swing import grid,improve
from pinch_floor_metrics import visual


def anchors(d,data,G,row,ends,count):
    candidates = []
    initial = np.array(row['normal_ray'])
    for end in ends:
        photo,area,width,ratio = end['shape']
        if photo<.60 or width<.85 or ratio<.75:
            continue
        f = Flight(d,data,end)
        # Crossing a projected tangent tends to cause a loss of contact.
        # This is a preference and depends only on the two measured ray angles.
        same = np.min(np.array(end['dot'])*initial)
        score = (min(min(end['margin_px']),3.5)+2.*photo+.35*width+min(.25,same)*2.5
                 -1.6*f.arc-.33*abs(f.twist)-.32*end['record']['cost'])
        candidates.append((score,f))
    selected = []
    for score,f in sorted(candidates,key=lambda p:-p[0]):
        if _beta(G,np.r_[d.n@f.R1,np.zeros(3)])<=.2:
            continue
        selected.append(f)
        if len(selected)==count:
            break
    return selected


def reserve(d,f,P,M,X,trial,c):
    gaps = np.empty((35,2))
    ids = np.array(trial['frame_samples'])-30
    gaps[ids] = trial['margin_px']
    for i in np.setdiff1d(np.arange(31),ids):
        gaps[i] = footprint(d,(f.mesh,P[2*i],M[2*i]),c)[0]
    gaps[31:] = gaps[30]
    camera = P[::2]
    px = project(c@camera[:,:3,:3].transpose(0,2,1)+camera[:,None,:3,3],d.K)
    center = project(X[::2],d.K)
    v = px[:,1]-px[:,0]
    length = np.linalg.norm(v,axis=1)
    assert length.min()>1. and np.isfinite(gaps).all()
    line = center-px.mean(1)
    mid = np.linalg.norm(line,axis=1)*2./length
    off = np.abs(line[:,0]*v[:,1]-line[:,1]*v[:,0])*2./length**2
    weak = gaps.min(1)
    lower = float(np.sort(weak)[:9].mean())
    return dict(all_margin_px=gaps.tolist(),lower_quarter_mean=lower,
                min_margin_px=float(weak.min()),line_max=float(off.max()),mid_max=float(mid.max()))


def search(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    assert a.endpoints.isidentifier()
    src = OUT/a.endpoints/folder.name
    conf = read(src/'settings.json')
    assert conf['inputs']==keys and conf['parameters']['source']==a.source
    ends = read(src/'terminal.json')
    rows = source(d,keys,a.source,folder)
    ref = visual(d,np.eye(4),None,None)
    counts = Counter()
    accepted = []
    with (folder/'scanned.jsonl').open('x',encoding='utf-8') as log:
        for row in rows[:conf['parameters']['count']]:
            geometry,held,data,patches,G,c,evidence = recover(d,row)
            if evidence['minimum']<=0.:
                counts['preview_hidden'] += 1
                continue
            pool = anchors(d,data,G,row,[e for e in ends if e['id']==row['id']],a.count)
            for i,f in enumerate(pool):
                hb = grid(f)
                for T in (15.,18.,21.,24.):
                    params,J,X,R,P,M = improve(f,hb,T,1.,0.)
                    if J>500.:
                        counts['jerk'] += 1
                        continue
                    trial,reason = preview(d,f,c,params,ref,held)
                    if reason is not None:
                        counts[reason] += 1
                        continue
                    if trial['peak_speed']>1.7:
                        counts['speed'] += 1
                        continue
                    assert abs(trial['jerk']-J)<1.e-6
                    evidence_all = reserve(d,f,P,M,X,trial,c)
                    weak = np.min(evidence_all['all_margin_px'],axis=1)
                    score = (2.*weak.min()+1.6*evidence_all['lower_quarter_mean']
                             +.45*np.minimum(weak,4.).mean()+.14*(weak>0.).sum()
                             +.8*min(4.,weak[15:].min())+2.7*trial['shape_min'][0]
                             -.8*evidence_all['line_max']-.6*evidence_all['mid_max']
                             +70.*row['radius_W']-.5*f.endpoint['record']['cost'])
                    trial['merit'] = float(score)
                    rec = dict(id=row['id'],endpoint=f.endpoint,**trial,**evidence_all)
                    accepted.append(rec)
                    print(json.dumps(rec,allow_nan=False),file=log,flush=True)
                if i%8==0:
                    print('grip',row['id'],'anchor',i+1,'pass',len(accepted),'reject',dict(counts),
                          'elapsed',perf_counter()-d.start)
    save(folder/'proposals.json',sorted(accepted,key=lambda t:-t['merit']))
    save(folder/'summary.json',dict(passed=len(accepted),counts=dict(counts),
         source_sha256=sha(src/'terminal.json')))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('endpoints')
    p.add_argument('--count',type=int,default=24)
    search(p.parse_args())

