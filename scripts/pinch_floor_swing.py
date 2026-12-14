"""Look for an early swing in the tangent plane, with minimum-jerk wrist correction."""
import json
from collections import Counter
from pinch_floor import np,OUT,save,read,sha,prepare,argparse,footprint,perf_counter
from pinch_floor_endpoints import source,recover,Rotation
from pinch_floor_paths import smooth
from pinch_floor_metrics import visual
from pinch_floor_ray import Flight,preview,lift_basis


def grid(f):
    u = np.linspace(0.,1.,61)
    phase = smooth(u)
    k = lift_basis(u)
    work = []
    for H in np.arange(.075,.125,.005):
        a = H/f.height-smooth(1./3.)
        if np.diff(phase+a*k).min()<-1.e-9:
            continue
        for b in np.arange(-.08,.101,.015):
            if b<=a-.015 and np.diff(phase+b*k).min()>=-1.e-9:
                work.append([H,b])
    assert work
    return np.array(work)


def jerk_vec(X,R,f):
    spin = Rotation.from_matrix(R@f.R0.T).as_rotvec()
    z = np.c_[X+R@f.g,np.sqrt(.5)*X,np.sqrt(.06)*spin]
    return (np.diff(z,3,axis=0)*60.**3/np.sqrt(len(z)-3)).ravel()


def improve(f,hb,T,A,B):
    """Linearise at a neutral wrist and minimise over the native height / slide grid.
    For each pair the minimum over camera-ray twist is a scalar least-squares fit.
    Return the exact nonlinear value after committing the selected trial.
    """
    t = np.linspace(15.,30.,61)
    x0 = np.array([.09,.0,0.])
    def controls(x):
        return [T,-.88,*x.tolist(),A,B]
    def residual(x):
        X,R,P,M = f.evaluate(t,controls(x))
        return jerk_vec(X,R,f)
    z = residual(x0)
    J = np.array([(residual(x0+di)-z)/.001 for di in .001*np.eye(3)])
    D = J@J.T
    q = J@z
    assert (np.linalg.eigvalsh(D)>0.).all()
    ab = hb-x0[:2]
    lead = np.clip(-(q[2]+ab@D[:2,2])/D[2,2],-.45,.45)
    p = np.c_[ab,lead]
    energy = (p@D*p).sum(1)+2.*p@q+z@z
    chosen = x0+p[energy.argmin()]
    X,R,P,M = f.evaluate(t,controls(chosen))
    r = jerk_vec(X,R,f)
    return controls(chosen),float(r@r),X,R,P,M


def choose(d,data,plans,count):
    selected = {}
    for plan in plans:
        rec = plan['endpoint']['record']
        margin = np.array(plan['margin_px'])
        score = (.8*min(2.,float(margin[9:13].min()))+.28*(margin.min(1)>0.).sum()
                 +min(2.,float(margin[-1].min()))-.65*rec['cost']
                 -plan['jerk']/420.+2.*plan['shape_min'][0])
        i = rec['endpoint_id']
        if i not in selected or selected[i][0]<score:
            selected[i] = score,plan['endpoint']
    return [Flight(d,data,e) for k,e in sorted(selected.values(),key=lambda v:-v[0])[:count]]


def search(a):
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
    with (folder/'scanned.jsonl').open('x',encoding='utf-8') as log:
        for row in rows:
            geom,held,data,_,G,c,evidence = recover(d,row)
            assert evidence['minimum']>0.
            ends = choose(d,data,[r for r in proposals if r['id']==row['id']],a.count)
            for f in ends:
                hb = grid(f)
                for angle in np.deg2rad(np.arange(-48.,49.,12.)):
                    for scale in (.85,1.,1.15):
                        for T in (10.,11.,12.,13.,14.,15.,16.):
                            k = float(scale*np.cos(angle))
                            h = float(scale*np.sin(angle))
                            params,J,X,R,P,M = improve(f,hb,T,k,h)
                            if J>500.:
                                counts['jerk'] += 1
                                continue
                            speed = Rotation.from_matrix(R[1:]@R[:-1].transpose(0,2,1)).magnitude()*48.
                            if speed.max()>1.7:
                                counts['angular_speed'] += 1
                                continue
                            middle = footprint(d,(f.mesh,P[30],M[30]),c)[0].min()
                            if middle<=0.:
                                counts['middle_frame'] += 1
                                continue
                            early = footprint(d,(f.mesh,P[24],M[24]),c)[0].min()
                            if early<=0. and middle<1.:
                                counts['early_frame'] += 1
                                continue
                            trial,reason = preview(d,f,c,params,ref,held)
                            if reason is not None:
                                counts[reason] += 1
                                continue
                            assert abs(trial['jerk']-J)<1.e-6
                            signal = np.array(trial['margin_px'])
                            trial['merit'] += 1.05*min(2.,float(signal[9:13].min()))
                            row_out = dict(id=row['id'],endpoint=f.endpoint,**trial)
                            accepted.append(row_out)
                            print(json.dumps(row_out,allow_nan=False),file=log,flush=True)
                print(row['id'],f.endpoint['record']['endpoint_id'],'total',len(accepted),
                      'exclusions',dict(counts),'elapsed',perf_counter()-d.start)
    save(folder/'proposals.json',sorted(accepted,key=lambda t:-t['merit']))
    save(folder/'summary.json',dict(passed=len(accepted),counts=dict(counts),source_sha256=sha(src/'proposals.json')))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('routes')
    p.add_argument('--count',type=int,default=8)
    search(p.parse_args())

