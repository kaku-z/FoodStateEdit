"""Native arc on the same centroid, with a smooth independent clock for wrist orientation."""
import json
from pinch_floor import (np,OUT,save,read,sha,prepare,argparse,centers,footprint,
                         perf_counter,apply,project,_beta)
from pinch_floor_endpoints import source,recover,arcs,pose,Rotation,terminal
from pinch_floor_metrics import visual
from foodstateedit.utensils.contact_actions import smooth
from foodstateedit.utensils.wrist_lift import minimum_margin
from foodstateedit.utensils.support_wrench import contact_demand
from foodstateedit.utensils.swept_pinch import axes
from force_geometry import _right_margin
from force_motion import check_exit,poses
from scipy.spatial import ConvexHull


def turn_clock(d,data,X,R,path,rate):
    P0,M0,X0,A,B,head,g,mesh = data
    initial = P0[:3,:3]
    spin = Rotation.from_matrix(R@initial.T).as_rotvec()
    link = np.linalg.solve(P0,M0)
    def changed(t):
        m,p,f = path(t)
        u = np.clip((2*t-30.)/30.,0.,1.)
        s = smooth(1.-(1.-u)**rate)
        current = Rotation.from_rotvec(spin*s).as_matrix()@initial
        center = p[:3,3]/d.W+p[:3,:3]@A
        P = pose(current,d.W*(center-current@A))
        return m,P,P@link
    for t in (15.,30.,32.):
        for i in (1,2):
            assert np.allclose(changed(t)[i],path(t)[i])
    return changed


def inspect(d,data,states,tool,P,M,centres,G,reference):
    n = len(P)
    assert n==35
    V = (tool['vertices']@P[:,:3,:3].transpose(0,2,1)+P[:,None,:3,3])/d.W
    depths = V[:,:,2].min()
    floor = ((V-d.cam['origin']/d.W)@d.n).min()
    if depths<=.05 or floor<=0.:
        return dict(rejected='depth_floor')
    shaft = axes(tool,d.W).reshape(4,3)@P[:,:3,:3].transpose(0,2,1)+P[:,None,:3,3]/d.W
    if _right_margin(d.K,shaft).min()<=0.:
        return dict(rejected='right_edge')
    F = d.cam['food']['vertices_source']
    U = (F@M[:,:3,:3].transpose(0,2,1)+M[:,None,:3,3])
    if ((U-d.cam['origin'])@d.n).min()<-1.e-7*d.W:
        return dict(rejected='food_floor')
    angle = Rotation.from_matrix(P[1:,:3,:3]@P[:-1,:3,:3].transpose(0,2,1)).magnitude()*24.
    if angle.max()>1.9:
        return dict(rejected='too_fast',peak_rad_s=float(angle.max()))
    # Only reject using the native force cone itself. All retained paths are
    # later tested at all 35 frames, including their torque and eight corners.
    _,demand,_ = contact_demand(d.cam,tool,P,M,.25,thin=13)
    samples = np.array([0,2,4,6,9,12,15,19,22,27,32])
    beta = []
    for b in demand[samples]:
        cap = _beta(G,b)
        if cap<=.2:
            return dict(rejected='force',failed_frame=int(30+samples[len(beta)]),beta=cap)
        beta.append(cap)
    gaps,area = [np.array(y) for y in zip(*(footprint(d,s,centres) for s in states),strict=True)]
    shape = np.array([visual(d,M[j],tool,P[j])[:4]/reference[:4] for j in [0,6,10,14,18,24,30]])
    if shape[:,0].min()<.60 or shape[:,2].min()<.85 or shape[:,3].min()<.75:
        return dict(rejected='photo_shape',shape=shape.min(0).tolist())
    m = gaps.min(1)
    ok = m>0.
    summary = dict(bilateral=int(ok.sum()),early=int(ok[:18].sum()),transition=int(ok[15:19].sum()),
                   end=int(ok[24:].sum()),each=(gaps>0.).sum(0).tolist(),
                   worst_start=int(30+np.flatnonzero(~ok).max()) if not ok.all() else None,
                   min_area=float(area[:,:,:2].min()),min_sampled_beta=min(beta),
                   sampled_shape=shape.min(0).tolist(),peak_rad_s=float(angle.max()),
                   margin_px=gaps.tolist(),unshifted_px2=area[:,:,0].tolist())
    return summary


def run(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    rows = source(d,keys,a.source,folder)
    assert a.endpoints.isidentifier()
    prior = OUT/a.endpoints/folder.name
    meta = read(prior/'settings.json')
    assert meta['parameters']['source']==a.source and meta['inputs']==keys
    ends = read(prior/'terminal.json')
    ref = visual(d,np.eye(4),None,None)
    prepared = []
    for row in rows[:meta['parameters']['count']]:
        geometry,held,data,patches,G,c,evidence = recover(d,row)
        if evidence['minimum']<=0.:
            continue
        candidates = [e for e in ends if e['id']==row['id'] and e['shape'][0]>=.60
                      and e['shape'][2]>=.85 and e['shape'][3]>=.75]
        print('eligible',row['id'],len(candidates),'elapsed',perf_counter()-d.start)
        for e in candidates:
            R = np.array(e['R'])
            end_beta = _beta(G,np.r_[d.n@R,np.zeros(3)])
            if end_beta<=.2:
                continue
            q = e['record']
            score = (min(e['margin_px'])+2.*e['shape'][0]-.013*e['angle']
                     +2.*(end_beta-.2)-.25*q['cost']+.018*min(v[1] for v in e['area_px2']))
            prepared.append((score,e,row,data,G,c,end_beta))
    print('end force pass',len(prepared),'elapsed',perf_counter()-d.start)
    proposals = []
    counts = {}
    with (folder/'paths.jsonl').open('x',encoding='utf-8') as log:
        for j,(score,e,row,data,G,c,end_beta) in enumerate(sorted(prepared,key=lambda z:-z[0])[:a.count]):
            R = np.array(e['R'])
            X = np.array(e['X'])
            for path,details in arcs(d.cam,data,X,R,e['record']):
                for rate in a.rates:
                    current = path if rate==0. else turn_clock(d,data,X,R,path,rate)
                    trial = inspect(d,data,*poses(current),c,G,ref)
                    result = dict(id=row['id'],endpoint_id=e['record']['endpoint_id'],rate=rate,
                         end_beta=end_beta,terminal=e,details=details,**trial)
                    print(json.dumps(result,allow_nan=False),file=log,flush=True)
                    if 'rejected' in trial:
                        reason = trial['rejected']
                        counts[reason] = counts.get(reason,0)+1
                    else:
                        proposals.append(result)
                break
            if j%8==0:
                print('tested',j+1,'viable',len(proposals),'rejected',counts,'elapsed',perf_counter()-d.start)
    proposals.sort(key=lambda r:(r['bilateral'],r['early'],r['transition'],min(r['each']),r['sampled_shape'][0]),reverse=True)
    save(folder/'proposals.json',proposals)
    save(folder/'counts.json',dict(eligible=len(prepared),passed=len(proposals),reasons=counts))
    for trial in proposals[:5]:
        print({k:v for k,v in trial.items() if k not in ('margin_px','unshifted_px2','terminal','details')})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','pineapple','broccoli'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('endpoints')
    p.add_argument('--count',type=int,default=32)
    p.add_argument('--rates',type=float,nargs='+',default=[0.,1.45,2.,2.8,4.])
    run(p.parse_args())
