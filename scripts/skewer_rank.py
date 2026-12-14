"""Generate whole-scene fork contacts with the original stroke and first indentation time."""
from collections import Counter
from datetime import datetime, timezone
from scipy.stats import qmc
from skewer_core import (np, cv2, T, Path, njit, travel, minimum_margin, tool_axes, pose, project,
                         apply, HANDLE, GRIP, HELD, read, save, sha, scene, jobs, neighbour_trace)
from skewer_view import signatures, signature, exposure, evidence, landing


@njit(cache=True)
def aligned_tips(vertices, faces, tips, depth, basis, anchor):
    # First entry on each exact longitudinal section, then translate the tips
    # to keep the old maximum insertion length. A previous lobe is never used.
    count = len(basis)
    values = np.zeros((count,4))
    shifts = np.zeros(count)
    local = np.empty_like(vertices)
    for k in range(count):
        for j in range(len(vertices)):
            for m in range(3):
                local[j,m] = ((vertices[j,0]-anchor[k,0])*basis[k,0,m]+
                              (vertices[j,1]-anchor[k,1])*basis[k,1,m]+
                              (vertices[j,2]-anchor[k,2])*basis[k,2,m])
        first = np.full(4,np.inf)
        second = np.full(4,np.inf)
        for ia,ib,ic in faces:
            a,b,c = local[ia],local[ib],local[ic]
            if min(a[2],b[2],c[2])>1.e-8 or max(a[2],b[2],c[2])< -1.e-8:
                continue
            ey,ez = b[1]-a[1],b[2]-a[2]
            fy,fz = c[1]-a[1],c[2]-a[2]
            det = ey*fz-ez*fy
            if abs(det)<1.e-12:
                continue
            for r in range(4):
                dy = tips[r,1]-a[1]
                u = (dy*fz+a[2]*fy)/det
                v = (-ey*a[2]-ez*dy)/det
                if min(u,v,1-u-v)<-1.e-8:
                    continue
                x = a[0]+u*(b[0]-a[0])+v*(c[0]-a[0])
                if x<first[r]-1.e-7:
                    second[r],first[r] = first[r],x
                elif first[r]+1.e-7<x<second[r]:
                    second[r] = x
        at = np.min(first)+depth
        if not np.isfinite(at) or at>=np.min(second):
            continue
        shifts[k] = at
        for r in range(4):
            values[k,r] = max(0.,at-first[r])
    return values, shifts


def grid(g, power):
    a0,p0 = next((a,b) for a in range(-54,61,6) for b in (24,32,44,54,64)
                 if np.max(abs(tool_axes(g.n,a,b)-g.C[:3,:3]))<1.e-9)
    u = 2*qmc.Sobol(4,seed=177).random_base2(power)-1.
    # One global box and one centred on the unmodified grasp. No case-specific constants.
    yaw,pitch = u[:,0],u[:,1]
    glob = np.c_[3.+57.*yaw,44.+20.*pitch,.05*u[:,2],.028*u[:,3]]
    loc = np.c_[a0+18.*yaw,p0+12.*pitch,.025*u[:,2],.012*u[:,3]]
    table = np.vstack([glob,loc])
    table = table[(table[:,0]>=-54)&(table[:,0]<=60)&(table[:,1]>=24)&(table[:,1]<=64)]
    R = np.stack([tool_axes(g.n,a,b) for a,b in table[:,:2]])
    D = float(g.depth.max())
    center = g.C[:3,3]/g.W-.5*D*g.C[:3,0]
    origin = center+table[:,2,None]*R[:,:,1]+table[:,3,None]*R[:,:,2]
    d,x = aligned_tips(g.V/g.W,g.F,g.tip,D,R,origin)
    X = (origin+x[:,None]*R[:,:,0])*g.W
    Q = np.repeat(np.eye(4)[None],len(X),axis=0)
    Q[:,:3,:3],Q[:,:3,3] = R,X
    return Q,d,table


def screen(g, C):
    """Contact gates and the 37-frame wrist and handle constraints."""
    n,W,K = g.n,g.W,g.K
    P = g.M[28:]@C
    # Start and end of the wider grip path; thresholds follow joint_camera and solve_ray_motion.
    finger = P[:,:3,:3]@GRIP+P[:,:3,3]/W
    change = finger[-1]-finger[0]
    back = finger[0]-g.center/W
    back -= n*(back@n)
    if np.linalg.norm(change)>=.53 or change@n<=.02 or (change@back)<=.015*np.linalg.norm(back):
        return 'wrist'
    line = travel(P,HANDLE*W)
    if line[...,2].min() <= .05*W:
        return 'shaft_z'
    a,b,tail = project(line,K).transpose(1,0,2)
    if (b[:,0]<=a[:,0]).any() or b[-1,0]<=644 or (tail[:,0]<=640).any():
        return 'handle'
    y = a[:,1]+(640-a[:,0])*(b[:,1]-a[:,1])/(b[:,0]-a[:,0])
    if not (y.min()>22 and y.max()<458):
        return 'exit'
    probe = travel(P[::4],g.hull)
    if probe[...,2].min()<=.05*W or ((probe-g.o)@n).min()<.0004*W:
        return 'plate'
    head = project(travel(P[::4],g.head),K)
    margin = minimum_margin(head,640,480)
    if margin.min()<17 or min(margin[0],margin[-1])<18:
        return 'margin'
    if g.sdf[tuple(head[-1].astype(np.int64).T[::-1])].min()<=3.:
        return 'origin'
    return 'ok'


def rough_check(g,C):
    t = np.array([28,31,35,40,46,54,64])
    stroke = np.repeat(C[None],4,axis=0)
    stroke[:,:3,3] -= np.array([.075,.055,.035,.015])[:,None]*g.W*C[:3,0]
    path = np.vstack([g.M[t]@C,stroke])
    if neighbour_trace(g,path).min()<=0.:
        return False
    return True


def rank(g, power):
    signatures(g)
    g.sdf = cv2.distanceTransform((~g.cam['target']).astype('uint8'),cv2.DIST_L2,5)
    base = dict(exposure=exposure(g,g.C), cue=evidence(g,g.C,g.depth), landing=landing(g,g.C), contact=g.C,
                depths=g.depth, onset=g.onset)
    candidates,d,table = grid(g,power)
    keep = (d>=.015).sum(1)>=2
    rejects = Counter(section=int((~keep).sum()))
    rows = []
    for i in np.flatnonzero(keep):
        C = candidates[i]
        gate = screen(g,C)
        if gate!='ok':
            rejects[gate] += 1
            continue
        if not rough_check(g,C):
            rejects['columns'] += 1
            continue
        losses = np.array([signature(g,g.M[t]@C,t)[-1] for t in (28,44,55,60,64)])
        value = .7*losses[2:].mean()+.3*losses.mean()+.003*(4-int((d[i]>=.015).sum()))
        rows.append(dict(id=int(i), contact=C, score=float(value), loss=losses, depths=d[i], parameters=table[i]))
    assert len(rows)+sum(rejects.values()) == len(candidates)
    rows.sort(key=lambda r:r['score'])
    print(g.key,len(candidates),'feasible coarse',len(rows),'rejected',dict(rejects),
          'cost',base['exposure']['cost'],'best rough',rows[0]['score'] if rows else None,flush=True)
    return dict(key=g.key, candidates=len(candidates), power=power, baseline=base,
                rejected=dict(rejects), feasible=len(rows), selected=rows[:192])


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out')
    ap.add_argument('--power',type=int,default=12)
    args=ap.parse_args()
    root=T/args.out
    assert root.name.startswith('skewer_') and root.resolve().parent==T.resolve()
    root.mkdir()
    cases=jobs()
    files={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('skewer_core.py'),
                                  Path(__file__).with_name('skewer_view.py'))}
    save(root/'protocol.json',dict(cases=cases,power=args.power,files=files,utc=datetime.now(timezone.utc).isoformat(),
        weight=[.35,.20,.25,.20],frames=dict(held=[28,64],late=[55,64]),late_weight=.7,
        ordering='Sobol candidate ranking only. All winners require dense contact, entry, carried path, wrench and exposure checks.'))
    for job in cases:
        out=root/job['key']
        g=scene(job,out)
        save(out/'rank.json',rank(g,args.power))
    assert all(sha(Path(__file__).with_name(f))==h for f,h in files.items())
