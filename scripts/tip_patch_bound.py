"""Continuous friction upper certificate and a deliberately optimistic axial-line counterfactual."""
from tip_patch_data import (MU,H,RAYS,BUDGET,W_MM,run,save,np,sys,beta,normalized,
                            force_cone,clearance)

EPS=1.e-10


def dual_sector(d,u,side,h,limit):
    """Bound the support of every contact on every compressed food triangle, not only shell samples."""
    a,b=d.rods[side]
    e=d.axis[side]
    length=np.linalg.norm(b-a)
    slope=.008/length
    norm=np.sqrt(1.+MU**2)
    angle=np.arctan(MU)
    # Every subtriangle is enclosed in a ball of radius rho around its centroid.
    cells=d.faces.copy()
    lo=np.inf
    hi=-np.inf
    leaves=0
    rejected=0
    examined=0
    exact=-np.inf
    minimum=np.inf
    for depth in range(32):
        assert len(cells)<500000
        examined+=len(cells)
        p=cells.mean(1)
        r=np.linalg.norm(cells-p[:,None],axis=2).max(1)
        along=(p-a)@e
        s=np.clip(along,0.,length)
        delta=p-a-s[:,None]*e
        rho=np.linalg.norm(delta,axis=1)
        g=rho-.009-slope*s
        minimum=min(minimum,float(g.min()))
        # distance-to-segment and clamped axial coordinate are one-Lipschitz.
        gap_lo=g-r*(1.+slope)
        keep=gap_lo<=h+EPS
        rejected+=int((~keep).sum())
        p,r,rho,delta,g,gap_lo,along,cells=[z[keep] for z in (p,r,rho,delta,g,gap_lo,along,cells)]
        if not len(cells):
            break
        assert rho.min()>1.e-12
        radial=delta/rho[:,None]
        v=u[:3]+np.cross(u[3:],p-d.C)
        size=np.linalg.norm(v,axis=1)
        assert size.min()>1.e-12
        psi=np.arccos(np.clip((v*radial).sum(1)/size,-1.,1.))
        # I - projection onto a convex segment is non-expansive. Include the exact
        # conical gradient tilt as well as the legacy pure radial normal.
        cone=np.where(r<rho,np.arcsin(np.minimum(1.,r/rho)),np.pi)
        cone+=np.where(along+r>=0.,np.arctan(slope),0.)
        max_normal=norm*size*np.cos(np.maximum(0.,np.abs(psi-angle)-cone))
        # Allow relocating the contact from the food point onto the analytic rod
        # at the same generator coordinate (a signed radial shift of at most h).
        upper=max_normal+np.linalg.norm(u[3:])*(norm*r+h*(MU+slope))
        eligible=g<=h-EPS
        if eligible.any():
            exact=max(exact,float((norm*size*np.cos(psi-angle))[eligible].max()))
        if exact>limit+EPS:
            return dict(status='dual_inconclusive',sample_support=exact,depth=depth,examined=examined)
        # If a point already exhausts the conservative relocation allowance,
        # refining its triangle cannot certify this particular upper bound.
        if exact+np.linalg.norm(u[3:])*h*(MU+slope)>=limit-EPS:
            return dict(status='relocation_bound_inconclusive',sample_support=exact,depth=depth,examined=examined)
        done=(upper<limit-EPS)&(gap_lo>-h+EPS)
        if done.any():
            leaves+=int(done.sum())
            hi=max(hi,float(upper[done].max()))
            lo=min(lo,float(gap_lo[done].min()))
        cells=cells[~done]
        if not len(cells):
            break
        # Longest-edge bisection avoids exponentially over-refining thin food walls.
        edge=np.linalg.norm(cells-np.roll(cells,-1,axis=1),axis=2).argmax(1)
        ids=np.arange(len(cells))
        x,y,z=[cells[ids,(edge+i)%3] for i in range(3)]
        mid=.5*(x+y)
        cells=np.vstack((np.stack([x,mid,z],1),np.stack([mid,y,z],1)))
    if len(cells):
        return dict(status='unresolved_cover',remaining=len(cells),sample_support=exact,examined=examined)
    assert leaves and hi<limit and -h<lo and np.isfinite(hi+lo+exact+minimum)
    return dict(status='bounded',upper=hi,clearance_lower_W=lo,least_sampled_gap_W=minimum,
                sampled_support=exact,depth=depth,examined=examined,contact_leaves=leaves,
                excluded_by_gap=rejected)


def rigorous(d):
    u=np.array(d.proof['frames'][d.worst]['dual']['normal'])
    dots=d.D@u
    assert abs(dots[d.worst]-1.)<1.e-8 and dots.min()>.3
    tests=[]
    for h in (H,.001,.0015,.002,.003):
        limit=dots.min()/BUDGET-1.e-5
        sides=[dual_sector(d,u,j,h,limit) for j in (0,1)]
        record=dict(h_W=h,h_mm=h*W_MM,sides=sides,dual_threshold=limit)
        if all(q['status']=='bounded' for q in sides):
            bound=max(q['upper'] for q in sides)
            normal=dots/bound
            assert normal.min()>BUDGET
            record.update(all_frames_lower_mg=normal.tolist(),minimum_mg=float(normal.min()),
                          hardest_lower_mg=float(normal[d.worst]))
        tests.append(record)
        print('continuous',h,record.get('minimum_mg'),[(z['status'],z['examined']) for z in sides],flush=True)
    # Tighten the argument at the actual band while retaining the looser cover above.
    tight=[dual_sector(d,u,j,H,.125) for j in (0,1)]
    if all(q['status']=='bounded' for q in tight):
        bound=max(q['upper'] for q in tight)
        normal=dots/bound
        tests.append(dict(h_W=H,h_mm=H*W_MM,sides=tight,dual_threshold=.125,
                          all_frames_lower_mg=normal.tolist(),minimum_mg=float(normal.min()),
                          hardest_lower_mg=float(normal[d.worst])))
    return dict(dual=u.tolist(),all_projected_demands=dots.tolist(),bounds=tests)


def ideal_line(d):
    # Extend every original force ray by +/-L along its own shaft. No clipping
    # at the cap or cone and no pressure cap. This algebraic model is fictitious.
    G=d.G
    E=np.repeat(d.axis,[len(p)*RAYS for p,n in d.original],axis=0)
    H6=np.vstack((np.zeros_like(G[:3]),np.cross(E,G[:3].T).T))
    def rays(s):
        return np.hstack((G+s*H6,G-s*H6))
    u=np.array(d.proof['frames'][d.worst]['dual']['normal'])
    score=u@G
    slope=np.abs(u@H6)
    target=u@d.D[d.worst]/BUDGET
    assert score.max()<target and np.any(slope>0.)
    i=slope>0.
    needed=float(np.min((target-score[i])/slope[i]))
    assert needed>0.
    low=0.; high=.03
    idx=d.worst
    for _ in range(8):
        assert beta(rays(high),d.D[idx])*BUDGET>=1.
        l=low; h=high
        while h-l>2.e-7:
            m=(l+h)/2.
            if beta(rays(m),d.D[idx])*BUDGET<1.:
                l=m
            else:
                h=m
        low=l
        pressures=np.array([1./beta(rays(h),b) for b in d.D])
        if pressures.max()<=BUDGET+1.e-8:
            high=h
            break
        idx=int(pressures.argmax())
    assert high-low<2.e-7 and low>=needed-2.e-7
    print('ideal extra axial half-length mm',W_MM*low,W_MM*high,'witness',needed*W_MM,flush=True)
    return dict(necessary_dual_W=needed,necessary_dual_mm=needed*W_MM,length_bracket_W=[low,high],
                length_bracket_mm=[low*W_MM,high*W_MM],limiting_frame=idx+30,
                all_frames_mg_at_upper=pressures.tolist())


def solve(d,out):
    q=rigorous(d)
    save(out/'continuous.json',q)
    base,cloud=[],[]
    for side,(p,n) in enumerate(d.original):
        a=d.rods[side,0]
        s=(p-a)@d.axis[side]
        intervals=[float(s.min()),float(s.max())]
        uniq=np.unique(np.round(p,10),axis=0)
        gaps=clearance(uniq,d.rods)[side]*W_MM
        base.append(dict(rod=side,samples=len(p),distinct=len(uniq),axial_mm=(W_MM*np.array(intervals)).tolist(),
                         cap_samples=int((s<0.).sum()),gap_mm=[float(gaps.min()),float(gaps.max())]))
        cloud.append((np.mean(p,axis=0,keepdims=True),normalized(np.mean(n,axis=0,keepdims=True))))
    reduced=force_cone(cloud,d.C,MU,count=RAYS)
    endpoint=np.array([beta(reduced,b) for b in d.D])
    original=np.array([beta(d.G,b) for b in d.D])
    assert np.max(abs(original-np.array([f['beta'] for f in d.proof['frames']])))<1.e-8
    save(out/'baseline.json',dict(pressure_stretches=d.stretch.tolist(),volume_W3=d.vol,center_W=d.C.tolist(),
             rods=base,original_normal_mg=(1./original).tolist(),two_mean_contacts_beta=endpoint.tolist(),
             hardest_frame=d.worst+30,peak_mg=float(1./original.min())))
    save(out/'line.json',ideal_line(d))


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1],solve)

