"""Pressure diagnostics on measured mesh clearances: compatible cones and local linear compliance."""
from tip_patch_data import (np,run,sys,save,read,sha,OUT,MU,H,RAYS,BUDGET,W_MM,beta,force_cone,
                            normalized,SCALE)
from tip_patch_mesh import probes,cast,patch,joined,describe
from tip_patch_distance import near_point
from scipy.optimize import linprog


def directions(n,shift=0.):
    ref=np.eye(3)[np.abs(n).argmin(1)]
    left=normalized(np.cross(n,ref))
    front=np.cross(n,left)
    theta=2*np.pi*(np.arange(RAYS)+shift)/RAYS
    return left[:,None]*np.cos(theta)[None,:,None]+front[:,None]*np.sin(theta)[None,:,None]


def compatible(q,C):
    # Parametrize tractions in the rod-normal unit plane. Intersect that
    # regular polygon with the food-side friction cone using half-space clips.
    nr=q['n']; nf=q['food']
    outer=nr[:,None]+MU*directions(nr)
    planes=directions(nf,.5)-MU*np.cos(np.pi/RAYS)*nf[:,None]
    pieces=[]
    index=[]
    for j,(shape,clip) in enumerate(zip(outer,planes,strict=True)):
        for normal in clip:
            p=shape@normal
            if np.all(p<=1.e-13):
                continue
            if np.all(p>1.e-13):
                shape=np.empty((0,3))
                break
            new=[]
            for k,x in enumerate(shape):
                a,b=p[k-1],p[k]
                if (a>0. and b<0.) or (b>0. and a<0.):
                    new.append(shape[k-1]+(x-shape[k-1])*(a/(a-b)))
                if b<=1.e-13:
                    new.append(x)
            shape=np.array(new)
            if len(shape)==0:
                break
        if len(shape):
            pieces.append(shape)
            index.extend([j]*len(shape))
    if not len(index):
        return None
    force=np.vstack(pieces)
    ids=np.array(index)
    assert np.max(np.abs((force*nr[ids]).sum(1)-1.))<1.e-7
    food_cost=(force*nf[ids]).sum(1)
    assert food_cost.min()>0.
    for a in (nr[ids],nf[ids]):
        assert np.max(np.linalg.norm(np.cross(force,a),axis=1)-MU*(force*a).sum(1))<1.e-8
    G=np.c_[force,np.cross(q['p'][ids]-C,force)].T
    return G,food_cost,len(np.unique(ids))


def mutual_capacity(G,cost,b):
    # Independent total normal-load limits on the two parametrizations of each force.
    inequalities=np.c_[G.T*SCALE,-np.ones(len(cost)),-cost]
    unit=np.r_[b*SCALE,0.,0.]
    sol=linprog(np.r_[np.zeros(6),1.,1.],A_ub=inequalities,b_ub=np.zeros(len(cost)),A_eq=unit[None],
                b_eq=[1.],bounds=[(None,None)]*6+[(0.,None)]*2,method='highs-ds',
                options=dict(threads=1,presolve=False,primal_feasibility_tolerance=1.e-9,
                             dual_feasibility_tolerance=1.e-9))
    assert sol.success,sol.message
    t=-sol.ineqlin.marginals
    assert max(t.sum(),t@cost)<=1.+1.e-7 and t.min()>=-1.e-7
    error=np.abs(SCALE*(G@t-sol.fun*b)).max()
    assert error<1.e-7 and np.max(inequalities@sol.x)<1.e-7
    return float(sol.fun)


def dual_test(d,q):
    b=d.D[d.worst]
    ideal=force_cone([(q['p'],q['n'])],d.C,MU,count=RAYS)
    unconstrained=beta(ideal,b)
    c=compatible(q,d.C)
    if c is None:
        return dict(status='no_compatible_rays',beta_unconstrained=unconstrained)
    G,cost,n=c
    v=mutual_capacity(G,cost,b)
    assert v<=unconstrained+1.e-7
    return dict(status='finite' if v>1.e-8 else 'no_nonzero_load',
                rays=len(cost),effective_sites=n,beta_unconstrained=unconstrained,beta_common=v,
                rod_only_mg=float(1/unconstrained) if unconstrained>1.e-8 else None,
                common_mg=float(1/v) if v>1.e-8 else None)


def old_normals(d):
    # At shared edges enumerate all incident face directions separately.
    rows=[]
    for side,(p,n) in enumerate(d.original):
        _,idx=np.unique(np.round(p,10),axis=0,return_index=True)
        for i in idx:
            z=near_point(p[i],d.faces,d.normals,-n[i])
            assert z['min_mm']<1.e-7
            rows.append((side,p[i],n[i],z['nearest_faces'],z['angle_range_deg']))
    pts=[]; rods=[]; foods=[]
    for side,p,n,faces,limits in rows:
        for f in faces:
            pts.append(p)
            rods.append(n)
            foods.append(-d.normals[f])
    q=dict(p=np.array(pts),n=np.array(rods),food=np.array(foods))
    report=[]
    for side in (0,1):
        angles=np.array([r[-1][0] for r in rows if r[0]==side])
        report.append(dict(side=side,distinct=len(angles),min_over_incident_deg=np.quantile(angles,[0,.5,1]).tolist(),
             incompatible_count=int((angles>2*np.rad2deg(np.arctan(MU))).sum())))
    return dict(sides=report,compatibility=dual_test(d,q))


def linear_pressure(d,q):
    # Friction is circular for this coordinate bound. The scalar elastic
    # modulus cancels when the total normal load is used as the scale.
    assert np.all(q['delta']>0) and np.all(q['strain']<1)
    w=q['area']*q['strain']
    assert w.min()>0
    w/=w.sum()
    nx=q['n'][:,0]
    projected=MU*np.sqrt(np.maximum(0.,1.-nx**2))
    span=[float(w@(nx-projected)),float(w@(nx+projected))]
    load_possible=[BUDGET*min(0.,span[0]),BUDGET*max(0.,span[1])]
    b=d.D[:,0]
    missing=np.flatnonzero((b<load_possible[0])|(b>load_possible[1]))
    return dict(share_fixed=float(w[q['side']==0].sum()),unit_normal_mean=(w@q['n']).tolist(),
                per_mg_x_range=span,budget_x_range_mg=load_possible,
                full_required_x_mg=b.tolist(),f34_required_x_mg=float(b[d.worst]),
                rejected_by_x=(30+missing).tolist(),incompatible_weight=float(w[q['alpha_deg']>
                   2*np.rad2deg(np.arctan(MU))].sum()),over_8pct_weight=float(w[q['strain']>.08].sum()))


def solve(d,out):
    initial=old_normals(d)
    save(out/'original.json',initial)
    print('original',initial,flush=True)
    results=[]
    for level in (24,48):
        probes_pair=[probes(d,j,level) for j in range(2)]
        start=[cast(d,p,0.) for p in probes_pair]
        for eta in ((0.,.25,.50,.75,1.) if level==24 else (0.,1.)):
            current=start if eta==0. else [cast(d,p,eta) for p in probes_pair]
            h=H if eta==0. else 0.
            for model in ('ideal','mesh'):
                zones=[patch(d,p,c,b,model,h) for p,c,b in zip(probes_pair,current,start,strict=True)]
                assert all(len(z['p'])>=3 for z in zones)
                q=joined(zones)
                record=dict(level=level,release=eta,h_W=h,model=model,
                            zones=[describe(z) for z in zones],normal_test=dual_test(d,q))
                if eta>0.:
                    pressure=linear_pressure(d,q)
                    record['linear_pressure']=pressure
                print(level,eta,model,record['normal_test'],end=' ',flush=True)
                if eta>0.:
                    print(np.round(pressure['per_mg_x_range'],4),'excluded',len(pressure['rejected_by_x']),end=' ')
                print(flush=True)
                results.append(record)
        save(out/f'level_{level}.json',[r for r in results if r['level']==level])
    save(out/'pressure.json',results)


if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1],solve)

