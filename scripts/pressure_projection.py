"""Quasi-static support of a carried rigid bite during rim entry, in plate units."""
import numpy as np
from scipy.optimize import minimize
from foodstateedit.utensils.rolling_contact import boundary,solid_center,tilt,apply
from foodstateedit.utensils.swept_spoon import full_support,separation_cam


def balance(cam,tool,base,t0):
    """Make the smallest smooth tilt change that puts the COM inside the contact hull."""
    U,W,O=cam['axes'],cam['W'],cam['origin']
    n=U[:,2]
    F=cam['food']
    C=solid_center(F)
    B=C-((C-O)@n)*n
    offsets=F['underside_source']-B
    toe=offsets[np.argmax((offsets@U[:,:2])@((base(7.)[1][:3,3]-B)@U[:,:2]))]
    outline=boundary(F)
    gap=separation_cam(cam,tool)
    support=full_support(cam,tool)
    t=7.+np.arange(673)/96.
    assert t[0]<t0<14
    obs=[base(u) for u in t]
    old=np.stack([x[2] for x in obs])
    assert all(x[0] is tool for x in obs)
    angles=np.arange(256)*(2*np.pi/256)
    axes=np.array([np.cos(angles),np.sin(angles)])
    # Compact support. No movement at first contact, no change to the
    # acquired pose. The function and its derivative agree at the joins.
    def kernel(a,b):
        d=abs(a[:,None]-b[None,:])/.80
        r=np.maximum(0.,1.-d)
        gate=np.clip(np.minimum(a-t0,14.-a)/.35,0.,1.)
        e=gate*gate*(3.-2.*gate)
        return r**4*(1.+4.*d)*e[:,None]
    def shape(P,M,dg):
        old_n=M[:3,:3]@n@U
        g=old_n[:2]/old_n[2]+dg
        R=tilt(U,-g/np.sqrt(1.+g@g))
        A=np.eye(4)
        A[:3,:3]=R
        A[:3,3]=B+U[:,:2]@(U[:,:2].T@(toe-R@toe))-R@B
        dz=max(gap(P,A)[0],-np.min((apply(A,F['vertices_source'])-O)@n)/W)
        A[:3,3]+=dz*n*W
        return A
    def constraint(P,M):
        normal=M[:3,:3]@n@U
        B1=apply(M,B)
        b=B1-n*((B1-O)@n)
        rows=support(cam,B,b,outline,M[:3,:3],P,tool)
        z=rows@normal/normal[2]
        local=rows[:,:2]-(apply(M,C)-b)@U[:,:2]/W
        near=z.max()-z<.002
        margin=(local[near]@axes).max(0)
        k=margin.argmin()
        if margin[k]>=0.:
            return float(margin[k]),np.zeros(2),0.
        # A half-space without support: bring its highest support site close
        # enough to touch. h_i = Z_i + X_i . g, with g = n_xy / n_z.
        witness=np.flatnonzero(local@axes[:,k]>.0006)
        assert len(witness)>0,margin[k]
        j=witness[z[witness].argmax()]
        i=z.argmax()
        A=local[j]-local[i]
        size=np.linalg.norm(A)
        deficit=z[i]-z[j]-.00172
        assert size>0 and deficit>0
        return float(margin[k]),A/size,float(deficit/size)
    updates=[]
    steps=[]
    dx=np.zeros((len(t),2))
    states=old.copy()
    rows=[constraint(P,M) for (_,P,_),M in zip(obs,states,strict=True)]
    for it in range(8):
        margin=np.array([q[0] for q in rows])
        ids=np.flatnonzero(margin<0.)
        print('equilibrium pass',it,'unsupported',len(ids),'worst margin',margin.min(),flush=True)
        steps.append(dict(min_margin_W=float(margin.min()),unsupported=len(ids),times=t[ids].tolist()))
        if len(ids)==0:
            break
        assert np.all((t[ids]>t0+.35)&(t[ids]<14.-.35)),t[ids]
        A=np.stack([rows[i][1] for i in ids])
        d=np.array([rows[i][2] for i in ids])
        # Dual of minimum-norm temporal projection, one constraint per contact witness.
        G=(A@A.T)*kernel(t[ids],t[ids])
        scale=d.max()
        def value(x):
            return .5*x@G@x-x@(d/scale),G@x-d/scale
        sol=minimize(value,np.zeros(len(ids)),method='L-BFGS-B',jac=True,bounds=[(0.,None)]*len(ids),
                     options=dict(maxiter=500,gtol=1.e-10,ftol=1.e-13))
        assert sol.success and (G@sol.x-d/scale).min()>-1.e-4,sol.message
        coeff=A*(sol.x*scale)[:,None]
        updates.append((t[ids],coeff))
        inc=kernel(t,t[ids])@coeff
        assert np.isfinite(inc).all() and np.any(inc)
        dx+=inc
        active=np.flatnonzero(np.any(dx!=0.,axis=1))
        states[active]=np.stack([shape(obs[i][1],old[i],dx[i]) for i in active])
        for i in active:
            rows[i]=constraint(obs[i][1],states[i])
        delta=float(np.abs(states[active]-old[active]).mean())
        assert delta>0 and np.isfinite(delta)
        print('tilt projection',len(ids),'witnesses',len(active),'states, local pose delta_l1',delta,flush=True)
        steps[-1].update(witnesses=len(ids),sites=len(active),local_pose_delta_l1=delta)
    assert steps[-1]['unsupported']==0,steps[-1]
    def sample(u):
        mesh,P,M=base(u)
        dg=sum((kernel(np.array([u]),x)[0]@w for x,w in updates),start=np.zeros(2))
        return mesh,P,shape(P,M,dg) if np.any(dg) else M
    trace=dict(sample_count=len(t),continuity='compact C2 tilt corrections at fixed spoon poses',
        max_slope_change=float(np.linalg.norm(dx,axis=1).max()),history=steps,
        basis=[dict(times=x.tolist(),coeff=w.tolist()) for x,w in updates])
    assert np.allclose(old[[0,-1]],states[[0,-1]],atol=0.,rtol=0.)
    assert np.max(np.abs(np.stack([sample(u)[2] for u in t])-states))<1.e-12
    return sample,trace


def contact_clock(path,t0,W):
    """Make time density proportional to angular and translational travel during seating."""
    from scipy.interpolate import CubicHermiteSpline
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    from scipy.integrate import cumulative_trapezoid
    u=np.linspace(t0,14.,289)
    states=[path(x) for x in u]
    R=Rotation.from_matrix(np.stack([m[:3,:3] for _,_,m in states]))
    Q=np.stack([p[:3,3] for _,p,_ in states])/W
    turns=(R[1:]*R[:-1].inv()).magnitude()
    shift=np.linalg.norm(np.diff(Q,axis=0),axis=1)
    phase=(u-t0)/(14.-t0)
    edge=np.minimum(phase,1.-phase)
    x=np.minimum(edge/.22,1.)
    window=x**3*(10.-15.*x+6.*x*x)
    def density(v):
        y=gaussian_filter1d(v,.105/(u[1]-u[0]),mode='nearest')
        a=np.interp(u,.5*(u[:-1]+u[1:]),y)
        assert np.all(a>=0.) and window@a>0.
        return a*(window.sum()/(window@a))
    speed=.67*density(turns)+.33*density(shift)
    rho=1.+.64*window*(speed-1.)
    t=t0+cumulative_trapezoid(rho,u,initial=0.)
    assert abs(t[-1]-14.)<1.e-10 and t[0]==t0 and np.all(rho>=.36)
    t[-1]=14.
    clock=CubicHermiteSpline(t,u,1./rho,extrapolate=False)
    v=np.linspace(t0,14.,2401)
    rate=clock(v,1)
    assert rate.min()>0 and np.max(abs(rate[[0,-1]]-1.))<1.e-10
    delta=np.abs(v-clock(v))
    assert np.isfinite(delta).all() and np.mean(delta)>0.
    print('seating clock, active, t12 delta_l1, max delta, min/max rate',int((delta>1.e-8).sum()),
          delta.mean(),delta.max(),rate.min(),rate.max(),flush=True)
    def timed(t):
        return path(float(clock(t)) if t0<t<14. else t)
    return timed,dict(original_t12=u.tolist(),elapsed_t12=t.tolist(),density=rho.tolist(),
               speed_ratio=[float(rate.min()),float(rate.max())],max_delay_s=float(delta.max()/12.))
