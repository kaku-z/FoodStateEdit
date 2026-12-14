"""Constrain jerk along the entire mass and grip path, including entry and exit."""
from clock_limit import (derive_path,action,time_polynomial,spin,smooth,lift_basis,Path,sys,plans,read,sha,save,
                         T,OBS,cv2,np,Rotation,Polynomial,BPoly,comb)
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from closure_clock import magnitude
from lift_clock import N,integrals


def path_basis(x):
    p=Polynomial([0,0,0,10,-15,6])
    a=1./3.
    c=np.linalg.solve(np.array([[1,1,1,(1-a)**5],[3,4,5,5*(1-a)**4],[6,12,20,20*(1-a)**3],[a**3,a**4,a**5,0.]]),
                      np.array([0.,0.,0.,1.]))
    q=Polynomial([0.,0.,0.,*c[:3]])
    z=Polynomial([0.,0.,0.,0.,0.,c[3]])
    h=np.stack([p.deriv(i)(x) for i in range(5)])
    k=np.stack([q.deriv(i)(x)+z.deriv(i)(np.maximum(x-a,0.)) for i in range(5)])
    assert np.max(abs(h[0]-smooth(x)))<1.e-9 and np.max(abs(k[0]-lift_basis(x)))<1.e-9
    return h,k


def rotation(axis,h):
    parts=spin(axis,h[:4])
    W=np.cross(axis,np.eye(3)).T
    a,b,c,d=h[1:,:,None,None]
    z=parts[0]@(d*W+(3*b*b+4*a*c)*(W@W)+6*a*a*b*(W@W@W)+a**4*(W@W@W@W))
    return [*parts,z]


def analytic(info,h,k):
    cam,path,theta,(a,b,c),distance,poses=info
    W=cam['W']
    p,_,C=path(np.array([0.,1.]),theta*0.)
    diff=(C[1]-C[0])/W
    n=cam['axes'][:,2]
    lift=n*(diff@n)
    dx=(diff-lift)*b+lift*a
    X=h[...,None]*diff+k[...,None]*dx
    X[0]+=C[0]/W
    U=p[0,:3,:3]
    hand=np.array([-.45,0.,.03])+U.T@(p[0,:3,3]-C[0])/W
    A=rotation(Rotation.from_matrix(p[1,:3,:3]@U.T).as_rotvec(),h+c*k)
    B=rotation(theta,h)
    P=np.stack([X[j]+sum(comb(j,i)*(A[i]@U@B[j-i]@hand) for i in range(j+1)) for j in range(5)])
    return np.stack([X,P],2)


def weights(t):
    base=np.vstack([np.zeros(N),np.cumsum(np.eye(N),axis=0)])/N
    b=BPoly(base[:,None,:],[0.,1.])
    return np.stack([b(t,j) for j in range(4)])


def flow(d,A,items):
    x,w,r,z=(A@d)
    assert np.all(np.diff(x)>0) and min(w)>.00001
    h,k=path_basis(x)
    P=np.concatenate([analytic(q,h,k) for q in items],axis=2)
    u,v,a,j,snap=P
    f,g,h=[y[:,None,None] for y in (w,r,z)]
    vel=v*f
    acc=a*f*f+v*g
    jerk=j*f**3+3*a*f*g+v*h
    d1=(a*f,v)
    d2=(j*f*f+a*g,2*a*f,v)
    d3=(snap*f**3+3*j*f*g+a*h,3*j*f*f+3*a*g,3*a*f,v)
    return u,[(vel,d1),(acc,d2),(jerk,d3)]


def constraints(d,A,items,omega):
    _,data=flow(d,A,items)
    rows=[]
    jac=[]
    for i,(field,parts) in enumerate(data):
        q=np.einsum('ijc,ijc->ij',field,field)
        grad=np.stack([2*np.einsum('ijc,ijc->ij',field,p) for p in parts])
        ix=(np.argmax(q,axis=0),np.arange(q.shape[1]))
        rows.append(q[ix])
        jac.append(sum(a[ix][:,None]*B[ix[0]] for a,B in zip(grad,A[:len(parts)],strict=True)))
        if i==2:
            rows.append(omega@q)
            jac.append(sum((omega[:,None]*a).T@B for a,B in zip(grad,A,strict=True)))
    return np.stack(rows),np.stack(jac)


def quadrature(n):
    nodes,w=np.polynomial.legendre.leggauss(n)
    return np.r_[0.,.5+.5*nodes,1.],np.r_[0.,w/2,0.]


def metric_clock(length,items,cohort,reference,ceiling):
    ts,omega=quadrature(80)
    A=weights(ts)
    d=np.ones(N)
    base,_=constraints(d,A,items,omega)
    cap=np.square(np.array([1.12,1.15,1.32,ceiling])*((length/30.)**np.array([1.,2.,3.,3.])))
    limit=base*cap[:,None]
    coeff=integrals(np.array([2,5,10,14])/length)
    track=CubicSpline(np.linspace(0.,1.,31),np.stack([magnitude(row) for row in cohort],1),bc_type='clamped')
    alpha=np.array(reference['median_fraction'])
    D=np.array(reference['median_R'])
    scale=np.median(track(14./30.))
    diff=np.diff(np.eye(N),axis=0)
    def value(y):
        tau=coeff@y
        q=track(tau)
        shape=q/q[-1]-alpha[:,None]
        center=(q-D[:,None])/scale
        dd=diff@y
        cost=((shape**2+.28*center**2).sum(0)).mean()+.003*dd@dd
        v=shape/q[-1]+.28*center/scale
        v[-1]-=(shape*q).sum(0)/(q[-1]**2)
        return cost,2*coeff.T@(v*track(tau,1)).mean(1)+.006*diff.T@dd
    def margins(y):
        r,g=constraints(y,A,items,omega)
        return (1.-r/limit).ravel(),(-g/limit[...,None]).reshape(-1,N)
    opt=minimize(value,d,method='SLSQP',jac=True,bounds=[(.55,1.65)]*N,constraints=[
        dict(type='eq',fun=lambda y:y.mean()-1,jac=lambda y:np.ones(N)/N),
        dict(type='ineq',fun=lambda y:margins(y)[0],jac=lambda y:margins(y)[1])],
        options=dict(maxiter=200,ftol=1.e-10))
    assert opt.success and np.min(margins(opt.x)[0])>-1.e-6,opt.message
    assert abs(opt.x.mean()-1.)<1.e-8 and value(opt.x)[0]<value(d)[0]
    return opt.x,dict(iterations=opt.nit,initial_loss=value(d)[0],final_loss=value(opt.x)[0])


def record(d,length,items,keys):
    ts,omega=quadrature(384)
    A=weights(ts)
    unit=np.ones_like(d)
    base,_=constraints(unit,A,items,omega)
    measure,_=constraints(d,A,items,omega)
    phases=time_polynomial(d)(np.array([2,5,10,14])/length)
    r=np.sqrt(measure/base)*((30./length)**np.array([1,2,3,3]))[:,None]
    e=[]
    motion=[]
    for info in items:
        cam,p,th,offs,distance,_=info
        truth=[action(cam,p,th,offs,time_polynomial(z),48) for z in [unit,d]]
        e.extend(np.sqrt(truth[1]/truth[0])*(30./length)**3)
        motion.append([distance(a) for a in phases])
    assert np.max(abs(r[-1]-e))<1.e-5
    assert np.max(r[:3]/np.array([[1.125],[1.155],[1.325]]))<1.,r.max(1)
    m=np.asarray(motion)
    return dict(length=length,d=d.tolist(),samples=keys,phase=phases.tolist(),displacement_R=m.tolist(),
                fraction=(m/m[:,3:]).tolist(),dynamics=r.reshape(4,len(keys),2).tolist(),
                medians=np.median(r,1).tolist(),maxima=r.max(1).tolist(),
                target_median_R=np.median(m,0).tolist(),fraction_median=np.median(m/m[:,3:],0).tolist())


if __name__=='__main__':
    assert len(sys.argv)==2 and __debug__
    out=T/sys.argv[1]
    out.mkdir()
    cv2.setNumThreads(1)
    cohort=plans()
    keys=[p['key'] for p in cohort]
    data=[derive_path(p,out) for p in cohort]
    observed=read(OBS)['real']['attach']
    result={}
    for length in [32,34,36]:
        d,fit=metric_clock(length,data,cohort,observed,.993)
        q=record(d,length,data,keys)
        assert q['maxima'][-1]<1.
        q.update(fit=fit,code=sha(Path(__file__)),rhythm=sha(OBS))
        result[str(length)]=q
        save(out/f'clock{length}.json',q)
        for k in ['medians','maxima','target_median_R','fraction_median']:
            print(length,k,np.array(q[k]).round(4),flush=True)
    save(out/'fit.json',result)
