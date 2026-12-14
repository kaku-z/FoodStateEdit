"""Project a shared monotone clock onto a path-specific budget in seconds per unit phase."""
from clock_limit import np, read, load, time_polynomial, curve, brentq
from numpy.polynomial import chebyshev as cheb
from entry_ray import curve as delayed_path,DT

LIMIT=np.asarray([1.12,1.15,1.32000001,.993])[:,None]


def select_path(cam,base,schema):
    data=read(base/'withdraw.json')
    m=load(base/'motion.npz')
    assert data['source_frame']==30 and data['last_moving_frame']==60
    if schema=='arc':
        assert 'delay_fraction' not in data
        return curve(cam,m,data),np.array([0.,1./3.,1.])
    assert schema=='delayed'
    path,_=delayed_path(cam,m,data)
    tau=data['delay_fraction']
    knots=np.array([0.,DT/15.,1/30.,tau,1./3.,tau+(1-tau)/3.,1.])
    assert np.all(np.diff(knots)>0.)
    return path,knots


def geometry_jets(body,knots,n):
    # Fit each analytic arc separately. The fork's short quintic bridge is C2 only.
    node,w=np.polynomial.legendre.leggauss(n)
    zz=np.r_[-1.,node,1.]
    u=[];omega=[];jets=[]
    worst=0.
    for a,b in zip(knots[:-1],knots[1:],strict=True):
        zz0=np.cos(np.pi*np.arange(21)/20)
        half=.5*(b-a)
        p=body(a+half*(1+zz0))
        z=cheb.chebfit(zz0,(p-p[-1]).reshape(21,6),19)
        s=a+half*(1+zz)
        s[0],s[-1]=a,b
        truth=body(s)
        err=np.max(abs((cheb.chebval(zz,z).T).reshape(-1,2,3)+p[-1]-truth))
        assert err<1.e-9,err
        worst=max(worst,err)
        jets.append(np.stack([cheb.chebval(zz,cheb.chebder(z,m=k,scl=1./half)).T.reshape(len(zz),2,3) for k in (1,2,3)]))
        u.append(s)
        omega.append(half*np.r_[0.,w,0.])
    return np.concatenate(u),np.concatenate(omega),np.concatenate(jets,axis=1),float(worst)


def costs(body,knots,clock,n):
    s,omega,(v,a,j),worst=geometry_jets(body,knots,n)
    t=np.asarray([brentq(lambda t:clock(t)-p,0.,1.,xtol=1.e-14) for p in s])
    x,y,z=[clock(t,i)[:,None,None] for i in range(1,4)]
    assert np.min(x)>.54 and np.isfinite(z).all()
    def evaluate(eta):
        # h=d normalized time / ds. Integrate energy on the motion coordinate.
        h=(1.-eta)+eta/x
        dh=-eta*y/x**3
        ddh=eta*(3*y**2/x**5-z/x**4)
        assert np.min(h)>0
        V=v/h
        A=a/h**2-v*dh/h**3
        J=j/h**3-3*a*dh/h**4+v*(3*dh**2/h**5-ddh/h**4)
        speed=[np.linalg.norm(p,axis=2).max(0) for p in (V,A,J)]
        rms=np.sqrt((omega*h[:,0,0])@np.sum(J**2,axis=2))
        return np.stack([*speed,rms])
    start=evaluate(0.)
    assert (start>0.).all()
    return lambda w:evaluate(w)/start*(30./36.)**np.array([[1.],[2.],[3.],[3.]]),worst


def project_rate(cam,path,knots,theta,d):
    W=cam['W']
    def body(s):
        q,_,c=path(s,theta)
        return np.stack([c/W,q[:,:3,:3]@np.array([-.45,0.,.03])+q[:,:3,3]/W],axis=1)
    f=time_polynomial(d)
    energy,_=costs(body,knots,f,80)
    full=energy(1.)
    def score(v):
        return np.max(energy(v)/LIMIT)-1.
    samples=np.linspace(0.,1.,33)
    slack=np.array([score(e) for e in samples])
    idx=int(np.flatnonzero(slack<=0.)[-1])
    eta=1. if idx==32 else brentq(score,samples[idx],samples[idx+1])
    assert .01<eta<=1.
    def phase(t):
        v=np.atleast_1d(t)
        assert np.all((v>=0)&(v<=1))
        # u=(1-eta)*s+eta*F^{-1}(s), invert through s=F(r).
        r=np.array([brentq(lambda r:(1-eta)*f(r)+eta*r-x,0.,1.) for x in v])
        s=f(r)
        assert np.max(abs((1-eta)*s+eta*r-v))<1.e-9
        return s
    check,worst=costs(body,knots,f,192)
    ratios=check(eta)
    print('transfer_eta',eta,'unprojected',full.max(1),'selected',ratios.max(1),flush=True)
    assert np.max(abs(ratios[-1]-energy(eta)[-1]))<1.e-5
    assert np.max(ratios[:3]-LIMIT[:3])<.004 and ratios[-1].max()<1.
    return phase,dict(eta=float(eta),unprojected=full.tolist(),limits=LIMIT.ravel().tolist(),ratios=ratios.tolist(),
        maxima=ratios.max(1).tolist(),coordinate_residual=worst,phase_samples=samples.tolist(),excess=slack.tolist(),
        objective='project inverse duration density against continuous hand and mass budgets')
