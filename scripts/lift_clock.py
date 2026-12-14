"""Fit ONE strictly increasing lift clock to observed screen progress under motion budgets."""
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.special import comb
from ray_batch import prior,T,ROOT
from run_pickup_scene import read,save,load,sha,np
from ray_lift import solid_center
import sys

OBS=T/'rhythm/phase_a/times.json'
N=12
H=14./30.
KNOTS=121
TICKS=np.linspace(0.,1.,KNOTS)
EVENTS=(.25,.5,.75)


def plans():
    items=[dict(j,reference=str(T/'ray1'/j['key'])) for j in prior() if j['key'].endswith('_fork')]
    extra=read(T/'jaw_ray1/plan.json')['cases']
    items.extend(dict(q,reference=str(T/'jaw_ray1'/q['key'])) for q in extra)
    assert len(items)==8 and len(set(j['key'] for j in items))==8
    return items


def integrals(u):
    u=np.atleast_1d(u)
    assert u.ndim==1 and np.all((u>=0)&(u<=1))
    k=np.arange(N+1)
    b=comb(N,k)*u[:,None]**k*(1.-u[:,None])**(N-k)
    return np.cumsum(b[:,::-1],axis=1)[:,::-1][:,1:]/N


def time_map(u,d):
    t=integrals(u)@d
    assert d.shape==(N,) and d.min()>0 and abs(d.mean()-1)<1.e-8
    assert t.min()>=-1.e-10 and t.max()<=1.+1.e-10
    return np.clip(t,0.,1.)


def body(item):
    src=Path(item['src'])
    geom=load(src/'surface.npz')
    W=load(src/'scene.npz')['W']
    ref=Path(item['reference'])
    assert sha(ref/'motion.npz')==read(ref/'orientation.json')['new_sha256']
    m=load(ref/'motion.npz')
    assert np.array_equal(m['load_attached'],np.arange(65)>=30)
    p=m['poses_camera'][30:61]
    a=m['material_poses_camera'][30:61]
    assert np.max(abs(p@np.linalg.solve(p[0],a[0])-a))<1.e-8
    x=(a[:,:3,:3]@solid_center(geom)+a[:,:3,3])/W
    grip=p[:,:3,:3]@np.array([-.45,0.,.03])+p[:,:3,3]/W
    return np.stack([x,grip],1)


def clock_solve(curves,x,y):
    samples=np.stack(curves,axis=1)
    assert samples.shape==(31,8,2,3)
    fit=CubicSpline(np.linspace(0.,1.,31),samples,axis=0,bc_type='clamped')
    A=integrals(TICKS)
    B=integrals(x)
    eq=np.stack([np.ones(N)/N,integrals([H])[0],np.eye(N)[-1]])
    target=np.array([1.,H,1.])
    D=np.diff(np.eye(N),axis=0)
    def loss(d):
        e=B@d-y
        diff=D@d
        return e@e+.001*(diff@diff),2*(B.T@e+.001*D.T@diff)
    def metrics(z,j):
        out=[]; deriv=[]
        for k in (1,2,3):
            xk=np.diff(z,k,axis=0)
            jk=np.diff(j,k,axis=0)
            ss=np.sum(xk*xk,axis=-1)
            jac=2*np.sum(jk*xk[...,None],axis=-2)
            if k<3:
                idx=np.argmax(ss,axis=0)
                g=np.indices(idx.shape)
                out.append(ss[idx,g[0],g[1]])
                deriv.append(jac[idx,g[0],g[1]])
            else:
                out.append(ss.mean(0))
                deriv.append(jac.mean(0))
        return np.stack(out),np.stack(deriv)
    def evaluate(d):
        t=A@d
        return metrics(fit(t),fit(t,1)[...,None]*A[:,None,None,None,:])
    initial=np.ones(N)
    old=evaluate(initial)[0]
    assert old.min()>1.e-13
    limits=np.array([1.15,1.36,1.48])[:,None,None]**2*old
    def inequality(d):
        return (1.-evaluate(d)[0]/limits).ravel()
    def derivative(d):
        return (-evaluate(d)[1]/limits[...,None]).reshape(-1,N)
    constraints=[dict(type='eq',fun=lambda d:eq@d-target,jac=lambda d:eq),
                 dict(type='ineq',fun=inequality,jac=derivative)]
    optimum=minimize(loss,initial,method='SLSQP',jac=True,bounds=[(.5,1.75)]*N,constraints=constraints,
                     options=dict(ftol=1.e-12,maxiter=200))
    assert optimum.success,(optimum.message,optimum.x)
    d=optimum.x
    assert abs(eq@d-target).max()<1.e-8 and inequality(d).min()>-1.e-6
    assert loss(d)[0]<loss(initial)[0] and (B@d>x).all()
    assert np.diff(time_map(TICKS,d)).min()>0
    return dict(d=d.tolist(),cost_before=float(loss(initial)[0]),cost_after=float(loss(d)[0]),
                step_change=float(np.abs(A@d-TICKS).mean()),advance_frames=((B@d-x)*30.).tolist(),
                request_frames=((y-x)*30.).tolist(),peak_ratios=np.sqrt(evaluate(d)[0]/old).max((1,2)).tolist(),
                iterations=optimum.nit)


def main(out):
    out.mkdir()
    observed=read(OBS)
    assert observed['real']['attach']['total']==5
    q=observed['passage_comparison']
    assert tuple(r['fraction'] for r in q)==EVENTS
    x,y=np.array([[np.mean(r[f])*24./30. for r in q] for f in ['observed_s','control_s']])
    items=plans()
    results=clock_solve([body(r) for r in items],x,y)
    results.update(rhythm_sha256=sha(OBS),code_sha256=sha(Path(__file__)))
    save(out/'clock.json',results)
    print(results,flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    main(T/sys.argv[1])
