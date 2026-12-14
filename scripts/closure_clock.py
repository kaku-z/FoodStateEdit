"""Re-use the stationary closure interval, minimizing joint hand and mass jerk."""
from lift_clock import Path,sys,OBS,T,plans,load,np,read,save,sha,solid_center,body,N,time_map,integrals,CubicSpline,minimize
from retime_lift import progress
RATIO=30./32.


def magnitude(row):
    src=Path(row['src'])
    x=load(src/'scene.npz')
    geom=load(src/'surface.npz')
    M=load(Path(row['reference'])/'motion.npz')['material_poses_camera']
    K=np.diag([5/3,5/3,1.])@x['K']
    seq=progress(geom,x['target'],K,M[30:])['motion_R']
    return seq[:31]


def optimize(items):
    real=read(OBS)['real']['attach']
    assert real['total']==real['shape_n']==5
    target=np.asarray(real['median_fraction'])
    dist=np.asarray(real['median_R'])
    assert target.shape==dist.shape==(4,) and target[-1]==1
    samples=np.stack([body(row) for row in items],axis=1)
    grid=np.linspace(0.,1.,31)
    fit=CubicSpline(grid,samples,bc_type='clamped')
    length=CubicSpline(grid,np.array([magnitude(r) for r in items]).T,bc_type='clamped')
    AD=integrals(np.array([2,5,10,14])/32.)
    A=integrals(np.linspace(0.,1.,129))
    D=np.diff(np.eye(N),axis=0)
    pick=np.median([magnitude(r)[14] for r in items])
    assert pick>1.

    def loss(d):
        phase=AD@d
        # Smooth motion interpolation is used only during the clock fit.
        signal=length(phase)
        diff=signal/signal[-1]-target[:,None]
        anchor=(signal-dist[:,None])/pick
        reg=D@d
        err=np.mean(np.sum(diff**2+.28*anchor**2,axis=0))+.003*(reg@reg)
        partial=2.*(diff/signal[-1]+.28*anchor/pick)/len(items)
        partial[-1]-=2.*np.sum(diff*signal,axis=0)/(signal[-1]**2)/len(items)
        grad=AD.T@(partial*length(phase,1)).sum(1)+.006*D.T@reg
        return err,grad

    def norms(a,d):
        t=a@d
        p=fit(t)
        J=fit(t,1)[...,None]*a[:,None,None,None,:]
        values=[];jac=[]
        for k in (1,2,3):
            v=np.diff(p,k,axis=0);j=np.diff(J,k,axis=0)
            q=np.sum(v*v,axis=3)
            ds=2*np.sum(j*v[...,None],axis=3)
            if k==3:
                values.append(q.mean(0));jac.append(ds.mean(0))
            else:
                jj=np.argmax(q,axis=0)
                grid=np.indices(jj.shape)
                values.append(q[jj,grid[0],grid[1]])
                jac.append(ds[jj,grid[0],grid[1]])
        return np.stack(values),np.stack(jac)
    d=np.ones(N)
    base=norms(integrals(np.linspace(0.,1.,121)),d)[0]
    assert base.min()>0.
    cap=base*np.array([1.12,1.15,1.06])[:,None,None]**2
    def feasible(y):
        return (1.-norms(A,y)[0]/cap).ravel()
    def grad(y):
        return (-norms(A,y)[1]/cap[...,None]).reshape(-1,N)
    conditions=[dict(type='eq',fun=lambda y:y.mean()-1,jac=lambda y:np.ones(N)/N),
                dict(type='ineq',fun=feasible,jac=grad)]
    sol=minimize(loss,d,method='SLSQP',jac=True,bounds=[(.55,1.65)]*N,constraints=conditions,
                  options=dict(ftol=1.e-11,maxiter=300))
    assert sol.success and feasible(sol.x).min()>-1.e-6,sol.message
    v=sol.x
    assert abs(v.mean()-1.)<1.e-8 and loss(v)[0]<loss(d)[0]
    ratios=np.sqrt(norms(A,v)[0]/base)
    return dict(d=v.tolist(),cost_plain=loss(d)[0],cost_fitted=loss(v)[0],iterations=sol.nit,
                linear_clock_control_frames=(AD@d*30).tolist(),fitted_frames=(AD@v*30).tolist(),
                peak_ratio_control=ratios.max((1,2)).tolist(),time_points=[2,5,10,14],
                code_sha256=sha(Path(__file__)),rhythm_sha256=sha(OBS))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    out=T/sys.argv[1]
    out.mkdir()
    result=optimize(plans())
    save(out/'clock.json',result)
    print(result)
