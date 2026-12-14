"""A lower bound on jerk for exact scene-specific screen landmarks; no generated video."""
from closure_lift import current,Path,plans,np,sys,prepare,read,load,save,sha,T,OBS,calibrated_scene,curve,cv2
from retime_lift import project
from ray_lift import solid_center,Rotation,lift_basis,smooth
from scipy.optimize import brentq
from scipy.interpolate import BPoly
from numpy.polynomial import Polynomial
from math import comb


def kernel(t):
    # Subtract projection onto 1,s,s^2 for all three terminal conditions.
    s=np.asarray(t)
    a,b=np.minimum(s[:,None],s),np.maximum(s[:,None],s)
    K=.25*(a**5/5.+(b-a)*a**4/2.+(b-a)**2*a**3/3.)
    i=np.arange(3)
    moment=s[:,None]**(i+3)/((i+1)*(i+2)*(i+3))
    H=1./(i[None,:]+i[:,None]+1.)
    K-=moment@np.linalg.solve(H,moment.T)
    assert np.max(abs(K.diagonal()-(s*(1-s))**5/20.))<1.e-13
    assert np.linalg.eigvalsh(K).min()>0
    return K


def lower(q,t,x):
    residual=q-(x[0]+smooth(t)[:,None,None]*(x[-1]-x[0]))
    K=kernel(t)
    dual=np.linalg.solve(K,residual.reshape(len(t),-1)).reshape(residual.shape)
    return 720.*np.sum((x[-1]-x[0])**2,axis=1)+(dual*residual).sum((0,2))


def time_polynomial(d):
    # The derivative of a Bernstein curve is its forward difference times its order.
    assert min(d)>0. and abs(np.mean(d)-1)<1.e-8
    c=np.r_[0.,np.cumsum(d)/len(d)]
    c[-1]=1.
    return BPoly(c[:,None],[0.,1.])


def knot(u):
    a=1./3.
    c=np.linalg.solve(np.array([[1,1,1,(1-a)**5],[3,4,5,5*(1-a)**4],[6,12,20,20*(1-a)**3],[a**3,a**4,a**5,0.]]),
                      np.array([0.,0.,0.,1.]))
    q=Polynomial([0.,0.,0.,*c[:3]])
    v=Polynomial([0.,0.,0.,0.,0.,c[-1]])
    f=np.stack([q.deriv(j)(u)+v.deriv(j)(np.maximum(0.,u-a)) for j in range(4)])
    assert np.max(abs(f[0]-lift_basis(u)))<1.e-10
    return f


def derivatives(f,z):
    y,y1,y2,y3=f
    _,a,b,c=z
    return np.stack([y,a*y1,a*a*y2+b*y1,a**3*y3+3*a*b*y2+c*y1])


def spin(axis,h):
    v=np.eye(3)
    W=np.cross(axis,v).T
    R=Rotation.from_rotvec(np.outer(h[0],axis)).as_matrix()
    s,t,r=[a[:,None,None] for a in h[1:]]
    return [R,R@(s*W),R@(t*W+s**2*(W@W)),R@(r*W+3*s*t*(W@W)+s**3*(W@W@W))]


def action(cam,path,theta,offs,clock,n):
    # Integrate each smooth piece separately in normalized time. No finite differences.
    x,w=np.polynomial.legendre.leggauss(n)
    mid=brentq(lambda t:clock(t)-1./3.,0.,1.)
    t=np.r_[mid*(1+x)/2,mid+(1-mid)*(1+x)/2]
    weight=np.r_[w*mid/2,w*(1-mid)/2]
    z=np.stack([clock(t,j) for j in range(4)])
    u=z[0]
    L=Polynomial([0.,0.,0.,10.,-15.,6.])
    b=derivatives(np.stack([L.deriv(j)(u) for j in range(4)]),z)
    k=derivatives(knot(u),z)
    P,M,X=path(np.array([0.,1.]),np.zeros(3))
    W=cam['W']
    X=X/W
    n=cam['axes'][:,2]
    up=((X[-1]-X[0])@n)*n
    side=X[-1]-X[0]-up
    U=P[0,:3,:3]
    rot=Rotation.from_matrix(P[1,:3,:3]@U.T).as_rotvec()
    grip=np.array([-.45,0.,.03])+U.T@(P[0,:3,3]/W-X[0])
    a,h,r=offs
    center=(b+a*k)[:,:,None]*up+(b+h*k)[:,:,None]*side
    center[0]+=X[0]
    A=spin(rot,b+r*k)
    B=spin(theta,b)
    hand=np.stack([center[j]+sum(comb(j,i)*(A[i]@U@B[j-i]@grip) for i in range(j+1)) for j in range(4)])
    pose,_,check=path(u,theta)
    assert np.max(abs(check/W-center[0]))<1.e-9
    assert np.max(abs(pose[:,:3,:3]@np.array([-.45,0.,.03])+pose[:,:3,3]/W-hand[0]))<1.e-9
    jerk=np.stack([center[3],hand[3]],1)
    integral=weight@(jerk**2).sum(-1)
    assert np.all(integral>0.)
    return integral


def derive_path(row,out):
    ref,rec=current(row)
    name=row['key']
    src,base=Path(row['src']),Path(row['base'])
    _,x,s,target=prepare(src,read(ref/'complete.json')['tool'],out/name)
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    data=read(base/'withdraw.json')
    path=curve(cam,load(base/'motion.npz'),data)
    theta=np.array(rec['theta'])
    K=cam['K']
    surface=s['model']['top_source']
    u,v=project(surface,K).astype(int).T
    R=np.sqrt(x['target'].sum()/np.pi)
    inside=cv2.distanceTransform(x['target'].astype('uint8'),cv2.DIST_L2,5)[v,u]>=.10*R
    assert inside.sum()>=24
    p=surface[inside]
    a0=path(np.array([0.]),theta)[1][0]
    src_uv=project(p@a0[:3,:3].T+a0[:3,3],K)

    def distance(t):
        a=path(np.array([t]),theta)[1][0]
        q=project(p@a[:3,:3].T+a[:3,3],K)
        return np.linalg.norm(np.median(q-src_uv,axis=0))/R

    def poses(t):
        Q,_,C=path(t,theta)
        return np.stack([C/cam['W'],Q[:,:3,:3]@np.array([-.45,0.,.03])+Q[:,:3,3]/cam['W']],1)
    return cam,path,theta,data['offsets'],distance,poses


def measure(row,out,d,target):
    cam,path,theta,offs,distance,poses=derive_path(row,out)
    old=time_polynomial(np.ones_like(d))
    new=time_polynomial(d)
    t=np.array([2.,5.,10.,14.])
    # Choose increasing waypoints by one-dimensional inversion, and report the roots.
    probe=np.linspace(0.,.65,57)
    v=np.array([distance(x) for x in probe])
    assert min(np.diff(v))>0. and v[-1]>target[-1]
    s=np.array([brentq(lambda x:distance(x)-q,0.,.65) for q in target])
    assert np.all(np.diff(s)>0) and max(abs(np.array([distance(x) for x in s])-target))<1.e-8
    energy=[]
    for m in [old,new]:
        a=action(cam,path,theta,offs,m,32)
        b=action(cam,path,theta,offs,m,64)
        assert np.allclose(a,b,atol=1.e-8,rtol=1.e-8),(a,b)
        energy.append(b)
    j,n=energy
    x=poses(np.array([0.,1.]))
    bounds={}
    for length in [30,32,36]:
        requested=t/length
        unit=lower(poses(s),requested,x)
        test=lower(poses(new(requested)),requested,x)
        assert np.all(test<=n*(1.+1.e-9))
        bounds[str(length)]=dict(fit=np.sqrt(unit/j)*(30./length)**3,early=np.sqrt(lower(poses(s[[1]]),requested[[1]],x)/j)*(30./length)**3,
                       curve_budget_use=np.sqrt(test/n),integrated_change=np.sqrt(unit/j)*(30./length)**2.5)
    ratio=np.sqrt(n/j)*(30./32)**3
    return dict(key=row['key'],phase=s,aim=target,old_integrated=j,beat2_integrated=n,new_rms_ratio=ratio,
                pace=np.array([distance(a) for a in new(t/32.)]),bounds=bounds)


def serial(x):
    if isinstance(x,dict):
        return {k:serial(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):
        return x.tolist()
    assert isinstance(x,str)
    return x


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    out=T/sys.argv[1]
    out.mkdir()
    cv2.setNumThreads(1)
    a=read(T/'beat2/clock.json')
    desired=np.array(read(OBS)['real']['attach']['median_R'])
    batch=[]
    for row in plans():
        q=measure(row,out,np.asarray(a['d']),desired)
        batch.append(q)
        print(q['key'],*[np.round(q['bounds'][str(f)]['fit'],3) for f in [32,36]],'actual',q['new_rms_ratio'].round(3),flush=True)
        save(out/q['key']/'cost.json',serial(q))
    save(out/'energy.json',dict(script=sha(Path(__file__)),input_sha256=sha(OBS),clock=sha(T/'beat2/clock.json'),
                                rows=[serial(q) for q in batch]))
