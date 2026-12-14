"""Force and moment demand during carry, in units of mg and mg times plate width."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from .natural_motion import apply
from .rolling_contact import solid_center
from .swept_pinch import axes
from .balanced_pinch import shell,clearance
from .geometry import SpoonSpec


def dynamics(vertices,faces,center,pose,n,plate_m,rate):
    """Uniform solid. Centered signed tetrahedral second moments in the tool frame."""
    assert .1<=plate_m<.75 and rate>0 and pose.shape[1:]==(4,4)
    T=(vertices-center)[faces]
    dm=np.einsum('ij,ij->i',np.cross(T[:,0],T[:,1]),T[:,2])
    mass=dm.sum()
    assert abs(mass)>1.e-8
    q=T.sum(1)
    assert np.linalg.norm(dm@q/mass)<.00001
    variance=(q.T@(dm[:,None]*q)+np.einsum('n,nai,naj->ij',dm,T,T))/(20.*mass)
    assert np.linalg.eigvalsh(variance)[0]>0
    inertia=np.eye(3)*np.trace(variance)-variance
    R=pose[:,:3,:3]
    assert np.allclose(R@R.transpose(0,2,1),np.eye(3))
    x=R@center+pose[:,:3,3]
    # The poses have a true dwell on both ends of the carrying interval.
    x=np.vstack([x[0],x,x[-1]])
    acc=np.diff(x,n=2,axis=0)*rate**2
    padded=Rotation.from_matrix(np.concatenate([R[:1],R,R[-1:]]))
    w=(padded[1:]*padded[:-1].inv()).as_rotvec()*rate
    rot=lambda a:np.einsum('nji,nj->ni',R,a)
    omega=rot((w[1:]+w[:-1])/2)
    alpha=rot(np.diff(w,axis=0)*rate)
    f=rot(n[None]+acc*plate_m/9.81)
    torque=(alpha@inertia+np.cross(omega,omega@inertia))*plate_m/9.81
    assert np.linalg.norm(f,axis=1).min()>.3 and np.isfinite(torque).all()
    return np.c_[f,torque]


def shafts(points,tool,W,h):
    rods=axes(tool,W)
    g=clearance(points,rods)
    assert np.abs(g.min(1)).max()<.0005
    contacts=[]
    for r,d in zip(rods,g,strict=True):
        v=r[1]-r[0]
        p=points[d<h]
        assert len(p)>0
        s=np.clip((p-r[0])@v/(v@v),0.,1.)
        inward=p-r[0]-s[:,None]*v
        inward/=np.linalg.norm(inward,axis=1,keepdims=True)
        contacts.append((p,inward))
    return contacts


def bowl(points,tool,W,h):
    from foodstateedit.video.pickup_radiance import ray_tree,cast_first
    v=tool['vertices']/W
    tree=ray_tree(dict(vertices_source=v,faces=tool['faces']))
    direction=np.broadcast_to([0.,0.,-1.],points.shape).copy()
    start=points.copy()
    start[:,2]=v[:,2].max()+.1
    inv=cast_first(start,direction,*tree,1.e-6)
    gap=points[:,2]-start[:,2]+inv
    s=SpoonSpec()
    r=np.array([s.bowl_a,s.bowl_b])
    inside=(np.linalg.norm(points[:,:2]/r,axis=1)<1.)
    assert np.abs(gap[inside].min())<.0005
    p=points[inside&(gap<h)]
    assert len(p)>2
    m=np.c_[-.062*p[:,:2]/r**2,np.ones(len(p))]
    m/=np.linalg.norm(m,axis=1,keepdims=True)
    return [(p,m)]


def contact_demand(cam,tool,P,M,plate_m,thin=13):
    W=cam['W'];n=cam['axes'][:,2];food=cam['food']
    L=np.linalg.solve(P,M)
    assert np.max(abs(L-L[0]))<1.e-7 and np.allclose(np.linalg.det(L[:,:3,:3]),1)
    Y=apply(L[0],food['vertices_source'])/W
    C=apply(L[0],solid_center(food))/W
    Q=P.copy()
    Q[:,:3,3]/=W
    demand=dynamics(Y,food['faces'],C,Q,n,plate_m,24.)
    sample=apply(L[0],shell(food,thin))/W
    return C,demand,sample


def force_cone(contacts,center,mu,count=12):
    p,n=[np.vstack(z) for z in zip(*contacts,strict=True)]
    assert 0<mu<2 and count>=6 and np.allclose((n*n).sum(1),1.)
    ref=np.eye(3)[np.abs(n).argmin(1)]
    left=np.cross(n,ref)
    left/=np.linalg.norm(left,axis=1,keepdims=True)
    front=np.cross(n,left)
    theta=2*np.pi*np.arange(count)/count
    axis=n[:,None]+mu*(left[:,None]*np.cos(theta)[None,:,None]+front[:,None]*np.sin(theta)[None,:,None])
    twist=np.cross((p-center)[:,None],axis)
    return np.concatenate([axis,twist],axis=2).reshape(-1,6).T


def capacity(G,b):
    """Support function of feasible body wrenches along b, per unit clamp load.
    Dual of max beta subject to G @ f = beta*b, f>=0, sum(f)<=1.
    A capacity of zero means no admissible forces for a nonzero load.
    """
    assert G.shape[0]==6 and b.shape==(6,) and np.linalg.norm(b[:3])>.3
    scale=np.array([1.,1.,1.,20.,20.,20.])
    planes=np.c_[G.T*scale,-np.ones(G.shape[1])]
    unit=np.r_[b*scale,0.]
    cost=np.r_[np.zeros(6),1.]
    sol=linprog(cost,A_ub=planes,b_ub=np.zeros(len(planes)),A_eq=unit[None],
                b_eq=[1.],bounds=[(None,None)]*6+[(0.,None)],method='highs-ds')
    assert sol.success,sol.message
    beta=sol.x[-1]
    pressure=-sol.ineqlin.marginals
    assert np.max(planes@sol.x)<2.e-6 and abs(sol.x@unit-1.)<2.e-6
    assert pressure.min()>=-1.e-6 and pressure.sum()<=1.+1.e-6
    assert np.linalg.norm(G@pressure-beta*b)<1.e-5
    return float(beta)
