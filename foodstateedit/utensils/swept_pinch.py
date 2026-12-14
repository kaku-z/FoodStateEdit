"""Lift both sticks over the object before the lower tip stops at the compression plane."""
import numpy as np
from numba import njit
from scipy.optimize import LinearConstraint,minimize
from scipy.interpolate import BSpline
from .natural_motion import apply
from .balanced_pinch import shell
from .contact_actions import smooth
from .geometry import ChopsticksSpec


def axes(mesh,W):
    V=mesh['vertices']/W
    assert V.shape==(124,3)
    v=V.reshape(2,62,3)
    return np.stack([v[:,37:49].mean(1),v[:,-1]],axis=1)


@njit(cache=True)
def lateral_bound(points,rod,r,rate,side):
    # At fixed x,z each sphere on the taper forbids an interval of y.
    # Its squared half width is A - B*(s-h)^2. Maximize the endpoint
    # analytically over the full rod and both rounded ends.
    x,y,z=rod[0]
    u,v,w=rod[1]-rod[0]
    B=u*u+w*w-rate*rate
    assert B>0
    width=np.sqrt(B*(B+v*v))
    bound=-np.inf
    for i,j,k in points:
        p,q=i-x,k-z
        h=(p*u+q*w+r*rate)/B
        A=B*h*h+r*r-p*p-q*q
        if A<0.:
            continue
        s=min(1.,max(0.,h+side*v*np.sqrt(A)/width))
        d=A-B*(s-h)**2
        if d>=0.:
            bound=max(bound,side*(y+s*v-j)+np.sqrt(d))
    return bound


def approach(cam,base,lead=.50):
    assert cam['kind']=='chopsticks'
    W=cam['W'];s=ChopsticksSpec()
    cloud=shell(cam['food'],13)
    # Move toward the working side of the surface before closing. Near the
    # endpoint an upward, slightly outward direction releases the fixed tip.
    n=cam['axes'][:,2]
    grip=base(9.)[1]
    away=n-.65*grip[:3,1]
    along=np.cross(away,grip[:3,1])
    e=along/np.linalg.norm(along)
    u=away/np.linalg.norm(away)
    U=np.column_stack([e,u,np.cross(e,u)])
    assert np.allclose(U.T@U,np.eye(3))
    def ready(t):
        mesh,P,M=base(t)
        d=grip[:3,3]-P[:3,3]
        R=P.copy()
        f=t/9.
        R[:3,3]+=lead*f*f*(3-2*f)*(d-(n@d)*n)
        return mesh,R,M
    span=np.arange(3.,9.,1/48)
    bounds=[]
    for t in span:
        mesh,P,M=ready(t)
        rods=axes(mesh,W)@P[:3,:3].T@U+P[:3,3]@U/W
        points=apply(M,cloud)@U/W
        r=s.tip_radius+.0020*(1.-smooth((t-7.)/2.))
        rate=s.back_radius-s.tip_radius
        lo=max(lateral_bound(points,rod,r,rate,-1.) for rod in rods)
        bounds.append([max(0.,lo),.065])
    bounds=np.array(bounds)
    assert np.all(bounds[:,1]>bounds[:,0]),(span[np.argmin(np.diff(bounds))],bounds.min(0),bounds.max(0))
    # A cubic spline with zero speed and displacement at either end.
    knots=np.r_[np.full(3,3.),np.arange(3.,9.01,.5),np.full(3,9.)]
    b=BSpline(knots,np.eye(len(knots)-4)[:,2:-2],3,extrapolate=False)
    A=b(span)
    assert np.all(A>=0)
    Q=A.T@A+.085*b(span,2).T@b(span,2)+.025*b(span,3).T@b(span,3)
    def loss(x):
        return .5*x@Q@x,Q@x
    sol=minimize(loss,np.zeros(A.shape[1]),jac=True,method='SLSQP',
                 constraints=LinearConstraint(A[1:],*bounds[1:].T),options=dict(ftol=1.e-12,maxiter=250))
    assert sol.success,sol.message
    offset=A@sol.x
    assert np.all(offset>=bounds[:,0]-1.e-8) and np.all(offset<=bounds[:,1]+1.e-8)
    def sample(t):
        if 0<t<9:
            mesh,P,M=ready(t)
            if t>3:
                P[:3,3]+=U[:,1]*W*float(b(t)@sol.x)
            return mesh,P,M
        return base(t)
    return sample,dict(lead=lead,knots=knots.tolist(),weights=sol.x.tolist(),time=span.tolist(),
                       bounds_W=bounds.tolist(),adjustment_W=offset.tolist())
