"""Two tapered chopsticks and downward columns through neighbouring food points."""
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation
from .swept_pinch import axes,lateral_bound
from scipy.interpolate import BSpline
from scipy.optimize import minimize, LinearConstraint
from .pressure_contact import neighbour_points

@njit(cache=True)
def column_gap(P,a,b):
    u,v,w=b-a
    A=u*u+v*v
    B=A+w*w
    rate=.008
    assert A>rate**2
    margin=np.inf
    # The tip centre follows a straight line along the taper parameter s.
    # For centre-to-column distance d(s), minimize d(s)-r(s). The nearest
    # point is either in the vertical interior (2-D) or at the top (3-D).
    for i,j,k in P:
        x,y,z=i-a[0],j-a[1],k-a[2]
        for upper in (False,True):
            norm=B if upper else A
            t=(u*x+v*y+(w*z if upper else 0.))/norm
            d=(x-t*u)**2+(y-t*v)**2+((z-t*w)**2 if upper else 0.)
            s=min(1.,max(0.,t+rate*np.sqrt(d/(norm*(norm-rate**2)))))
            distance=np.sqrt((x-s*u)**2+(y-s*v)**2+max(0.,s*w-z)**2)
            margin=min(margin,distance-(.009+rate*s))
    return margin


def plan_obstacles(cam,s):
    Q=neighbour_points(cam,s)
    U=cam['axes'];O=cam['origin'];W=cam['W']
    assert np.allclose(U.T@U,np.eye(3))
    def measure(P,rods):
        ends=(rods@P[:3,:3].T+(P[:3,3]-O)/W)@U
        return np.array([column_gap(Q,a,b) for a,b in ends])
    return measure


def closing_clearance(test,P,pair,open_gap,compression_angle):
    rods=np.stack([rod for mesh,rod in pair])
    a,b=rods[1]
    pivot=a+.68*(b-a)
    travel=np.linalg.norm(a-pivot)
    opening=np.arcsin(open_gap/travel)
    # The bound is conservative between angles as well: the farthest
    # moving centre can travel no more than travel*dtheta/2 per half step.
    n=int(np.ceil((opening+compression_angle)*travel/.001))
    angles=np.linspace(-compression_angle,opening,n+1)
    R=Rotation.from_rotvec(angles[:,None]*np.array([0.,0.,1.])).as_matrix()
    shaft=(rods[1]-pivot)@R.transpose(0,2,1)+pivot
    margins=np.array([test(P,np.array([r]))[0] for r in shaft])
    fixed=test(P,rods[:1])[0]
    return min(fixed,margins.min()-.5*travel*(angles[1]-angles[0]))


def approach(cam,s,path,*,lead=False):
    # Carry the open tips over adjacent pieces, without changing lateral grip
    # position, closing angle or the contact phase. y is up in lateral_bound.
    u=cam['axes'][:,[0,2,1]]
    points=neighbour_points(cam,s)[:,[0,2,1]]
    W=cam['W']
    def advance(t):
        if lead and t<9.:
            # Deliver XY and opening before vertical touchdown. The map
            # has slope 1 at entry and zero speed and acceleration at rest.
            q=t/9.
            return 9.*(1.-(1.-q)**3*(1.+2.*q))
        return t
    span=np.arange(0.,9.+1./96,1./48)
    bounds=[]
    for t in span:
        m,P,M=path(advance(t))
        rods=(axes(m,W)@P[:3,:3].T+(P[:3,3]-cam['origin'])/W)@u
        # Keep .002 W away on entry. Match the .001 W collision constraint
        # of closing_clearance continuously at the beginning of closure.
        s0=np.clip((advance(t)-7.)/2.,0.,1.)
        radius=.011-.001*s0**3*(10-15*s0+6*s0*s0)
        bounds.append(max(0.,max(lateral_bound(points,r,radius,.008,-1.) for r in rods)))
    heights=np.array(bounds)
    event=[float(x) for x in [heights[0],heights[-1],heights.max(),span[heights.argmax()]]]
    print('jaw neighbour lift start/end/peak/time12',event,flush=True)
    assert heights[0]==heights[-1]==0. and heights.max()<.13,event
    knots=np.r_[np.full(3,0.),np.arange(0.,9.01,.5),np.full(3,9.)]
    b=BSpline(knots,np.eye(len(knots)-4)[:,3:-3],3,extrapolate=False)
    H=b(span)
    J=H.T@H+.12*b(span,2).T@b(span,2)+.12*b(span,3).T@b(span,3)
    lo=LinearConstraint(H[1:-1],heights[1:-1],.13)
    solution=minimize(lambda x:(.5*x@J@x,J@x),np.zeros(J.shape[0]),jac=True,method='SLSQP',
                      constraints=lo,options=dict(ftol=1.e-11,maxiter=350))
    assert solution.success,solution.message
    z=H@solution.x
    assert (z-heights).min()>-1.e-7 and abs(z[[0,-1]]).max()<1.e-10
    def above(t):
        m,P,M=path(advance(t))
        if t<9.:
            P=P.copy()
            P[:3,3]+=W*u[:,1]*float(b(t)@solution.x)
        return m,P,M
    return above,dict(time12=span.tolist(),lateral_clock=[advance(t) for t in span],minimum=heights.tolist(),actual=z.tolist(),
                      peak_W=float(z.max()),peak_at=float(span[z.argmax()]))


def check_path(cam,s,path,*,stop=32):
    W=cam['W']
    test=plan_obstacles(cam,s)
    assert stop in (15,32)
    times=np.linspace(0.,stop,32*stop+1)
    values=[]
    for t in times:
        m,P,F=path(t)
        rods=axes(m,W)
        values.append(test(P,rods))
    a=np.array(values)
    return dict(times=times.tolist(),gaps=a.tolist(),minimum=a.min(0).tolist(),
                time_min=times[a.argmin(0)].tolist(),collisions=int((a<0.).any(1).sum()))
