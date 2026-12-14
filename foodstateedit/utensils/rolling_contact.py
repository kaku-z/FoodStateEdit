"""Conserve the original rigid load while the rim tips it off the plate."""
import numpy as np
from scipy.optimize import minimize
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from .support_hull import boundary,envelope
from .natural_motion import apply


def solid_center(food):
    v=food['vertices_source']
    p=v.mean(0)
    tr=(v-p)[food['faces']]
    mass=np.einsum('ij,ij->i',np.cross(tr[:,0],tr[:,1]),tr[:,2])/6
    assert abs(mass.sum())>1.e-12
    return p+(mass@tr.sum(1))/(4*mass.sum())


def tilt(axes,a):
    # An in-plane vector b has elevation a.b after the minimum rotation.
    axis=np.cross(a@axes[:,:2].T,axes[:,2])
    norm=np.linalg.norm(axis,axis=-1)
    assert np.max(norm)<.86
    scale=np.arcsin(norm)/np.maximum(norm,1.e-12)
    return Rotation.from_rotvec(axis*scale[...,None]).as_matrix()


def fit_tilt(X,obstacles,a,active,*,center=0.,speed=.72,bending=1.1,moment=0.):
    """Regularized minimum height of the centre of mass, in units of foot radius."""
    assert X.shape==(*obstacles.shape,2) and len(active)==len(X)
    assert active.any() and not active[0] and active[-1]
    def energy(z):
        b=np.zeros_like(a)
        b[active]=z.reshape(-1,2)
        res=obstacles-np.einsum('tc,tnc->tn',b,X)
        peak=res.max(1,keepdims=True)
        p=np.exp((res-peak)/.005)
        norm=p.sum(1,keepdims=True)
        h=peak+.005*np.log(norm)
        # 48 Hz. The angular regularizer suppresses changes of supporting vertex.
        d=np.diff(b,axis=0)
        q=np.diff(d,axis=0)
        J=h.sum()+.035*(b*b).sum()+speed*(d*d).sum()+bending*(q*q).sum()+(b*center).sum()
        centroid=np.einsum('tn,tnc->tc',p/norm,X)
        grad=-centroid+.07*b+center
        if moment:
            # Pressure is the derivative of the soft support envelope. Its
            # planar first moment should coincide with the vertical COM ray.
            e=centroid-center
            D=X-centroid[:,None,:]
            J+=.5*moment*(e*e).sum()
            grad-=moment/.005*np.einsum('tn,tnc->tc',
                (p/norm)*np.einsum('tnc,tc->tn',D,e),D)
        grad[1:]+=2*speed*d
        grad[:-1]-=2*speed*d
        grad[:-2]+=2*bending*q
        grad[1:-1]-=4*bending*q
        grad[2:]+=2*bending*q
        return J,grad[active].ravel()
    sol=minimize(energy,a[active].ravel(),jac=True,method='L-BFGS-B',
                 options=dict(ftol=1.e-12,gtol=1.e-8,maxiter=800))
    assert sol.success and np.isfinite(sol.fun),sol.message
    angle=np.zeros_like(a)
    angle[active]=sol.x.reshape(-1,2)
    return angle


def seating(cam,tool_pose):
    assert cam['kind']=='spoon'
    food=cam['food']
    axes=cam['axes'];W=cam['W'];n=axes[:,2]
    C=solid_center(food)
    base=food['underside_source']
    depth=(C-cam['origin'])@n
    B=C-depth*n
    res=base-B
    assert abs(res@n).max()<1.e-6*W and 0<depth<.2*W
    r=np.linalg.norm(np.ptp(res@axes[:,:2],axis=0))*.35
    outline=boundary(food)
    t=np.arange(6.75,14.01,.125)
    poses=[tool_pose(u)[1] for u in t]
    a=np.zeros((len(t),2))
    approach=poses[0][:3,3]-B
    toe=res[np.argmax((res@axes[:,:2])@(approach@axes[:,:2]))]
    def pivot(R):
        # The leading edge stays in place horizontally during the initial roll.
        # Its projection would otherwise retract as the fruit tilts, repeatedly
        # switching the same contact on and off at a nearly tangent rim.
        return B+axes[:,:2]@(axes[:,:2].T@(toe-R@toe))
    updates=[]
    for k in range(5):
        rotations=tilt(axes,a)
        # Update the horizontal footprint of the support after rotating the object.
        rows=[envelope(cam,B,pivot(R),outline,R,p,cam['mesh']) for p,R in zip(poses,rotations,strict=True)]
        width=max(map(len,rows))
        X=np.zeros((len(t),width,2))
        h=np.full((len(t),width),-np.inf)
        for j,(R,values) in enumerate(zip(rotations,rows,strict=True)):
            A=axes[:,:2].T@R.T@axes[:,:2]
            X[j,:len(values)]=values[:,:2]@np.linalg.inv(A)*W/r
            h[j,:len(values)]=values[:,2]
        active=h.max(1)>0
        b=fit_tilt(X,h*W/r,a,active)
        updates.append(float(np.max(np.abs(b-a))))
        a=.35*a+.65*b
    assert updates[0]>0 and np.linalg.norm(a[-1])>0
    slopes=PchipInterpolator(t,a,axis=0,extrapolate=False)

    def place(u,P):
        assert 6.75<=u<=14.
        free=envelope(cam,B,B,outline,np.eye(3),P,cam['mesh'])
        if not np.any(free[:,2]>0):
            assert u<t[active.argmax()]+.125,'spoon lost the food during approach'
            return np.eye(4)  # Plate-only phase, before the first unilateral contact.
        ref=slopes(u)
        a=ref.copy()
        # Local equilibrium inside the temporal trajectory. The log-sum-exp
        # gradient is the centre of pressure of the discrete support samples.
        for _ in range(5):
            R=tilt(axes,a)
            rows=envelope(cam,B,pivot(R),outline,R,P,cam['mesh'])
            X=rows[:,:2]@np.linalg.inv(axes[:,:2].T@R.T@axes[:,:2])*W/r
            Z=rows[:,2]*W/r
            centroid=((R@n)@axes[:,:2])*depth/r
            def loss(b):
                d=Z-X@b
                m=d.max()
                p=np.exp((d-m)/.0018)
                J=m+.0018*np.log(p.sum())+.08*((b-ref)**2).sum()+centroid@b
                return J,centroid-X.T@(p/p.sum())+.16*(b-ref)
            opt=minimize(loss,a,jac=True,method='BFGS',options=dict(gtol=1.e-6))
            assert opt.success,(u,opt.message,opt.jac)
            a=.16*a+.84*opt.x
        R=tilt(axes,a)
        rows=envelope(cam,B,pivot(R),outline,R,P,cam['mesh'])
        normal=(R@n)@axes
        assert normal[2]>.5
        dz=np.max(rows@normal)/normal[2]
        M=np.eye(4)
        M[:3,:3]=R
        M[:3,3]=pivot(R)+dz*W*n-R@B
        assert abs(np.linalg.det(R)-1)<1.e-8
        return M
    joint=np.linalg.solve(poses[-1],place(14,poses[-1]))
    def sample(u):
        m,P,F=tool_pose(u)
        if u<6.75:
            assert np.allclose(F,np.eye(4))
            return m,P,F
        if u<14:
            return m,P,place(u,P)
        return m,P,P@joint
    return sample,dict(radius_W=float(r/W),center=C.tolist(),angles_deg=np.rad2deg(
        np.arcsin(np.linalg.norm(a,axis=1))).tolist(),slope_xy=a.tolist(),support_times=t.tolist(),
        fixed_iterations_change=updates,link=joint.tolist())


def support_record(cam,u,state,obstacle=envelope):
    mesh,P,M=state
    W=cam['W'];U=cam['axes'];n=U[:,2]
    o=cam['origin']
    base=apply(M,cam['food']['underside_source'])
    z=(base-o)@n/W
    origin=solid_center(cam['food'])
    B=origin-((origin-o)@n)*n
    B0=B
    B=apply(M,B0)
    B=B-n*((B-o)@n)
    rows=obstacle(cam,B0,B,boundary(cam['food']),M[:3,:3],P,mesh)
    height=(apply(M,B0)-B)@n/W
    normal=M[:3,:3]@n@U
    h=rows[:,2]
    # A signed horizontal margin from the centre to the hull of near-contacts.
    # Negative means an approximate gravity-only equilibrium cannot be supported.
    gap=height-rows@normal/normal[2]
    assert gap.min()<.001 and z.min()>-1.e-6,(u,gap.min(),z.min())
    touching=gap<.002
    C=apply(M,solid_center(cam['food']))
    xy=rows[touching,:2]-(C-B)@U[:,:2]/W
    angle=np.arange(256)*(2*np.pi/256)
    margin=(xy@np.array([np.sin(angle),np.cos(angle)])).max(0).min()
    direction=n@M[:3,:3]@n
    return dict(frame12=float(u),min_clearance=float(gap.min()),contact_points=int(touching.sum()),bowl_overlap=int((h>0).sum()),
        plate_sites=int((touching&(h==0)).sum()),spoon_sites=int((touching&(h>0)).sum()),
        gravity_margin_W=float(margin),base_min_W=float(z.min()),base_max_W=float(z.max()),
        com_W=float((C-o)@n/W),angle=float(np.rad2deg(np.arccos(np.clip(direction,-1,1)))))
