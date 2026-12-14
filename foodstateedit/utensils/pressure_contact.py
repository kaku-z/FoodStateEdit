"""A moving jaw presses a constant-volume load against the fixed jaw.
The spoon respects the observed neighbouring food before solving for tilt.
Units: W is plate width, t is the original 12 Hz time coordinate.
"""
import numpy as np
from numba import njit
from scipy.interpolate import PchipInterpolator,BSpline
from scipy.optimize import brentq,LinearConstraint,minimize
from scipy.spatial.transform import Rotation
from .natural_motion import apply
from .rolling_contact import solid_center
from .contact_actions import smooth
from .swept_pinch import axes,approach
from .balanced_pinch import pinch_motion,shell,solve_jaws
from .swept_spoon import lip_path
from .vertical_clearance import vertex_face


def isochoric(axis,center,factor):
    assert abs(axis@axis-1.)<1.e-8 and .7<factor<=1.
    T=np.eye(4)
    A=np.outer(axis,axis)
    T[:3,:3]=factor*A+(np.eye(3)-A)/np.sqrt(factor)
    T[:3,3]=center-T[:3,:3]@center
    assert abs(np.linalg.det(T[:3,:3])-1.)<1.e-10
    return T


@njit(cache=True)
def gap(points,rod,shift):
    d=rod[1]-rod[0]
    den=d@d
    best=np.inf
    for x,y,z in points:
        a=x+shift[0]-rod[0,0]
        b=y+shift[1]-rod[0,1]
        c=z+shift[2]-rod[0,2]
        t=min(1.,max(0.,(a*d[0]+b*d[1]+c*d[2])/den))
        distance=np.sqrt((a-t*d[0])**2+(b-t*d[1])**2+(c-t*d[2])**2)
        best=min(best,distance-(.009+.008*t))
    return best


def contact_law(cam,mesh,P,cloud):
    W=cam['W'];n=cam['axes'][:,2]
    C=solid_center(cam['food'])
    B=C-n*((C-cam['origin'])@n)
    along=P[:3,1]
    a=along-n*(along@n)
    a/=np.linalg.norm(a)
    direction=P[:3,:3].T@a
    rods=axes(mesh,W)
    pivot=rods[1,0]+.68*(rods[1,1]-rods[1,0])
    zero=np.zeros(3)
    Y=apply(np.linalg.inv(P),cloud)/W
    contact=[gap(Y,r,zero) for r in rods]
    assert np.max(np.abs(contact))<.0005
    def turn(v,theta):
        return pivot+(v-pivot)@Rotation.from_rotvec([0.,0.,theta]).as_matrix().T
    # First solve tangency on the fixed shaft. The second scalar variable is
    # the moving shaft angle about the grip. Do not translate both shafts.
    def contact_root(e):
        Z=apply(np.linalg.solve(P,isochoric(a,B,1.-e)),cloud)/W
        fixed=lambda x:gap(Z,rods[0],x*direction)-contact[0]
        if fixed(0.)<=0.:
            return dict(reason='compression_closes_fixed_side',gap=fixed(0.))
        # For a thin lobe the shaft can emerge on the opposite side. The
        # first intersection, not the sign at maximum travel, defines contact.
        for s in range(1,21):
            if fixed(-.002*s)<=0.:
                break
        else:
            return dict(reason='no_fixed_shaft_contact',gap=fixed(-.04))
        d=brentq(fixed,-.002*s,0.)
        moving=lambda h:gap(Z,turn(rods[1],-h),d*direction)-contact[1]
        if moving(0.)<=0.:
            return dict(reason='nonclosing',gap=moving(0.))
        for s in range(1,21):
            if moving(.003*s)<=0.:
                break
        else:
            return dict(reason='no_moving_shaft_contact',gap=moving(.06))
        return dict(angle=brentq(moving,0.,.003*s),shift=d)
    movable=mesh['vertices'][62:]/W
    def pose(angle,e,d):
        M=isochoric(a,B,1.-e)
        M[:3,3]+=a*d*W
        V=np.vstack([mesh['vertices'][:62],W*turn(movable,angle)])
        return dict(mesh,vertices=V),P,M
    return contact_root,pose,contact,a,B,pivot


def squeeze(cam,compression=.08,select=solve_jaws,max_opening=.182):
    close,record=pinch_motion(cam,select,max_opening)
    enter,correction=approach(cam,close)
    mesh,P,F=enter(14.)
    assert np.allclose(F,np.eye(4)) and 0<compression<.2
    cloud=shell(cam['food'],13)
    solve,pose,contact,a,B,pivot=contact_law(cam,mesh,P,cloud)
    assert np.allclose(pivot,record['pivot'])
    strain=np.linspace(0.,compression,33)
    shift=[0.]
    angles=[0.]
    for e in strain[1:]:
        root=solve(e)
        assert 'angle' in root,(e,root)
        shift.append(root['shift'])
        angles.append(root['angle'])
    assert np.all(np.diff(angles)>0) and np.all(np.diff(shift)<0)
    # Parametrize pressure by jaw angle. There is no artificial pause when
    # the moving stick first encounters the visible surface.
    by_angle=PchipInterpolator(angles,np.c_[strain,shift],extrapolate=False)
    opening=np.deg2rad(record['travel_deg'])
    def drive(t):
        return opening*(1.-smooth((t-8.35)/5.65))-angles[-1]*smooth((t-9.)/5.)
    onset=brentq(drive,9.,14.)
    def sample(t):
        if t<=9.:
            return enter(t)
        angle=drive(t)
        e,d=by_angle(max(-angle,0.))
        return pose(angle,e,d)
    return sample,dict(record,approach_sweep=correction,pressure_axis=a.tolist(),plate_pivot=B.tolist(),
                       pressure_begin12=onset,contact_W=contact,pressure_shift_W=shift,
                       compression=strain.tolist(),extra_angle_rad=angles)


def neighbour_points(cam,s):
    t=s['state'];A=cam['axes'];O=cam['origin'];W=cam['W']
    y,x=np.where(s['distance_to_other']<.1)
    ray=np.c_[x+.5,y+.5,np.ones_like(x)]@np.linalg.inv(t['intrinsics']).T
    xyz=(ray*t['original_depth'][y,x,None]-O)@A/W
    c=(solid_center(cam['food'])-O)@A/W
    valid=(xyz[:,2]>.004)&(xyz[:,2]<.22)&(np.linalg.norm(xyz[:,:2]-c[:2],axis=1)<.34)
    points=xyz[valid]
    assert points.shape[0]>100 and np.isfinite(points).all()
    return points


def avoid(cam,tool,points):
    U=cam['axes'];O=cam['origin'];W=cam['W']
    baseline=lip_path(cam,tool)
    def violation(t):
        plate=(apply(baseline(t),tool['vertices'])-O)@U/W
        xy=plate[:,:2]
        keep=np.all((points[:,:2]>xy.min(0))&(points[:,:2]<xy.max(0)),axis=1)
        return vertex_face(points[keep],plate,tool['faces'],1.)[0]
    # Only a normal translation is optimized. The cross-section tests already
    # include the rotated rim and the full thickness of the shell.
    grid=np.linspace(6.5,14.,721)
    lo=np.array([violation(t) for t in grid])
    clearance=[float(lo[0]),float(lo[-1]),float(lo.max()),int(np.isneginf(lo).sum())]
    print('spoon start/end/max signed overlap and disjoint count',clearance,flush=True)
    # vertex_face maximises over an empty set when the projected polygons
    # are disjoint. Those instants need no extra lift. NaN/+inf are errors.
    hit=np.isfinite(lo)
    assert np.all(hit|np.isneginf(lo)) and lo[0]<-.001 and lo[-1]<-.001,clearance
    knots=np.r_[np.full(3,6.5),np.linspace(6.5,14.,16),np.full(3,14.)]
    b=BSpline(knots,np.eye(len(knots)-4)[:,3:-3],3,extrapolate=False)
    fit=grid[2:-2:2]
    A=b(fit)
    D=b(fit,2)
    L=b(fit,3)
    Q=A.T@A+.19*D.T@D+.026*L.T@L
    target=np.maximum(0.,lo[2:-2:2]+.0012)
    def loss(x):
        return .5*x@Q@x,Q@x
    sol=minimize(loss,np.zeros(A.shape[1]),jac=True,method='SLSQP',bounds=[(0.,.02)]*A.shape[1],
                 constraints=LinearConstraint(A,target,.020),options=dict(ftol=1.e-13,maxiter=240))
    assert sol.success,sol.message
    off=b(grid)@sol.x
    assert np.min(off-lo)>.0005 and np.max(off)<.02,(np.min(off-lo),np.max(off))
    def raised(t):
        pose=baseline(t)
        if 6.5<t<14.:
            pose[:3,3]+=U[:,2]*W*(b(t)@sol.x)
        return pose
    def peak(x):
        return float(x.max()) if len(x) else None
    interleaved=hit&(np.arange(len(grid))%2==1)
    gaps=(off-lo)[interleaved]
    return raised,dict(neighbour_count=len(points),t12=grid.tolist(),intersecting=int(hit.sum()),
                       old_intrusion_W=[float(t) if np.isfinite(t) else None for t in lo],rise_W=off.tolist(),
                       new_max_intrusion_W=peak((lo-off)[hit]),old_max_intrusion_W=peak(lo[hit]),
                       min_interleaved_gap_W=float(gaps.min()) if len(gaps) else None,peak_rise_W=float(off.max()))
