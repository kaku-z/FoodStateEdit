"""Minimum integrated squared jerk through a clearance event in 3D.
Coordinates and derivatives are expressed in plate widths, normalized time.
"""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from .camera_carry import reach_points,minimum_margin
from .natural_motion import apply,project
from .projected_pickup import pose,unit
from .rolling_contact import solid_center
from .contact_actions import smooth
from ..video.contour_render import raster_depth_normal


def lift_basis(t,u=1/3):
    # Unique piecewise quintic K, C4 at u, clamped value, velocity and
    # acceleration at 0 and 1. K(u)=1. K alone changes the waypoint.
    d=1-u
    A=np.array([[1,1,1,d**5],[3,4,5,5*d**4],[6,12,20,20*d**3],[u**3,u**4,u**5,0.]])
    v=np.linalg.solve(A,[0.,0.,0.,1.])
    return np.stack([t**3,t**4,t**5,np.maximum(t-u,0.)**5],axis=-1)@v


def geometry(cam,src):
    tool=dict(vertices=src['tool_vertices'][30],faces=src['tool_faces'])
    return acquired(cam,tool,src['poses_camera'][30],src['material_poses_camera'][30])


def acquired(cam,tool,P0,M0):
    W=cam['W']
    food=cam['food']
    X0=apply(M0,solid_center(food))/W
    U=P0[:3,:3]
    A=U.T@(X0-P0[:3,3]/W)
    B=apply(np.linalg.solve(P0,M0),food['vertices_source'])/W-A
    H=reach_points(cam['kind'],tool,W)/W-A
    shaft=np.array([-.45,0.,.03])-A
    return P0,M0,X0,A,B,H,shaft,tool


def endpoint(cam,src,data,distance):
    P0,M0,X0,A,B,H,finger,tool=data
    K=cam['K'];n=cam['axes'][:,2];W=cam['W']
    final=src['poses_camera'][-1]
    R=final[:3,:3]
    old=final[:3,3]/W+R@A
    uv=project(old,K)
    r=np.sqrt(cam['target'].sum()/np.pi)
    g0=P0[:3,:3]@finger
    hand=unit(g0-n*(g0@n))
    # Preserve orientation and seek a higher finish with positive hand withdrawal.
    # Screen-space limits apply to the whole working end, not only its centre.
    x,y,z=np.meshgrid(np.linspace(0,2.4,13),np.linspace(-.8,.8,9),np.linspace(.26,.34,9))
    screens=uv+np.c_[x.ravel(),y.ravel()]*r
    rays=np.c_[screens,np.ones(screens.shape[0])]@np.linalg.inv(K).T
    X=rays*((X0@n+z.ravel())/(rays@n))[:,None]
    G=X-X0+R@finger-g0
    mesh=tool['vertices']/W-A
    hull=B[ConvexHull(B).vertices]
    work=np.vstack([hull,H])@R.T
    margin=minimum_margin(project(work+X[:,None],K),640,480)
    best_back=(mesh@R.T)[:,2].min()+X[:,2]
    projection=project(X+R@finger,K)
    reach=np.linalg.norm(G,axis=1)
    ok=(margin>=18)&(best_back>.05)&(reach<.53)&(G@hand>.04)&(G@n>.02)
    ok&=(projection[:,0]>640)&(screens[:,0]>project(X0,K)[0])
    ids=np.flatnonzero(ok)
    assert len(ids)>0,(cam['kind'],'no full head inside frame')
    center=X[ids]
    pixel=project(center[:,None]+hull@R.T,K)
    u,v=np.floor(pixel).astype(int).transpose(2,0,1)
    behind=(distance[v,u]<1.).mean(1)
    target=cam['target']
    proximity=cv2.distanceTransform((~target).astype('uint8'),2,5)
    separation=proximity[v,u].min(1)
    drift=(screens[ids]-uv)/r
    err=(4*behind+2*np.maximum(0.,1.-separation/(.55*r))
         +.22*((z.ravel()[ids]-.31)/.05)**2+.058*(drift**2).sum(1)
         +.17*np.maximum(0,1.-margin[ids]/32.)**2+.45*np.maximum(0,1.-G[ids]@hand/.15)**2)
    for idx in ids[np.argsort(err)]:
        V=B@R.T+X[idx]
        Y=mesh@R.T+X[idx]
        f=raster_depth_normal(V,cam['food']['faces'],K,640,480)[0]
        g=raster_depth_normal(Y,tool['faces'],K,640,480)[0]
        if not np.any(np.isfinite(np.minimum(f,g))&target):
            return X[idx],dict(prior_height=float((old-X0)@n),height=float(z.ravel()[idx]),
                withdrawal=float(G[idx]@hand),margin_px=float(margin[idx]),goal=screens[idx].tolist(),
                forearm_displacement=float(reach[idx]),choices=len(ids))
    raise AssertionError('all candidate placements cover the original source')


def lift(cam,src,distance):
    assert src['poses_camera'].shape==(65,4,4)
    data=geometry(cam,src)
    X1,record=endpoint(cam,src,data,distance)
    return spline(cam,data,X1,src['poses_camera'][-1,:3,:3],record)


def spline(cam,data,X1,R1,record):
    for path,details in arcs(cam,data,X1,R1,record):
        return path,details
    raise AssertionError(('no monotonic jerk spline clears the plate and camera frustum',record))


def arcs(cam,data,X1,R1,record):
    P0,M0,X0,A,B,H,finger,tool=data
    W=cam['W'];K=cam['K'];n=cam['axes'][:,2]
    initial=P0[:3,:3]
    spin=Rotation.from_matrix(R1@initial.T).as_rotvec()
    up=((X1-X0)@n)*n
    slide=X1-X0-up
    r=np.sqrt(cam['target'].sum()/np.pi)
    link=np.linalg.solve(P0,M0)
    probes=np.vstack([H,B[ConvexHull(B).vertices]])
    uv0=project(X0,K)
    travel=project(X1,K)-uv0
    along=unit(travel)
    t=np.linspace(0,1,61)
    base=smooth(t)
    kernel=lift_basis(t)
    assert abs(kernel[20]-1)<1.e-10 and abs(kernel[-1])<1.e-9
    opts=[]
    def jerk(x):
        return np.mean(np.sum((np.diff(x,3,axis=0)*60**3)**2,axis=1))
    for clearance in np.arange(.075,.125,.005):
        a=clearance/(up@n)-base[20]
        rise=base+a*kernel
        if np.min(np.diff(rise))<-1.e-9:
            continue
        # Lift should lead the lateral withdrawal. Their clocks coincide at both ends.
        for b in np.arange(-.08,.101,.015):
            if b>a-.015:
                continue
            withdraw=base+b*kernel
            if np.min(np.diff(withdraw))<-1.e-9:
                continue
            X=X0+np.outer(rise,up)+np.outer(withdraw,slide)
            screen=project(X,K)
            if min(np.diff(screen,axis=0)@along)<-.02:
                continue
            displacement=np.linalg.norm(screen[20]-uv0)/r
            for c in np.arange(-.08,.001,.02):
                angle=base+c*kernel
                if np.min(np.diff(angle))<-1.e-9:
                    continue
                R=Rotation.from_rotvec(angle[:,None]*spin).as_matrix()@initial
                wrist=X+R@finger
                energy=jerk(wrist)+.5*jerk(X)+.06*jerk(angle[:,None]*spin)
                cost=energy/400.+(displacement-1.)**2+.5*((c+.04)/.08)**2
                opts.append((cost,a,b,c,energy,displacement,X,R))
    for cost,a,b,c,energy,displacement,X,R in sorted(opts,key=lambda z:z[0]):
        raised=probes@R.transpose(0,2,1)+X[:,None]
        if np.any(minimum_margin(project(raised,K),640,480)<17.) or ((raised-cam['origin']/W)@n).min()<-1.e-7:
            continue
        record=dict(record,waypoint_time=10/24,waypoint_height=float((X[20]-X0)@n),
            progress_radii=float(displacement),offsets=[float(v) for v in (a,b,c)],jerk=float(energy),
            source_frame=30,last_moving_frame=60,rotation_deg=float(np.linalg.norm(spin)*180/np.pi))
        def sample(q,a=a,b=b,c=c):
            assert 14.5<=q<=32.
            u=np.clip((2*q-30.)/30.,0.,1.)
            phase=smooth(u)
            h=lift_basis(u)
            center=X0+(phase+a*h)*up+(phase+b*h)*slide
            R=Rotation.from_rotvec(spin*(phase+c*h)).as_matrix()@initial
            P=pose(R,W*(center-R@A))
            return tool,P,P@link
        assert np.allclose(sample(15.)[1],P0) and np.allclose(sample(15.)[2],M0)
        yield sample,record
