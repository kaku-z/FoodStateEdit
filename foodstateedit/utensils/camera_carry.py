"""Joint wrist and camera-space search for the withdrawal after binding."""
import numpy as np
import cv2
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from scipy.optimize import brentq
from .natural_motion import apply, project
from .contact_actions import smooth
from .geometry import SpoonSpec,ForkSpec
from .projected_pickup import unit


def reach_points(kind,m,W):
    if kind=='fork':
        f=ForkSpec()
        length=f.tine_length+f.head_length
    elif kind=='spoon':
        length=SpoonSpec().bowl_a+SpoonSpec().shell
    else:
        assert kind=='chopsticks'
        length=.13
    tool=m['vertices']
    inside=tool[:,0]>=-length*W-1.e-6
    # Retain the cross-section where the shaft leaves the working end.
    edges=m['faces'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    a,b=edges[inside[edges[:,0]]&~inside[edges[:,1]]].T
    t=(-length*W-tool[a,0])/(tool[b,0]-tool[a,0])
    assert len(t)>0 and np.min(t)>-.001 and np.max(t)<1.001
    head=np.vstack([tool[inside],tool[a]+t[:,None]*(tool[b]-tool[a])])
    return head[ConvexHull(head).vertices]


def minimum_margin(x,w,h):
    return np.minimum(x,np.array([w,h])-x).min(axis=(-2,-1))


def endpoint(kind,tr,mesh,V,mesh_food_faces,target,K,n,W,dist):
    # The hand is a virtual point on the shaft, not the carried object's centre.
    b=15
    h,w=dist.shape
    assert target.shape==(h,w) and np.linalg.norm(n)>.999999
    U=tr['poses_camera'][b]
    F=tr['material_poses_camera'][b]
    link=np.linalg.solve(U,F)
    q=apply(link,V)
    centre=q.mean(0)
    c0=apply(U,centre)
    u0=project(c0,K)
    shaft=np.array([-.45,0,.03])*W
    g0=apply(U,shaft)
    grip=unit(g0-c0)
    planar=unit(grip-n*(grip@n))
    anchor=np.array([[-.28,0,.01],[-.62,0,.04]])*W
    work=reach_points(kind,mesh,W)
    food=q[ConvexHull(q).vertices]
    assert np.allclose(apply(U,q),apply(F,V))
    h0=minimum_margin(project(apply(tr['poses_camera'][-1],work),K),w,h)
    r=np.sqrt(target.sum()/np.pi)
    yy,xx=np.nonzero(target)
    source=np.array([xx.mean()+.5,yy.mean()+.5])
    srcdist=cv2.distanceTransform((~target).astype('uint8'),cv2.DIST_L2,5)
    # A fixed low-discrepancy quadrature over endpoint, height and wrist rotation.
    u=qmc.Sobol(6,seed=37).random_base2(15)
    az=(u[:,0]*2-1)*np.pi
    travel=(.155+.27*u[:,1])*h
    goal=u0+travel[:,None]*np.c_[np.cos(az),np.sin(az)]
    z=.18+.09*u[:,2]
    yaw=(u[:,3]*2-1)*25.
    pitch={'spoon':-8.,'fork':-15.,'chopsticks':-9.}[kind]+(u[:,4]*2-1)*(5. if kind=='spoon' else 9.)
    roll=(u[:,5]*2-1)*({'spoon':6.,'fork':25.,'chopsticks':21.}[kind])
    turn=np.c_[roll,pitch]
    R=Rotation.from_rotvec(np.deg2rad(yaw[:,None])*n).as_matrix()@U[:3,:3]
    R=R@Rotation.from_euler('YX',turn[:,::-1],degrees=True).as_matrix()
    rays=np.c_[goal,np.ones(len(u))]@np.linalg.inv(K).T
    c=rays*((c0@n+z*W)/(rays@n))[:,None]
    g=c+R@(shaft-centre)
    forward=(g-g0)@grip/W
    horizontal=(g-g0)@planar/W
    delta=(c-c0)/W
    grip_move=(g-g0)/W
    work_move=(c-c0)@planar/W
    # Never send a rear shaft across the focal plane.
    rear=mesh['vertices'][np.argmin(mesh['vertices'][:,0])]
    back=c+R@(rear-centre)
    allowed=(back[:,2]>.045*W)&(forward>.045)&(horizontal>-.10)&(grip_move@n>.025)
    allowed&=(np.linalg.norm(delta,axis=1)<.48)&(np.linalg.norm(grip_move,axis=1)<.51)
    allowed&=(goal[:,0]>1.1*r)&(goal[:,0]<w-1.5*r)&(goal[:,1]>1.15*r)&(goal[:,1]<h-1.15*r)
    ids=np.flatnonzero(allowed)
    assert len(ids)>0
    def on_screen(indices,points):
        return project((points-centre)@R[indices].transpose(0,2,1)+c[indices,None],K)
    a,b1=on_screen(ids,anchor).transpose(1,0,2)
    assert np.min(b1[:,0]-a[:,0])>0
    exit_y=a[:,1]+(w-a[:,0])*(b1[:,1]-a[:,1])/(b1[:,0]-a[:,0])
    ids=ids[(exit_y>.045*h)&(exit_y<.955*h)&(b1[:,0]>w)]
    head=on_screen(ids,work)
    load=on_screen(ids,food)
    margin=np.minimum(minimum_margin(head,w,h),minimum_margin(load,w,h))
    ok=margin>=.062*h
    ids=ids[ok]
    assert len(ids)>0,(kind,'head and load outside frame')
    head,load,margin=head[ok],load[ok],margin[ok]
    # Require actual clearance from the old footprint. Include all handle edges,
    # not just the location of the food centre.
    shaft_pts=mesh['vertices'][mesh['vertices'][:,0]<-.1*W]
    hull=shaft_pts[ConvexHull(shaft_pts).vertices]
    right=on_screen(ids,hull)
    edge=project(c[ids],K)
    axis=project(g[ids],K)-edge
    along=((source-edge)*axis).sum(1)/np.sum(axis*axis,axis=1)
    contact=edge+np.clip(along,0,1)[:,None]*axis
    clear=np.linalg.norm(contact-source,axis=1)/r
    def smallest(uv):
        x,y=np.floor(uv).astype(int).transpose(2,0,1)
        return srcdist[y,x].min(axis=1)
    x,y=load.astype(int).transpose(2,0,1)
    behind=(dist[y,x]<1.5).mean(1)
    ok=(clear>1.65)&(smallest(load)>3.)&(smallest(head)>3.)
    ok&=right[...,0].max(1)>w
    # A progression in depth and image space is rewarded only when there is
    # room for the whole active end and the actual food is readable.
    j=ids[ok]
    assert len(j)>0,(kind,'no endpoints clear of source',len(ids))
    protected=dist[goal[j,1].astype(int),goal[j,0].astype(int)]
    normal=(project(c[j],K)-u0)/travel[j,None]
    target_side=unit(np.r_[planar[0],planar[1]])
    # Normalized visual cost; no asset-specific constants.
    error=(2.1*behind[ok]+.97*np.maximum(1-protected/(1.2*r),0)
           +.62*np.maximum(0,1-margin[ok]/(.19*h))
           +.68*np.maximum(0,(.09-horizontal[j])/.19)
           +.13*np.maximum(0,-work_move[j]/.12)
           +.23*np.square((travel[j]/h-.305)/.15)
           +.10*np.square((z[j]-.225)/.045)
           +.09*np.square(yaw[j]/23.)+.07*np.square((np.abs(roll[j])-12.)/12.)
           +.10*(1.-normal@target_side))
    order=np.argsort(error)
    # Evaluate the visibility of the intermediate route and exactly rasterize
    # the assembly at the finish before choosing a trajectory.
    from ..video.contour_render import raster_depth_normal
    best=None
    candidates=0
    for at in order[:128]:
        i=j[at]
        if best is not None and error[at]>=best[0]:
            break
        X=c[i]
        T=X-R[i]@centre
        cloud=np.vstack([q,mesh['vertices']])@R[i].T+T
        assert cloud[:,2].min()>0
        fz,_=raster_depth_normal(cloud[:len(q)],mesh_food_faces,K,w,h)
        tz,_=raster_depth_normal(cloud[len(q):],mesh['faces'],K,w,h)
        occ=np.isfinite(np.minimum(fz,tz))
        if np.any(occ&target):
            continue
        visible=np.sum(np.isfinite(fz)&(fz<tz))/np.isfinite(fz).sum()
        if visible<.54:
            continue
        t=np.arange(2,11)/10.
        # Perspective-correct line, with a slight bow towards the clear plate.
        along=u0+(goal[i]-u0)*t[:,None]
        x,y=along.astype(int).T
        cover=np.maximum(0,1-dist[y,x]/(.93*r))
        score=error[at]+.38*cover.mean()+.54*(1-visible)
        candidates+=1
        if best is None or score<best[0]:
            best=(score,i,float(visible),float(margin[ok][at]))
    assert best is not None,kind
    cost,i,see,gutter=best
    return R[i],c[i],dict(cost=float(cost),feasible=len(j),tested=candidates,
              margin_before_px=float(h0),margin_px=gutter,load_visibility=see,
              endpoint=goal[i].tolist(),height_W=float(z[i]),wrist_along_grip_W=float(forward[i]),
              wrist_planar_W=float(horizontal[i]),food_planar_W=float(work_move[i]),
              pitch_change=float(pitch[i]),roll=float(roll[i]),yaw=float(yaw[i]))


def plan_camera(kind,tr,mesh,food,target,state,W,dist):
    """Quintic depth and screen curves share a clock; orientation is an SO(3) geodesic."""
    K=state['intrinsics']
    o,n=state['T_plate'][:3,3],state['T_plate'][:3,2]
    V=food['vertices_source']
    R1,X1,report=endpoint(kind,tr,mesh,V,food['faces'],target,K,n,W,dist)
    P=tr['poses_camera'].copy()
    M=tr['material_poses_camera'].copy()
    assert len(P)==len(M)==33 and tr['load_attached'].argmax()==15
    link=np.linalg.solve(P[15],M[15])
    A=apply(link,V.mean(0))
    X0=apply(M[15],V.mean(0))
    R0=P[15,:3,:3]
    omega=Rotation.from_matrix(R0.T@R1).as_rotvec()
    p=project(X0,K);d=project(X1,K)-p
    r=np.sqrt(target.sum()/np.pi)
    reach=np.linalg.norm(d)
    tangent=np.array([-d[1],d[0]])/reach
    step=np.arange(17)/16
    h,w=target.shape
    working=reach_points(kind,mesh,W)
    finger=np.array([-.45,0,.03])*W
    opts=[]
    for amplitude in np.linspace(-.175,.175,15):
        def points(u):
            s=smooth(u)
            offset=amplitude*reach*(4*s*(1-s))**2
            return p+s[...,None]*d+offset[...,None]*tangent
        # The first one-radius displacement is measured in the camera plane.
        u_ref=brentq(lambda v: np.linalg.norm(points(v)-p)-r,0.,1.)
        t_ref=.34*12/16
        coeff=(u_ref-t_ref)/(t_ref*(1-u_ref))
        v=step*(1+coeff)/(1+coeff*step)
        assert coeff>-.6 and np.min(np.diff(v))>0
        uv=points(v)
        rays=np.c_[uv,np.ones(17)]@np.linalg.inv(K).T
        x,y=uv.astype(int).T
        crowd=np.maximum(0.,1.-dist[y,x]/(1.15*r))
        for height_rate in (.77,.84,.92,1.):
            level=X0@n+smooth(v/height_rate)*((X1-X0)@n)
            center=rays*(level/(rays@n))[:,None]
            assert np.allclose(center[[0,-1]],[X0,X1])
            for timing in (-.09,0,.12):
                s=smooth(v+timing*4*v*(1-v))
                R=R0@Rotation.from_rotvec(s[:,None]*omega).as_matrix()
                T=center-R@A
                grip=T+R@finger
                head=project(working@R.transpose(0,2,1)+T[:,None],K)
                obj=apply(link,V)@R.transpose(0,2,1)+T[:,None]
                screen=project(obj,K)
                margin=np.minimum(minimum_margin(head,w,h),minimum_margin(screen,w,h))
                if margin.min()<.048*h or np.min((obj-o)@n)<-1.e-7:
                    continue
                wrist_step=np.diff(grip,axis=0)/W
                length=np.linalg.norm(wrist_step,axis=1).sum()
                curve=length-np.linalg.norm(wrist_step.sum(0))
                wrist_cost=np.sum(np.square(np.diff(grip/W,n=3,axis=0)))*16**5
                payload_cost=np.sum(np.square(np.diff(center/W,n=3,axis=0)))*16**5
                xy=screen[3:].astype(int)
                crossing=(dist[xy[...,1],xy[...,0]]<1.).mean()
                score=(.15*crowd[4:].mean()+1.6*crossing+.6*curve+.08*abs(amplitude)
                       +.00048*wrist_cost+.00029*payload_cost+.035*(height_rate-.84)**2/.16**2)
                opts.append((float(score),T,R,dict(lateral_ratio=float(amplitude),clock=float(coeff),
                       lift_rate=height_rate,rotation_timing=timing,mean_overlap_proxy=float(crossing),
                       wrist_jerk=float(wrist_cost),payload_jerk=float(payload_cost),min_margin=float(margin.min()),
                       max_speed_px_per_frame=float(np.linalg.norm(np.diff(uv,axis=0),axis=1).max()))))
    assert opts,kind
    score,T,R,stat=min(opts,key=lambda item:item[0])
    assert np.allclose(R[0],R0) and np.allclose(T[0],P[15,:3,3])
    P[16:32,:3,:3]=R[1:]
    P[16:32,:3,3]=T[1:]
    P[32]=P[31]
    M[16:]=P[16:]@link
    assert np.allclose(np.linalg.solve(P[15:],M[15:]),link,atol=1.e-10,rtol=0.)
    return dict(tr,poses_camera=P,material_poses_camera=M),dict(report,path=stat,cost_path=score)
