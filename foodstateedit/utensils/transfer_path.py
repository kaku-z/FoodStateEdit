"""Constrained slip-in and transfer on the camera rays of a single food instance."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from .natural_motion import apply,project,ry
from .projected_pickup import pose,unit,at_height,tool_axes,cross_edge,occlusion,grasp
from .geometry import SpoonSpec,ChopsticksSpec,chopsticks_mesh
from .contact_actions import smooth


def rotate(axis,degrees):
    return Rotation.from_rotvec(unit(axis)*np.deg2rad(degrees)).as_matrix()


def bowl_height(pose_R,pose_x,base,n,W):
    """Height needed to carry each bottom point above the bowl along gravity.
    Intersect the entire ray with the lower half ellipsoid. Sampling at the
    vertical projection into the spoon's local XY misses the leading lip.
    """
    bowl=SpoonSpec()
    radii=np.array([bowl.bowl_a,bowl.bowl_b,bowl.bowl_c])
    v=(n@pose_R)/radii
    q=((base-pose_x)@pose_R/W)/radii
    q[...,2]-=1
    a=v@v
    b=q@v
    c=(q**2).sum(-1)-1
    disc=b*b-a*c
    assert v[2]>0
    root=np.sqrt(np.maximum(disc,0))
    enter=(-b-root)/a
    leave=(-b+root)/a
    rim=-q[...,2]/v[2]
    # Outside the projected bowl the supporting obstacle is the plate.
    surface=np.where(leave<=rim,leave,enter)
    return np.maximum(0,np.where((disc>=0)&(enter<=rim),surface+.0007,0))


def spoon_insert(model,mesh,state,W,distance_to_other,*,placements=None):
    K,plate=state['intrinsics'],state['T_plate']
    n,o=plate[:3,2],plate[:3,3]
    base=model['underside_source']
    mid=np.median(base,axis=0)
    mid-=n*((mid-o)@n)
    h,w=distance_to_other.shape
    verts=mesh['vertices']
    S=SpoonSpec()
    # Fit the curved receiver at every subevent. Tip direction and direction
    # of loading are independent, which permits rolling a spoon onto its side.
    candidates=[]
    times=np.arange(8)/7
    shift=1-smooth(.10+.90*times)
    shift/=shift[0]
    poses=[(y,p,np.zeros(3)) for y in (6,18,30,42) for p in (9,14,18)] if placements is None else placements
    assert poses
    for yaw,pitch,off in poses:
        flat=tool_axes(n,yaw,0)
        directions=range(54,127,8) if placements is None else [yaw+a for a in (-94,-83,-72,-61,61,72,83,94)]
        end=tool_axes(n,yaw,pitch)
        centre=mid+off+n*(.001*W-(verts@(end.T@n)).min())
        seated=float(bowl_height(end,centre,base,n,W).max())
        u=(base+seated*n*W-centre)@end/W
        inside=(u[:,0]/S.bowl_a)**2+(u[:,1]/S.bowl_b)**2<1
        if not inside.all() or not .1*h<cross_edge(pose(end,centre),K,w)<.92*h:
            continue
        for azimuth in directions:
            back=-tool_axes(n,azimuth,0)[:,0]
            if abs(azimuth-yaw)>98:
                continue
            for roll in (23,32,41,50):
                R0=rotate(np.cross(back,n),roll)@flat
                dist=np.max((base-mid-off)@back)-np.min(verts@(R0.T@back))+.004*W
                if not .09*W<dist<.25*W:
                    continue
                vec=Rotation.from_matrix(end@R0.T).as_rotvec()
                R=Rotation.from_rotvec(vec[None]*smooth((times-.13)/.82)[:,None]).as_matrix()@R0
                centre_h=.001*W-np.min(verts@(R.transpose(0,2,1)@n).T,axis=0)
                positions=mid+off+shift[:,None]*dist*back+centre_h[:,None]*n
                heights=np.array([bowl_height(r,x,base,n,W).max() for r,x in zip(R,positions,strict=True)])
                if heights[0]>0 or (heights[1:]>0).sum()<5:
                    continue
                vertices=verts@R.transpose(0,2,1)+positions[:,None,:]
                path=vertices.reshape(-1,3)
                hit=occlusion(path,state['after_depth'],K,W)
                xy=np.floor(project(path,K)).astype(int)
                x,y=xy.T
                in_frame=(x>=0)&(x<w)&(y>=0)&(y<h)
                interference=np.mean(distance_to_other[y[in_frame],x[in_frame]]<1)
                edge=np.array([cross_edge(pose(r,x),K,w) for r,x in zip(R,positions,strict=True)])
                if not (.05*h<edge.min() and edge.max()<.99*h):
                    continue
                # A discontinuous jump onto the lip is costly even when the
                # final contact satisfies the exact bowl support constraint.
                jump=abs(np.diff(heights)).max()
                recoil=np.maximum(0,-np.diff(heights)).sum()
                curvature=np.linalg.norm(np.diff(heights,n=2))
                cost=16*hit+3.5*interference+13*jump+10*recoil+6*curvature+.002*abs(azimuth-90)+.002*abs(yaw-25)
                P=np.stack([pose(r,x) for r,x in zip(R,positions,strict=True)])
                candidates.append((cost,P,heights,dict(azimuth=azimuth,loading_tilt=roll,heading=yaw,
                    offset_W=(off/W).tolist(),pitch=pitch,collision=hit,nearby_fraction=float(interference),max_jump_W=float(jump),
                    negative_step_W=float(recoil))))
    assert candidates,'no spoon path with initial separation and full bowl capture'
    if placements is None:
        value,P,heights,meta=min(candidates,key=lambda x:x[0])
    else:
        from .spoon_seating import choose_slip
        value,P,heights,meta=choose_slip(candidates,state,model,mesh,W,distance_to_other)
    assert np.isfinite(P).all() and (heights[-3:]>0).all()
    return P,heights,dict(meta,score=float(value),height_W=heights.tolist(),candidates=len(candidates))

def visible_transfer(kind,P,seated,V,mesh,state,W,dist):
    """Search a common 3D wrist transform, penalizing occlusion along the path."""
    n=state['T_plate'][:3,2]
    K=state['intrinsics']
    h,w=dist.shape
    S=project(V,K)
    center=V.mean(0)
    start=apply(seated,center)
    source=project(start,K)
    radius=.5*np.linalg.norm(np.ptp(S,axis=0))
    local=apply(np.linalg.solve(P,seated),V)
    anchor=local.mean(0)
    phase=np.arange(17)/16.
    u=smooth(phase)
    rise=.158*W*smooth(phase/.83)
    # Wrist roll reveals a side of the food only after it is above the plate.
    tilt,roll={'fork':(-14.,13.),'chopsticks':(-8.,-13.),'spoon':(-10.,5.)}[kind]
    turn=smooth((phase-.10)/.88)
    options=[]
    handle=mesh['vertices']
    # Sampling the centre line as well as mesh vertices covers a long handle.
    edge=handle[np.argmin(handle[:,0])]
    line=np.linspace([0.,0.,0.],edge,70)
    proxy=np.concatenate((handle,line),axis=0)
    for yaw in (-17.,0.,17.):
        R=np.stack([rotate(n,yaw*t)@P[:3,:3]@ry(tilt*t)@rotate([1,0,0],roll*t) for t in turn])
        for angle in range(-180,180,10):
            e=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
            for reach in [max(2.1*radius,.21*h),max(2.4*radius,.26*h),max(2.7*radius,.33*h)]:
                goal=source+e*reach
                if min(goal[0],goal[1],w-goal[0],h-goal[1])<.95*radius+7:
                    continue
                # A slight arc clears the plate before the withdrawal.
                uv=source+(goal-source)*u[:,None]
                uv[:,1]-=.085*reach*4*u*(1-u)
                rays=np.c_[uv,np.ones(17)]@np.linalg.inv(K).T
                p=rays*((start@n+rise)/(rays@n))[:,None]
                T=p-R@anchor
                final=pose(R[-1],T[-1])
                edge_y=cross_edge(final,K,w)
                if not .07*h<edge_y<.93*h:
                    continue
                food=project(apply(final,local),K)
                if food.min()<11 or food[:,0].max()>w-11 or food[:,1].max()>h-11:
                    continue
                separation=np.maximum(food.min(0)-S.max(0),S.min(0)-food.max(0)).max()
                if separation<6:
                    continue
                tool=project(proxy[None]@R[6:].transpose(0,2,1)+T[6:,None,:],K)
                if np.max(tool[-1,:,0])<w or np.min(tool[-1,:,0])>w-52:
                    continue
                work=tool[-1,:len(handle)][handle[:,0]>-.19*W]
                if work.min()<10 or work[:,1].max()>h-10 or work[:,0].max()>w-10:
                    continue
                # Normalized source distance of the moving handle's closest point.
                close=np.min(np.linalg.norm(tool-source,axis=2),axis=1)/radius
                interference=np.maximum(0,1.14-close)
                if close[-1]<.90:
                    continue
                x,y=uv.round().astype(int).T
                crowd=np.maximum(0,1.-dist[y,x]/(.78*radius+4))
                # Avoid hiding the load against another piece at the end.
                x,y=food.round().astype(int).T
                behind=np.mean(dist[y,x]<2)
                retreat=.5*(1-e[0])
                aspect=abs(edge_y-goal[1])/(w-goal[0])
                backtrack=abs(np.minimum(0,np.diff(uv,axis=0)@e)).sum()
                cost=(2.2*crowd[-1]+1.5*crowd[4:].mean()+behind*2+
                      interference.mean()+interference[-1]+.39*retreat+.35*e[1]+.17*abs(aspect-.35)
                      +.65*abs(reach/h-.26)+.002*abs(yaw)+backtrack)
                options.append((float(cost),R,T,dict(goal=goal.tolist(),separation_px=float(separation),
                      min_handle_clearance_ratio=float(close[-1]),twist_deg=yaw,retreat=float(retreat),
                      occluded_fraction_proxy=float(behind),crowding=float(crowd[4:].mean()))))
    assert options, f'no clear path and right edge grip for {kind}'
    value,R,T,evidence=min(options,key=lambda c:c[0])
    poses=np.stack([pose(r,t) for r,t in zip(R,T,strict=True)])
    assert np.allclose(poses[0],P)
    return poses,dict(evidence,cost=value,solutions=len(options))


def entering(P,ready,kind,K,n,W,w,h):
    pre=P[ready]
    point=pre[:3,3]
    xy=project(point,K)
    enter=np.array([w+(.16 if kind=='spoon' else .055)*w,np.clip(cross_edge(pre,K,w),.13*h,.89*h)])
    for i in range(ready):
        # Cubic Hermite entry has nonzero velocity crossing the frame.
        t=i/ready
        alpha=t*(1.18+.64*t-.82*t*t)
        arc=.10*np.linalg.norm(enter-xy)*4*alpha*(1-alpha)
        uv=enter+alpha*(xy-enter)+np.array([0.,arc])
        P[i,:3,:3]=pre[:3,:3]@ry(6.*(1-alpha))
        P[i,:3,3]=at_height(K,uv,n,point@n+.119*W*(1-smooth(t)))


def transfer(kind,model,mesh,state,W,distance_to_other,fork_tips,axial_depth,*,check_stroke=False,placements=None):
    n=state['T_plate'][:3,2]
    K=state['intrinsics']
    h,w=distance_to_other.shape
    P=np.repeat(np.eye(4)[None],33,axis=0)
    M=P.copy()
    opening=np.zeros(33)
    f=np.arange(33)
    if kind=='spoon':
        ready=7
        contact,heights,fit=spoon_insert(model,mesh,state,W,distance_to_other,placements=placements)
        P[ready:15]=contact
        M[ready:15,:3,3]=heights[:,None]*n*W
        final_mesh=mesh
    else:
        C,gap,fit=grasp(kind,model,mesh,state,W,distance_to_other,fork_tips,axial_depth,check_stroke=check_stroke)
        ready=9
        P[ready:15]=C
        if kind=='fork':
            # Approach along the tine axis. Keep food stationary during piercing.
            offset=-.075*W*C[:3,0]
            final_mesh=mesh
        else:
            assert kind=='chopsticks'
            opening=gap+.068*W*(1-smooth((f-ready)/(14-ready)))
            offset=.5*(opening[0]-gap)*C[:3,1]
            final_mesh=chopsticks_mesh(gap/W+2*ChopsticksSpec().tip_radius,scale=W)
        P[ready:15,:3,3]+=(1-smooth((f[ready:15]-ready)/(14-ready)))[:,None]*offset
    entering(P,ready,kind,K,n,W,w,h)
    # Exact event binding is delayed until contact has been established.
    carry,meta=visible_transfer(kind,P[14],M[14],model['vertices_source'],final_mesh,state,W,distance_to_other)
    P[15:32]=carry
    P[32]=P[31]
    binding=np.linalg.solve(P[14],M[14])
    M[15:]=P[15:]@binding
    assert np.allclose(P[15],P[14]) and np.allclose(np.linalg.solve(P[15:],M[15:]),binding)
    assert np.allclose(np.linalg.det(P[:,:3,:3]),1.,atol=1e-10,rtol=0)
    return dict(poses_camera=P,material_poses_camera=M,opening=opening,load_attached=f>=15),dict(
        ready=ready,locked=14,bind=15,finish=31,fit=fit,carry=meta)
