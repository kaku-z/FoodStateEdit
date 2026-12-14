"""Contact-phase motion: wedge-and-seat, one-sided pinch, then carry."""
import numpy as np
from .natural_motion import (apply,unit,ry,minimum_jerk,plan_natural_motion,
                             choose_translation,entry_point,spoon_contact)
from .articulated import pinch_mesh

def smooth(u):
    u=np.clip(u,0,1);return u*u*u*(10-15*u+6*u*u)

def axis_rotation(axis,angle):
    a=unit(axis);N=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
    return np.eye(3)+np.sin(angle)*N+(1-np.cos(angle))*(N@N)

def pinch_corridor(kind,C,vertices,state,W):
    n=unit(state['T_plate'][:3,2]);origin=state['T_plate'][:3,3]
    tangent=unit(C[:3,0]-n*np.dot(C[:3,0],n));K=state['intrinsics'];depth=state['after_depth'];h,w=depth.shape
    jaw_height=float(np.clip(.35*np.ptp(vertices@n)/W,.004,.017));candidates=[]
    for yaw in [0,-25,25,-50,50]:
        t=axis_rotation(n,np.deg2rad(yaw))@tangent
        for pitch in [20,35,50]:
            x=np.cos(np.deg2rad(pitch))*t-n*np.sin(np.deg2rad(pitch));y=unit(np.cross(n,x))
            P=C.copy();P[:3,:3]=np.stack([x,y,unit(np.cross(x,y))],1)
            local=vertices@P[:3,:3];P[:3,3]=vertices.mean(0)+x*.20*np.ptp(local[:,0])
            q=(vertices-P[:3,3])@P[:3,:3];band=(q[:,0]>-.05*W)&(q[:,0]<.015*W)
            section=q[band] if band.sum()>4 else q;gap=float(np.ptp(section[:,1]))
            P[:3,3]+=y*(section[:,1].max()+section[:,1].min())/2
            mesh=pinch_mesh(kind,gap/W,gap/W,scale=W,jaw_half_height=jaw_height)
            floor=np.min((apply(P,mesh['vertices'])-origin)@n);P[:3,3]+=n*max(0,.001*W-floor)
            shaft=mesh['vertices'][mesh['vertices'][:,0]<-.05*W];visibility=[]
            for distance in [0.,.085,.18]:
                Q=P.copy();Q[:3,3]+=W*(-distance*t+(distance*.55)*n)
                v=apply(Q,shaft);uv=v@K.T;uv=np.floor(uv[:,:2]/uv[:,2:]).astype(int)
                good=(v[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
                ids=np.flatnonzero(good)
                visibility.append(float((v[ids,2]<=depth[uv[ids,1],uv[ids,0]]+.003*W).mean()) if len(ids) else 1.)
            score=6*(1-min(visibility))+2*(1-np.mean(visibility))+abs(yaw)/700+(pitch-35)**2/12000+15*max(0,gap/W-.16)
            candidates.append((score,P,mesh['vertices'],gap,jaw_height,t,dict(heading_change_degrees=yaw,pitch_degrees=pitch,shaft_visible_fractions=visibility)))
    return min(candidates,key=lambda x:x[0])[1:]

def wrist_path(C,canonical,state,W,positions,angles,indices,rest):
    n=unit(state['T_plate'][:3,2]);origin=state['T_plate'][:3,3]
    theta=minimum_jerk(angles,indices,97,rest_indices=rest)
    R=np.array([C[:3,:3]@ry(a) for a in theta]);grip=np.array([-.55*W,0,.025*W])
    target=np.asarray(positions)+R[indices]@grip
    tangent=unit(state['T_plate'][:3,0]);side=unit(np.cross(n,tangent));basis=np.stack([tangent,side,n],1)
    local=(target-origin)@basis/W
    offsets=np.einsum('nij,j->ni',R,grip)
    floor=np.min(np.einsum('nvi,i->nv',canonical[None]@R.transpose(0,2,1),n),axis=1)
    lower=(offsets@n-floor+.001*W)/W
    # A nose-down spoon changes its lowest vertex. Seat every path knot
    # above the plate before solving the continuous lower-bound problem.
    local[:,2]=np.maximum(local[:,2],lower[indices]+1e-7)
    xy=minimum_jerk(local[:,:2],indices,97,rest_indices=rest)
    z=minimum_jerk(local[:,2],indices,97,lower=lower,rest_indices=rest)
    wrist=np.c_[xy,z]*W@basis.T+origin
    poses=np.tile(np.eye(4),(97,1,1));poses[:,:3,:3]=R;poses[:,:3,3]=wrist-offsets
    return poses,wrist,theta

def plan_contact_action(kind,payload,tool,old,state,W):
    family={'spork':'spoon','tongs':'chopsticks'}.get(kind,kind)
    if family=='chopsticks':
        previous=dict(contact_pose=(np.linalg.inv(payload['transform'])@old['poses_camera'][-1]).tolist())
        base=None
    elif family=='spoon':
        C=np.linalg.inv(payload['transform'])@old['poses_camera'][-1]
        canonical=apply(np.linalg.inv(old['poses_camera'][-1]),tool['vertices'])
        C,wedge,adapt=spoon_contact(C,canonical,payload,state,W)
        n=unit(state['T_plate'][:3,2])
        E,back,clear=choose_translation(C,payload['vertices_source'],canonical,n,W,state['intrinsics'],state['original_depth'].shape,-7.,compact=kind=='spork')
        previous=dict(contact_pose=C.tolist(),final_pose=E.tolist(),source_wedge_lift=wedge,vectors_camera=dict(withdrawal=back.tolist()))
        base=None
    else:
        base,previous=plan_natural_motion(family,payload,tool,old,state,W,
                                        settle_grasp=True,fork_oblique=family=='fork')
    if family=='fork':
        previous['actual_utensil']=kind;return base,previous
    n=unit(state['T_plate'][:3,2]);K=state['intrinsics'];origin=state['T_plate'][:3,3]
    C=np.array(previous['contact_pose']);canonical=apply(np.linalg.inv(old['poses_camera'][-1]),tool['vertices'])
    vertices=payload['vertices_source'];closed=0.
    if family=='chopsticks':
        C,canonical,closed,jaw_height,tangent,corridor=pinch_corridor(kind,C,vertices,state,W)
        x=C[:3,0]
        E,back,clear=choose_translation(C,vertices,canonical,n,W,K,state['original_depth'].shape,-3.)
        entry=entry_point(C,-x,n,W,K,state['original_depth'].shape)
        knots=np.array([0,22,34,42,50,66,92,96])
        positions=[entry,C[:3,3]-.085*W*tangent+.05*W*n,C[:3,3],C[:3,3],C[:3,3],
                   C[:3,3]+.12*W*n+.015*W*back,E[:3,3],E[:3,3]]
        poses,wrist,theta=wrist_path(C,canonical,state,W,positions,[0,0,0,0,0,-1,-3,-3],knots,(34,50))
        poses[34:51]=C
        opening=closed+max(.045*W,.35*closed)*(1-smooth((np.arange(97)-34)/12))
        materials=np.tile(np.eye(4),(97,1,1));detach=50
        binding=np.linalg.inv(poses[detach]);materials[detach:]=poses[detach:]@binding
        record=dict(method='one stationary contact, opposing jaw closes, settle before lift',
                    closed_inner_gap=closed,close_frames=[34,46],settle_frames=[46,50],contact_frame=34,corridor=corridor)
        extra=dict(asymmetric_grip=np.array(True),closed_gap=np.array(closed),jaw_half_height=np.array(jaw_height))
    else:
        tangent=unit(C[:3,0]-n*np.dot(C[:3,0],n))
        E=np.array(previous['final_pose']);back=np.array(previous['vectors_camera']['withdrawal'])
        entry=entry_point(C,-C[:3,0],n,W,K,state['original_depth'].shape)
        knots=np.array([0,22,32,40,50,66,92,96])
        positions=[entry,C[:3,3]-.22*W*tangent+.055*W*n,C[:3,3]-.17*W*tangent+.002*W*n,
                   C[:3,3]-.095*W*tangent,C[:3,3],C[:3,3]+.12*W*n+.015*W*back,E[:3,3],E[:3,3]]
        poses,wrist,theta=wrist_path(C,canonical,state,W,positions,[5,5,4,1,0,-3,-7,-7],knots,(50,))
        bottom=vertices[np.unique(payload['faces'][payload['bottom_faces']])]
        pivot=bottom.mean(0);pivot+=tangent*((bottom-pivot)@tangent).max()
        axis=unit(np.cross(n,tangent));span=max(np.ptp(bottom@tangent),.02*W)
        rock=np.clip(np.arctan2(.035*W,span),np.deg2rad(5),np.deg2rad(14))
        materials=np.tile(np.eye(4),(97,1,1));required=np.zeros(97)
        for f in range(32,51):
            u=smooth((f-32)/16);R=axis_rotation(axis,rock*np.sin(np.pi*u)**2)
            materials[f,:3,:3]=R;materials[f,:3,3]=pivot-R@pivot
            q=(apply(materials[f],bottom)-poses[f,:3,3])@poses[f,:3,:3]
            r2=(q[:,0]/(.12*W))**2+(q[:,1]/(.12/1.55*W))**2;inside=r2<.99
            if inside.any():
                surface=.45*(.12/1.55)*W*(1-np.sqrt(np.maximum(0,1-r2[inside])))
                required[f]=max(0,float(np.max(surface-q[inside,2]+.001*W))/np.dot(n,poses[f,:3,2]))
        final_lift=max(float(required.max()),float(previous['source_wedge_lift']))
        lift=np.maximum(required,final_lift*smooth((np.arange(97)-32)/16))
        lift=np.maximum.accumulate(lift)
        for f in range(32,51):materials[f,:3,3]+=n*lift[f]
        materials[48:51,:3,:3]=np.eye(3);materials[48:51,:3,3]=final_lift*n
        detach=50;binding=np.linalg.inv(poses[detach])@materials[detach]
        materials[detach:]=poses[detach:]@binding;opening=np.zeros(97)
        record=dict(method='plate-level leading edge, rear-edge rock, bowl support envelope, rigid seat then lift',
                    contact_frame=32,rock_frames=[32,48],rock_peak_degrees=float(np.rad2deg(rock)),
                    seat_frames=[48,50],seat_lift_over_W=final_lift/W,hinge_point=pivot.tolist())
        extra={}
    record.update(actual_utensil=kind,detach_frame=detach,finish_frame=92,pose_knot_frames=knots.tolist(),
                  contact_pose=C.tolist(),final_pose=poses[-1].tolist(),
                  material_final_pose=materials[-1].tolist(),grasp_relative_transform=binding.tolist(),
                  vectors_camera=dict(plate_normal=n.tolist(),approach_tangent=tangent.tolist(),withdrawal=back.tolist()),
                  limitations=['Geometric contact; no calibrated friction or deformable-body forces','Generated video may deviate from geometry'])
    return dict(poses_camera=poses,material_poses_camera=materials,opening=opening,
                load_attached=np.arange(97)>=detach,wrist_camera=wrist,rotation_degrees=theta,**extra),record
