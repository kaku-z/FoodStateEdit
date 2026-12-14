"""Wrist-centred, contact-locked motion for a rigid first bite.

The whole four-second wrist curve minimizes discrete jerk. Contact orientation
is retained during extraction; carrying no longer turns the tool toward a
separately optimized display pose. This is kinematics, not a friction model.
"""
import numpy as np


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def apply(T, v):
    return np.asarray(v) @ T[:3, :3].T + T[:3, 3]


def ry(degrees):
    a = np.deg2rad(degrees); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def spoon_contact(C0, canonical_tool, payload, state, W):
    """Choose an entry heading with an exposed handle and a supported bite.

    The choice happens before entry. No display-driven yaw is added after
    loading. Depth tests use the photographed scene; selected food is allowed
    to contact the bowl. A vertical wedge displacement seats its underside.
    """
    n = unit(state['T_plate'][:3,2]);origin=state['T_plate'][:3,3]
    K=state['intrinsics'];depth=state['after_depth'];h,w=depth.shape
    handle=canonical_tool[canonical_tool[:,0]<-.13*W]
    bottom=payload['vertices_source'][np.unique(payload['faces'][payload['bottom_faces']])]
    N=np.array([[0,-n[2],n[1]],[n[2],0,-n[0]],[-n[1],n[0],0]])
    options=[]
    for yaw in range(-75,76,15):
        a=np.deg2rad(yaw);around=np.eye(3)+np.sin(a)*N+(1-np.cos(a))*(N@N)
        for pitch in [10,16,22]:
            C=C0.copy();C[:3,:3]=around@C0[:3,:3]@ry(pitch)
            floor=np.min((apply(C,canonical_tool)-origin)@n)
            C[:3,3]+=n*max(0,.001*W-floor)
            visible=[]
            for t in [1.,.5,0.]:
                P=C.copy();P[:3,3]+=-C[:3,0]*.13*W*t+n*.12*W*t
                v=apply(P,handle);q=v@K.T;uv=np.floor(q[:,:2]/q[:,2:]).astype(int)
                good=(v[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
                ids=np.flatnonzero(good)
                visible.append(float((v[ids,2]<=depth[uv[ids,1],uv[ids,0]]+.002*W).mean()) if len(ids) else 1.)
            def support(lift):
                q=(bottom+lift*n-C[:3,3])@C[:3,:3]
                r2=(q[:,0]/(.12*W))**2+(q[:,1]/(.12/1.55*W))**2
                inside=r2<.99
                surface=.45*(.12/1.55)*W*(1-np.sqrt(np.maximum(0,1-r2[inside])))
                return float(inside.mean()),float(np.min(q[inside,2]-surface)) if inside.any() else -W
            lo,hi=0.,.15*W
            for _ in range(24):
                mid=(lo+hi)/2
                if support(mid)[1]<-.001*W:lo=mid
                else:hi=mid
            fraction,gap=support(hi)
            if fraction<.85 or gap<-.002*W:continue
            score=3*(1-visible[-1])+1-np.mean(visible)+abs(yaw)/750+abs(pitch-16)/120+hi/W
            options.append((score,C,hi,dict(entry_yaw_degrees=yaw,handle_pitch_degrees=pitch,
                handle_visible_fractions=visible,underside_in_bowl_fraction=fraction,minimum_bowl_gap=gap)))
    if not options:raise ValueError('No photographed-scene spoon corridor with bowl support')
    _,C,lift,report=min(options,key=lambda x:x[0])
    return C,lift,report


def minimum_jerk(values, indices, count, lower=None, rest_indices=()):
    """One global quadratic solve; interior knots share velocity/acceleration.

    Only the clip endpoints have zero velocity and acceleration. Optional
    scalar lower bounds keep the tool above the plate; active bounds enter
    the same optimization rather than clamping the resulting animation.
    """
    values = np.asarray(values, float)
    scalar = values.ndim == 1
    if scalar: values = values[:, None]
    d3 = np.diff(np.eye(count), n=3, axis=0)
    d2 = np.diff(np.eye(count), n=2, axis=0)
    q = d3.T @ d3 + .0003 * d2.T @ d2 + np.eye(count) * 1e-10
    c = np.eye(count)[indices]
    edge = np.zeros((4, count))
    edge[0, :2] = [-1, 1]; edge[1, :3] = [1, -2, 1]
    edge[2, -2:] = [-1, 1]; edge[3, -3:] = [1, -2, 1]
    c = np.vstack([c, edge]); b = np.vstack([values, np.zeros((4, values.shape[1]))])
    for k in rest_indices:
        rest=np.zeros((2,count));rest[0,k-1:k+2]=[-1,0,1];rest[1,k-1:k+2]=[1,-2,1]
        c=np.vstack([c,rest]);b=np.vstack([b,np.zeros((2,values.shape[1]))])
    active = []
    for _ in range(count):
        ca = np.vstack([c, np.eye(count)[active]]) if active else c
        ba = np.vstack([b, np.asarray(lower)[active, None]]) if active else b
        mat = np.block([[q, ca.T], [ca, np.zeros((len(ca), len(ca)))]])
        solution = np.linalg.solve(mat, np.vstack([np.zeros((count, values.shape[1])), ba]))
        x = solution[:count]
        if lower is None: break
        violation = np.asarray(lower) - x[:, 0]
        free = np.ones(count, bool); free[list(indices)] = False; free[active] = False
        if free.any() and violation[free].max() > 1e-8:
            active.append(int(np.argmax(np.where(free, violation, -np.inf)))); continue
        # For x>=lower the equality multiplier is nonpositive.
        multipliers = solution[count+len(c):, 0]
        if len(active) and multipliers.max() > 1e-8:
            del active[int(np.argmax(multipliers))]; continue
        break
    assert np.max(np.abs(c @ x - b)) < 1e-6
    if lower is not None: assert np.min(x[:, 0]-lower) > -1e-6
    return x[:, 0] if scalar else x


def project(v, K):
    q = np.asarray(v) @ np.asarray(K).T
    return q[..., :2] / q[..., 2:]


def bbox(v, K):
    uv = project(v, K)
    return np.r_[uv.min(0), uv.max(0)]


def entry_point(contact, direction, n, W, K, size):
    """Place the head beyond the actual camera boundary, not hide it midair."""
    h, w = size; p = contact[:3, 3]
    uv = project(p[None], K)[0]
    trial = p + direction * .2 * W + n * .06 * W
    d = project(trial[None], K)[0] - uv
    if np.linalg.norm(d) < 1: d = uv - np.array([w/2, h/2])
    d = unit(d)
    candidates = []
    for axis, lo, hi in [(0, -.22*w, 1.22*w), (1, -.22*h, 1.22*h)]:
        target = hi if d[axis] > 0 else lo
        if abs(d[axis]) > 1e-8: candidates.append((target-uv[axis])/d[axis])
    target_uv = uv + min(t for t in candidates if t > 0) * d
    z = max(.45*p[2], trial[2])
    return np.linalg.inv(K) @ np.r_[target_uv, 1.] * z


def choose_translation(C, vertices, canonical_tool, n, W, K, size, tilt, compact=False):
    """Choose clearance and withdrawal, without changing the grasp heading."""
    h, w = size; x = C[:3, 0]
    back = -x + n * np.dot(x, n)
    if np.linalg.norm(back) < .05:
        back = C[:3, 3] - vertices.mean(0)
        back -= n * np.dot(back, n)
    if np.linalg.norm(back) < 1e-8: back = C[:3, 1]
    back = unit(back); side = unit(np.cross(n, back))
    invC = np.linalg.inv(C); source_box = bbox(vertices, K)
    source_center = project(vertices.mean(0)[None], K)[0]
    candidates = []
    head = canonical_tool[np.linalg.norm(canonical_tool, axis=1) < .24*W]
    for direction_angle in ([0,-25,25,-50,50,-75,75] if compact else [0, -25, 25, -50, 50]):
        a = np.deg2rad(direction_angle); direction = np.cos(a)*back + np.sin(a)*side
        for lift in ([.07,.10,.14,.20,.26] if compact else [.14, .20, .26, .32]):
            for pull in ([.03,.06,.10,.14] if compact else [.08, .14, .20]):
                E = C.copy(); E[:3, :3] = C[:3, :3] @ ry(tilt)
                E[:3, 3] += W*(lift*n + pull*direction)
                moved = apply(E @ invC, vertices)
                if min(moved[:, 2]) <= 0: continue
                bounds = bbox(np.vstack([moved, apply(E, head)]), K)
                margin = min(bounds[0], bounds[1], w-bounds[2], h-bounds[3])
                if margin < .035*min(h, w): continue
                box = bbox(moved, K)
                intersection = np.maximum(0, np.minimum(box[2:],source_box[2:])-np.maximum(box[:2],source_box[:2])).prod()
                overlap = intersection / max(1, np.prod(box[2:]-box[:2]))
                displacement = np.linalg.norm(project(moved.mean(0)[None],K)[0]-source_center)/min(h,w)
                energy = 6*overlap + 4*max(0,.13-displacement) + .5*lift + .3*pull + abs(direction_angle)/180
                candidates.append((energy, E, direction, lift, pull, overlap, displacement))
    if not candidates: raise ValueError('No in-frame carried pose with retained grasp heading')
    best = min(candidates, key=lambda v:v[0])
    return best[1], best[2], dict(lift_plate_widths=best[3],withdrawal_plate_widths=best[4],
                                 projected_source_overlap=best[5],projected_displacement=best[6])


def plan_natural_motion(kind, payload, tool, old_trajectory, state, W, frames=97, settle_grasp=False, fork_oblique=False):
    """Return tool and material SE(3), fixed-grasp transport and vector records."""
    n = unit(state['T_plate'][:3, 2]); K = state['intrinsics']
    old_final = old_trajectory['poses_camera'][-1]
    C = np.linalg.inv(payload['transform']) @ old_final
    canonical_tool = apply(np.linalg.inv(old_final), tool['vertices'])
    plate_origin = state['T_plate'][:3, 3]
    wedge = 0.;contact_adaptation = None
    if kind=='fork' and fork_oblique:
        # An almost optical-axis-aligned shaft can swing abruptly in the
        # image after a tiny 3-D tilt. Establish a visible oblique insertion
        # axis before contact, keeping the actual prong tips inside the bite.
        back=unit(-C[:3,0]+n*np.dot(C[:3,0],n))
        a=np.deg2rad(45.);axis=unit(-np.cos(a)*n-np.sin(a)*back)
        lateral=unit(np.cross(n,axis));normal=unit(np.cross(axis,lateral))
        C[:3,:3]=np.stack([axis,lateral,normal],1)
        vertices=payload['vertices_source'];height=(vertices-plate_origin)@n
        anchor=vertices.mean(0);anchor+=n*(.65*height.max()+.35*height.min()-np.dot(anchor-plate_origin,n))
        tips=canonical_tool[canonical_tool[:,0]>canonical_tool[:,0].max()-.003*W].mean(0)
        C[:3,3]=anchor-C[:3,:3]@tips
        floor=np.min((apply(C,canonical_tool)-plate_origin)@n)
        C[:3,3]+=n*max(0,.001*W-floor)
        contact_adaptation=dict(oblique_from_plate_normal_degrees=45.,prong_tip_local=tips.tolist(),target_inside_bite=anchor.tolist(),carry_tilt_degrees=0.)
    if kind == 'spoon':
        C,wedge,contact_adaptation = spoon_contact(C,canonical_tool,payload,state,W)
    final_tilt = {'spoon':-7., 'fork':-6., 'chopsticks':-3.}[kind]
    if kind=='fork' and fork_oblique:final_tilt=0.
    E, back, clear = choose_translation(C,payload['vertices_source'],canonical_tool,n,W,K,
                                       state['original_depth'].shape,final_tilt)
    indices = np.array([0,24,32,44,62,92,96])
    x = C[:3, 0]
    entry = entry_point(C,-x,n,W,K,state['original_depth'].shape)
    if kind == 'spoon':
        positions = [entry,C[:3,3]-.13*W*x+.12*W*n,C[:3,3]-.055*W*x+.04*W*n,
                     C[:3,3],C[:3,3]+.12*W*n+.015*W*back,E[:3,3],E[:3,3]]
        angles = [8,8,4,0,-3,final_tilt,final_tilt]
    elif kind == 'fork':
        positions = [entry,C[:3,3]-.065*W*x,C[:3,3]-.032*W*x,
                     C[:3,3],C[:3,3]+.12*W*n+.015*W*back,E[:3,3],E[:3,3]]
        angles = [0,0,0,0,-2,final_tilt,final_tilt]
    else:
        # Hold the tip midpoint while the aperture closes. Repeated position
        # constraints prevent a global spline from making a small poke/rebound.
        indices = np.array([0,24,32,36,40,44,62,92,96])
        positions = [entry,C[:3,3]-.07*W*x+.02*W*n,C[:3,3],C[:3,3],C[:3,3],
                     C[:3,3],C[:3,3]+.12*W*n+.015*W*back,E[:3,3],E[:3,3]]
        angles = [0,0,0,0,0,0,-1,final_tilt,final_tilt]
    rest=(44,) if settle_grasp else ()
    theta = minimum_jerk(angles,indices,frames,rest_indices=rest)
    rotations = np.array([C[:3,:3] @ ry(a) for a in theta])
    grip = np.array([-.55*W,0,.025*W])
    key_R = rotations[indices]
    desired_wrist = np.asarray(positions) + key_R @ grip
    tangent = unit(state['T_plate'][:3,0]); side = unit(np.cross(n,tangent))
    basis = np.stack([tangent,side,n],1)
    local_wrist = (desired_wrist-plate_origin) @ basis / W
    path = minimum_jerk(local_wrist[:,:2],indices,frames,rest_indices=rest)
    offsets = np.einsum('nij,j->ni',rotations,grip)
    min_z = np.min(np.einsum('nvi,i->nv',canonical_tool[None] @ rotations.transpose(0,2,1),n),axis=1)
    lower = (offsets @ n - min_z + .001*W)/W
    height = minimum_jerk(local_wrist[:,2],indices,frames,lower=lower,rest_indices=rest)
    wrist = np.c_[path,height] * W @ basis.T + plate_origin
    poses = np.tile(np.eye(4),(frames,1,1));poses[:,:3,:3]=rotations
    poses[:,:3,3] = wrist - offsets
    detach = 44; contact = 32
    materials = np.tile(np.eye(4),(frames,1,1))
    t = np.clip((np.arange(frames)-contact)/(detach-contact),0,1)
    smooth = t**3*(10-15*t+6*t*t)
    materials[:,:3,3] = smooth[:,None]*wedge*n
    binding = np.linalg.inv(poses[detach]) @ materials[detach]
    materials[detach:] = poses[detach:] @ binding
    closed = float(old_trajectory['opening'][-1]) if kind=='chopsticks' else 0.
    opening = np.full(frames,closed)
    if kind=='chopsticks':
        closing = np.clip((np.arange(frames)-28)/14,0,1)
        closing = closing**3*(10-15*closing+6*closing*closing)
        opening += .055*W*(1-closing)
    relative = np.linalg.inv(poses[detach:]) @ materials[detach:]
    error = float(np.max(np.abs(relative-binding)))
    assert error < 1e-10
    trace = np.trace(np.swapaxes(poses[detach,:3,:3],0,1) @ poses[-1,:3,:3])
    record = dict(method='global wrist minimum jerk + contact-locked rigid transport',
        vectors_camera=dict(plate_normal=n.tolist(),approach_axis=x.tolist(),withdrawal=back.tolist(),grip_local=grip.tolist()),
        contact_frame=contact,detach_frame=detach,finish_frame=92,pose_knot_frames=indices.tolist(),
        grasp_rest_frames=[43,44,45] if settle_grasp else [],
        contact_pose=C.tolist(),final_pose=poses[-1].tolist(),
        grasp_relative_transform=binding.tolist(),max_grasp_transform_error=error,
        carry_rotation_degrees=float(np.degrees(np.arccos(np.clip((trace-1)/2,-1,1)))),
        max_rotation_from_contact_degrees=float(np.max(np.abs(theta))),
        minimum_tool_plate_clearance=float(np.min((wrist-offsets-plate_origin)@n+min_z)),
        source_wedge_lift=wedge,contact_adaptation=contact_adaptation,translation=clear,
        limitations=['Kinematic contact proxy; no force or friction simulation',
                     'Geometry and hidden surfaces inherited from single-image reconstruction'])
    return dict(poses_camera=poses,opening=opening,load_attached=np.arange(frames)>=detach,
                material_poses_camera=materials,wrist_camera=wrist,rotation_degrees=theta),record
