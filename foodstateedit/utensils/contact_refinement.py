"""Surface-contact acquisition and clearance-first separation, without a model API.

The same rigid entity is stationary, acquired, then transported. Support and
pinch locations are solved on the *current* continuous entity, not its older
voxel proxy. These are geometric constraints, not measured contact forces.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .contact_actions import smooth, axis_rotation
from .natural_motion import apply, unit, minimum_jerk, choose_translation, entry_point


def spoon_entry_corridor(C, canonical, payload, state, W):
    """Choose a swept bowl footprint avoiding other raised scene surfaces.

    This is a geometric search, not multiple video generations. Depth relative
    to the fitted plate supplies obstacles; selected food is explicitly exempt.
    """
    from PIL import Image, ImageDraw
    from scipy.spatial import ConvexHull
    from scipy.ndimage import binary_dilation
    depth=state['original_depth'];h,w=depth.shape;K=state['intrinsics']
    n=unit(state['T_plate'][:3,2]);origin=state['T_plate'][:3,3]
    yy,xx=np.mgrid[:h,:w];rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(K).T
    height=(rays*depth[...,None]-origin)@n
    selected=np.asarray(state.get('continuous_coverage',state['instance_mask']))>.05
    exempt=binary_dilation(selected,iterations=3)
    obstacles=np.isfinite(height)&(height>.016*W)&~exempt
    head=canonical[canonical[:,0]>-.125*W]
    bottom=payload['vertices_source'][np.unique(payload['faces'][payload['bottom_faces']])]
    options=[]
    for yaw in [0,-30,30,-60,60,-90,90,-120,120,-150,150,180]:
        P=C.copy();P[:3,:3]=axis_rotation(n,np.deg2rad(yaw))@C[:3,:3]
        tangent=unit(P[:3,0]-n*np.dot(P[:3,0],n))
        lift=bowl_support(P,bottom,n,W)
        local=(bottom+lift*n-P[:3,3])@P[:3,:3]
        support=np.mean((local[:,0]/(.12*W))**2+(local[:,1]/(.12/1.55*W))**2<1.)
        if support<.80:continue
        try:
            carry,_,_=choose_translation(P,payload['vertices_source'],canonical,n,W,K,depth.shape,-7.,compact=True)
        except ValueError:
            continue
        travel=max(.12*W-((bottom-P[:3,3])@tangent).min()+.012*W,.15*W)
        conflicts=[]
        for progress in [0.,.25,.5,.75,1.]:
            v=apply(shifted(P,-travel*(1-progress)*tangent),head);q=v@K.T;uv=q[:,:2]/q[:,2:]
            hull=ConvexHull(uv);image=Image.new('1',(w,h));ImageDraw.Draw(image).polygon([tuple(p) for p in uv[hull.vertices]],fill=1)
            footprint=np.asarray(image,dtype=bool)
            conflicts.append(float(obstacles[footprint].mean()) if footprint.any() else 0.)
        cost=np.mean(conflicts)+max(conflicts)+.015*abs(yaw)/180
        options.append((cost,P,carry,dict(yaw_degrees=yaw,swept_obstacle_fractions=conflicts,
                                         underside_in_bowl_fraction=float(support))))
    if not options:raise ValueError('No supported spoon entry corridor')
    _,pose,carry,best=min(options,key=lambda q:q[0])
    return pose,carry,dict(chosen=best,candidates=[q[3] for q in options],
                     obstacle_definition='depth height > 0.016 plate widths, excluding selected entity; inferred geometry')


def pose_curve(poses, frames, count=97):
    """Monotone phase interpolation: no cubic overshoot past a contact target."""
    result = np.tile(np.eye(4), (count, 1, 1))
    for left, right, A, B in zip(frames[:-1], frames[1:], poses[:-1], poses[1:]):
        ids = np.arange(left, right + 1)
        u = smooth((ids - left) / (right - left))
        result[ids, :3, 3] = A[:3, 3] * (1-u[:, None]) + B[:3, 3] * u[:, None]
        result[ids, :3, :3] = Slerp([0., 1.], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))(u).as_matrix()
    return result


def shifted(C, delta):
    out = C.copy(); out[:3, 3] += delta
    return out


def section_hits(vertices, faces, x, z):
    """Intersections of a y-directed line with a closed triangular entity."""
    tri = vertices[faces]; a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    e, f = b-a, c-a
    den = e[:, 0]*f[:, 2] - e[:, 2]*f[:, 0]
    valid = np.abs(den) > 1e-14
    den = np.where(valid, den, 1.)
    u = ((x-a[:, 0])*f[:, 2] - (z-a[:, 2])*f[:, 0]) / den
    v = (e[:, 0]*(z-a[:, 2]) - e[:, 2]*(x-a[:, 0])) / den
    valid &= (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1+1e-8)
    ids = np.flatnonzero(valid)
    if len(ids) < 2: return None
    y = a[ids, 1] + u[ids]*e[ids, 1] + v[ids]*f[ids, 1]
    lo, hi = np.argmin(y), np.argmax(y)
    normals = np.cross(e[ids], f[ids]); normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return np.array([y[lo], y[hi]]), np.abs(normals[[lo, hi], 1])


def surface_pinch(C, payload, W):
    """Locate opposing surface contacts at the actual tip height and station."""
    local = (payload['vertices_source'] - C[:3, 3]) @ C[:3, :3]
    centre = np.median(local, axis=0); options = []
    for x in np.linspace(np.quantile(local[:, 0], .25), np.quantile(local[:, 0], .65), 9):
        for z in np.linspace(np.quantile(local[:, 2], .25), np.quantile(local[:, 2], .7), 11):
            hits = section_hits(local, payload['faces'], x, z)
            if hits is None: continue
            ys, align = hits; gap = ys[1]-ys[0]
            if not .015*W < gap < .16*W: continue
            mid = np.array([x, ys.mean(), z])
            score = np.linalg.norm((mid-centre)/W) + .5*(1-align.min()) + .1*gap/W
            options.append((score, mid, gap, align))
    if not options: raise ValueError('No opposing surface-contact section within chopstick reach')
    _, mid, gap, align = min(options, key=lambda q:q[0])
    contact = C.copy(); contact[:3, 3] += C[:3, :3] @ mid
    points = np.array([[0, -gap/2, 0], [0, gap/2, 0]])
    return contact, gap, dict(points_camera=apply(contact, points).tolist(),
                             opposing_normal_alignment=align.tolist(), inner_gap=gap)


def bowl_support(pose, bottom, normal, W):
    """Minimum upward displacement clearing the bowl's upper surface.

    The moving rim first raises the bite; the bowl interior then allows it to
    settle. Unlike a cumulative maximum, this does not keep the bite hovering
    at the largest earlier rim height.
    """
    def gap(lift):
        q = (bottom + lift*normal - pose[:3, 3]) @ pose[:3, :3]
        r2 = (q[:, 0]/(.12*W))**2 + (q[:, 1]/(.12/1.55*W))**2
        inside = r2 < 1.
        if not inside.any(): return W
        surface = .45*(.12/1.55)*W*(1-np.sqrt(np.maximum(0, 1-r2[inside])))
        return float(np.min(q[inside, 2] - surface - .0007*W))
    if gap(0.) >= 0: return 0.
    lo, hi = 0., .2*W
    for _ in range(32):
        mid = (lo+hi)/2
        if gap(mid) < 0: lo = mid
        else: hi = mid
    if gap(hi) < -1e-6*W: raise ValueError('Bowl support not reachable along the plate normal')
    return hi


def refine_contact(kind, payload, tool, bind, state, old_tr, W):
    """Return a generic action trajectory and explicit acquisition event graph."""
    n = unit(state['T_plate'][:3, 2]); count = len(old_tr['poses_camera'])
    attached = np.flatnonzero(old_tr['load_attached']); previous_detach = int(attached[0])
    C = old_tr['poses_camera'][previous_detach].copy()
    E = old_tr['poses_camera'][-1].copy(); entry = old_tr['poses_camera'][0].copy()
    tangent = unit(C[:3, 0] - n*np.dot(n, C[:3, 0]))
    vertices = payload['vertices_source']; details = {}
    if kind == 'spoon':
        canonical=apply(np.linalg.inv(bind['poses_camera'][-1]),tool['vertices'])
        C,E,corridor=spoon_entry_corridor(C,canonical,payload,state,W)
        entry=C.copy()
        entry[:3,3]=entry_point(C,-C[:3,0],n,W,state['intrinsics'],state['original_depth'].shape)
        tangent=unit(C[:3,0]-n*np.dot(C[:3,0],n))
        # Put the leading rim just outside the continuous bite at slide start.
        bottom = vertices[np.unique(payload['faces'][payload['bottom_faces']])]
        projected = (bottom-C[:3, 3]) @ tangent
        travel = max(.12*W - projected.min() + .012*W, .15*W)
        slide = shifted(C, -travel*tangent)
        ready = shifted(slide, .055*W*n)
        detach = 54
        separated = shifted(C, .115*W*n)
        poses = pose_curve([entry, ready, slide, C, C, separated, E, E],
                           [0, 20, 28, 50, detach, 70, 92, 96], count)
        required = np.zeros(51)
        required[28:] = [bowl_support(p, bottom, n, W) for p in poses[28:51]]
        starts = np.flatnonzero(required > .00001*W)
        first_contact = int(starts[0]) if len(starts) else 50
        lift = np.zeros(count)
        # Smooth only the contact interval under its geometric lower bound.
        # The existing jerk solver fixes the first three samples (zero initial
        # velocity/acceleration). Leave them before the first active contact.
        start = max(0, first_contact-4); end = detach
        lower = np.r_[required[start:51], np.repeat(required[-1], end-50)]/W
        lift[start:end+1] = minimum_jerk([0., lower[-1]], [0, end-start],
                                        end-start+1, lower=lower)*W
        materials = np.tile(np.eye(4), (count, 1, 1))
        materials[:detach+1, :3, 3] = lift[:detach+1, None]*n
        opening = np.zeros(count)
        extra = {}
        details = dict(slide_frames=[28, 50], support_start=first_contact,
                       entry_corridor=corridor,
                       support_lift_over_W=(lift/W).tolist(),
                       required_lift_over_W=(required/W).tolist(), slide_distance_over_W=travel/W,
                       support_model='moving rim lower bound, then settle into bowl; no cumulative maximum')
        close_end = 50; contact = first_contact
    elif kind == 'chopsticks':
        C, gap, contacts = surface_pinch(C, payload, W)
        contact = 32; close_end = 48; detach = 54
        # The stationary stick lands first. Only the opposing stick closes.
        ready = shifted(C, -.065*W*tangent + .055*W*n)
        separated = shifted(C, .12*W*n)
        poses = pose_curve([entry, ready, C, C, separated, E, E],
                           [0, 20, contact, detach, 70, 92, 96], count)
        margin = max(.04*W, .45*gap)
        opening = gap + margin*(1-smooth((np.arange(count)-contact)/(close_end-contact)))
        materials = np.tile(np.eye(4), (count, 1, 1))
        extra = dict(asymmetric_grip=np.array(True), closed_gap=np.array(gap),
                     jaw_half_height=old_tr.get('jaw_half_height', np.array(.017)))
        details = dict(close_frames=[contact, close_end], settle_frames=[close_end, detach],
                       contacts=contacts, closure='one fixed tip, one rotating stick; continuous-entity surface section')
    else:
        # Retain the established oblique fork insertion; strengthen separation
        # by clearing vertically before any lateral carrying motion.
        contact = 32; close_end = previous_detach; detach = previous_detach
        separated = shifted(C, .115*W*n)
        poses = old_tr['poses_camera'].copy()
        poses[detach:] = pose_curve([C, separated, E, E], [0, 18, 92-detach, 96-detach], count-detach)
        materials = old_tr['material_poses_camera'].copy()
        opening = old_tr['opening'].copy(); extra = {}
    binding = np.linalg.inv(poses[detach]) @ materials[detach]
    materials[detach:] = poses[detach:] @ binding
    # Geometric clearance is a state variable, not a fade/shrink of the bite.
    centroid = vertices.mean(0)
    displacement = np.array([(apply(T, centroid[None])[0]-centroid) @ n for T in materials])
    acquired = smooth((np.arange(count)-contact)/max(1, close_end-contact))
    separation = np.clip((displacement-displacement[detach])/(.06*W), 0, 1)
    separation[:detach] = 0
    tr = dict(poses_camera=poses, material_poses_camera=materials, opening=opening,
              load_attached=np.arange(count)>=detach, acquisition_progress=acquired,
              separation_progress=separation, source_clearance=displacement,
              contact_frame=np.array(contact), acquire_frame=np.array(close_end),
              detach_frame=np.array(detach), **extra)
    # One actual rigid binding, including at the switch: no teleport on detach.
    recovered = np.linalg.inv(poses[detach:]) @ materials[detach:]
    report = dict(schema='foodstateedit.contact_action.v2', kind=kind,
        events=dict(contact=contact, acquired=close_end, detach=detach,
                    separated=int(np.flatnonzero(separation>=.999)[0]) if np.any(separation>=.999) else None),
        phases=['approach', 'acquire', 'settle', 'clear_source', 'carry'],
        constant_binding_error=float(np.max(np.abs(recovered-binding))),
        source_entity_vertices_unchanged=True, details=details,
        limits=['Geometric contact on inferred single-view shape; no calibrated forces',
                'A video model can still deviate from these conditions'])
    assert report['constant_binding_error'] < 1e-10
    assert np.all(np.isfinite(materials)) and np.all(np.isfinite(poses))
    return tr, report
