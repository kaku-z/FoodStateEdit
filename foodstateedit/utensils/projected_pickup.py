"""Contact first, then observable transport. All grasp distances use plate widths."""
import numpy as np
from .natural_motion import apply, project, ry
from .contact_actions import smooth
from .contact_refinement import section_hits, bowl_support
from .geometry import ChopsticksSpec, SpoonSpec, chopsticks_mesh


def unit(x):
    length = np.linalg.norm(x)
    assert np.isfinite(length) and length > 1e-10
    return x / length


def pose(R, t):
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = R, t
    return P


def cross_edge(p, K, width):
    a, b = project(apply(p, np.array([[0., 0., 0.], [-.05, 0., 0.]])), K)
    dx, dy = b-a
    assert dx > 0
    return a[1] + (width-a[0])*dy/dx


def tool_axes(n, heading, pitch):
    a, b = np.deg2rad([heading, pitch])
    back = np.array([np.cos(a), np.sin(a), 0.])
    back = unit(back - n*(back@n))
    x = -np.cos(b)*back - np.sin(b)*n
    y = unit(np.cross(n, x))
    return np.column_stack([x, y, np.cross(x, y)])


def occlusion(points, depth, K, W):
    uv = np.floor(project(points,K)).astype(int)
    h,w = depth.shape
    use = (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    x,y = uv[use].T
    assert len(x)>0
    return float(np.mean(points[use,2] > depth[y,x]+.003*W))


def grasp(kind, model, mesh, state, W, distance_to_other, fork_tips, axial_depth,*,check_stroke=False):
    V, faces = model['vertices_source'], model['faces']
    K, plane, depth = state['intrinsics'], state['T_plate'], state['after_depth']
    h,w = depth.shape
    n, o = plane[:3,2], plane[:3,3]
    base = model['underside_source']
    mid = np.median(base,axis=0)
    mid -= n*((mid-o)@n)
    candidates = []
    levels=(.004,.008,.012)
    pitches={'fork':(32,44,54),'chopsticks':(34,44,54),'spoon':(10,15,19)}[kind]
    if kind=='fork' and check_stroke:
        from .formed_steel import forged_fork
        from .camera_carry import reach_points,minimum_margin
        from .prong_sections import prong_profile
        work=reach_points('fork',forged_fork(W,fork_tips)[0],W)
        thickness=np.quantile((model['top_source']-o)@n/W,.75)
        assert 0 < thickness < .5
        levels=np.unique(np.r_[levels,thickness*np.array([.27,.50,.69,.82])])
        pitches=(24,32,44,54,64)
    # A family of right-hand grips, tested on the actual continuous surface.
    for yaw in range(-54,61,6):
        for pitch in pitches:
            R = tool_axes(n,yaw,pitch)
            C = pose(R,mid)
            if kind=='fork' and check_stroke:
                heel=mid-.75*W*R[:,0]
                if heel[2]<=.04*W or project(heel,K)[0]<=project(mid,K)[0]:
                    continue
            edge = cross_edge(C,K,w)
            if not .07*h < edge < .94*h:
                continue
            cost = .17*abs(yaw-24)/60 + .16*abs(edge/h-.65)
            local = (V-mid)@R/W
            if kind == 'fork':
                for lateral in np.linspace(-.025,.025,7):
                    for inset in levels:
                        for forward in (0., .012, .024):
                            offset = lateral*R[:,1]+inset*n+forward*unit(R[:,0]-n*(n@R[:,0]))
                            p = pose(R,mid+W*offset)
                            if check_stroke:
                                if minimum_margin(project(apply(p,work),K),w,h)<18.*w/640:
                                    continue
                                lengths,exits=prong_profile(local-offset@R,faces,fork_tips)
                                d=np.asarray(lengths)
                                # No tine may start already inside or traverse a disconnected lobe.
                                if np.min(exits)<=.075 or d.max()>=.075:
                                    continue
                            else:
                                d = np.asarray(axial_depth(local-offset@R,faces,fork_tips))
                            if (d >= .015).sum() < 2:
                                continue
                            shaft = apply(p,mesh['vertices'])
                            if np.min((shaft-o)@n) < .0004*W:
                                continue
                            collision = occlusion(shaft,depth,K,W)
                            penalty = 6*collision + np.linalg.norm(offset)*3 - .20*(d>=.015).sum() - 4*np.minimum(.030,d).sum()
                            candidates.append((cost+penalty,p,0.,dict(penetration_W=d.tolist(),collision=collision)))
            elif kind == 'chopsticks':
                for x in np.linspace(-.028,.032,8):
                    for level in np.linspace(.011,.035,7):
                        z = (level-x*(R[:,0]@n))/(R[:,2]@n)
                        hit = section_hits(local,faces,x,z)
                        if hit is None:
                            continue
                        bounds, align = hit
                        gap = np.ptp(bounds)
                        if not .04 < gap < ChopsticksSpec().max_grip:
                            continue
                        shift = np.array([x,bounds.mean(),z])
                        p = pose(R,mid + R@shift*W)
                        stick = chopsticks_mesh(gap+.018,scale=W)['vertices']
                        collision = occlusion(apply(p,stick),depth,K,W)
                        # Minimize prong penetration on the first 4 cm of the shafts.
                        y = local-shift
                        band = (y[:,0]>=-.15)&(y[:,0]<0)&(np.abs(y[:,2])<.009)
                        intrusion = np.maximum(np.abs(y[band,1])-gap/2,0.).sum()/len(y)
                        penalty = 6*collision+2.5*np.linalg.norm(shift)+.5*(1-align.min())+30*intrusion
                        candidates.append((cost+penalty,p,float(gap*W),dict(normal_alignment=align.tolist(),
                            section_W=bounds.tolist(),collision=collision,shaft_intrusion_W=float(intrusion))))
            else:
                assert kind=='spoon'
                # Keep the near lip below the bite. Side-loading directions are
                # searched separately from handle direction to avoid neighbours.
                B = SpoonSpec()
                C[:3,3] += n*(.001*W-np.min((apply(C,mesh['vertices'])-o)@n))
                seated = bowl_support(C,base,n,W)
                q = (base+seated*n-C[:3,3])@R/W
                rho = (q[:,0]/B.bowl_a)**2+(q[:,1]/B.bowl_b)**2
                if (rho<1).mean()<.80:
                    continue
                pts = apply(C,mesh['vertices'])
                for side in range(-20,101,10):
                    back = -tool_axes(n,yaw+side,0)[:,0]
                    travel = np.max((base-mid)@back)-np.min((pts-mid)@back)+.009*W
                    if not .10*W < travel < .30*W:
                        continue
                    path = (pts[None]+np.linspace(0,travel,7)[:,None,None]*back).reshape(-1,3)
                    collision = occlusion(path,depth,K,W)
                    uv = np.floor(project(path,K)).astype(int)
                    x,y = uv.T
                    ok = (x>=0)&(x<w)&(y>=0)&(y<h)
                    near = np.mean(distance_to_other[y[ok],x[ok]]<1)
                    penalty = 12*collision + 4*near + .03*abs(side)/90
                    candidates.append((cost+penalty,C.copy(),0.,dict(shift=(travel*back).tolist(),
                        coverage=float((rho<1).mean()),collision=collision,near_food=float(near))))
    assert candidates, f'no valid {kind} contact geometry'
    value,P,gap,evidence = min(candidates,key=lambda c:c[0])
    assert .04*h < cross_edge(P,K,w) < .96*h
    return P,gap,dict(evidence,feasible=len(candidates),grasp_cost=float(value))


def at_height(K, uv, n, height):
    ray = np.linalg.solve(K, [*uv, 1.])
    assert ray@n < 0 and height < 0
    return ray * (height/(ray@n))


def carry_path(P, seating, V, n, W, K, dist, pitch):
    """Solve the projection and the clearance independently, then bind in SE(3)."""
    h,w = dist.shape
    center=V.mean(0)
    start=apply(seating,center)
    uv0=project(start,K)
    size=.5*np.linalg.norm(np.ptp(project(V,K),axis=0))
    anchor_local=apply(np.linalg.solve(P,seating),center)
    samples=np.linspace(0,1,17)
    travel=smooth(samples)
    height=.16*W*smooth(np.minimum(1,samples/.82))
    options=[]
    for angle in np.arange(-180,180,10):
        e=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
        for radius in [max(2.5*size,.19*h), max(2.8*size,.24*h),max(3.*size,.29*h)]:
            goal=uv0+radius*e
            length=min(goal[0],goal[1],w-goal[0],h-goal[1])
            if length<1.24*size+5:
                continue
            c=at_height(K,goal,n,start@n+height[-1])
            R=P[:3,:3]@ry(pitch)
            end=pose(R,c-R@anchor_local)
            carried=apply(end@np.linalg.solve(P,seating),V)
            uv=project(carried,K)
            if uv[:,0].max()>w-12 or uv[:,0].min()<12 or uv[:,1].max()>h-12 or uv[:,1].min()<12:
                continue
            # The carried silhouette should be distinguishable from nearby food.
            landmarks=uv0+travel[:,None]*(goal-uv0)
            x,y=landmarks.T.round().astype(int)
            crowd=np.maximum(0,1-dist[y,x]/(size+3))
            projected=project(V,K)
            separation=np.maximum(uv.min(0)-projected.max(0),projected.min(0)-uv.max(0)).max()
            if separation < 5 or not .03*h < cross_edge(end,K,w) < .97*h:
                continue
            grip=project(end[:3,3],K)
            if grip[0]>w-50:
                continue
            cost=2*crowd[-1]+1.4*crowd[5:].mean()+.4*abs(radius/h-.24)+.14*(1-e[0])+.06*e[1]
            options.append((cost,goal,crowd,separation))
    assert options, 'no projected destination with a clear source and a visible grip'
    cost,goal,crowd,separation=min(options,key=lambda row:row[0])
    poses=[]
    for u,v,z in zip(samples,travel,height,strict=True):
        centre=at_height(K,uv0+v*(goal-uv0),n,start@n+z)
        R=P[:3,:3]@ry(pitch*smooth(u))
        poses.append(pose(R,centre-R@anchor_local))
    return np.stack(poses),dict(projected_goal=goal.tolist(),target_separation_px=float(separation),
                               nearby_penalty=float(crowd[-1]),valid_endpoints=len(options))


def plan(kind, model, mesh, state, W, distance_to_other, fork_tips, axial_depth):
    C,gap,fit=grasp(kind,model,mesh,state,W,distance_to_other,fork_tips,axial_depth)
    K=state['intrinsics']
    n=state['T_plate'][:3,2]
    h,w=distance_to_other.shape
    V=model['vertices_source']
    P=np.repeat(C[None],33,axis=0)
    M=np.repeat(np.eye(4)[None],33,axis=0)
    opening=np.zeros(33)
    f=np.arange(33)
    ready,locked,bind,end=9,14,15,31
    if kind=='fork':
        approach=-.061*W*C[:3,0]
    elif kind=='spoon':
        approach=np.array(fit['shift'])
        ready=8
    else:
        assert kind=='chopsticks'
        opening=gap+.056*W*(1-smooth((f-ready)/(locked-ready)))
        approach=.5*(opening[0]-gap)*C[:3,1]
    # Boundary crossing is solved for the working end, not the wrist.
    pivot=C[:3,3]+approach
    projected=project(pivot,K)
    entry=np.array([w+(.14 if kind=='spoon' else .05)*w,
                    np.clip(cross_edge(pose(C[:3,:3],pivot),K,w),.12*h,.91*h)])
    for i in range(ready+1):
        # Start outside the field already moving. Decelerate toward the contact.
        u=smooth(.19+.81*i/ready)
        a=(u-smooth(.19))/(1-smooth(.19))
        uv=entry+a*(projected-entry)
        z=.115*W*(1-smooth(i/ready))
        P[i,:3,3]=at_height(K,uv,n,pivot@n+z)
        P[i,:3,:3]=C[:3,:3]@ry(5*(1-a))
    P[ready:locked+1,:3,3]=C[:3,3]+(1-smooth((f[ready:locked+1]-ready)/(locked-ready)))[:,None]*approach
    if kind=='spoon':
        bottom=model['underside_source']
        for i in range(ready,bind+1):
            M[i,:3,3]=bowl_support(P[i],bottom,n,W)*n
        fit['wedge_height_W']=(M[ready:bind+1,:3,3]@n/W).tolist()
    tilt={'fork':-8.,'spoon':-6.,'chopsticks':-5.}[kind]
    lift,move=carry_path(C,M[bind],V,n,W,K,distance_to_other,tilt)
    P[bind:end+1]=lift
    P[-1]=P[end]
    B=np.linalg.solve(C,M[bind])
    M[bind:]=P[bind:]@B
    rel=np.linalg.solve(P[bind:],M[bind:])
    assert np.isfinite(P).all() and np.isfinite(M).all()
    assert np.allclose(np.linalg.det(P[:,:3,:3]),1.,atol=1e-10,rtol=0)
    assert np.max(abs(rel-B))<1e-10 and np.allclose(P[locked],P[bind])
    assert np.allclose(M[locked],M[bind])
    return dict(poses_camera=P,material_poses_camera=M,opening=opening,load_attached=f>=bind),dict(
        ready=ready,locked=locked,bind=bind,finish=end,fit=fit,carry=move,
        max_relative_error=float(np.max(abs(rel-B))))
