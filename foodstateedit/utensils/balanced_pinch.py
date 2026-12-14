"""Closing a pair of tapered sticks on an entire object rather than one section."""
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation, Slerp
from .rolling_contact import solid_center
from .geometry import mesh,merge,ChopsticksSpec,WOOD
from .natural_motion import apply,project,ry
from .projected_pickup import pose,unit,tool_axes,at_height,cross_edge,occlusion
from .contact_actions import smooth


def shell(food,steps):
    v=food['vertices_source']
    a,b,c=v[food['faces']].transpose(1,0,2)
    tri=v[food['faces']]
    edges=np.vstack([np.linalg.norm(tri[:,i]-tri[:,(i+1)%3],axis=-1) for i in range(3)])
    keep=edges.max(0)>.16*edges.max()
    dense=[v,(a+b+c)/3]
    a,b,c=a[keep],b[keep],c[keep]
    for i in range(steps+1):
        for j in range(steps+1-i):
            if max(i,j,steps-i-j)<steps:
                dense.append((a*i+b*j+c*(steps-i-j))/steps)
    return np.vstack(dense)


def jaw_model(gap,sign,max_grip=ChopsticksSpec().max_grip):
    S=ChopsticksSpec()
    assert sign in (-1,1) and S.min_grip<gap<max_grip
    start=np.array([0.,sign*(gap/2+S.tip_radius),0.])
    end=np.array([-S.length,sign*S.back_half_spacing,S.back_lift*(sign>0)])
    d=end-start
    x=unit(d)
    y=unit(np.cross([0.,0.,1.],x))
    z=np.cross(x,y)
    angles=np.arange(12)*2*np.pi/12
    circle=np.cos(angles)[:,None]*y+np.sin(angles)[:,None]*z
    # Round tips let both the end and the side support the food.
    theta=np.linspace(0,np.pi*.5,5)[1:]
    v=[start-S.tip_radius*x]
    for a in theta:
        v.extend(start+S.tip_radius*(np.sin(a)*circle-np.cos(a)*x))
    v.extend(end+S.back_radius*circle)
    v.append(end)
    f=[]
    for i in range(12):
        j=(i+1)%12
        f+=[[0,1+j,1+i],[len(v)-1,1+48+i,1+48+j]]
        for k in range(4):
            u=1+k*12
            f+=[[u+i,u+j,u+j+12],[u+i,u+j+12,u+i+12]]
    return mesh(v,f,WOOD),np.stack([start,end])


def clearance(y,rods):
    """Signed distance to the two tapered shafts including their rounded ends."""
    m=[]
    for a,b in rods:
        d=b-a
        t=np.clip((y-a)@d/(d@d),0,1)
        radius=.009+.008*t
        m.append(np.linalg.norm(y-a-t[:,None]*d,axis=1)-radius)
    return np.array(m)


@njit(cache=True)
def closing(v,x,z):
    # Intersect every surface point with both sticks' reachable lateral intervals.
    # For fixed grip centre, the first contacts are the outermost interval ends.
    center=0.
    for it in range(5):
        minus=1.e10
        plus=-1.e10
        i0=-1
        i1=-1
        for i in range(len(v)):
            dx=v[i,0]-x
            if dx>.009:
                continue
            u=max(0.,-dx/.9)
            r2=(.009+.008*u)**2-max(0.,dx)**2
            y=v[i,1]
            h=v[i,2]-z
            a2=r2-h*h
            b2=r2-(h-.02*u)**2
            if a2>=0.:
                lo=(y-np.sqrt(a2)-u*(center-.03))/(1.-u)
                if lo<minus:
                    minus=lo
                    i0=i
            if b2>=0.:
                hi=(y+np.sqrt(b2)-u*(center+.03))/(1.-u)
                if hi>plus:
                    plus=hi
                    i1=i
        if min(i0,i1)<0:
            break
        center=.5*(minus+plus)
    return i0,i1,center,plus-minus-.018


def geometry_cost(score,m,com,R):
    return score


def jaw_pool(cam,rank,max_grip):
    n=cam['axes'][:,2];W=cam['W'];K=cam['K']
    C=solid_center(cam['food'])
    base=C-n*((C-cam['origin'])@n)
    raw=(shell(cam['food'],2)-base)/W
    assert np.linalg.norm(raw,axis=1).max()<.45
    assert cam['kind']=='chopsticks'
    candidates=[]
    for yaw in np.arange(-52,60,4):
        for pitch,roll in [(p,r) for p in (25,31,37,43,49,55,61) for r in (-12,-6,0,6,12)]:
            upright=tool_axes(n,yaw,pitch)
            R=upright@Rotation.from_rotvec([np.deg2rad(roll),0.,0.]).as_matrix()
            pts=raw@R
            com=(C-base)@R/W
            for a in np.linspace(-.055,.055,12):
                for height in np.linspace(.011,.045,9):
                    offset=a*unit(R[:,0]-n*(n@R[:,0]))+height*n
                    x,_,z=offset@R
                    i,j,center,gap=closing(pts,x,z)
                    if min(i,j)<0 or not .037<gap<max_grip-.007:
                        continue
                    origin=np.array([x,center,z])
                    X=base+W*(R@origin)
                    edge=cross_edge(pose(R,X),K,640)
                    if not 42<edge<443:
                        continue
                    m=pts[[i,j]]
                    section=m-origin
                    if np.max(np.abs(section[:,0]))>.052 or np.max(section[:,0])>.004:
                        continue
                    jaws=np.array([[0.,-gap/2-.009,0.],[0.,gap/2+.009,0.]])
                    centers=X+jaws@R.T*W
                    if np.min((centers-cam['origin'])@n)/W<.010:
                        continue
                    # The line of applied forces should run under the centre.
                    diff=unit(m[1]-m[0])
                    com_offset=np.linalg.norm(np.cross(com-m[0],diff))
                    axis=np.linalg.norm(section[:,[0,2]]-np.array([[-.013,0.],[-.013,0.]]))
                    reach=np.linalg.norm(m.mean(0)-com)
                    # A tangential contact on the round end can push a piece
                    # away instead of trapping it. Prefer opposing shaft sides.
                    centering=np.linalg.norm(section[:,2])/.009
                    score=(16*com_offset+9*reach+7*axis+1.9*(1.-diff[1])+.45*centering+
                        .28*abs(yaw-21)/50+.2*abs(pitch-39)/30+.18*abs(edge/480.-.65))
                    candidates.append((float(rank(score,m,com,R)),R,origin,gap,yaw,pitch,roll))
    assert candidates,'no closed jaw pair has two supports and a right hand grip'
    return base,candidates


def refine_jaws(cam,base,candidates,budget,max_grip,*,pose_indices=slice(15,None)):
    n=cam['axes'][:,2];W=cam['W'];K=cam['K']
    C=solid_center(cam['food'])
    cfg=cam['tr']
    exact=(shell(cam['food'],9)-base)/W
    final=[]
    anchor_pose=cfg['material_poses_camera']
    for cost,R,origin,_,yaw,pitch,roll in sorted(candidates,key=lambda a:a[0])[:budget]:
        pts=exact@R
        x,_,z=origin
        i,j,m,gap=closing(pts,x,z)
        assert min(i,j)>=0
        if not .037<gap<max_grip:
            continue
        origin=np.array([x,m,z])
        P=pose(R,base+W*R@origin)
        pair=[jaw_model(gap,h,max_grip) for h in (-1,1)]
        rods=np.stack([r for _,r in pair])
        dist=clearance(pts-origin,rods).min(1)
        if np.min(dist)<-.0005 or np.max(abs(dist))>.0005:
            continue
        verts=np.vstack([g['vertices'] for g,_ in pair])*W
        world=apply(P,verts)
        floor=np.min((world-cam['origin'])@n)/W
        if floor<.0005:
            continue
        collision=occlusion(world,cam['bg_depth'],K,W)
        # Check the right edge through the entire transfer. The two shafts must not cross.
        grip=rods[:,1]*W
        tip=rods[:,0]*W
        c0=apply(P,tip);c1=apply(P,grip)
        T=anchor_pose[pose_indices]
        u=project((c0@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3]).reshape(-1,3),K).reshape(-1,2,2)
        v=project((c1@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3]).reshape(-1,3),K).reshape(-1,2,2)
        if np.min(v[:,:,0])<644 or np.min(v[:,:,0]-u[:,:,0])<=0:
            continue
        y=u[:,:,1]+(v[:,:,1]-u[:,:,1])*(640-u[:,:,0])/(v[:,:,0]-u[:,:,0])
        if y.min()<22 or y.max()>458 or np.min(y[:,1]-y[:,0])<7:
            continue
        f=pts[[i,j]]
        com=(C-base)@R/W
        axis=unit(f[1]-f[0])
        off=np.linalg.norm(np.cross(com-f[0],axis))
        tip_length=np.abs(f[:,0]-x)
        dirs=rods[:,1]-rods[:,0]
        u=np.clip(((f-origin-rods[:,0])*dirs).sum(1)/(dirs*dirs).sum(1),0.,1.)
        normal=(f-origin)-(rods[:,0]+u[:,None]*dirs)
        agreement=np.array([unit(normal[0])@axis,-unit(normal[1])@axis])
        if np.min(agreement)<.70 or np.max(f[:,0]-x)>.004:
            continue
        # Tip depth and moment arm are evaluated again on the denser surface.
        total=cost+21*off+10*collision+4*np.linalg.norm(tip_length-.014)+.8*(1-axis[1])+1.5*(2-agreement.sum())
        final.append((total,P,gap,pair,dict(plate_margin_W=float(floor),axis_offset_W=float(off),
            yaw=float(yaw),pitch=float(pitch),roll=float(roll),side_contact_W=(f-origin).tolist(),
            min_gaps_W=dist.tolist(),shaft_crossing_clearance_px=float(np.min(y[:,1]-y[:,0])),
            normal_alignment=agreement.tolist(),projected_depth_overlap=float(collision),closure_candidates=len(candidates))))
    assert final,'no dense contact pair with two visible, noncrossing sticks'
    return final


def jaw_candidates(cam,rank,budget,max_grip=.155):
    base,candidates=jaw_pool(cam,rank,max_grip)
    return refine_jaws(cam,base,candidates,budget,max_grip)


def solve_jaws(cam):
    final=jaw_candidates(cam,geometry_cost,200)
    cost,P,gap,pair,record=min(final,key=lambda x:x[0])
    return P,gap,pair,dict(record,cost=float(cost),dense_candidates=len(final))


def pinch_motion(cam,select=solve_jaws,max_opening=.182):
    closed,gap,pair,record=select(cam)
    W=cam['W'];n=cam['axes'][:,2];K=cam['K']
    x=closed[:3,3];R=closed[:3,:3]
    mesh0,rod0=pair[0];mesh1,rod1=pair[1]
    grip=rod1[0]+.68*(rod1[1]-rod1[0])
    room=min(.062,max_opening-gap)
    assert room>.025
    theta=np.arcsin(room/np.linalg.norm(rod1[0]-grip))
    enter=np.array([640*1.055,np.clip(cross_edge(closed,K,640),.13*480,.89*480)])
    uv=project(x,K)
    path=cam['tr']['material_poses_camera']
    rotate=Slerp(np.arange(33),Rotation.from_matrix(path[:,:3,:3]))

    def sample(t):
        assert 0<=t<=32
        opening=(1-smooth((t-8.35)/5.65))*theta
        G=Rotation.from_rotvec(np.array([0.,0.,opening])).as_matrix()
        moving=grip+(mesh1['vertices']-grip)@G.T
        tool=merge(mesh0,dict(mesh1,vertices=moving))
        tool['vertices']*=W
        M=pose(rotate(t).as_matrix(),np.array([np.interp(t,np.arange(33),path[:,j,3]) for j in range(3)]))
        if t<9:
            v=t/9.
            s=v*(1.18+.64*v-.82*v*v)
            arc=.10*np.linalg.norm(enter-uv)*4*s*(1-s)
            aim=enter+s*(uv-enter)+np.array([0.,arc])
            P=pose(R@ry(6*(1-s)),at_height(K,aim,n,x@n+.119*W*(1-smooth(v))))
        else:
            P=M@closed
        return tool,P,M
    record.update(gap_W=float(gap),pivot=grip.tolist(),travel_deg=float(np.rad2deg(theta)),
                  closed_frame=14,stationary_jaw=0)
    return sample,record
