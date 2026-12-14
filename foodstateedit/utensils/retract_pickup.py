"""First clear the plate, then withdraw toward the original grip in the plate frame."""
import numpy as np
from .natural_motion import apply, project
from .projected_pickup import unit, cross_edge
from .contact_actions import smooth


def retract(tr, tool, target, vertices, plate, intrinsics, width, dist):
    """Change only the XYZ translation after binding. All rotations are frozen."""
    P=tr['poses_camera'].copy()
    M=tr['material_poses_camera'].copy()
    assert P.shape==M.shape==(33,4,4) and tr['load_attached'].argmax()==15
    K=intrinsics
    n=plate[:3,2]
    u=P[15,:3,0]
    grip=unit(-u+n*(u@n))
    side=np.cross(n,grip)
    assert np.allclose(grip@side,0) and np.linalg.norm(side)>.999
    h,w=dist.shape
    assert target.shape==(h,w) and target.any()
    center=vertices.mean(0)
    X=apply(M[15],center)
    uv0=project(X,K)
    R=M[15:32,:3,:3]
    V=vertices-center
    extent=np.ptp(project(vertices,K),axis=0)
    r=np.linalg.norm(extent)*.5
    anchor=apply(np.linalg.solve(P[15],M[15]),center)
    t=np.arange(17)/16
    # Normal speed peaks earlier. The horizontal shift starts after unloading the plate.
    z=.158*smooth(t/.83)
    s=smooth((t-.075)/.925)
    head=tool[tool[:,0]>=-.155*width]
    assert len(head)>4
    candidates=[]
    y0,x0=np.nonzero(target)
    for angle in range(-60,61,5):
        a=np.deg2rad(angle)
        e=np.cos(a)*grip+np.sin(a)*side
        for distance in np.arange(.08,.341,.01):
            p=X+width*(s[:,None]*distance*e+z[:,None]*n)
            uv=project(p,K)
            delta=uv[-1]-uv0
            length=np.linalg.norm(delta)
            if delta[0]<r or length<1.75*r or np.min(np.diff(uv,axis=0)@delta)<-1e-6:
                continue
            translation=p-P[15:32,:3,:3]@anchor
            exit_y=cross_edge(np.c_[P[31,:,:3],np.r_[translation[-1],1.]],K,w)
            if not .075*h<exit_y<.925*h:
                continue
            head_xy=project(head@P[31,:3,:3].T+translation[-1],K)
            if head_xy.min()<5 or head_xy[:,0].max()>w-6 or head_xy[:,1].max()>h-6:
                continue
            # The complete carried mesh must remain visible and clear the source.
            q=project(V[None]@R[[5,9,12,14,16]].transpose(0,2,1)+p[[5,9,12,14,16],None],K)
            if q.min()<7 or q[...,0].max()>w-8 or q[...,1].max()>h-8:
                continue
            xmin,ymin=q[-1].min(0)
            xmax,ymax=q[-1].max(0)
            separation=max(xmin-x0.max(),ymin-y0.max(),x0.min()-xmax,y0.min()-ymax)
            if separation<4:
                continue
            xy=project(tool[None]@P[27:32,:3,:3].transpose(0,2,1)+translation[12:,None],K)
            if np.min(xy[:,:,0].max(1))<w or np.min(xy[:,:,0])<x0.max()+2:
                continue
            x,y=q.round().astype(int).transpose(2,0,1)
            behind=np.mean(dist[y,x]<2,axis=1)
            x,y=uv.round().astype(int).T
            cover=np.maximum(0,1-dist[y,x]/(.80*r))
            # Discourage crossing other food at the end and sideways pushing.
            speed=np.linalg.norm(np.diff(uv,axis=0),axis=1)
            cost=(1.9*behind[-1]+.65*behind[1:].mean()+.90*cover[-1]+.5*cover[6:].mean()
                  +.95*(1-np.cos(a))+.65*abs(distance-.239)+.04*speed.max()/r
                  +.18*max(0.,(xmin+2*r+.05*w-w)/r))
            candidates.append((float(cost),p,translation,dict(angle=float(angle),reach_W=float(distance),
                       goal=uv[-1].tolist(),pixel_advance=delta.tolist(),right_margin=float(w-xmax),
                       separation_px=float(separation),clearance_proxy=float(1-behind[-1]))))
    assert candidates,'no feasible retreat towards hand with visible food and clear source'
    cost,path,translations,stats=min(candidates,key=lambda c:c[0])
    P[16:32,:3,3]=translations[1:]
    M[16:32,:3,3]=path[1:]-R[1:]@center
    P[32]=P[31]
    M[32]=M[31]
    for a,b in ((P,tr['poses_camera']),(M,tr['material_poses_camera'])):
        assert np.array_equal(a[:16],b[:16]) and np.array_equal(a[:,:3,:3],b[:,:3,:3])
    assert np.allclose(np.linalg.solve(P[15:],M[15:]),np.linalg.solve(P[15],M[15]))
    def toward(m):
        return float((apply(m[-1],center)-X)@grip/width)
    before=toward(tr['material_poses_camera'])
    after=toward(M)
    assert after>=.04-1e-8 and abs((path[-1]-X)@n/width-.158)<1e-9,(after,(path[-1]-X)@n/width,n@n,n@grip,stats)
    return dict(tr,poses_camera=P,material_poses_camera=M),dict(stats,solutions=len(candidates),
                objective=cost,old_grip_W=before,grip_W=after,normal_W=.158)
