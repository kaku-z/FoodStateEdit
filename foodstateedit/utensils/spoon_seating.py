"""Find a stable bowl placement under the whole item and outside food columns."""
import numpy as np
from scipy.spatial import ConvexHull
from .projected_pickup import tool_axes,pose,cross_edge
from .pressure_contact import neighbour_points
from .swept_spoon import spoon_shell
from .vertical_clearance import vertex_face
from .geometry import SpoonSpec
from .transfer_path import bowl_height


def seats(cam,s):
    # Candidate offsets are always in the plate plane. Centre a small load
    # wherever it fits, instead of forcing the bowl into adjacent pieces.
    W=cam['W']
    U,o=cam['axes'],cam['origin']
    n=U[:,2]
    foot=cam['food']['underside_source']
    mid=np.median(foot,axis=0)
    mid-=n*((mid-o)@n)
    uv=(foot-mid)@U[:,:2]/W
    hull=foot[ConvexHull(uv).vertices]
    tool=spoon_shell(W)[0]
    S=SpoonSpec()
    Q=neighbour_points(cam,s)
    K=cam['K']
    offsets=np.stack(np.meshgrid(np.arange(-5,6)*.010,np.arange(-4,5)*.008),axis=-1).reshape(-1,2)
    feasible=[]
    before=0
    overlap=[]
    for yaw in (-30,-18,-6,6,18,30,42,54):
        basis=tool_axes(n,yaw,0)[:,:2]
        for pitch in (7,11,15,19):
            R=tool_axes(n,yaw,pitch)
            z=.0002*W-np.min(tool['vertices']@(R.T@n))
            for shift in offsets:
                off=W*basis@shift
                center=mid+off+n*z
                if not 50<cross_edge(pose(R,center),K,640)<440:
                    continue
                height=bowl_height(R,center,foot,n,W).max()
                placed=(hull+height*n*W-center)@R/W
                span=np.max((placed[:,0]/S.bowl_a)**2+(placed[:,1]/S.bowl_b)**2)
                if span>=1:
                    continue
                before+=1
                vert=(tool['vertices']@R.T+center-o)@U/W
                xy=vert[:,:2]
                keep=np.all((Q[:,:2]>=xy.min(0))&(Q[:,:2]<=xy.max(0)),axis=1)
                need=vertex_face(Q[keep],vert,tool['faces'],1.)[0]
                overlap.append(need)
                if need>=-.001:
                    continue
                cost=np.linalg.norm(shift)+.015*span+.00035*abs(yaw-24)+.0006*abs(pitch-14)
                feasible.append((cost,yaw,pitch,off))
    print('tested bowl positions, fitting, clear',8*4*len(offsets),before,len(feasible),flush=True)
    assert before,'whole item exceeds the aperture of the spoon at every seat'
    assert feasible,('no full bowl position clears neighbours',before,min(overlap))
    # Keep both a good fit for each orientation and the lowest-cost alternative
    # across all offsets. Every resulting insertion is checked continuously.
    best={}
    for _,yaw,pitch,off in sorted(feasible,key=lambda r:r[0]):
        if (yaw,pitch) not in best:
            best[yaw,pitch]=off
    return [(y,p,v) for (y,p),v in best.items()]


def choose_slip(candidates,state,food,mesh,W,distance):
    """Price the finite height of the lip when it first crosses the contact patch."""
    from .swept_spoon import entering_lip
    from .transfer_path import entering
    from .vertical_clearance import separation_cam
    plane=state['T_plate']
    K=state['intrinsics']
    h,w=state['original_depth'].shape
    u=plane[:3,:3]
    n,o=u[:,2],plane[:3,3]
    tool=spoon_shell(W)[0]
    cam=dict(kind='spoon',axes=u,origin=o,W=W,mesh=mesh,food=food)
    separation=separation_cam(cam,tool)
    Q=neighbour_points(cam,dict(state=state,distance_to_other=distance))
    def interference(T):
        A=(tool['vertices']@T[:3,:3].T+T[:3,3]-o)@u/W
        lo=A[:,:2].min(0);hi=A[:,:2].max(0)
        use=np.all((Q[:,:2]>=lo)&(Q[:,:2]<=hi),axis=1)
        return vertex_face(Q[use],A,tool['faces'],1.)[0]
    best=np.inf
    screened=[]
    for cost,P,heights,meta in sorted(candidates,key=lambda x:x[0]):
        if cost>=best:
            break
        t=np.empty((16,4,4))
        t[7:15]=P
        t[15]=P[-1]
        entering(t,7,'spoon',K,n,W,w,h)
        lip=entering_lip(cam,tool,t)
        def contact(s):
            return separation(lip(s),np.eye(4))[0]
        l=6.5
        r=14.
        if contact(l)>=0. or contact(r)<=0.:
            continue
        for j in range(12):
            mid=(l+r)/2
            if contact(mid)>0.:
                r=mid
            else:
                l=mid
        # At first contact the load should pivot on the plate. A lip higher than
        # the plate contact patch would lift the whole unsupported object instead.
        jump=contact(r)
        screened.append(jump)
        if jump>=.002:
            continue
        clashes=np.array([interference(lip(z)) for z in np.arange(6.5,14.01,.25)])
        assert (np.isfinite(clashes)|np.isneginf(clashes)).all()
        intrusion=max(0.,clashes.max())
        if clashes[0]>=-.001 or clashes[-1]>=-.001 or intrusion>=.018:
            continue
        score=cost+15.*jump+13.*intrusion
        if score<best:
            best=score
            plan=P,heights,dict(meta,neighbour_cost=13.*float(intrusion),first_lip_W=float(jump),first_overlap12=r)
    print('entry paths checked',len(screened),'least lip jump',min(screened,default=None),flush=True)
    assert np.isfinite(best),('no low contact on a full seat',len(screened))
    return best,*plan
