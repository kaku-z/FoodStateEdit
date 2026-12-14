"""Select the pinch line by required object wrench, then solve the approach."""
import numpy as np
from .balanced_pinch import jaw_candidates,unit,shell,clearance
from .swept_pinch import axes
from .geometry import merge
from .natural_motion import apply
from .continuous_carry import carry
from .pressure_contact import squeeze,contact_law
from .support_wrench import shafts,force_cone,capacity,contact_demand
from .shaft_obstacles import closing_clearance,plan_obstacles,check_path,approach
from ..video.contour_render import raster_depth_normal
import cv2

PRESS=.08
OPENING=.252


def interface(cam,end):
    """Length of each visible contact in units of the local shaft diameter."""
    mesh=cam['food']
    W,K=cam['W'],cam['K']
    bridge=[]
    for m,P,M in end:
        x=apply(M,mesh['vertices_source'])
        rods=apply(P,m['vertices'])
        z=raster_depth_normal(x,mesh['faces'],K,640,480)[0]
        tips=rods.reshape(2,62,3)[:,37:49].mean(1)
        diameter=.018*W*K[0,0]/tips[:,2]
        assert np.all(diameter>0)
        jaw=m['faces'][:,0]//62
        assert np.all(jaw[:,None]==m['faces']//62)
        d=np.stack([raster_depth_normal(rods,m['faces'][jaw==j],K,640,480)[0] for j in range(2)])
        visible=(z<d.min(0)).astype('uint8')
        rim=(cv2.dilate(visible,np.ones((3,3),np.uint8))>visible)
        count=np.sum((d<z)&rim,axis=(1,2))
        bridge.append(count/diameter)
    L=np.stack(bridge)
    # Use the weakest contact over time. After two diameters there is
    # little advantage in occluding an even larger part of the food.
    return dict(minimum=float(L.min()),length=L.tolist(),factor=float(1.-np.exp(-L.min()/2)))


def preselect(cam,torsion,test):
    # Filter collisions before truncating by torque. The dense and swept
    # constraints below are still evaluated on the refined contacts.
    from .balanced_pinch import jaw_pool,refine_jaws
    from .projected_pickup import pose
    from .geometry import ChopsticksSpec
    spec=ChopsticksSpec()
    W=cam['W']
    base,pool=jaw_pool(cam,torsion,OPENING-.027)
    keep=[]
    clear=[]
    for row in pool:
        _,R,origin,w,*_=row
        P=pose(R,base+W*R@origin)
        a=w/2+spec.tip_radius
        b=spec.back_half_spacing
        rods=np.array([[[0.,-a,0.],[-spec.length,-b,0.]],
                       [[0., a,0.],[-spec.length, b,spec.back_lift]]])
        margin=test(P,rods).min()
        clear.append(margin)
        if margin>=.001:
            keep.append(row)
    print('clear coarse contacts',len(keep),'of',len(pool),'best margin',max(clear),flush=True)
    assert keep,('no collision-free coarse jaw pose',len(pool),max(clear))
    # Here the transport is only a force-estimation preview. The visible
    # frame exit of both rods is enforced along the final spline itself.
    return refine_jaws(cam,base,keep,1050,OPENING-.027,pose_indices=slice(15,16))


def plan(cam,test,visual,contact_image=interface,*,screen=False):
    assert cam['kind']=='chopsticks'
    W=cam['W']
    n=cam['axes'][:,2]
    tr=cam['tr']['material_poses_camera'][15:]
    gravity=(tr[:,:3,:3]@tr[0,:3,:3].T).transpose(0,2,1)@n
    def torsion(cost,points,com,R):
        axis=unit(points[1]-points[0])
        lever=np.cross(com-points[0],axis)
        return cost+180.*np.max(np.abs((gravity@R)@lever))
    # Opening varies with finger span. Keep at least .027 W of free
    # travel after entering with both shafts outside the target.
    candidates=preselect(cam,torsion,test) if screen else jaw_candidates(cam,torsion,1050,OPENING-.027)
    cloud=shell(cam['food'],13)
    trials=[]
    eligible=[]
    for j,(cost,P,width,pair,record) in enumerate(candidates):
        opening=min(.062,OPENING-width)
        if test(P,np.stack([rod for mesh,rod in pair])).min()<.001:
            trials.append(dict(index=j,rejected='neighbour_at_touch'))
            continue
        mesh=merge(pair[0][0],pair[1][0])
        mesh['vertices']*=W
        Y=apply(np.linalg.inv(P),cloud)/W
        d=clearance(Y,axes(mesh,W)).min(1)
        if np.abs(d).max()>=.0005:
            trials.append(dict(index=j,rejected='dense_gap',gap=d.tolist()))
            continue
        solve,closed,_,_,_,_=contact_law(cam,mesh,P,cloud)
        root=solve(PRESS)
        if 'reason' in root:
            trials.append(dict(index=j,rejected=root['reason'],gap=root['gap']))
            continue
        theta,dx=root['angle'],root['shift']
        safety=closing_clearance(test,P,pair,opening,theta)
        if safety<.001:
            trials.append(dict(index=j,rejected='neighbour_during_press',margin_W=float(safety)))
            continue
        grasp=closed(-theta,PRESS,dx)
        # Evaluate only the bound interval. The final trajectory uses the same
        # carry() but also solves the pre-contact approach and jaw rotation.
        transfer=carry(cam,lambda t:grasp)
        end=[transfer(t/2.) for t in range(30,65)]
        pose,load=[np.stack([entry[i] for entry in end]) for i in (1,2)]
        C,demand,points=contact_demand(cam,grasp[0],pose,load,.25)
        betas=[]
        for tolerance in (.0005,.001):
            patches=shafts(points,grasp[0],W,tolerance)
            cone=force_cone(patches,C,.4)
            betas.append([capacity(cone,b) for b in demand[::4]])
        # Geometric mean across compliance assumptions. Visibility is distinct
        # from penetration, so it scales utility but never changes feasibility.
        seen=1.-record['projected_depth_overlap']
        objective=float(np.sqrt(min(betas[0])*min(betas[1]))*seen)
        evidence={}
        if objective>0 and visual:
            evidence=contact_image(cam,end[::4])
            objective*=evidence['factor']
        if objective>0:
            print('support',j,'worst ratios',np.min(betas,1),'utility',round(objective,5),flush=True)
        trials.append(dict(index=j,gap_W=width,pressure_points=[len(p) for p,n in patches],
                        aperture_deg=[record['yaw'],record['pitch'],record['roll']],
                        fraction=betas,visible=seen,margin_W=float(safety),initial_cost=cost,
                        evidence=evidence,objective=objective))
        eligible.append((objective,-cost,j))
    rejection=[t['rejected'] for t in trials if 'rejected' in t]
    counts={reason:rejection.count(reason) for reason in sorted(set(rejection))}
    print('jaw constraints',len(candidates),counts,'eligible',len(eligible),flush=True)
    assert len(trials)==len(candidates) and eligible,('all jaw poses rejected',counts)
    score,_,best=max(eligible)
    assert score>0,('no balanced grip',len(candidates))
    cost,P,width,pair,record=candidates[best]
    return P,width,pair,dict(record,cost=cost,dense_candidates=len(candidates),
        selection=dict(frame24=list(range(30,65,4)),trial=trials,winner=best,
                       utility=score,friction=.4,tolerance_W=[.0005,.001],plate_m=.25))


def equilibrium(cam,s,visual,contact_image=interface,*,screen=False):
    test=plan_obstacles(cam,s)
    path,record=squeeze(cam,compression=PRESS,select=lambda c:plan(c,test,visual,contact_image,screen=screen),max_opening=OPENING)
    if visual:
        report=record['selection']
        g=report['trial'][report['winner']]['evidence']
        assert g['minimum']>0 and 0<g['factor']<1.
        print('grasp',report['winner'],'projected min diameter units',g['minimum'],flush=True)
    path,lift=approach(cam,s,path,lead=screen)
    # A preview for ranking contacts is not the actual withdrawal trajectory.
    # In joint mode this first test covers the full approach and press, followed
    # by a 1025-sample test on the actual path in run_joint_pickup.solve.
    clearance=check_path(cam,s,path,stop=15) if screen else check_path(cam,s,carry(cam,path))
    print('open jaw peak rise (W)',lift['peak_W'],'time',lift['peak_at'],flush=True)
    print('neighbour clearance',clearance['minimum'],clearance['time_min'],clearance['collisions'],flush=True)
    assert min(clearance['minimum'])>0.,'trajectory hits a neighbouring food column'
    return path,dict(record,neighbours=clearance,entry_above_neighbours=lift)
