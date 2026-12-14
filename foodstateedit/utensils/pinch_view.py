"""Optimize wrist roll after closure, preserving the load centre and the two contacts."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import log_ndtr
from .apparent_contact import tolerance
from .shaft_obstacles import plan_obstacles
from .support_wrench import contact_demand,shafts,force_cone,capacity
from .wrist_lift import solid_center,apply,project,pose,smooth
from .swept_pinch import axes


def roll(path,center,theta,duration):
    def sample(t):
        m,P,M=path(t)
        ramp=smooth(np.clip((2*t-30)/duration,0.,1.))
        point=apply(M,center)
        R=Rotation.from_rotvec(P[:3,0]*theta*ramp).as_matrix()
        transform=pose(R,point-R@point)
        return m,transform@P,transform@M
    return sample


def capacity_curve(cam,seq):
    m=seq[0][0]
    P,M=(np.stack([u[i] for u in seq]) for i in (1,2))
    center,demand,pts=contact_demand(cam,m,P,M,.25)
    cones=[force_cone(shafts(pts,m,cam['W'],radius),center,.4) for radius in (.0005,.001)]
    return np.array([[capacity(A,b) for b in demand] for A in cones])


def plan_roll(cam,s,path):
    assert cam['kind']=='chopsticks'
    W=cam['W']
    n=cam['axes'][:,2]
    center=solid_center(cam['food'])
    gap=plan_obstacles(cam,s)
    baseline=[path(i/2) for i in range(30,65)]
    bound=capacity_curve(cam,baseline).min(1)
    assert np.min(bound)>0.
    v=cam['food']['vertices_source']
    trial=[]
    for degrees in range(-42,43,3):
        for time in ((30,) if not degrees else (22,26,30)):
            theta=np.deg2rad(degrees)
            T=time/24.
            peak=1.875*abs(theta)/T
            if peak>1.50:
                continue
            sample=roll(path,center,theta,time)
            seq=[sample(j/2) for j in range(30,65,2)]
            # Keep the grip on the right. Both tips must remain in frame and
            # the shafts must be separated where they leave it.
            tools,P,M=zip(*seq)
            rods=axes(tools[0],W)
            X=np.stack([apply(t,rods.reshape(-1,3)*W) for t in P])
            uv=project(X.reshape(-1,3),cam['K']).reshape(-1,2,2,2)
            u,g=uv[:,:,0],uv[:,:,1]
            if g[...,0].min()<644 or u[...,0].max()>=623:
                continue
            y=u[...,1]+(g[...,1]-u[...,1])*(640-u[...,0])/(g[...,0]-u[...,0])
            if not (y.min()>22 and y.max()<458 and min(y[:,1]-y[:,0])>=7):
                continue
            min_gap=min(gap(t,rods).min() for t in P)
            food=np.stack([apply(t,v) for t in M])
            if min_gap<=0 or ((food-cam['origin'])@n).min() < -1.e-7*W:
                continue
            e=tolerance(cam,seq)
            margin=np.asarray(e['clearance_px'])
            lengths=np.asarray(e['length'])
            # Expected cost under local registration uncertainty at 640x480.
            # The scale is a design choice, not a calibrated probability of success.
            loss=-log_ndtr(margin/1.25).sum(1)+.18*np.exp(-lengths/2.).sum(1)
            effort=.055*(theta/.6)**2+.015*(np.sqrt(720.)*theta/T**3/15.)**2
            trial.append(dict(degrees=degrees,duration=time,cost=float(loss.mean()+effort),
                       contact_loss=float(loss.mean()),rotation_cost=float(effort),peak_rate=float(peak),
                       min_gap=float(min_gap),end_margin=margin[-1].tolist()))
    assert trial,'no wrist motion is feasible'
    for row in sorted(trial,key=lambda x:x['cost']):
        sample=roll(path,center,np.deg2rad(row['degrees']),row['duration'])
        seq=[sample(j/2.) for j in range(30,65)]
        beta=capacity_curve(cam,seq)
        row['min_capacity']=beta.min(1).tolist()
        if (beta.min(1)>=.9*bound).all():
            break
    else:
        raise AssertionError('wrist turn sacrificed too much mechanical support')
    assert row['degrees']!=0,('selection returned identical wrist motion',row)
    drift=max(np.linalg.norm(apply(q[2],center)-apply(b[2],center)) for q,b in zip(seq,baseline,strict=True))/W
    assert drift<1.e-8
    stats=dict(parent=tolerance(cam,baseline),after=tolerance(cam,seq),candidates=trial,choice=row,
               pressure_bound=bound.tolist(),capacity=beta.tolist(),center_drift=float(drift))
    return sample,stats
