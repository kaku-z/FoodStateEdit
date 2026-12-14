"""Select a camera-feasible lift for the actual grasp, before committing to wrist rotation."""
import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from .wrist_lift import acquired,minimum_margin,unit,solid_center,project,arcs,smooth
from ..video.contour_render import raster_depth_normal


def load_preview(cam,distance):
    """Nominal food translation for comparing closing forces before a tool is bound."""
    n=cam['axes'][:,2]
    W=cam['W']
    K=cam['K']
    X0=solid_center(cam['food'])/W
    uv=project(X0,K)
    r=np.sqrt(cam['target'].sum()/np.pi)
    a,d=np.meshgrid(np.arange(0.,360.,5.),np.linspace(2.4*r,3.6*r,7))
    goal=uv+d.reshape(-1,1)*np.c_[np.cos(np.deg2rad(a.ravel())),np.sin(np.deg2rad(a.ravel()))]
    mask=np.all((goal>r+18)&(goal<[640-r-18,480-r-18]),axis=1)
    goal=goal[mask]
    assert len(goal)>0,'no projected landing area large enough for nominal motion'
    q=np.c_[goal,np.ones(len(goal))]@np.linalg.inv(K).T
    height=.24
    X=q*((X0@n+height)/(q@n))[:,None]
    x,y=np.floor(goal).astype(int).T
    cost=np.linalg.norm(X-X0,axis=1)+.2*np.maximum(1-distance[y,x]/r,0.)+.12*(goal[:,1]-uv[1])/r
    i=int(np.argmin(cost))
    T=np.repeat(np.eye(4)[None],33,axis=0)
    T[15:,:3,3]=W*smooth(np.arange(18)/16.)[:,None]*(X[i]-X0)
    assert np.allclose(T[31],T[32]) and np.allclose(T[15],np.eye(4))
    return T


def destination(cam,data,distance):
    P,M,X0,A,B,H,g,mesh=data
    K,W,kind=cam['K'],cam['W'],cam['kind']
    n=cam['axes'][:,2]
    target=cam['target']
    assert distance.shape==target.shape==(480,640)
    radius=np.sqrt(target.sum()/np.pi)
    initial=P[:3,:3]
    hand0=initial@g
    back=unit(hand0-n*(n@hand0))
    start=project(X0,K)
    # Endpoint space includes turning toward the lens while retaining the grip
    # on the right, useful when the selected piece is already near the right rim.
    u=qmc.Sobol(6,seed=37).random_base2(16)
    a=u[:,0]*2*np.pi
    length=2.05*radius+(220.-2.05*radius)*u[:,1]
    goal=start+length[:,None]*np.c_[np.cos(a),np.sin(a)]
    h=.215+.12*u[:,2]
    yaw=(u[:,3]-.5)*80.
    span={'fork':(-39.,-1.,30.),'spoon':(-13.,2.,6.),'chopsticks':(-25.,5.,38.)}[kind]
    pitch=span[0]+u[:,4]*(span[1]-span[0])
    roll=(u[:,5]*2-1.)*span[2]
    R=Rotation.from_rotvec(np.deg2rad(yaw)[:,None]*n).as_matrix()@initial
    R=R@Rotation.from_euler('YX',np.c_[pitch,roll],degrees=True).as_matrix()
    q=np.c_[goal,np.ones(len(h))]@np.linalg.inv(K).T
    assert np.max(q@n)<0.
    X=q*((X0@n+h)/(q@n))[:,None]
    hand=X+R@g
    pull=hand-(X0+hand0)
    out=pull@back
    ok=(np.linalg.norm(pull,axis=1)<.53)&(pull@n>.02)&(out>.015)&(np.linalg.norm(X-X0,axis=1)<.50)
    ok&=np.all((goal>18.)&(goal<[622.,462.]),axis=1)
    tool=mesh['vertices']/W-A
    hull=tool[ConvexHull(tool).vertices]
    face=B[ConvexHull(B).vertices]
    work=np.vstack([face,H])
    ids=np.flatnonzero(ok)
    depth=(R[ids,2,:]@hull.T).min(1)+X[ids,2]
    ids=ids[depth>.05]
    assert len(ids)>0,('wrist reach too short',kind)
    if kind=='chopsticks':
        from .swept_pinch import axes
        handles=axes(mesh,W)-A
    else:
        handles=np.array([[[-.18,0.,.01],[-.62,0.,.04]]])-A
    # Both sticks, or the handle centreline, must leave on the right.
    seg=handles.reshape(-1,3)@R[ids].transpose(0,2,1)+X[ids,None]
    assert seg[:,:,2].min()>0.
    uv=project(seg,K).reshape(len(ids),len(handles),2,2)
    p0,p1=uv[:,:,0],uv[:,:,1]
    dx=p1[:,:,0]-p0[:,:,0]
    assert np.isfinite(dx).all()
    ok=(dx>0.).all(1)&(p1[:,:,0]>644.).all(1)
    ids=ids[ok]
    y=p0[ok,:,1]+(640.-p0[ok,:,0])*(p1[ok,:,1]-p0[ok,:,1])/dx[ok]
    ok=((y>22)&(y<458)).all(1)
    if kind=='chopsticks':
        ok&=y[:,1]-y[:,0]>7.
    ids=ids[ok]
    assert len(ids)>0,('no right-hand exit',kind)
    sdf=cv2.distanceTransform((~target).astype('uint8'),2,5)
    costs=[]
    for j in range(0,len(ids),384):
        z=ids[j:j+384]
        screen=project(work@R[z].transpose(0,2,1)+X[z,None],K)
        margin=minimum_margin(screen,640,480)
        locs=np.flatnonzero(margin>=18)
        i=z[locs]
        x,y=screen[locs].astype(int).transpose(2,0,1)
        off=sdf[y,x].min(1)
        behind=(distance[y[:,:len(face)],x[:,:len(face)]]<1.5).mean(1)
        effort=.13*(yaw[i]/30.)**2+.10*(roll[i]/span[2])**2+.1*((pitch[i]-.5*sum(span[:2]))/(span[1]-span[0]))**2
        cost=(1.9*behind+.13*((h[i]-.29)/.046)**2+.12*((length[i]-150)/80.)**2+effort
             +.25*np.maximum(0.,1.-margin[locs]/56.)+.4*np.maximum(0.,1.-off/radius)
             +.22*np.maximum(0.,1.-out[i]/.125)+.18*np.sin(a[i])+.13*(1.-np.cos(a[i])))
        costs.extend((float(e),int(ii),float(m)) for ii,m,e,gap in zip(i,margin[locs],cost,off,strict=True) if gap>3.)
    assert costs,('no endpoint clears load, working end and plate',kind,len(ids))
    best=np.inf
    checked=0
    tested=0
    no_arc=0
    for lower,i,margin in sorted(costs):
        if lower>=best:
            break
        f=raster_depth_normal(X[i]+B@R[i].T,cam['food']['faces'],K,640,480)[0]
        t=raster_depth_normal(X[i]+tool@R[i].T,mesh['faces'],K,640,480)[0]
        if np.isfinite(np.minimum(f,t)[target]).any():
            continue
        visibility=float((f<t).sum()/np.isfinite(f).sum())
        if visibility<.54:
            continue
        checked+=1
        score=lower+.55*(1.-visibility)
        if score<best:
            tested+=1
            # The lowest-cost endpoint can have no collision-free wrist arc.
            rec=dict(heading_deg=float(yaw[i]),roll_deg=float(roll[i]),pitch_change_deg=float(pitch[i]),
                height=float(h[i]),goal=goal[i].tolist(),margin_px=margin,visibility=visibility,
                withdrawal=float(out[i]),feasible_hull=len(costs),cost=float(score))
            for path,details in arcs(cam,data,X[i],R[i],rec):
                best=score
                selected=path,details
                break
            else:
                no_arc+=1
    print('endpoints tested, no feasible arc',tested,no_arc,flush=True)
    assert np.isfinite(best),('no visible endpoint with a feasible wrist arc',kind,checked,tested,no_arc)
    path,rec=selected
    return path,dict(rec,visible_options=checked,checked_paths=tested,blocked_paths=no_arc)


def along_path(cam,path):
    from .swept_pinch import axes
    F=[path(t) for t in np.linspace(15.,32.,273)]
    K=cam['K']
    rods=axes(F[0][0],cam['W'])*cam['W']
    P=np.stack([pose for _,pose,_ in F])
    uv=project(rods.reshape(-1,3)@P[:,:3,:3].transpose(0,2,1)+P[:,None,:3,3],K).reshape(len(F),2,2,2)
    a,b=uv[:,:,0],uv[:,:,1]
    assert np.all(b[:,:,0]>644) and np.all(b[:,:,0]>a[:,:,0])
    edge=a[:,:,1]+(640-a[:,:,0])*(b[:,:,1]-a[:,:,1])/(b[:,:,0]-a[:,:,0])
    gap=edge[:,1]-edge[:,0]
    assert edge.min()>22. and edge.max()<458. and gap.min()>7.,(edge.min(),edge.max(),gap.min())
    return float(gap.min())


def withdraw(cam,engage,distance):
    data=acquired(cam,*engage(15.))
    path,record=destination(cam,data,distance)
    def complete(t):
        return path(t) if t>=15. else engage(t)
    return complete,record
