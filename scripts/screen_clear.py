"""Move the bite off a confusing background, compensating the new viewing ray."""
from solve_ray_motion import (Counter,sys,Path,np,cv2,read,load,save,sha,prepare,validate,
    curve,calibrated_scene,project,reach_points,minimum_margin,raster_depth_normal,ConvexHull,
    solid_center,triangle_volume,budget_test,movement,axes,plan_obstacles,motion_state,T61,T35,DATA)
from ray_lift import smooth,source_rays
from scipy.ndimage import gaussian_filter


def likelihood(rgb,mask):
    assert rgb.dtype==np.uint8 and rgb.shape==(480,640,3)
    lab=cv2.cvtColor(rgb.astype('float32')/255,cv2.COLOR_RGB2Lab)
    bins=np.floor((lab+[0.,128.,128.])/[5.,4.,4.]).astype(np.int32)
    assert np.all((bins>=0)&(bins<[21,64,64]))
    core=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
    hist=np.zeros((21,64,64))
    np.add.at(hist,tuple(bins[core].T),1./core.sum())
    density=gaussian_filter(hist,[1.6,1.4,1.4])[tuple(bins.transpose(2,0,1))]
    ref=np.median(density[core])
    assert ref>0 and np.isfinite(density).all()
    prob=density/(density+.25*ref)
    return cv2.GaussianBlur(prob,(0,0),2.5)


def align(X,Y):
    unit=lambda z:z/np.linalg.norm(z,axis=-1,keepdims=True)
    a,b=unit(X),unit(Y)
    w=np.cross(a,b)
    dot=(a*b).sum(-1)
    assert dot.min()>.65
    skew=np.cross(np.eye(3),w[...,None,:])
    D=np.eye(3)+skew+skew@skew/(1.+dot[...,None,None])
    assert np.max(abs((D@a[...,None])[...,0]-b))<1.e-8
    return D


def translated(base,theta):
    def at(t,shift):
        P,M,X=base(t,theta)
        Y=X+smooth(np.atleast_1d(t))[:,None]*shift
        B=align(X,Y)
        Q,N=P.copy(),M.copy()
        for S,V in ((P,Q),(M,N)):
            V[:,:3,:3]=B@S[:,:3,:3]
            V[:,:3,3]=Y+(B@(S[:,:3,3]-X)[:,:,None])[:,:,0]
        return Q,N,Y
    return at


def weights(labels,r):
    band=np.ceil(.22*r)
    rows=[]
    for lab in labels:
        m=lab==1
        dist=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5)
        inside=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
        ring=(dist>0)&(dist<=band)
        shell=ring&(lab==0)
        border=m&(inside<=band)
        assert ring.any() and border.any()
        access=shell.sum()/ring.sum()
        w=.5*shell/ring.sum()+.25*access*(border/border.sum()+m/m.sum())
        assert abs(w.sum()-access)<1.e-8
        y,x=np.nonzero(m|ring)
        b=np.s_[y.min():y.max()+1,x.min():x.max()+1]
        rows.append((w[b].astype('float32'),np.array([x.min(),y.min()])))
    return rows


def suggestions(cam,path,labels,photo):
    mask=cam['target']
    K,W,n=cam['K'],cam['W'],cam['axes'][:,2]
    r=(mask.sum()/np.pi)**.5
    colour=likelihood(photo,mask)
    steps=np.array([48,54,60])
    u=(steps-30)/30.
    _,_,C=path(u,np.zeros(3))
    screens=project(C[-1],K)
    x,y=np.meshgrid(np.arange(-33,34),np.arange(-33,34))
    dv=np.c_[x.ravel(),y.ravel()]*4.
    rays=np.c_[dv+screens,np.ones(len(dv))]@np.linalg.inv(K).T
    assert np.max(rays@n)<0.
    dx=rays*((C[-1]@n)/(rays@n))[:,None]-C[-1]
    ok=np.linalg.norm(dx,axis=1)<.23*W
    dx=dx[ok]
    assert np.max(abs(dx@n))<W*1.e-8
    delta=project(C[:,None]+smooth(u)[:,None,None]*dx[None],K)-project(C,K)[:,None]
    priors=np.array([.18,.27,.55])
    pm=colour.astype('float32')
    approx=np.zeros(len(dx))
    for (kernel,offset),vec,wt in zip(weights(labels[steps],r),delta,priors,strict=True):
        cost=cv2.matchTemplate(pm,kernel,cv2.TM_CCORR)
        coords=(offset+vec).astype('float32')[:,None,:]
        approx+=wt*cv2.remap(cost,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=4.)[:,0]
    regular=.084*(np.linalg.norm(dx,axis=1)/W/.15)**2
    order=np.argsort(approx+regular)
    return dx[order],colour,u,priors,r,regular[order],approx[order]


def apply(P,points):
    return points@P[:,:3,:3].transpose(0,2,1)+P[:,None,:3,3]


def search(cam,s,m,tool,path,labels,photo,out):
    K,W,F,n=cam['K'],cam['W'],cam['food'],cam['axes'][:,2]
    kind=cam['kind']
    v=F['vertices_source']
    V=tool['vertices']
    hull=v[ConvexHull(v).vertices]
    body=V[ConvexHull(V).vertices]
    H=reach_points(kind,tool,W)
    dx,lik,u,weights_t,r,reg,approx=suggestions(cam,path,labels,photo)
    P0,M0,X=path(T61,np.zeros(3))
    entry=movement(P0,W)
    assert np.max(abs(P0[::2]-m['poses_camera'][30:61]))<1.e-8
    wrist=P0[0,:3,:3]@np.array([-.45,0.,.03])+P0[0,:3,3]/W
    direction=wrist-X[0]/W
    direction-=n*(direction@n)
    direction/=np.linalg.norm(direction)
    def raster(P,M):
        f=raster_depth_normal(v@M[:3,:3].T+M[:3,3],F['faces'],K,640,480)[0]
        t=raster_depth_normal(V@P[:3,:3].T+P[:3,3],tool['faces'],K,640,480)[0]
        assert np.isfinite(f).any() and np.isfinite(t).any()
        return np.where(f<t,1,2*np.isfinite(t)).astype('uint8'),float((f<t).sum()/np.isfinite(f).sum())
    def risk(planes):
        v=[]
        for w,(x,y) in weights(planes,r):
            v.append(float((lik[y:y+w.shape[0],x:x+w.shape[1]]*w).sum()))
        return dict(score=float(weights_t@v),per_frame=v)
    before=risk(labels[[48,54,60]])
    zero=int(np.argmin(np.linalg.norm(dx,axis=1)))
    assert np.linalg.norm(dx[zero])<1.e-7*W and abs(approx[zero]-before['score'])<.0001
    old,visible=raster(P0[-1],M0[-1])
    assert not old[cam['target']].any()
    pre=dict(before=before,start_motion=entry,start_visibility=visible,proposals=len(dx),
             predicted_gain=before['score']-float(approx[0]+reg[0]))
    save(out/'field.json',pre)
    if kind!='fork':
        pressure=budget_test(cam,tool,m,out)
        if read(out/'force_before.json')['infeasible']:
            return dict(pre,status='original_force_infeasible')
    chop=kind=='chopsticks'
    if chop:
        rod=axes(tool,W)
        gap=plan_obstacles(cam,s)
    else:
        rod=np.array([[[-.18,0.,.01],[-.62,0.,.04]]])
    counts=Counter()
    a,b,w=source_rays(F,K)
    def dist(B):
        d=project(apply(B,a),K)-project(apply(B,b),K)
        return float(np.sqrt(np.mean((d*d).sum(2)@w)))
    uncertainty=dist(M0[2::2])

    def test(d,penalty):
        P,M,C=path(T61,d)
        effort=movement(P,W)
        if effort['wrist_jerk']>1.25*entry['wrist_jerk'] or effort['angular_peak']>1.15*entry['angular_peak']:
            return 'jerk'
        pull=P[-1,:3,:3]@np.array([-.45,0.,.03])+P[-1,:3,3]/W-wrist
        if not (np.linalg.norm(pull)<.53 and pull@n>.02 and pull@direction>.015):
            return 'reach'
        if project(C[-1],K)[0]<project(C[0],K)[0]:
            return 'withdrawal'
        handle=project(apply(P,rod.reshape(-1,3)*W),K).reshape(len(P),len(rod),2,2)
        start,end=handle[:,:,0],handle[:,:,1]
        if not chop:
            start,end=start[-1:],end[-1:]
        if np.any(end[:,:,0]<=644) or np.any(end[:,:,0]<=start[:,:,0]):
            return 'handle'
        y=start[:,:,1]+(640-start[:,:,0])*(end[:,:,1]-start[:,:,1])/(end[:,:,0]-start[:,:,0])
        if y.min()<=22 or y.max()>=458 or (chop and (y[:,1]-y[:,0]).min()<=7):
            return 'exit'
        head=apply(P,H)
        item=apply(M,hull)
        full=apply(P,body)
        if full[...,2].min()<=.05*W or ((full-cam['origin'])@n).min()<=0 or ((item-cam['origin'])@n).min()<-1.e-7*W:
            return 'clearance'
        margin=minimum_margin(project(np.concatenate([item,head],axis=1),K),640,480)
        if margin.min()<17. or margin[-1]<18.:
            return 'framing'
        lab,vis=raster(P[-1],M[-1])
        if lab[cam['target']].any() or vis<max(.54,visible-.025):
            return 'visibility'
        planes=[raster(P[i],M[i])[0] for i in [36,48]]+[lab]
        after=risk(planes)
        if after['score']+penalty+.02>=before['score'] or after['per_frame'][-1]>before['per_frame'][-1]:
            return 'weak separation'
        q=dist(M[2::2])
        if q>1.10*uncertainty:
            return 'ray budget'
        if chop:
            poses=path(np.linspace(0.,1.,481),d)[0]
            if np.min([gap(vv,rod) for vv in poses])<=0:
                return 'neighbour'
        if kind!='fork':
            check=pressure(*path(T35,d)[:2])
            if check!='admissible':
                return check
        A=align(X,C)
        assert np.max(abs(A@P0[:,:3,:3]-P[:,:3,:3]))<1.e-8
        return dict(shift=d.tolist(),shift_W=float(np.linalg.norm(d)/W),shift_px=(project(C[-1],K)-project(X[-1],K)).tolist(),
                    visibility=vis,after=after,min_margin=float(margin.min()),motion=effort,
                    old_ray=uncertainty,new_ray=q,penalty=float(penalty))
    for d,p,risk_approx in zip(dx,reg,approx,strict=True):
        if risk_approx+p+.02>=before['score']:
            break
        result=test(d,p)
        if isinstance(result,dict):
            return dict(pre,**result,status='proposed',rejected=dict(counts))
        counts[result]+=1
    return dict(pre,status='no_displacement_meets_gain',rejected=dict(counts))


def experiment(src,old,out):
    ref=DATA/'ray1'/old.name
    prior=read(ref/'orientation.json')
    trace=read(ref/'complete.json')
    kind=trace['tool']
    keys,x,s,target=prepare(src,kind,out)
    assert keys==trace['request'] and trace['control_sha256']==sha(ref/'control.npz')
    assert prior['old_sha256']==sha(old/'motion.npz') and prior['new_sha256']==sha(ref/'motion.npz')
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    m=load(ref/'motion.npz')
    tool=motion_state(m,30)[0]
    path=translated(curve(cam,load(old/'motion.npz'),read(old/'withdraw.json')),np.array(prior['theta']))
    labels=np.load(ref/'control.npz')['labels']
    result=search(cam,s,m,tool,path,labels,x['photo'],out)
    print(old.name,result,flush=True)
    save(out/'screen.json',result)
    if result['status']=='proposed':
        P,M,C=path(T35,np.array(result['shift']))
        new={k:v.copy() for k,v in m.items()}
        delta=float(np.abs(P-m['poses_camera'][30:]).mean())
        assert delta>0 and np.isfinite(delta)
        new['poses_camera'][31:]=P[1:]
        new['material_poses_camera'][31:]=M[1:]
        motion,test=validate([motion_state(new,i) for i in range(65)],cam)
        food=s['model']
        center=solid_center(food)
        dc=np.max(abs(M[:,:3,:3]@center+M[:,:3,3]-C))/cam['W']
        assert dc<1.e-8 and test['bind_frame']==30
        volume=triangle_volume(food['vertices_source'],food['faces'])
        assert volume>0
        ev=max(abs(triangle_volume(food['vertices_source']@R[:3,:3].T+R[:3,3],food['faces'])/volume-1) for R in M)
        assert ev<1.e-8
        np.savez_compressed(out/'motion.npz',**motion)
        result.update(binding=test,relative_volume_error=float(ev),max_center_error_W=float(dc),
            pose_delta_l1=delta,old_sha256=sha(ref/'motion.npz'),new_sha256=sha(out/'motion.npz'))
        save(out/'orientation.json',result)
        print('actual pose delta_l1',delta,flush=True)
    else:
        assert result['status'] in ('no_displacement_meets_gain','original_force_infeasible')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    cv2.setNumThreads(1)
    experiment(*(Path(x) for x in sys.argv[1:]))
