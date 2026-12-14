"""Reparametrize the attached phase on its original 3D curve, with actual force checks."""
from lift_clock import OBS,plans,T,ROOT,time_map,read,sha,load,save,np,sys,Path
from solve_ray_motion import (prepare,calibrated_scene,validate,solid_center,curve,motion_state,movement,
                               measure,triangle_volume,project,cv2,T35)
from ray_batch import run
from rhythm_measure import first_sustained


def current(item):
    ref=Path(item['reference'])
    ori=read(ref/'orientation.json')
    assert ori['old_sha256']==sha(Path(item['base'])/'motion.npz') and ori['new_sha256']==sha(ref/'motion.npz')
    return ref,ori


def progress(geom,mask,K,M):
    p=geom['top_source']
    center=np.sqrt(mask.sum()/np.pi)
    x,y=project(p,K).astype(int).T
    ids=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)[y,x]>=.10*center
    assert ids.sum()>=24
    uv=project(p[ids]@M[:,:3,:3].transpose(0,2,1)+M[:,None,:3,3],K)
    step=np.linalg.norm(np.median(uv-uv[0],axis=1),axis=1)/center
    assert step.shape==(35,) and step[14]>.25
    ticks=np.arange(15)/24.
    def limits(h,extra):
        t=first_sustained(ticks,step[:15],h,following=extra)
        assert t is not None
        return t
    return dict(motion_R=step.tolist(),fraction=(step[[2,5,10,14]]/step[14]).tolist(),
                half=limits(.50*step[14],0),onset=limits(.10,1),
                full_half=first_sustained(np.arange(35)/24.,step,.5*step[-1],following=0))


def metrics(P,C,W):
    wrist=P[:,:3,:3]@np.array([-.45,0.,.03])+P[:,:3,3]/W
    both=np.stack([C/W,wrist],axis=1)
    vals=[]
    for k in (1,2,3):
        y=np.linalg.norm(np.diff(both,k,axis=0),axis=-1)*96**k
        vals.append((np.sqrt((y**2).mean(0)) if k==3 else y.max(0)).tolist())
    return np.array(vals)


def plan(src,old,folder):
    key=folder.name
    item,=[p for p in plans() if p['key']==key]
    assert src==Path(item['src']) and old==Path(item['base'])
    ref,trace=current(item)
    record=read(ref/'complete.json')
    tool_type=record['tool']
    assert tool_type in ['fork','chopsticks']
    keys,x,s,target=prepare(src,tool_type,folder)
    assert keys==record['request']
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    geom=s['model']
    m=load(ref/'motion.npz')
    tool=motion_state(m,30)[0]
    path=curve(cam,load(old/'motion.npz'),read(old/'withdraw.json'))
    params=folder.parent/'clock.json'
    coef=read(params)
    assert coef['rhythm_sha256']==sha(OBS) and coef['code_sha256']==sha(ROOT/'scripts/lift_clock.py')
    theta=np.array(trace['theta'])
    d=np.array(coef['d'])
    P0,M0,C0=path(T35,theta)
    P,M,C=path(time_map(T35,d),theta)
    assert max(np.abs(P0-m['poses_camera'][30:]).max(),np.abs(M0-m['material_poses_camera'][30:]).max())<1.e-8
    ix=[0,14,30,31,32,33,34]
    assert np.max(abs(P[ix]-P0[ix]))<1.e-8 and np.max(abs(M[ix]-M0[ix]))<1.e-8
    new={k:v.copy() for k,v in m.items()}
    new['poses_camera'][31:60]=P[1:30]
    new['material_poses_camera'][31:60]=M[1:30]
    delta=float(np.mean(np.abs(P[1:30]-P0[1:30])))
    assert delta>0 and np.all(np.diff(time_map(T35[:31],d))>0)
    motion,test=validate([motion_state(new,i) for i in range(65)],cam)
    assert test['bind_frame']==30 and np.array_equal(motion['load_attached'],m['load_attached'])
    W=cam['W']
    center=solid_center(geom)
    dc=np.max(np.abs(M[:,:3,:3]@center+M[:,:3,3]-C))/W
    assert dc<1.e-8
    unit=triangle_volume(geom['vertices_source'],geom['faces'])
    assert unit>0.
    error=max(abs(triangle_volume(geom['vertices_source']@R[:3,:3].T+R[:3,3],geom['faces'])/unit-1.) for R in M)
    assert error<1.e-8
    grid=np.linspace(0.,1.,121)
    phys=[]
    for u in [grid,time_map(grid,d)]:
        Q,_,X=path(u,theta)
        phys.append(metrics(Q,X,W))
    ratios=phys[1]/phys[0]
    stats=dict(peak_speed=ratios[0].tolist(),peak_acc=ratios[1].tolist(),rms_jerk=ratios[2].tolist(),
               prior=phys[0].tolist(),after=phys[1].tolist())
    save(folder/'dynamics.json',stats)
    assert np.all(ratios<np.array([[1.20],[1.45],[1.6]])),stats
    if tool_type=='chopsticks':
        for q,a,tag in [(P0,M0,'prior'),(P,M,'after')]:
            force=measure(cam,tool,q,a)
            save(folder/(tag+'_force.json'),force)
            assert force['mu']==.4 and force['budget_mg']==5. and force['h_W']==.0005
            assert force['infeasible']==[] and force['peak_required_normal_mg']<=5.,force['infeasible']
    before=progress(geom,x['target'],cam['K'],M0)
    after=progress(geom,x['target'],cam['K'],M)
    np.savez_compressed(folder/'motion.npz',**motion)
    save(folder/'orientation.json',dict(theta=trace['theta'],clock=sha(params),
         binding=test,relative_volume_error=float(error),max_center_error_W=float(dc),prior=before,new=after,
         pose_delta_l1=delta,old_sha256=sha(ref/'motion.npz'),new_sha256=sha(folder/'motion.npz')))
    print(key,before['half'],after['half'],delta,stats,flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    cv2.setNumThreads(1)
    plan(*map(Path,sys.argv[1:]))
