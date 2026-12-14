"""Trade ambiguity reduction against true-surface parallax. Fork motion only.
Keep the admission criteria and output convention in solve_ray_motion, with just one prescribed rotation.
"""
from solve_ray_motion import (np,load,read,save,Path,sha,validate,prepare,calibrated_scene,
    motion_state,movement,T35,T61,DATA,curve,solid_center,project,triangle_volume,
    ConvexHull,raster_depth_normal,reach_points,minimum_margin,cv2,sys,ray_system)
from ray_lift import endpoints,source_rays
from scipy.optimize import brentq


def balance(cam,path,prior):
    K=cam['K']
    a,b,w=source_rays(cam['food'],K)
    r=a/a[:,2,None]
    c=np.linalg.solve(r.T@(w[:,None]*r),r.T@(w/a[:,2]))
    assert np.min(r@c)>0.
    flat=r/(r@c)[:,None]
    assert np.max(abs(project(a,K)-project(flat,K)))<1.e-7
    theta=np.array(prior['theta'])
    def energy(u):
        M=path(T35[1:31],u*theta)[1]
        observed=endpoints(a,M,K)
        return np.stack([((observed-endpoints(p,M,K))**2).sum(-1)@w for p in (b,flat)])
    (d0,l0),(d1,l1)=[energy(x).mean(1) for x in (0.,1.)]
    assert d0>d1>0. and l0>l1>0.
    assert max(abs(np.sqrt(d0)-prior['pre']['rms_px']),abs(np.sqrt(d1)-prior['post']['rms_px']))<1.e-6
    def utility(u):
        d,l=energy(u).mean(1)
        return (d0-d)/(d0-d1),l/l0
    def excess(u):
        x,y=utility(u)
        return x-y
    eta=brentq(excess,0.,1.,xtol=1.e-8)
    scores=utility(eta)
    assert abs(scores[0]-scores[1])<1.e-6
    assert 0.<eta<1. and min(scores)>l1/l0
    e=energy(eta)
    assert d1<e[0].mean()<d0 and l1<e[1].mean()<l0
    assert np.sqrt(e[0,-1])<prior['pre']['end_px']
    q=np.linspace(0.,1.,17)
    table=np.array([utility(u) for u in q])
    assert np.min(np.diff(table[:,0]))>0. and np.max(np.diff(table[:,1]))<0.
    return eta*theta,dict(eta=float(eta),gain=float(scores[0]),retained=float(scores[1]),
         inverse_plane=c.tolist(),knots=q.tolist(),utilities=table.tolist(),
         old=np.sqrt([d0,l0]).tolist(),ray=np.sqrt([d1,l1]).tolist(),balanced=np.sqrt(e.mean(1)).tolist(),
         series_px=np.sqrt(e).tolist())


def solve(cam,s,tool,m,rec,folder,theta):
    W,K,F,n=cam['W'],cam['K'],cam['food'],cam['axes'][:,2]
    kind=cam['kind']
    path=curve(cam,m,rec)
    q,G,g,score=ray_system(cam,path)
    before=score(np.zeros(3))
    P0,M0,C0=path(T61,np.zeros(3))
    baseline=movement(P0,W)
    assert kind=='fork'
    H=reach_points(kind,tool,W)
    v=F['vertices_source']
    hull=v[ConvexHull(v).vertices]
    V=tool['vertices']
    T=V[ConvexHull(V).vertices]
    rod=np.array([[[-.18,0.,.01],[-.62,0.,.04]]])
    def apply(P,local):
        return local@P[:,:3,:3].transpose(0,2,1)+P[:,None,:3,3]
    def visible(P,M):
        f=raster_depth_normal(v@M[:3,:3].T+M[:3,3],F['faces'],K,640,480)[0]
        t=raster_depth_normal(V@P[:3,:3].T+P[:3,3],tool['faces'],K,640,480)[0]
        assert np.isfinite(f).any() and np.isfinite(t).any()
        return float((f<t).sum()/np.isfinite(f).sum()),int(np.isfinite(np.minimum(f,t))[cam['target']].sum())
    vis0,left=visible(P0[-1],M0[-1])
    assert left==0 and abs(vis0-rec['visibility'])<.002
    wrist=P0[0,:3,:3]@np.array([-.45,0.,.03])+P0[0,:3,3]/W
    back=wrist-C0[0]/W
    back=back-n*(back@n)
    back/=np.linalg.norm(back)
    settings=dict(q=q.tolist(),G=G.tolist(),g=g.tolist(),pre=before,old_motion=baseline,old_visibility=vis0)
    save(folder/'tangent.json',settings)
    def test(theta):
        P,M,C=path(T61,theta)
        assert np.array_equal(C,C0)
        effort=movement(P,W)
        if effort['wrist_jerk']>1.25*baseline['wrist_jerk'] or effort['angular_peak']>1.15*baseline['angular_peak']:
            return 'jerk'
        pull=P[-1,:3,:3]@np.array([-.45,0.,.03])+P[-1,:3,3]/W-wrist
        if not (np.linalg.norm(pull)<.53 and pull@n>.02 and pull@back>.015):
            return 'reach'
        handle=project(apply(P,rod.reshape(-1,3)*W),K).reshape(len(P),len(rod),2,2)
        a,b=handle[:,:,0],handle[:,:,1]
        a,b=a[-1:],b[-1:]
        if np.any(b[:,:,0]<=644) or np.any(b[:,:,0]<=a[:,:,0]):
            return 'handle'
        y=a[:,:,1]+(640-a[:,:,0])*(b[:,:,1]-a[:,:,1])/(b[:,:,0]-a[:,:,0])
        if y.min()<=22 or y.max()>=458:
            return 'exit'
        head=apply(P,H)
        item=apply(M,hull)
        full=apply(P,T)
        if full[...,2].min()<=.05*W or ((full-cam['origin'])@n).min()<=0 or ((item-cam['origin'])@n).min()<-1.e-7*W:
            return 'clearance'
        margin=minimum_margin(project(np.concatenate([item,head],axis=1),K),640,480)
        if margin.min()<17. or margin[-1]<18.:
            return 'framing'
        vis,left=visible(P[-1],M[-1])
        if left or vis<max(.54,vis0-.025):
            return 'visibility'
        after=score(theta)
        if after['cost']>=before['cost'] or after['end_px']>=before['end_px']:
            return 'actual cost'
        return dict(post=after,visibility=vis,margin_px=float(margin.min()),motion=effort,
                    angle_deg=float(np.rad2deg(np.linalg.norm(theta))),theta=theta.tolist())
    result=test(theta)
    assert isinstance(result,dict),result
    return dict(result,**settings,rejected={},candidates=1)


def experiment(src,base,out):
    kind=read(base/'request.json')['kind']
    keys,x,s,target=prepare(src,kind,out)
    info=read(base/'complete.json')
    assert info['tool']==kind and info['request']==keys
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    assert np.array_equal(cam['target'],x['target'])
    m=load(base/'motion.npz')
    tool=motion_state(m,30)[0]
    rec=read(base/'withdraw.json')
    ref=DATA/'ray1'/base.name
    prior=read(ref/'orientation.json')
    assert prior['old_sha256']==sha(base/'motion.npz') and prior['new_sha256']==sha(ref/'motion.npz')
    path=curve(cam,m,rec)
    theta,record=balance(cam,path,prior)
    save(out/'frontier.json',record)
    result=solve(cam,s,tool,m,rec,out,theta)
    result['parent']=sha(ref/'orientation.json')
    print('eta',record['eta'],'utilities',record['gain'],record['retained'],flush=True)
    P,M,C=path(T35,np.array(result['theta']))
    new={k:v.copy() for k,v in m.items()}
    delta=float(np.abs(P-m['poses_camera'][30:]).mean())
    changed=float(abs(P[1:]-load(ref/'motion.npz')['poses_camera'][31:]).mean())
    assert delta>0 and np.isfinite(delta) and changed>0.
    result['vs_ray_delta_l1']=changed
    print('vs ray pose delta_l1',changed,flush=True)
    new['poses_camera'][31:]=P[1:]
    new['material_poses_camera'][31:]=M[1:]
    motion,test=validate([motion_state(new,i) for i in range(65)],cam)
    food=s['model']
    center=solid_center(food)
    c_new=M[:,:3,:3]@center+M[:,:3,3]
    dc=float(np.max(np.abs(c_new-C))/cam['W'])
    assert dc<1.e-8 and test['bind_frame']==30
    volume=triangle_volume(food['vertices_source'],food['faces'])
    assert volume>0.
    ev=max(abs(triangle_volume(food['vertices_source']@R[:3,:3].T+R[:3,3],food['faces'])/volume-1) for R in M)
    assert ev<1.e-8
    np.savez_compressed(out/'motion.npz',**motion)
    result.update(binding=test,relative_volume_error=float(ev),max_center_error_W=dc,
            pose_delta_l1=delta,old_sha256=sha(base/'motion.npz'),new_sha256=sha(out/'motion.npz'))
    save(out/'orientation.json',result)
    print(base.name,'RMS px',result['pre']['rms_px'],'->',result['post']['rms_px'],
        'degrees',result['angle_deg'],'pose delta_l1',delta,'rejected',result['rejected'],flush=True)

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    cv2.setNumThreads(1)
    experiment(*(Path(x) for x in sys.argv[1:]))
