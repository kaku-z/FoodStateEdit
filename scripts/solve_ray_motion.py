"""Constrained wrist action after attachment. Development photographs only."""
from collections import Counter
import sys
from scipy.spatial import ConvexHull
from run_pickup_scene import prepare,load,read,save,sha,cv2,Path,validate,frame,calibrate,foreground,finish,Image,triangle_volume,raster_depth_normal
from run_joint_pickup import calibrated_scene
from prepare_gliding_pickup import spoon_shell,forged_fork
from ray_lift import np,Rotation,solid_center,curve,ray_system,trials,project
from com_margin import measure,contact_demand
from foodstateedit.utensils.camera_carry import reach_points,minimum_margin
from foodstateedit.utensils.swept_pinch import axes
from foodstateedit.utensils.shaft_obstacles import plan_obstacles
from foodstateedit.video.pickup_environment import chromatic_scale
from foodstateedit.video.pickup_unseen import complete_surfaces

DATA=Path(__file__).resolve().parents[1]/'outputs/pickup_transfer_20261213'
T35=np.minimum(np.arange(35)/30.,1.)
T61=np.linspace(0.,1.,61)


def budget_test(cam,tool,m,out):
    P,M=m['poses_camera'][30:],m['material_poses_camera'][30:]
    before=measure(cam,tool,P,M)
    save(out/'force_before.json',before)
    assert before['peak_required_normal_mg'] is not None
    threshold=max(5.,before['peak_required_normal_mg'])*(1.+1.e-7)
    radius=0. if before['infeasible'] else .95*before['radius_W']
    planes=np.array([f['dual']['normal'] for f in before['frames']])
    prices=np.array([f['dual']['budget_price'] for f in before['frames']])
    def check(Q,B):
        d=contact_demand(cam,tool,Q,B,.25)[1]
        slip=np.cross(d[:,None,:3],planes[None,:,3:])
        residual=d@planes.T+radius*np.abs(slip).sum(2)-threshold*prices
        if residual.max()>1.e-7:
            return 'dual bound'
        report=measure(cam,tool,Q,B)
        peak=report['peak_required_normal_mg']
        if peak is None or peak>threshold:
            return 'higher force'
        if radius>0 and (report['infeasible'] or report['radius_W']<radius):
            return 'lower tolerance'
        save(out/'force_after.json',report)
        return 'admissible'
    return check


def movement(P,W):
    wrist=P[:,:3,:3]@np.array([-.45,0.,.03])+P[:,:3,3]/W
    Q=Rotation.from_matrix(P[:,:3,:3])
    spin=(Q[1:]*Q[:-1].inv()).as_rotvec()
    return dict(wrist_jerk=float(np.sum(np.diff(wrist,3,axis=0)**2)*60**6/58),
        angular_peak=float(np.rad2deg(np.linalg.norm(spin,axis=1).max())*48.),
        wrist_path=float(np.linalg.norm(np.diff(wrist,axis=0),axis=1).sum()))


def solve(cam,s,tool,m,rec,folder):
    W,K,F,n=cam['W'],cam['K'],cam['food'],cam['axes'][:,2]
    kind=cam['kind']
    path=curve(cam,m,rec)
    q,G,g,score=ray_system(cam,path)
    before=score(np.zeros(3))
    P0,M0,C0=path(T61,np.zeros(3))
    baseline=movement(P0,W)
    if kind!='fork':
        pressure=budget_test(cam,tool,m,folder)
    H=reach_points(kind,tool,W)
    v=F['vertices_source']
    hull=v[ConvexHull(v).vertices]
    V=tool['vertices']
    T=V[ConvexHull(V).vertices]
    chop=kind=='chopsticks'
    if chop:
        rod=axes(tool,W)
        gap=plan_obstacles(cam,s)
    else:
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
    counts=Counter()
    candidates=trials(q,G,g,np.deg2rad(7. if kind=='spoon' else 20.))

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
        if not chop:
            a,b=a[-1:],b[-1:]
        if np.any(b[:,:,0]<=644) or np.any(b[:,:,0]<=a[:,:,0]):
            return 'handle'
        y=a[:,:,1]+(640-a[:,:,0])*(b[:,:,1]-a[:,:,1])/(b[:,:,0]-a[:,:,0])
        if y.min()<=22 or y.max()>=458 or (chop and (y[:,1]-y[:,0]).min()<=7):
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
        if chop:
            dense=path(np.linspace(0.,1.,481),theta)[0]
            if np.min([gap(vv,rod) for vv in dense])<=0:
                return 'neighbour'
        if kind!='fork':
            check=pressure(*path(T35,theta)[:2])
            if check!='admissible':
                return check
        return dict(post=after,visibility=vis,margin_px=float(margin.min()),motion=effort,
                    angle_deg=float(np.rad2deg(np.linalg.norm(theta))),theta=theta.tolist())
    for theta in candidates:
        result=test(theta)
        if isinstance(result,dict):
            return dict(result,**settings,rejected=dict(counts),candidates=len(candidates))
        counts[result]+=1
    save(folder/'rejected.json',dict(counts))
    raise RuntimeError(('no feasible descending wrist action',dict(counts)))


def motion_state(m,i):
    return dict(vertices=m['tool_vertices'][i],faces=m['tool_faces']),m['poses_camera'][i],m['material_poses_camera'][i]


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
    result=solve(cam,s,tool,m,rec,out)
    path=curve(cam,m,rec)
    P,M,C=path(T35,np.array(result['theta']))
    new={k:v.copy() for k,v in m.items()}
    delta=float(np.abs(P-m['poses_camera'][30:]).mean())
    assert delta>0 and np.isfinite(delta)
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
