"""Continuous 2 x 2 interventions on a frozen endpoint and an immutable contact."""
import os
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
from ablation_pose_setup import ROOT, T, DEST, PARENT, CLOCK, ARMS, read, save, sha, check_files

CACHE=Path(os.environ['NUMBA_CACHE_DIR'])
assert CACHE.parent==DEST and CACHE.name in ('c0','c1') and CACHE.is_dir()
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
import numba
import numpy as np
import cv2
from threadpoolctl import threadpool_info
from transfer_density import (load,prepare,calibrated_scene,select_path,project_rate,forged_fork,
    spoon_shell,solid_center,motion_state,metrics,triangle_volume)
from solve_ray_motion import (movement,T35,T61,project,reach_points,minimum_margin,
    raster_depth_normal,ConvexHull,axes,plan_obstacles)
from com_margin import contact_demand, shafts, bowl, force_cone, box_margin
from phase_density import costs, LIMIT
from clock_limit import time_polynomial

# entry_analyze changes the environment at import. Numba was already initialised
# in the private worker directory. Restore the variable before any compilation.
assert Path(numba.config.CACHE_DIR)==CACHE
os.environ['NUMBA_CACHE_DIR']=str(CACHE)
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(1)
FIELDS=('poses_camera','material_poses_camera')
SHUTTER=.12
EPS=1.e-8


def resources():
    assert not cv2.ocl.useOpenCL() and cv2.getNumThreads()==1 and numba.get_num_threads()==1
    assert CACHE==Path(numba.config.CACHE_DIR)==Path(os.environ['NUMBA_CACHE_DIR'])
    libs=[dict(name=i['internal_api'],threads=i['num_threads']) for i in threadpool_info() if i['user_api']=='blas']
    assert libs and all(x['threads']==1 for x in libs)
    return dict(blas=libs,opencv=cv2.getNumThreads(),numba=numba.get_num_threads(),
                cache=str(CACHE),numpy_version=np.__version__,opencv_version=cv2.__version__)


def fingerprint(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def view(Q,V):
    return V@Q[:,:3,:3].transpose(0,2,1)+Q[:,None,:3,3]


def control(folder,photo):
    raw=load(folder/'control.npz')
    assert set(raw)=={'xor','labels'}
    rgb,lab=raw['xor'],raw['labels']
    assert rgb.shape==(65,480,640,3) and lab.shape==(65,480,640)
    assert rgb.dtype==lab.dtype==np.uint8 and np.array_equal(rgb[0],photo)
    assert np.array_equal(np.unique(lab),[0,1,2])
    np.bitwise_xor.accumulate(rgb,axis=0,out=rgb)
    return rgb,lab


def load_scene(row,out):
    check_files(row['files'])
    job=row['job']
    key,kind=job['key'],row['kind']
    src,base,ref,carry=map(Path,[job[k] for k in ('src','base','reference','carry')])
    shared=PARENT/key
    request,x,s,target=prepare(src,kind,out)
    assert request==row['request']
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    assert np.array_equal(x['target'],cam['target'])
    prior=read(shared/'complete.json')
    orig,turned,endpoint=[load(p/'motion.npz') for p in (base,ref,carry)]
    for i,m in enumerate((orig,turned,endpoint)):
        assert set(m)==set(FIELDS)|{'tool_vertices','tool_faces','load_attached'}
        for k in FIELDS:
            assert m[k].dtype==np.float64 and m[k].shape==(65,4,4) and np.isfinite(m[k]).all()
            assert np.array_equal(orig[k][:29],m[k][:29])
            assert np.max(abs(np.linalg.det(m[k][:,:3,:3])-1.))<EPS
        V,F=m['tool_vertices'],m['tool_faces']
        assert V.dtype==np.float64 and V.ndim==3 and V.shape==(65,V.shape[1],3) and np.isfinite(V).all()
        assert F.dtype==np.int64 and F.ndim==2 and F.shape[1]==3 and 0<=F.min() and F.max()<V.shape[1]
        assert np.array_equal(V,orig['tool_vertices']) and np.array_equal(F,orig['tool_faces'])
        assert m['load_attached'].dtype==bool
        assert np.array_equal(m['load_attached'],np.arange(65)>=(28 if i==2 else 30))
    for k in (*FIELDS,'tool_vertices'):
        assert np.max(abs(orig[k][28:30]-orig[k][30]))<EPS
        assert np.array_equal(orig[k][:31],turned[k][:31])
    assert max(abs(orig[k][27]-orig[k][28]).max() for k in FIELDS)>1.e-7
    tool=motion_state(orig,28)[0]
    if kind in ('fork','spoon'):
        body,normals=forged_fork(cam['W'],s['fork_tips']) if kind=='fork' else spoon_shell(cam['W'])
        assert np.array_equal(body['faces'],tool['faces'])
        assert np.max(abs(body['vertices']-tool['vertices']))<1.e-12
        cam.update(mesh=body,tool_normals=normals)
    else:
        assert kind=='chopsticks'
    path,knots=select_path(cam,base,job['path_type'])
    theta=np.asarray(row['theta_rad'],dtype=np.float64)
    assert theta.shape==(3,) and 0<np.linalg.norm(theta)<=np.deg2rad(7. if kind=='spoon' else 20.)
    d=np.asarray(read(T/'beat3/clock.json')['d'])
    # The sole time fit is the previously fixed one for the balanced angle.
    # Check it against the archived clock, including the trajectory samples.
    phase,schedule=project_rate(cam,path,knots,theta,d)
    frozen=read(carry/'continuous.json')
    assert abs(schedule['eta']-frozen['eta'])<1.e-12 and frozen['eta']==row['time_eta']
    assert np.max(abs(np.asarray(schedule['ratios'])-frozen['ratios']))<EPS
    for a,original in ((np.zeros(3),orig),(theta,turned)):
        p,m,_=path(T35,a)
        assert np.max(abs(p-original['poses_camera'][30:]))<EPS
        assert np.max(abs(m-original['material_poses_camera'][30:]))<EPS
    for k,q in zip(FIELDS,path(phase(np.arange(37)/36.),theta)[:2],strict=True):
        assert np.max(abs(q-endpoint[k][28:]))<EPS
    old,old_lab=control(carry,x['photo'])
    full,full_lab=control(shared,x['photo'])
    assert np.array_equal(old_lab,full_lab) and np.array_equal(full_lab[0]==1,x['target'])
    assert np.array_equal(old[:29],full[:29]) and not np.array_equal(old,full)
    for p in (base,ref):
        a,b=control(p,x['photo'])
        assert np.array_equal(a[:29],old[:29]) and np.array_equal(b[:29],old_lab[:29])
    return SimpleNamespace(row=row,job=job,src=src,base=base,ref=ref,carry=carry,folder=shared,out=out,
        kind=kind,key=key,request=request,cam=cam,W=cam['W'],K=cam['K'],n=cam['axes'][:,2],
        o=cam['origin'],s=s,x=x,food=cam['food'],tool=tool,orig=orig,turned=turned,endpoint=endpoint,
        path=path,knots=knots,theta=theta,d=d,phase=phase,schedule=schedule,prior=prior,
        old=old,old_lab=old_lab,full=full,full_lab=full_lab)


def timing(g,t):
    def map_time(x):
        if t:
            return g.phase(np.clip((np.atleast_1d(x)-14.)/18.,0.,1.))
        return np.clip((np.atleast_1d(x)-15.)/15.,0.,1.)
    grid=np.arange(28,65)/2.
    samples=map_time(grid)
    assert samples[0]==0 and samples[-1]==1 and samples.shape==(37,)
    if t:
        assert np.all(np.diff(samples)>0) and np.array_equal(samples,g.phase(np.arange(37)/36.))
    else:
        assert np.array_equal(samples[2:],T35) and np.all(samples[:3]==0) and np.all(samples[-5:]==1)
    # Capture exactly the scalar times requested by native_pickup.frame.
    table={}
    nodes=[]
    for f in range(29,65):
        stamp=f/2.
        times=[stamp]
        if stamp<31.5:
            times.extend(stamp+j*SHUTTER*np.sqrt(.6) for j in (-1,1))
        for x in times:
            v=float(map_time(x)[0])
            assert x not in table and 0.<=v<=1.
            table[x]=v
            nodes.append([f,x,v])
        assert table[stamp]==samples[f-28]
    nodes=np.asarray(nodes)
    assert len(table)==len(nodes)==104
    return samples,table,dict(frames=np.arange(28,65),phase=samples,nodes=nodes,
        fields=['frame','stamp_12hz','phase'],phase_sha256=fingerprint(samples),
        node_sha256=fingerprint(nodes),start=28 if t else 30,finish=64 if t else 60,
        eta=g.schedule['eta'] if t else 0.,fit_theta_rad=g.theta,clock_applied=bool(t),
        clock_sha256=CLOCK)


def assemble(g,arm):
    assert arm in ARMS
    a,t=int(arm[1]),int(arm[3])
    theta=g.theta if a else np.zeros(3)
    samples,table,clock=timing(g,t)
    P,M,X=g.path(samples,theta)
    # Preserve the full historical prefix, and the exact balanced endpoint
    # calculation used by the pose files, even for the retimed path.
    new={k:v.copy() for k,v in g.orig.items()}
    for key,v in zip(FIELDS,g.path(T35,theta)[:2],strict=True):
        new[key][31:]=v[1:]
    if t:
        new['poses_camera'][29:64]=P[1:36]
        new['material_poses_camera'][29:64]=M[1:36]
    new['load_attached']=np.arange(65)>=28
    for name,z in zip(FIELDS,(P,M),strict=True):
        assert np.max(abs(z-new[name][28:]))<EPS
        assert np.array_equal(g.orig[name][:29],new[name][:29])
    assert np.array_equal(g.path(samples,np.zeros(3))[2],X)
    assert np.max(abs(g.path(samples,g.theta)[2]-X))==0.
    if arm=='a1t1':
        for name,v in new.items():
            assert np.array_equal(v,g.endpoint[name]),(g.key,name,float(np.max(abs(v-g.endpoint[name]))))
    if not t:
        baseline=g.turned if a else g.orig
        assert all(np.max(abs(new[k]-baseline[k]))<EPS for k in FIELDS)
    poses={}
    center=[]
    for stamp,phase in table.items():
        p,m,com=g.path(np.array([phase]),theta)
        center.append(com[0])
        poses[stamp]=(g.tool,p[0],m[0])
    clock.update(center_sha256=fingerprint(X),node_center_sha256=fingerprint(np.array(center)))
    def at(camera,stamp):
        assert camera is g.cam and stamp in poses
        return poses[stamp]
    return SimpleNamespace(arm=arm,a=a,t=t,theta=theta,clock=clock,new=new,at=at,
                           X=X,m=new['material_poses_camera'],p=new['poses_camera'])

def geometry(g,trial):
    V,F=g.food['vertices_source'],g.food['faces']
    tool=g.tool
    U=trial.new['tool_vertices']
    q,m=trial.p,trial.m
    W,n,o=g.W,g.n,g.o
    rigid=np.linalg.solve(q[28:],m[28:])
    drift=float(abs(rigid-rigid[0]).max())
    fixed=float(abs(U[28:]-U[28]).max())
    R=q[:,:3,:3]
    A=m[28:,:3,:3]@np.linalg.inv(m[28,:3,:3])
    assert all(np.max(abs(B@B.transpose(0,2,1)-np.eye(3)))<EPS for B in (R,A))
    assert np.max(abs(np.linalg.det(m[:,:3,:3])-1.))<EPS
    assert np.max(abs(q[:,3]-[0,0,0,1]))<EPS and np.max(abs(m[:,3]-[0,0,0,1]))<EPS
    steel=U@R.transpose(0,2,1)+q[:,None,:3,3]
    plate=float(((steel-o)@n).min()/W)
    load=view(m[28:],V)
    floor=float(((load-o)@n).min()/W)
    volume=triangle_volume(V,F)
    assert volume>0
    error=float(max(abs(triangle_volume(v,F)/volume-1.) for v in load))
    center=solid_center(g.food)
    dc=np.max(abs(m[28:,:3,:3]@center+m[28:,:3,3]-trial.X))/W
    rise=(trial.X[-1]-trial.X[0])@n/W
    assert dc<EPS and drift<EPS and fixed<EPS*W and error<EPS
    binding=dict(bind_frame=28,rigid_error=drift,tool_drift=fixed,min_plate_clearance_W=plate,
                 min_food_clearance_W=floor)
    # The correction rotates about the material COM, and never moves that COM.
    prior,ma,c0=g.path(T61,np.zeros(3))
    P,M,C=g.path(T61,trial.theta)
    assert np.array_equal(c0,C)
    neutral=movement(prior,W)
    effort=movement(P,W)
    wrist=P[:,:3,:3]@np.array([-.45,0.,.03])+P[:,:3,3]/W
    back=wrist[0]-C[0]/W
    back-=n*(back@n)
    back/=np.linalg.norm(back)
    pull=wrist[-1]-wrist[0]
    chop=g.kind=='chopsticks'
    rods=axes(tool,W) if chop else np.array([[[-.18,0.,.01],[-.62,0.,.04]]])
    track=project(view(P,rods.reshape(-1,3)*W),g.K).reshape(len(P),len(rods),2,2)
    a,b=track[:,:,0],track[:,:,1]
    if not chop:
        a,b=a[-1:],b[-1:]
    assert np.min(abs(b[:,:,0]-a[:,:,0]))>1.e-12
    y=a[:,:,1]+(640-a[:,:,0])*(b[:,:,1]-a[:,:,1])/(b[:,:,0]-a[:,:,0])
    head=view(P,reach_points(g.kind,tool,W))
    item=view(M,V[ConvexHull(V).vertices])
    steel=tool['vertices']
    full=view(P,steel[ConvexHull(steel).vertices])
    solid_min=float(((full-o)@n).min()/W)
    food_min=float(((item-o)@n).min()/W)
    margin=minimum_margin(project(np.concatenate([item,head],axis=1),g.K),640,480)
    def visible(p,a):
        z=raster_depth_normal(V@a[:3,:3].T+a[:3,3],F,g.K,640,480)[0]
        u=raster_depth_normal(steel@p[:3,:3].T+p[:3,3],tool['faces'],g.K,640,480)[0]
        assert np.isfinite(z).any() and np.isfinite(u).any()
        return float((z<u).sum()/np.isfinite(z).sum()),int(np.isfinite(np.minimum(z,u))[g.x['target']].sum())
    old,left=visible(prior[-1],ma[-1])
    assert left==0 and abs(old-read(g.base/'withdraw.json')['visibility'])<.002
    value,blocked=visible(P[-1],M[-1])
    checks=dict(physical_clearance=plate>0 and floor>-1.e-6 and rise>.14,
        swept_clearance=full[...,2].min()>.05*W and solid_min>0 and food_min>=-1.e-7,
        visible=value>=max(.54,old-.025) and blocked==0,
        margin=margin.min()>=17 and margin[-1]>=18,
        right=(b[:,:,0]>644).all() and (b[:,:,0]>a[:,:,0]).all(),
        exit=y.min()>22 and y.max()<458 and (not chop or (y[:,1]-y[:,0]).min()>7),
        reach=np.linalg.norm(pull)<.53 and pull@n>.02 and pull@back>.015,
        wrist=effort['wrist_jerk']<=1.25*neutral['wrist_jerk'],
        angular=effort['angular_peak']<=1.15*neutral['angular_peak'])
    report=dict(binding=binding,relative_volume_error=error,max_center_error_W=dc,rise_W=rise,
        min_swept_tool_W=solid_min,min_swept_food_W=food_min,min_margin=margin.min(),end_margin=margin[-1],
        old_visibility=old,visibility=value,occluded_terminal_source=blocked,
        wrist_distance_W=np.linalg.norm(pull),rise_hand_W=pull@n,withdrawal_W=pull@back,
        exit_y=[y.min(),y.max()],min_handle_x=b[:,:,0].min(),original=neutral,effort=effort)
    if chop:
        gap=plan_obstacles(g.cam,g.s)
        dense=g.path(np.linspace(0.,1.,481),trial.theta)[0]
        values=np.asarray([gap(p,rods) for p in dense])
        assert values.shape==(481,2) and np.isfinite(values).all()
        checks['neighbour']=values.min()>0
        report['neighbour_gap_W']=values.min(0)
    return dict(report,checks=checks)


def dynamics(g,trial):
    def body(u):
        p,_,c=g.path(u,trial.theta)
        return np.stack([c/g.W,p[:,:3,:3]@np.array([-.45,0.,.03])+p[:,:3,3]/g.W],axis=1)
    energy,err=costs(body,g.knots,time_polynomial(g.d),192)
    span=36 if trial.t else 30
    ratio=energy(trial.clock['eta'])*(36./span)**np.array([[1.],[2.],[3.],[3.]])
    assert ratio.shape==(4,2) and np.isfinite(ratio).all()
    if not trial.t:
        assert np.max(abs(ratio-1))<1.e-12
    elif trial.a:
        assert np.max(abs(ratio-g.schedule['ratios']))<EPS
    naive=np.linspace(0.,1.,121)
    actual=g.phase(np.linspace(0.,1.,145)) if trial.t else naive
    rows=[]
    for v in (naive,actual):
        p,_,c=g.path(v,trial.theta)
        rows.append(metrics(p,c,g.W))
    sampled=rows[1]/rows[0]
    assert sampled.shape==(3,2) and np.isfinite(sampled).all()
    # The 30-frame trajectory is the denominator. The 36-frame stringency
    # belongs only to the transported-arm clock. Never tune a0 to pass it.
    checks=dict(sampled=(sampled<np.array([[1.16],[1.20],[1.13]])).all())
    if trial.t:
        checks.update(peak=np.max(ratio[:3]-LIMIT[:3])<.004,rms=ratio[-1].max()<1.)
    return dict(checks=checks,duration_frames=span,continuous=ratio,maxima=ratio.max(1),
                coordinate_fit_error_W=err,prior=rows[0],after=rows[1],ratios=sampled)


def support(g,trial):
    if g.kind=='fork':
        return dict(model='rigid insertion as in coupled1',wrench_tested=False)
    assert g.kind in ('spoon','chopsticks')
    center,demand,points=contact_demand(g.cam,g.tool,trial.p[28:],trial.m[28:],.25,thin=13)
    assert demand.shape==(37,6)
    patches=(shafts if g.kind=='chopsticks' else bowl)(points,g.tool,g.W,.0005)
    G=force_cone(patches,center,.4,count=12)
    rows=[dict(frame=i,**box_margin(G,b,5.)) for i,b in enumerate(demand,28)]
    assert len(rows)==37 and all(r['max_lp_residual']<2.e-7 for r in rows)
    bad=[r['frame'] for r in rows if r['radius_W'] is None or r['radius_W']<=0.]
    hardest=min(rows,key=lambda r:r['beta'])
    peak=hardest['required_normal_mg']
    if trial.a:
        archived=read(g.carry/('after_force.json' if trial.t else 'prior_force.json'))
        assert peak is not None and abs(peak-archived['peak_required_normal_mg'])<1.e-7
    return dict(model=g.kind,wrench_tested=True,mu=.4,h_W=.0005,plate_m=.25,fps=24,
        normal_budget=5.,rays=12,thin=13,peak_required_normal_mg=peak,
        radius_W=None if bad else min(r['radius_W'] for r in rows),infeasible=bad,frames=rows)


def validate_motion(g,trial):
    report=geometry(g,trial)
    dyn=dynamics(g,trial)
    force=support(g,trial)
    for name,values in [('geometry',report),('dynamics',dyn),('support',force),('clock',trial.clock)]:
        save(g.out/(name+'.json'),values)
    failed=[scope+'.'+k for scope,log in [('geometry',report),('dynamics',dyn)]
            for k,v in log['checks'].items() if not v]
    if force['wrench_tested'] and (force['infeasible'] or not 0<force['peak_required_normal_mg']<=5.):
        failed.append('contact_force')
    with (g.out/'motion.npz').open('xb') as f:
        np.savez_compressed(f,**trial.new)
    motion=load(g.out/'motion.npz')
    assert all(np.array_equal(motion[k],v) for k,v in trial.new.items())
    delta=np.abs(trial.p-g.orig['poses_camera']).mean()
    if trial.t or trial.a:
        assert delta>0. and np.isfinite(delta)
    orientation=dict(theta=trial.theta,arm=trial.arm,clock=CLOCK,clock_applied=bool(trial.t),
        prior_theta=g.theta,pose_delta_l1=delta,old_sha256=sha((g.ref if trial.a else g.base)/'motion.npz'),
        binding=report['binding'],relative_volume_error=report['relative_volume_error'],failures=failed,
        new_sha256=sha(g.out/'motion.npz'))
    save(g.out/'orientation.json',orientation)
    print(g.key,trial.arm,'pose L1',float(delta),'guards',failed,'power ratios',dyn['maxima'],
          'force',force['peak_required_normal_mg'] if force['wrench_tested'] else 'rigid fork',flush=True)
    return orientation,dyn
