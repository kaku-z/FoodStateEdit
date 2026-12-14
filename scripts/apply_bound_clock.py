"""Reach the original endpoint at f64 with the continuous RMS-constrained clock."""
from closure_lift import (current,progress,Path,np,sys,prepare,read,load,save,sha,ROOT,OBS,calibrated_scene,
    curve,motion_state,time_map,triangle_volume,solid_center,cv2,T35,metrics,forces)
from solve_ray_motion import spoon_shell,forged_fork,Image,calibrate,chromatic_scale,foreground,finish,complete_surfaces,frame
from continuous_clock import record,derive_path,T
from com_margin import contact_demand,bowl,force_cone,box_margin


def support(cam,tool,P,M):
    if cam['kind']=='chopsticks':
        return forces(cam,tool,P,M)
    assert cam['kind']=='spoon' and P.shape==M.shape==(37,4,4)
    center,loadings,pts=contact_demand(cam,tool,P,M,.25,thin=13)
    patches=bowl(pts,tool,cam['W'],.0005)
    G=force_cone(patches,center,.4,count=12)
    checks=[dict(frame=j,**box_margin(G,b,5.)) for j,b in enumerate(loadings,28)]
    assert len(checks)==37 and all(q['radius_W'] is not None for q in checks)
    return dict(mu=.4,normal_budget=5.,peak_required_normal_mg=max(q['required_normal_mg'] for q in checks),
                radius_W=min(q['radius_W'] for q in checks),frames=checks)


def retime(src,base,reference,out,params):
    key=out.name
    item=dict(key=key,src=str(src),base=str(base),reference=str(reference))
    assert not out.exists()
    assert sha(params)==sha(T/'beat3/clock.json')
    ref,tr=current(item)
    rec=read(ref/'complete.json')
    kind=rec['tool']
    assert kind in ('fork','chopsticks','spoon')
    keys,x,s,target=prepare(src,kind,out)
    assert keys==rec['request']
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    geom=s['model']
    m=load(ref/'motion.npz')
    P,M,V=[m[k] for k in ['poses_camera','material_poses_camera','tool_vertices']]
    for y in [P,M,V]:
        assert np.max(abs(y[28:30]-y[30]))<1.e-8
    assert max(np.max(abs(y[27]-y[28])) for y in [P,M,V])>1.e-7
    assert np.array_equal(m['load_attached'],np.arange(65)>=30)
    config=read(params)
    assert config['code']==sha(ROOT/'scripts/continuous_clock.py') and config['rhythm']==sha(OBS)
    assert config['length']==36 and config['maxima'][3]<1.
    d=np.array(config['d'])
    path=curve(cam,load(base/'motion.npz'),read(base/'withdraw.json'))
    theta=np.array(tr['theta'])
    P0,M0,C0=path(T35,theta)
    assert np.max(abs(P[30:]-P0))<1.e-8 and np.max(abs(M[30:]-M0))<1.e-8
    times=time_map(np.minimum(1.,np.arange(37)/36.),d)
    assert np.all(np.diff(times)>0.)
    Q,A,C=path(times,theta)
    new={k:v.copy() for k,v in m.items()}
    new['poses_camera'][29:64]=Q[1:36]
    new['material_poses_camera'][29:64]=A[1:36]
    new['load_attached']=np.arange(65)>=28
    delta=float(abs(new['poses_camera'][29:64]-P[29:64]).mean())
    assert delta>0 and np.isfinite(delta)
    B,E=new['poses_camera'][28:],new['material_poses_camera'][28:]
    assert np.max(abs(B-Q))<1.e-8 and np.max(abs(E-A))<1.e-8
    link=np.linalg.solve(B,E)
    rigid=float(abs(link-link[0]).max())
    shape=float(abs(V[28:]-V[28]).max())
    W=cam['W']
    n=cam['axes'][:,2]
    o=cam['origin']
    allp=new['poses_camera']
    v=geom['vertices_source']
    clearance=float((((V@allp[:,:3,:3].transpose(0,2,1)+allp[:,None,:3,3])-o)@n).min()/W)
    floor=float((((v@E[:,:3,:3].transpose(0,2,1)+E[:,None,:3,3])-o)@n).min()/W)
    center=solid_center(geom)
    dc=float(np.max(abs(E[:,:3,:3]@center+E[:,:3,3]-C))/W)
    base_volume=triangle_volume(v,geom['faces'])
    error=float(max(abs(triangle_volume(v@b[:3,:3].T+b[:3,3],geom['faces'])/base_volume-1) for b in E))
    assert rigid<1.e-8 and shape<1.e-8*W and clearance>0 and dc<1.e-8 and error<1.e-8
    assert floor>-.000001 and (C[-1]-C[0])@n/W>.14
    phys=[]
    for u in [np.linspace(0.,1.,121),time_map(np.linspace(0.,1.,145),d)]:
        q,_,c=path(u,theta)
        phys.append(metrics(q,c,W))
    ratios=phys[1]/phys[0]
    stats=dict(peak_speed=ratios[0].tolist(),peak_acc=ratios[1].tolist(),rms_jerk=ratios[2].tolist(),
               prior=phys[0].tolist(),after=phys[1].tolist())
    save(out/'dynamics.json',stats)
    assert np.all(ratios<np.array([[1.16],[1.20],[1.13]])),stats
    if kind in ('spoon','chopsticks'):
        tool=motion_state(m,28)[0]
        for q,a,tag in [(P[28:],M[28:],'prior'),(B,E,'after')]:
            force=support(cam,tool,q,a)
            save(out/(tag+'_force.json'),force)
            assert force['peak_required_normal_mg']<=5.
    def timing(t):
        z=progress(geom,x['target'],cam['K'],t[:35])
        z.pop('full_half')
        return z
    np.savez_compressed(out/'motion.npz',**new)
    save(out/'orientation.json',dict(theta=tr['theta'],clock=sha(params),
        fixed28_prior=timing(M[28:]),fixed28_new=timing(E),fixed30_prior=timing(M[30:]),fixed30_new=timing(E[2:]),
        binding=dict(bind_frame=28,rigid_error=rigid,tool_drift=shape,min_plate_clearance_W=clearance,
                     min_food_clearance_W=floor),relative_volume_error=error,max_center_error_W=dc,pose_delta_l1=delta,
        old_sha256=sha(ref/'motion.npz'),new_sha256=sha(out/'motion.npz')))
    info=derive_path(item,out/'analytic')
    bound=record(d,36,[info],[key])
    save(out/'continuous.json',bound)
    print('continuous RMS jerk max',bound['maxima'][-1],flush=True)
    assert bound['maxima'][-1]<1.
    print(key,'changed_pose_delta_l1',delta,'plate',floor,'true budget ratios',ratios.tolist(),flush=True)


    folder=out
    old,rotation=ref,tr
    clock=params
    trace=read(folder/'orientation.json')
    prior=read(old/'complete.json')
    kind=prior['tool']
    assert prior['control_sha256']==sha(old/'control.npz')
    assert trace['old_sha256']==sha(old/'motion.npz')
    assert trace['new_sha256']==sha(folder/'motion.npz')
    base_geometry=base
    tool=motion_state(m,30)[0]
    if kind in ('fork','spoon'):
        mesh,normals=forged_fork(cam['W'],s['fork_tips']) if kind=='fork' else spoon_shell(cam['W'])
        assert np.array_equal(mesh['faces'],tool['faces']) and np.allclose(mesh['vertices'],tool['vertices'])
        cam['mesh']=mesh
        cam['tool_normals']=normals
    else:
        assert kind=='chopsticks'
    t=curve(cam,load(base_geometry/'motion.npz'),read(base_geometry/'withdraw.json'))
    def sample(q,origin,span):
        def state(camera,stamp):
            assert camera is cam and origin<=stamp<=32.2
            P,M,d=t(time_map(min(1.,(stamp-origin)/span),q),theta)
            return tool,P[0],M[0]
        return state
    theta=np.array(trace['theta'])
    assert np.array_equal(theta,np.array(rotation['theta']))
    coeff=np.array(read(clock)['d'])
    new=sample(coeff,14.,18.)
    base=sample(np.ones_like(coeff),15.,15.)
    plate=cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    optics=calibrate(cam,plate,profile=chromatic_scale)
    tex=foreground(cam)
    lighting=finish(cam,rgb=True)
    lighting['surfaces']=complete_surfaces(cam,s['state'])
    ctl=load(old/'control.npz')
    original=np.bitwise_xor.accumulate(ctl['xor'],axis=0)
    assert original.shape==(65,480,640,3) and np.array_equal(original[0],x['photo'])
    clip,labels=original.copy(),ctl['labels'].copy()
    err=[]
    for i in [40,60]:
        b,seg=frame(cam,i/2.,.12,pose_at=base)
        d=np.abs(b.astype('int16')-original[i])
        err.append(dict(frame=i,mean=float(d.mean()),max=int(d.max()),seg=int((seg!=labels[i]).sum())))
        print('control reproduction',err[-1],flush=True)
        assert d.mean()<.0002 and d.max()<=1 and np.array_equal(seg,labels[i]),err
    for i in range(29,65):
        clip[i],labels[i]=frame(cam,i/2.,.12,pose_at=new)
    assert np.array_equal(clip[:29],original[:29]) and np.array_equal(clip[64],original[64])
    assert np.all((labels[29:]==2).any((1,2))) and np.all((labels[29:]==1).any((1,2)))
    assert not labels[-1,x['target']].any()
    d=np.abs(clip.astype('int16')-original)
    active=np.any(d>0,axis=-1)
    pixels=int(active.sum())
    assert pixels>0 and lighting['finish']['samples']>0
    tau=lighting['surfaces']['side']
    assert tau['visible_samples']>tau['nonzero']>0 and tau['absolute_change']>0
    delta=float(d[active].mean())
    assert delta>0
    print('control changes',pixels,'delta_l1 active',delta,'whole',float(d.mean()),flush=True)
    np.savez_compressed(folder/'control.npz',xor=np.vstack([clip[:1],clip[:-1]^clip[1:]]),labels=labels)
    Image.fromarray(np.vstack([np.hstack(list(arr[[36,44,60]])) for arr in (original,clip)])).save(folder/'control.jpg',quality=96)
    save(folder/'complete.json',dict(request=keys,tool=kind,relative_volume_error=trace['relative_volume_error'],
        binding=trace['binding'],optics=optics,texture=tex,radiance=lighting,reproduction=err,
        mean_delta_l1=float(d.mean()),active_delta_l1=delta,changed_pixels=pixels,active=active.sum((1,2)).tolist(),
        control_sha256=sha(folder/'control.npz'),prior_sha256=prior['control_sha256']))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    cv2.setNumThreads(1)
    retime(*map(Path,sys.argv[1:]),T/'continuous1/clock36.json')
