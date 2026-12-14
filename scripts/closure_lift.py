"""Start withdrawal at the observed rigid closure, not two frames after it."""
from retime_lift import (current,progress,metrics,Path,plans,np,sys,prepare,read,load,save,sha,ROOT,T,OBS,
                         calibrated_scene,curve,motion_state,time_map,triangle_volume,solid_center,cv2,T35)
from com_margin import shafts,contact_demand,force_cone,box_margin


def forces(cam,tool,P,M):
    assert P.shape==M.shape==(37,4,4) and P.dtype==M.dtype==np.float64
    assert cam['kind']=='chopsticks'
    center,demand,samples=contact_demand(cam,tool,P,M,.25,thin=13)
    assert demand.shape==(37,6)
    contacts=shafts(samples,tool,cam['W'],.0005)
    G=force_cone(contacts,center,.4,count=12)
    rows=[dict(frame=i,**box_margin(G,b,5.)) for i,b in enumerate(demand,28)]
    bad=[q['frame'] for q in rows if q['radius_W'] is None]
    assert not bad,bad
    return dict(peak_required_normal_mg=max(q['required_normal_mg'] for q in rows),mu=.4,h_W=.0005,
                assumed_plate_m=.25,frames=rows,infeasible=bad,radius_W=min(q['radius_W'] for q in rows))


def plan(src,base,out):
    key=out.name
    item,=[r for r in plans() if r['key']==key]
    assert Path(item['src'])==src and Path(item['base'])==base
    ref,tr=current(item)
    rec=read(ref/'complete.json')
    kind=rec['tool']
    assert kind in ('fork','chopsticks')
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
    params=out.parent/'clock.json'
    config=read(params)
    assert config['code_sha256']==sha(ROOT/'scripts/closure_clock.py') and config['rhythm_sha256']==sha(OBS)
    d=np.array(config['d'])
    path=curve(cam,load(base/'motion.npz'),read(base/'withdraw.json'))
    theta=np.array(tr['theta'])
    P0,M0,C0=path(T35,theta)
    assert np.max(abs(P[30:]-P0))<1.e-8 and np.max(abs(M[30:]-M0))<1.e-8
    times=time_map(np.minimum(1.,np.arange(37)/32.),d)
    assert np.all(np.diff(times[:33])>0.)
    Q,A,C=path(times,theta)
    new={k:v.copy() for k,v in m.items()}
    new['poses_camera'][29:60]=Q[1:32]
    new['material_poses_camera'][29:60]=A[1:32]
    new['load_attached']=np.arange(65)>=28
    delta=float(abs(new['poses_camera'][29:60]-P[29:60]).mean())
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
    for u in [np.linspace(0.,1.,121),time_map(np.linspace(0.,1.,129),d)]:
        q,_,c=path(u,theta)
        phys.append(metrics(q,c,W))
    ratios=phys[1]/phys[0]
    stats=dict(peak_speed=ratios[0].tolist(),peak_acc=ratios[1].tolist(),rms_jerk=ratios[2].tolist(),
               prior=phys[0].tolist(),after=phys[1].tolist())
    save(out/'dynamics.json',stats)
    assert np.all(ratios<np.array([[1.16],[1.20],[1.13]])),stats
    if kind=='chopsticks':
        tool=motion_state(m,28)[0]
        for q,a,tag in [(P[28:],M[28:],'prior'),(B,E,'after')]:
            force=forces(cam,tool,q,a)
            save(out/(tag+'_force.json'),force)
            assert force['peak_required_normal_mg']<=5.
    def timing(t):
        return progress(geom,x['target'],cam['K'],t[:35])
    np.savez_compressed(out/'motion.npz',**new)
    save(out/'orientation.json',dict(theta=tr['theta'],clock=sha(params),prior=timing(M[30:]),new=timing(E),
        fixed28_prior=timing(M[28:]),fixed28_new=timing(E),fixed30_prior=timing(M[30:]),fixed30_new=timing(E[2:]),
        binding=dict(bind_frame=28,rigid_error=rigid,tool_drift=shape,min_plate_clearance_W=clearance,
                     min_food_clearance_W=floor),relative_volume_error=error,max_center_error_W=dc,pose_delta_l1=delta,
        old_sha256=sha(ref/'motion.npz'),new_sha256=sha(out/'motion.npz')))
    print(key,'changed_pose_delta_l1',delta,'plate',floor,'true budget ratios',ratios.tolist(),flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    cv2.setNumThreads(1)
    plan(*map(Path,sys.argv[1:]))
