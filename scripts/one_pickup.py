"""Solve from one reconstruction and one feasible approach. No roster, prompt, model or reference movie."""
import os,sys
from pathlib import Path

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5, 'one_pickup.py SCENE APPROACH CLOCK NEW_DIRECTORY'
    result=Path(sys.argv[4]).resolve()
    assert not result.exists(),result
    for lib in ('OPENBLAS','OMP','NUMBA','MKL'):
        os.environ[lib+'_NUM_THREADS']='1'
    cache_root=Path(os.environ['NUMBA_CACHE_DIR']).resolve()
    assert cache_root.is_dir() and len(str(cache_root))<140,cache_root
    os.environ['NUMBA_CACHE_DIR']=str(cache_root)

from solve_ray_motion import (solve,prepare,read,save,sha,load,np,cv2,calibrated_scene,solid_center,
                              motion_state,triangle_volume,T35,Image,forged_fork,spoon_shell,frame,
                              calibrate,chromatic_scale,foreground,finish,complete_surfaces)
from relief_balance import balance,solve as admit_fork
from transfer_density import support,project_rate,select_path,metrics
from receiver_ambient import complete_ambient
from foodstateedit.video.native_pickup import layer
import subprocess


def pickup(src,base,clock,out):
    assert not out.exists()
    request=read(base/'request.json')
    kind=request['kind']
    assert kind in ('fork','chopsticks','spoon')
    keys,x,s,target=prepare(src,kind,out)
    initial=read(base/'complete.json')
    assert keys==initial['request']==request['input_sha256'] and kind==initial['tool']
    assert sha(base/'control.npz')==initial['control_sha256']
    assert sha(clock)=='003e2814d9955ff6b3ddb62a1a62eb37e3b8869220b70ab94400bf2dae1ff913'
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    assert np.array_equal(cam['target'],x['target'])
    rec=read(base/'withdraw.json')
    m=load(base/'motion.npz')
    assert np.array_equal(m['load_attached'],np.arange(65)>=30)
    for k in ('poses_camera','material_poses_camera','tool_vertices'):
        assert len(m[k])==65 and np.max(abs(m[k][28:30]-m[k][30]))<1.e-8,k
    path,knots=select_path(cam,base,'arc')
    tool=motion_state(m,30)[0]
    end=out/'limit'
    end.mkdir()
    prior=solve(cam,s,tool,m,rec,end)
    save(end/'orientation.json',prior)
    theta,front=balance(cam,path,prior)
    save(out/'frontier.json',front)
    print('angle fraction',front['eta'],'ambiguity and parallax, px',front['old'],'->',front['balanced'],flush=True)
    if kind=='fork':
        report=admit_fork(cam,s,tool,m,rec,out,theta)
    else:
        cache=os.environ['NUMBA_CACHE_DIR']
        from relief_contact import admit,verify_support
        os.environ['NUMBA_CACHE_DIR']=cache
        report=admit(cam,s,tool,path,rec,theta,out)
    assert np.max(abs(np.asarray(report['post']['series_px'])-front['series_px'][0]))<1.e-8
    P,M,_=path(T35,theta)
    rot={k:a.copy() for k,a in m.items()}
    rot['poses_camera'][31:]=P[1:]
    rot['material_poses_camera'][31:]=M[1:]
    if kind!='fork':
        report['support']=verify_support(cam,tool,m,rot,out)
    save(out/'orientation.json',report)
    phase,schedule=project_rate(cam,path,knots,theta,np.asarray(read(clock)['d']))
    save(out/'continuous.json',schedule)
    u=phase(np.arange(37)/36.)
    assert np.min(np.diff(u))>0 and u[0]==0 and u[-1]==1
    Q,A,C=path(u,theta)
    assert Q.shape==A.shape==(37,4,4) and Q.dtype==A.dtype==np.float64
    after={k:a.copy() for k,a in rot.items()}
    after['poses_camera'][29:64]=Q[1:36]
    after['material_poses_camera'][29:64]=A[1:36]
    after['load_attached']=np.arange(65)>=28
    B,E,V=after['poses_camera'][28:],after['material_poses_camera'][28:],after['tool_vertices'][28:]
    assert np.max(abs(B-Q))<1.e-8 and np.max(abs(E-A))<1.e-8 and np.max(abs(V-V[0]))<1.e-8
    link=np.linalg.solve(B,E)
    rigid=float(np.max(abs(link-link[0])))
    geom=s['model']
    v=geom['vertices_source']
    W=cam['W']
    n=cam['axes'][:,2]
    o=cam['origin']
    floor=float((((v@E[:,:3,:3].transpose(0,2,1)+E[:,None,:3,3])-o)@n).min()/W)
    clearance=float((((V@B[:,:3,:3].transpose(0,2,1)+B[:,None,:3,3])-o)@n).min()/W)
    volume=triangle_volume(v,geom['faces'])
    assert volume>0. and (C[-1]-C[0])@n/W>.14 and floor>-.000001 and clearance>0
    error=float(max(abs(triangle_volume(v@t[:3,:3].T+t[:3,3],geom['faces'])/volume-1) for t in E))
    assert error<1.e-8 and rigid<1.e-8 and np.max(abs(E[:,:3,:3]@solid_center(geom)+E[:,:3,3]-C))/W<1.e-8
    measures=[]
    for t in (np.linspace(0.,1.,121),phase(np.linspace(0.,1.,145))):
        a,_,c=path(t,theta)
        measures.append(metrics(a,c,W))
    ratio=measures[1]/measures[0]
    assert np.all(ratio<np.array([[1.16],[1.20],[1.13]])),ratio
    if kind!='fork':
        demand=support(cam,tool,B,E)
        assert demand['peak_required_normal_mg']<=5. and demand['radius_W']>0.
        save(out/'after_force.json',demand)
    np.savez_compressed(out/'motion.npz',**after)
    drift=float(abs(B-m['poses_camera'][28:]).mean())
    assert drift>0.
    print('pose delta_l1',drift,'rigid error',rigid,'volume error',error,flush=True)

    if kind!='chopsticks':
        body,normals=forged_fork(W,s['fork_tips']) if kind=='fork' else spoon_shell(W)
        assert np.array_equal(body['faces'],tool['faces']) and np.allclose(body['vertices'],tool['vertices'])
        cam.update(mesh=body,tool_normals=normals)
    def pose(camera,t):
        assert camera is cam and t>=14.
        p,a,_=path(phase(min(1.,(t-14.)/18.)),theta)
        return tool,p[0],a[0]

    plate=cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    calibrate(cam,plate,profile=chromatic_scale)
    foreground(cam)
    light=finish(cam,rgb=True)
    side=complete_surfaces(cam,s['state'])['side']
    old=cam['clean']
    new,stats,_=complete_ambient(cam,s['state'],plate)
    mask=cam['target']
    assert np.array_equal(old[~mask],new[~mask])
    raw=load(base/'control.npz')
    original=np.bitwise_xor.accumulate(raw['xor'],axis=0)
    clip=original.copy()
    labels=raw['labels'].copy()
    assert original.shape==(65,480,640,3) and labels.shape==(65,480,640) and np.array_equal(original[0],x['photo'])
    assert np.array_equal(labels[0]==1,mask) and original.dtype==labels.dtype==np.uint8
    for i in range(29,65):
        obj,p,a=pose(cam,i/2)
        assert np.max(abs(p-B[i-28]))<1.e-8 and np.max(abs(a-E[i-28]))<1.e-8
        _,seg=layer(cam,obj,p,a,2,cam['psf'])
        cam['clean']=np.where((mask&(seg==0))[...,None],new,old)
        clip[i],labels[i]=frame(cam,i/2,.12,pose_at=pose)
        assert np.array_equal(labels[i],seg) and (seg==1).any() and (seg==2).any()
    assert light['finish']['samples']>0
    assert side['visible_samples']>side['nonzero']>0 and side['absolute_change']>0.
    print('lighting samples',light['finish']['samples'],'side samples',side['visible_samples'],
          'changed samples',side['nonzero'],'side delta_l1',side['absolute_change']/(3*side['nonzero']),flush=True)
    assert not labels[-1,mask].any() and np.array_equal(clip[:29],original[:29])
    delta=abs(clip.astype(np.int16)-original)
    active=delta.any(-1)
    assert active.any() and delta.mean()>0
    np.savez_compressed(out/'control.npz',xor=np.vstack([clip[:1],clip[1:]^clip[:-1]]),labels=labels)
    Image.fromarray(np.vstack([np.hstack(list(z[[28,35,46,64]])) for z in (original,clip)])).save(out/'compare.jpg',quality=96)
    subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-n','-f','rawvideo','-video_size','640x480',
        '-pixel_format','rgb24','-framerate','24','-i','pipe:0','-an','-threads','2','-c:v','libx264rgb',
        '-crf','0','-preset','fast',str(out/'layout.mp4')],input=clip.tobytes(),check=True)
    verify=subprocess.check_output(['ffmpeg','-loglevel','error','-threads','2','-i',str(out/'layout.mp4'),
        '-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    assert verify==clip.tobytes()
    save(out/'complete.json',dict(tool=kind,request=keys,clock=sha(clock),prior_control_sha256=initial['control_sha256'],
         previous_pose=sha(base/'motion.npz'),input_path=sha(base/'withdraw.json'),pose_sha256=sha(out/'motion.npz'),
         control_sha256=sha(out/'control.npz'),layout_sha256=sha(out/'layout.mp4'),relative_volume_error=error,
         binding=dict(bind_frame=28,rigid_error=rigid,food_floor_W=floor,clearance_W=clearance),receiver=stats,
         dynamics_ratio=ratio.tolist(),original_pixels=int(mask.sum()),exposed=(mask&(labels==0)).sum((1,2)).tolist(),
         light_samples=light['finish']['samples'],side_samples=side,
         pose_delta_l1=drift,mean_delta_l1=float(delta.mean()),changed_pixels=int(active.sum()),active_delta_l1=float(delta[active].mean())))
    print('frames',len(clip),'changed pixels',active.sum(),'delta_l1',delta.mean(),'active',delta[active].mean(),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    pickup(*(Path(x).resolve(strict=True) for x in sys.argv[1:4]),result)
