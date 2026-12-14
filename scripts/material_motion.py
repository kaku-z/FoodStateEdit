"""Change one material field on the initial visible surface. Keep coupled1 geometry and lighting."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
assert os.path.isdir(os.environ['NUMBA_CACHE_DIR'])
from transfer_density import (T,ROOT,np,read,sha,load,save,cv2,sys,Path,prepare,calibrated_scene,
    motion_state,forged_fork,spoon_shell,select_path,project_rate,calibrate,chromatic_scale,
    foreground,finish,complete_surfaces,frame,Image)
from receiver_ambient import complete_ambient


from material_band import material_band,in_motion
from foodstateedit.utensils.natural_motion import project
from ray_lift import solid_center


def render(job,dest):
    key=job['key']
    src,base,ref,parent=map(Path,[job['src'],job['base'],job['reference'],job['carry']])
    assert parent.name==dest.name==key and job['path_type']=='arc'
    rec=read(parent/'complete.json')
    orient=read(parent/'orientation.json')
    assert orient['new_sha256']==sha(parent/'motion.npz') and orient['old_sha256']==sha(ref/'motion.npz')
    assert rec['control_sha256']==sha(parent/'control.npz')
    assert rec['binding']['bind_frame']==28 and rec['relative_volume_error']<1.e-8
    kind=rec['tool']
    if kind in ('chopsticks','spoon'):
        assert read(parent/'after_force.json')['peak_required_normal_mg']<=5.
    keys,x,s,target=prepare(src,kind,dest)
    assert keys==rec['request']
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    m=load(parent/'motion.npz')
    tool=motion_state(m,28)[0]
    if kind in ('fork','spoon'):
        body,normals=forged_fork(cam['W'],s['fork_tips']) if kind=='fork' else spoon_shell(cam['W'])
        assert np.array_equal(body['faces'],tool['faces']) and np.allclose(body['vertices'],tool['vertices'])
        cam.update(mesh=body,tool_normals=normals)
    else:
        assert kind=='chopsticks'
    path,knots=select_path(cam,base,job['path_type'])
    theta=np.array(orient['theta'])
    phase,schedule=project_rate(cam,path,knots,theta,np.array(read(T/'beat3/clock.json')['d']))
    assert abs(schedule['eta']-read(parent/'continuous.json')['eta'])<1.e-8
    def pose(camera,t):
        assert camera is cam and t>=14.
        P,M,_=path(phase(min(1.,(t-14.)/18.)),theta)
        return tool,P[0],M[0]
    plate=cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    calibrate(cam,plate,profile=chromatic_scale)
    foreground(cam)
    finish(cam,rgb=True)
    complete_surfaces(cam,s['state'])
    old=cam['clean']
    new,stats,_=complete_ambient(cam,s['state'],plate)
    fixed=T/'coupled1'/key
    base_rec=read(fixed/'complete.json')
    assert base_rec['parent']==job and base_rec['pose_sha256']==orient['new_sha256']
    assert base_rec['control_sha256']==sha(fixed/'control.npz')
    raw=load(fixed/'control.npz')
    base_rgb=np.bitwise_xor.accumulate(raw['xor'],axis=0)
    labels=raw['labels']
    assert base_rgb.shape==(65,480,640,3) and labels.shape==base_rgb.shape[:3]
    assert base_rgb.dtype==labels.dtype==np.uint8 and np.array_equal(base_rgb[0],x['photo'])
    mask=cam['target']
    assert np.array_equal(mask,x['target']) and np.array_equal(mask,labels[0]==1)
    texture=cam['texture']
    full,report=material_band(cam)
    active=(full!=texture).any(-1)
    assert active.any() and np.all(mask[active])
    centre=solid_center(s['model'])
    E=m['material_poses_camera'][28:]
    projected=project(E[:,:3,:3]@centre+E[:,:3,3],cam['K'])
    d=np.linalg.norm(projected-projected[0],axis=1)/np.sqrt(mask.sum()/np.pi)
    u=d/np.sqrt(1.+d*d)
    assert u.shape==(37,) and u[0]==0 and u[-1]>.5
    out=base_rgb.copy()
    times=[]
    for i in range(29,65):
        _,p,a=pose(cam,i/2.)
        assert np.max(abs(p-m['poses_camera'][i]))<1.e-8 and np.max(abs(a-m['material_poses_camera'][i]))<1.e-8
        cam['clean']=np.where((mask&(labels[i]==0))[...,None],new,old)
        if i in (38,59):
            cam['texture']=texture
            v,lab=frame(cam,i/2.,.12,pose_at=pose)
            assert np.array_equal(v,base_rgb[i]) and np.array_equal(lab,labels[i]),(i,key)
        cam['texture']=in_motion(texture,full,active,u[i-28])
        out[i],lab=frame(cam,i/2.,.12,pose_at=pose)
        assert np.array_equal(lab,labels[i])
        times.append(int((out[i]!=base_rgb[i]).any(-1).sum()))
    changed=(out!=base_rgb).any(-1)
    diff=abs(out.astype(np.int16)-base_rgb)
    assert np.array_equal(out[:29],base_rgb[:29]) and min(times[12:])>0 and diff.mean()>0
    dilated=np.stack([cv2.dilate((lab==1).astype('uint8'),np.ones((17,17),np.uint8))>0 for lab in labels])
    assert not changed[~dilated].any()
    print(key,'changed samples',changed.sum(),'L1 full',diff.mean(),'active',diff[changed].mean(),
          'frames with nonzero delta',np.count_nonzero(times),flush=True)
    np.savez_compressed(dest/'control.npz',xor=np.vstack([out[:1],out[:-1]^out[1:]]),labels=labels)
    save(dest/'complete.json',dict(request=keys,tool=kind,parent=job,control_sha256=sha(dest/'control.npz'),
          prior_sha256=base_rec['control_sha256'],relative_volume_error=rec['relative_volume_error'],
          binding=rec['binding'],pose_sha256=sha(parent/'motion.npz'),material=report,
          mean_delta_l1=float(diff.mean()),active_delta_l1=float(diff[changed].mean()),
          after_28_progress=u.tolist(),changed=changed.sum((1,2)).tolist()))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>=3
    cv2.setNumThreads(1)
    root=T/sys.argv[1]
    assert root.parent==T and root.name.startswith('band_')
    jobs=read(T/'coupled1/inputs.json')['cases']
    keys=sys.argv[2:]
    assert len(set(keys))==len(keys) and set(keys)<={j['key'] for j in jobs}
    root.mkdir()
    save(root/'setup.json',dict(keys=keys,code=sha(Path(__file__)),material=sha(Path(__file__).with_name('material_band.py')),
                   input_sha256=sha(T/'coupled1/inputs.json'),base='coupled1'))
    for key in keys:
        plan,=[j for j in jobs if j['key']==key]
        render(plan,root/key)
