"""One support, view, timing and receiver rule. Render before any video inference."""
from transfer_density import (T,ROOT,np,read,sha,load,save,cv2,sys,Path,prepare,calibrated_scene,
    motion_state,forged_fork,spoon_shell,select_path,project_rate,calibrate,chromatic_scale,
    foreground,finish,complete_surfaces,frame,Image)
from receiver_ambient import complete_ambient


def inputs():
    rows=[]
    for tag,kind,n in [('carry_forks1',('fork',),6),('carry_support1',('chopsticks','spoon'),4)]:
        recipe=read(T/tag/'plan.json')
        assert recipe['parameters']==sha(T/'beat3/clock.json')
        assert recipe['code']==sha(Path(__file__).with_name('transfer_density.py'))
        assert len(recipe['cases'])==n
        for r in recipe['cases']:
            p=T/tag/r['key']
            assert read(p/'complete.json')['tool'] in kind
            rows.append(dict(r,carry=str(p)))
    assert len(set(x['key'] for x in rows))==10
    return rows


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
    ctl=load(parent/'control.npz')
    old_rgb=np.bitwise_xor.accumulate(ctl['xor'],axis=0)
    labels=ctl['labels']
    mask=cam['target']
    assert mask.dtype==bool and mask.sum()>0 and np.array_equal(mask,x['target'])
    assert old_rgb.shape==(65,480,640,3) and labels.shape==(65,480,640)
    assert old_rgb.dtype==labels.dtype==np.uint8 and np.array_equal(old_rgb[0],x['photo'])
    assert np.array_equal(old[~mask],new[~mask])
    clip=old_rgb.copy()
    for j in (38,59):
        rgb,lab=frame(cam,j/2.,.12,pose_at=pose)
        assert np.array_equal(rgb,clip[j]) and np.array_equal(lab,labels[j]),(j,key)
    open_mask=mask&(labels==0)
    for i in range(29,65):
        _,p,a=pose(cam,i/2.)
        assert np.max(abs(p-m['poses_camera'][i]))<1.e-8 and np.max(abs(a-m['material_poses_camera'][i]))<1.e-8
        # Visibility is known from the identical moving meshes. Only change the receiving surface.
        cam['clean']=np.where(open_mask[i,...,None],new,old)
        clip[i],seg=frame(cam,i/2.,.12,pose_at=pose)
        assert np.array_equal(seg,labels[i])
    diff=abs(clip.astype(np.int16)-old_rgb)
    changed=diff.any(-1)
    assert not changed[~open_mask].any() and not changed[:29].any()
    assert int(changed[64].sum())>0 and diff.mean()>0 and open_mask[-1].sum()==mask.sum()
    print(key,'pose and labels identical; receiver pixels',changed.sum(),'delta_l1 full',diff.mean(),
          'delta_l1 changed',diff[changed].mean(),flush=True)
    np.savez_compressed(dest/'control.npz',xor=np.vstack([clip[:1],clip[:-1]^clip[1:]]),labels=labels)
    frames=[28,36,45,64]
    Image.fromarray(np.vstack([np.hstack(list(q[frames])) for q in [old_rgb,clip]])).save(dest/'receiver.jpg',quality=97)
    save(dest/'complete.json',dict(request=keys,tool=kind,parent=job,control_sha256=sha(dest/'control.npz'),
        prior_sha256=rec['control_sha256'],relative_volume_error=rec['relative_volume_error'],
        binding=rec['binding'],orientation=sha(parent/'orientation.json'),pose_sha256=sha(parent/'motion.npz'),
        rotation_eta=read(ref/'frontier.json')['eta'],time_eta=schedule['eta'],maxima=schedule['maxima'],
        mean_delta_l1=float(diff.mean()),active_delta_l1=float(diff[changed].mean()),receiver=stats,
        original_pixels=int(mask.sum()),exposed=open_mask.sum((1,2)).tolist(),changed=changed.sum((1,2)).tolist()))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    cv2.setNumThreads(1)
    root=T/sys.argv[1]
    config=read(root/'inputs.json')
    assert sha(Path(__file__))==config['code'] and sha(Path(__file__).with_name('receiver_ambient.py'))==config['ambient']
    r,=[x for x in config['cases'] if x['key']==sys.argv[2]]
    render(r,root/r['key'])
