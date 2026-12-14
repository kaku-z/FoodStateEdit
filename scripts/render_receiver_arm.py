"""Pre-render the receiver variant. Keep foreground geometry, materials, and camera locked."""
from bed_samples import BED,ROOT,T,read,save,npz,sha,tile,cv2,np,Path
from bed_receiver import complete_receiver
from bed_occlusion import receiver_at
import sys


def build(src,base,folder):
    folder.mkdir()
    from solve_ray_motion import (prepare, calibrated_scene, motion_state, forged_fork, curve,
                                  calibrate, chromatic_scale, foreground, finish, complete_surfaces, frame)
    key=folder.name
    ray=T/'ray1'/key
    info, trace = read(ray/'complete.json'), read(ray/'orientation.json')
    assert info['control_sha256']==sha(ray/'control.npz')
    assert trace['old_sha256']==sha(base/'motion.npz') and trace['new_sha256']==sha(ray/'motion.npz')
    keys, x, s, target = prepare(src,'fork',folder/'input')
    assert info['request']==keys
    cam = calibrated_scene(s, dict(target=target), x['photo'], x['support'])
    assert np.array_equal(cam['target'], x['target'])
    m = npz(base/'motion.npz')
    tool = motion_state(m,30)[0]
    mesh, normals = forged_fork(cam['W'],s['fork_tips'])
    assert np.array_equal(mesh['faces'],tool['faces']) and np.allclose(mesh['vertices'],tool['vertices'])
    cam.update(mesh=mesh, tool_normals=normals)
    path = curve(cam,m,read(base/'withdraw.json'))
    theta = np.array(trace['theta'])
    def pose(camera,stamp):
        assert camera is cam and 15. <= stamp <= 32.2
        P,M,_ = path(min(1.,(stamp-15.)/15.),theta)
        return tool,P[0],M[0]
    plate = cv2.resize(x['support'].astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    calibrate(cam,plate,profile=chromatic_scale)
    foreground(cam)
    finish(cam,rgb=True)
    complete_surfaces(cam,s['state'])
    old = cam['clean']
    new, telemetry = complete_receiver(cam,s['state'],plate)
    observed = BED/'observed2'
    cand = BED/'membrane5'
    for source,receiver in [(observed,old),(cand,new)]:
        archive = source/(key+'.npz')
        assert read(source/'summary.json')['cases'][key]['archive']==sha(archive)
        other = npz(archive)['clean']
        assert np.array_equal(receiver,other), float(np.max(abs(receiver-other)))
    assert read(cand/'method.json')['sha256']==sha(ROOT/'scripts/bed_receiver.py')
    ctl = npz(ray/'control.npz')
    mask = cam['target']
    controls, labels = ctl['xor'], ctl['labels']
    assert controls.shape==(65,480,640,3) and controls.dtype==labels.dtype==np.uint8
    assert labels.shape==(65,480,640) and np.array_equal(labels[0],mask)
    np.bitwise_xor.accumulate(controls,axis=0,out=controls)
    assert np.array_equal(controls[0],x['photo'])
    assert receiver_at(cam,old,new,30,pose) is old

    rows=[]
    before=controls.copy()
    for i in range(31,65):
        cam['clean']=receiver_at(cam,old,new,i,pose)
        rgb,seg=frame(cam,i/2.,.12,pose_at=pose)
        assert np.array_equal(seg,labels[i]),i
        active=np.any(controls[i]!=rgb,axis=2)
        assert not np.any(active&(~mask|(seg>0))),i
        controls[i]=rgb
        rows.append(dict(frame=i,opened=int((mask&(seg==0)).sum()),changed=int(active.sum())))
    diff=np.abs(controls.astype(np.int16)-before)
    assert diff[:31].max()==0 and rows[-1]['changed']>0 and diff.mean()>0
    np.savez_compressed(folder/'control.npz',xor=np.vstack([controls[:1],controls[:-1]^controls[1:]]),labels=labels)
    delta=float(diff[31:,mask].mean())
    print('source delta',delta,rows[-1],flush=True)
    tile([x['photo'],before[64],controls[64]],mask,['原图','原控制末帧','底图重建末帧'],folder/'f64.png')
    save(folder/'complete.json',dict(tool='fork',relative_volume_error=info['relative_volume_error'],
         control_sha256=sha(folder/'control.npz'),prior_sha256=sha(ray/'control.npz'),mean_delta_l1=float(diff.mean()),
         delta_l1_source=delta,receiver=telemetry,rows=rows))


if __name__=='__main__':
    assert __debug__ and cv2.getNumThreads()==1
    build(*map(Path,sys.argv[1:]))
