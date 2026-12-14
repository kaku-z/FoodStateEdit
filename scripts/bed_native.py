"""One native integration example on the development chicken fork. No video model is involved."""
from bed_samples import (BED, ROOT, T, read, save, npz, sha, cases, tile, cv2, np, argparse, os, traceback, Path)
from bed_receiver import complete_receiver
from bed_occlusion import receiver_at


def test(folder):
    from solve_ray_motion import (prepare, calibrated_scene, motion_state, forged_fork, curve,
                                  calibrate, chromatic_scale, foreground, finish, complete_surfaces, frame)
    item, = [r for r in cases() if r['key']=='chicken_fork']
    key = item['key']
    src, base, ray = Path(item['src']), Path(item['base']), T/'ray1'/key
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
    rows = []
    for i in (31,40,44,64):
        cam['clean'] = receiver_at(cam,old,new,i,pose)
        assert np.array_equal(cam['clean'][~mask],old[~mask])
        rgb, seg = frame(cam,i/2.,.12,pose_at=pose)
        assert np.array_equal(seg,labels[i]), (i,int((seg!=labels[i]).sum()))
        delta = np.abs(rgb.astype(np.int16)-controls[i])
        active = (delta>0).any(axis=2)
        stats = dict(frame=i,changed=int(active.sum()),outside=int((active&~mask).sum()),
                     on_food=int((active&(seg==1)).sum()),on_fork=int((active&(seg==2)).sum()),
                     cover=int((mask&(seg>0)).sum()),mean_l1_on_target=float(delta[mask].mean()))
        print(stats,flush=True)
        save(folder/f'f{i}.json',stats)
        assert not np.any(active & (~mask | (seg>0))), stats
        if i>=40:
            assert stats['changed']>0
            tile([x['photo'],controls[i],rgb],mask,['原照片',f'原 ray1 叉取 · f{i}',f'新底图原生渲染 · f{i}'],folder/f'f{i}.png')
        rows.append(stats)
    cam['clean'] = old
    return dict(key=key,receiver=telemetry,input_control_sha256=info['control_sha256'],
                old_and_new_receivers_match_archives=True, labels_unchanged=True, frames=rows)


if __name__=='__main__':
    assert __debug__ and cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    tag = parser.parse_args().tag
    assert tag.isalnum()
    folder = BED/tag
    folder.mkdir()
    cache=str((folder/'numba').resolve())
    os.environ['NUMBA_CACHE_DIR']='\\\\?\\'+cache if os.name=='nt' else cache
    save(folder/'start.json',dict(scripts={n:sha(ROOT/'scripts'/n) for n in
         ('bed_native.py','bed_receiver.py','bed_occlusion.py','bed_samples.py')}))
    try:
        save(folder/'summary.json',test(folder))
    except Exception:
        save(folder/'failure.json',dict(traceback=traceback.format_exc()))
        raise

