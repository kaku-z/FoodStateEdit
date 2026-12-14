"""Reconstruct the six original development fork controls with an ambient receiver before rendering."""
from bed_samples import BED, ROOT, T, read, save, npz, sha, tile, cv2, np, Path, cases, write_npz
from bed_occlusion import receiver_at
from ray_batch import run
import os
import sys


def control(folder, reference, mask):
    archive = folder/'control.npz'
    info = read(folder/'complete.json')
    assert info['tool']=='fork' and info['control_sha256']==sha(archive)
    assert 0. <= info['relative_volume_error'] < 1.e-8 and info['mean_delta_l1']>0.
    package = npz(archive)
    assert set(package)=={'xor','labels'}
    clip,labels = package['xor'], package['labels']
    assert clip.shape==(65,480,640,3) and labels.shape==clip.shape[:3]
    assert clip.dtype==labels.dtype==np.uint8
    assert np.array_equal(labels[0],mask) and np.array_equal(clip[0],reference)
    assert not labels[64,mask].any() and set(np.unique(labels))=={0,1,2}
    np.bitwise_xor.accumulate(clip,axis=0,out=clip)
    return clip,labels,info


def impact(clip,base,mask,labels):
    assert clip.dtype==base.dtype==np.uint8 and clip.shape==base.shape==(65,480,640,3)
    assert np.array_equal(clip[:31],base[:31])
    diff = abs(clip.astype(np.int16)-base)
    active = np.any(diff!=0,axis=-1)
    assert not np.any(active & ((labels!=0) | (~mask)[None]))
    return dict(changed_pixels=int(active.sum()),mean_delta_l1=float(diff.mean()),
                delta_l1_source=float(diff[31:,mask].mean()),foreground_changes=int(active[labels!=0].sum()),
                exterior_changes=int(active[:,~mask].sum()),changed_through_30=int(active[:31].sum()),
                final_changes=int(active[-1].sum()),final_source_l1=float(diff[-1,mask].mean()))


def worker(src,base,folder):
    folder.mkdir()
    key = folder.name
    cache = str((folder/'numba').resolve())
    os.environ['NUMBA_CACHE_DIR'] = '\\\\?\\' + cache if os.name=='nt' else cache
    from receiver_ambient import complete_ambient
    from solve_ray_motion import (prepare, calibrated_scene, motion_state, forged_fork, curve, calibrate,
                                  chromatic_scale, foreground, finish, complete_surfaces, frame)
    recipe = read(folder.parent/'recipe.json')
    study = T/recipe['study']
    assert sha(study/'summary.json')==recipe['summary_sha256']
    checked = read(study/'summary.json')['cases'][key]
    assert sha(study/(key+'.npz'))==checked['archive']
    assert sha(BED/'observed2'/(key+'.npz'))==checked['inputs']['observed']
    assert sha(BED/'membrane5'/(key+'.npz'))==checked['inputs']['bed']
    ray,bed = T/'ray1'/key, T/'bed_shift1'/key
    trace = read(ray/'orientation.json')
    assert trace['old_sha256']==sha(base/'motion.npz') and trace['new_sha256']==sha(ray/'motion.npz')
    keys, x, s, target = prepare(src,'fork',folder/'input')
    assert keys==checked['inputs']['inputs']
    cam = calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    mask,photo = cam['target'],x['photo']
    assert np.array_equal(mask,x['target'])
    before,labels,info = control(ray,photo,mask)
    prior,other,oldinfo = control(bed,photo,mask)
    assert np.array_equal(labels,other)
    assert info['request']==keys and oldinfo['prior_sha256']==info['control_sha256']
    assert info['relative_volume_error']==oldinfo['relative_volume_error']
    assert np.array_equal(before[:31],prior[:31])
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
    assert np.array_equal(old,npz(BED/'observed2'/(key+'.npz'))['clean'])
    old.setflags(write=False)
    new,telemetry,_ = complete_ambient(cam,s['state'],plate)
    candidate = npz(study/(key+'.npz'))['clean']
    assert np.array_equal(new,candidate), float(np.max(abs(new-candidate)))
    assert np.array_equal(old[~mask],new[~mask])
    assert telemetry==checked['params']
    assert receiver_at(cam,old,new,30,pose) is old
    print('receiver float32 delta_l1',telemetry['delta_l1'],'reliability',telemetry['reliability'],flush=True)
    clip = before.copy()
    rows = []
    for i in range(31,65):
        selected = receiver_at(cam,old,new,i,pose)
        assert selected.shape==old.shape and selected.dtype==np.float32
        cam['clean'] = selected
        rgb,seg = frame(cam,i/2.,.12,pose_at=pose)
        assert rgb.shape==(480,640,3) and rgb.dtype==seg.dtype==np.uint8
        assert np.array_equal(seg,labels[i]),i
        opened = mask & (seg==0)
        applied = np.any(selected!=old,axis=-1)
        assert not (applied&~opened).any(),i
        assert np.array_equal(selected[applied],new[applied])
        delta = float(abs(selected[mask]-old[mask]).mean())
        scheduled = bool(applied.any())
        if not np.isfinite(delta) or ((delta>0.)!=scheduled):
            raise RuntimeError(('receiver activation',i,scheduled,delta))
        active = np.any(before[i]!=rgb,axis=2)
        assert not np.any(active&~applied),i
        clip[i] = rgb
        entry = dict(frame=i,opened=int(opened.sum()),changed=int(active.sum()),receiver_pixels=int(applied.sum()),
                     receiver_delta_l1=delta,rgb_delta_l1=float(abs(rgb.astype(np.int16)-before[i]).mean()),
                     vs_bed_pixels=int(np.any(rgb!=prior[i],axis=2).sum()))
        print(entry,flush=True)
        rows.append(entry)
    cam['clean'] = old
    assert [r['frame'] for r in rows]==list(range(31,65)) and rows[-1]['changed']>0
    assert rows[-1]['receiver_pixels']==telemetry['changed']
    assert rows[-1]['receiver_delta_l1']==telemetry['delta_l1']
    primary = impact(clip,before,mask,labels)
    extra = impact(clip,prior,mask,labels)
    assert primary['mean_delta_l1']>0 and primary['final_source_l1']>0
    assert (extra['mean_delta_l1']>0)==(telemetry['reliability']['information_gain']>0)
    a = folder/'control.npz'
    write_npz(a,dict(xor=np.vstack([clip[:1],clip[:-1]^clip[1:]]),labels=labels))
    verify = npz(a)
    assert np.array_equal(verify['labels'],labels)
    assert np.array_equal(np.bitwise_xor.accumulate(verify['xor'],axis=0),clip)
    box = tile([photo,prior[64],clip[64]],mask,['原照片','先前控制 · 末帧','环境遮挡 · 末帧'],folder/'f64.png')
    assert box==checked['crop']
    tile([photo,before[64],prior[64],clip[64]],mask,['原照片','ray1','先前控制','环境遮挡'],folder/'baselines.png')
    for index in [36,44]:
        tile([photo,prior[index],clip[index]],mask,['原照片','先前控制','环境遮挡'],folder/('f%d.png'%index))
    print('uint8 vs ray',primary,'vs previous',extra,flush=True)
    save(folder/'complete.json',dict(tool='fork',request=keys,relative_volume_error=info['relative_volume_error'],
         control_sha256=sha(a),prior_sha256=info['control_sha256'],bed_sha256=oldinfo['control_sha256'],
         mean_delta_l1=primary['mean_delta_l1'],delta_l1_source=primary['delta_l1_source'],
         receiver=telemetry,rows=rows,vs_ray=primary,vs_bed=extra,study=recipe['study'],
         static_sha256=checked['archive'],motion_sha256=trace['new_sha256'],labels_identical=65,
         prefix_identical=31,rendered=34))


def launch(study,tag):
    assert study.startswith('ambient') and study.isalnum()
    assert tag.startswith('ambient_control') and tag[len('ambient_control'):].isdigit()
    root = T/tag
    root.mkdir()
    source = T/study/'summary.json'
    report = read(source)
    assert all(sha(ROOT/'scripts'/name)==digest for name,digest in report['code'].items())
    rows = cases()
    assert set(report['cases'])=={r['key'] for r in rows}
    code = [Path(__file__).resolve(), *[ROOT/'scripts'/t for t in (
            'receiver_ambient.py','bed_receiver.py','bed_samples.py','bed_occlusion.py','solve_ray_motion.py')]]
    for f in code:
        with (root/(f.name+'.txt')).open('xb') as o:
            o.write(f.read_bytes())
    save(root/'recipe.json',dict(study=study,summary_sha256=sha(source),workers=2,
          primary='ray1',comparison='bed_shift1',motion='ray1 f31 to f64, unchanged f0 to f30'))
    run(root,'pre_render',rows,code,threads=2)
    results = {}
    for row in rows:
        folder = root/row['key']
        info = read(folder/'complete.json')
        assert sha(folder/'control.npz')==info['control_sha256']
        assert info['labels_identical']==65 and len(info['rows'])==info['rendered']==34
        results[row['key']] = {k:info[k] for k in ('control_sha256','vs_ray','vs_bed','labels_identical','prefix_identical')}
    assert len(results)==6 and sha(source)==read(root/'recipe.json')['summary_sha256']
    save(root/'summary.json',dict(cases=results))


if __name__=='__main__':
    assert __debug__ and cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()
    if len(sys.argv)==3:
        launch(*sys.argv[1:])
    else:
        assert len(sys.argv)==4
        worker(*map(Path,sys.argv[1:]))
