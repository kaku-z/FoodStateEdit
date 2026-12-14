"""Verify emitted scene, motion, sample-level visibility and decoded RGB controls."""
from entry_analyze import np,read,save,sha,load


def verify(src,out):
    done = read(out/'complete.json')
    keys = read(src/'identity.json')
    assert keys=={k:sha(src/k) for k in ('scene.npz','surface.npz')}
    assert read(out/'request.json')==dict(kind='fork',input_sha256=keys)
    assert done['request']==keys and done['tool']=='fork' and done['lift']==read(out/'withdraw.json')
    assert done['control_sha256']==sha(out/'control.npz') and done['relative_volume_error']<1.e-8
    m = load(out/'motion.npz')
    assert np.array_equal(m['load_attached'],np.arange(65)>=30)
    for k in ('poses_camera','material_poses_camera'):
        a = m[k]
        assert a.shape==(65,4,4) and np.isfinite(a).all()
    s,c = load(src/'scene.npz'),load(out/'control.npz')
    labels,frames = c['labels'],c['xor']
    assert frames.shape==(65,480,640,3) and labels.shape==(65,480,640)
    assert labels.dtype==frames.dtype==np.uint8 and np.array_equal(labels[0],s['target'])
    assert np.array_equal(frames[0],s['photo']) and not labels[-1,s['target']].any()
    np.bitwise_xor.accumulate(frames,axis=0,out=frames)
    delta = sum(int(np.abs(x.astype(np.int16)-frames[0]).sum()) for x in frames[1:])/frames[1:].size
    assert 0.<delta==done['mean_delta_l1']
    camera = read(out/'camera.json')
    assert camera['samples']==len(camera['rows'])==188 and camera['failed']==[]
    centers = [r for r in camera['rows'] if r['substep12']==0.]
    assert [r['frame'] for r in centers]==list(range(1,65))
    counts = (labels==2).sum((1,2))
    material = (labels==1).sum((1,2))
    assert counts[0]==0 and np.all(material>0.)
    assert all((counts[i]>0)==(q['visible']>0) for i,q in enumerate(centers,1))
    events = sorted(camera['rows'],key=lambda row:row['t12'])
    assert all((r['projected']>0)==(r['visible']>0) for r in events)
    first = next(r for r in events if r['projected']>0)
    assert all(r['visible']>0 for r in events if r['t12']>=first['t12'])
    record = dict(control_sha256=done['control_sha256'],motion_sha256=sha(out/'motion.npz'),
                  complete_sha256=sha(out/'complete.json'),mean_delta_l1=delta,
                  utensil_counts=counts.tolist(),target_counts=material.tolist(),
                  first_subsample=first,first_label_frame=int(np.flatnonzero(counts>0)[0]),
                  visibility_calls=len(events),fully_hidden_on_screen=0,
                  scene_obstructed_samples=sum(r['blocked_by_scene']>0 for r in events))
    save(out/'verified.json',record)
    print('verified',record['control_sha256'],record['motion_sha256'],'first label',record['first_label_frame'],flush=True)
