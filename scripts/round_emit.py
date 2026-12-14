"""Build new pre-inference controls under the two depth envelopes, on fixed poses."""
from round_preview import setup,emit,load,read,save,sha,chromatic_scale,cv2,sys,Path,np
from foodstateedit.utensils.wrist_lift import solid_center


def run(src,base,shape):
    out=shape/'render'
    cam,sample,x,s,keys=setup(src,base,out,shape)
    info=read(shape/'shape.json')
    prior=read(base/'complete.json')
    assert prior['control_sha256']==sha(base/'control.npz')
    record=dict(rigid_source=sha(base/'motion.npz'),shape=info['sha256'])
    emit(cam,keys,x,out,sample,record,profile=chromatic_scale,unseen=s['state'])
    old=load(base/'motion.npz')
    new=load(out/'motion.npz')
    delta={k:float(abs(new[k]-old[k]).max()) for k in ['poses_camera','material_poses_camera','tool_vertices']}
    assert max(delta.values())<1.e-8 and np.array_equal(old['load_attached'],new['load_attached'])
    a,b=[load(p/'control.npz') for p in [base,out]]
    f,g=[np.bitwise_xor.accumulate(c['xor'],axis=0) for c in [a,b]]
    assert np.array_equal(f[0],g[0]) and np.array_equal(a['labels'][0],b['labels'][0])
    outside=(b['labels']==1)&(a['labels']!=1)
    inside=(a['labels']==1)&(b['labels']!=1)
    mask=(a['labels']==1)|(b['labels']==1)
    dy=np.abs(f.astype(np.int16)-g)
    change=float(dy[mask].mean())
    assert change>0 and np.count_nonzero(inside)>0
    cm=solid_center(cam['food'])
    w=new['material_poses_camera']
    X=w[:,:3,:3]@cm+w[:,:3,3]
    receipt=dict(changed_pose=delta,volume_ratio_vs_reconstruction=info['volume_ratio'],
        error_within_motion=read(out/'complete.json')['relative_volume_error'],
        carried_position=X.tolist(),fewer_pixels=inside.sum((1,2)).tolist(),
        more_pixels=outside.sum((1,2)).tolist(),delta_l1_food=change,
        delta_l1_per_frame=dy.mean((1,2,3)).tolist(),prior=sha(base/'control.npz'),new=sha(out/'control.npz'))
    save(out/'difference.json',receipt)
    print('delta food',change,'extra pixels',outside.sum(),'reduced',inside.sum(),flush=True)
    assert outside.sum()==0,('changed depth order outside old support',outside.sum())


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    run(*map(Path,sys.argv[1:]))
