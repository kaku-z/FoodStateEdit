"""Hold source, grasp, 3D shapes and shutter fixed. Only the post-grasp translation varies."""
from prepare_projected_pickup import (KEYS,OUT,save,read,sha,load,np,sys,frame_mesh,evidence,Image)
from prepare_native_scene import native_scene,camera_model,frame
from prepare_native_pickup import init,store_native
from foodstateedit.utensils.retract_pickup import retract


def build_controls(arm,parent):
    dest=OUT/arm
    protocol=read(OUT/parent/'config.json')
    n=protocol['frames']
    assert (n,protocol['fps']) in ((33,12),(65,24))
    init(dest,n,protocol['fps'],'native wrist withdrawal')
    for k in KEYS:
        a=OUT/parent/'conditions'/k
        meta=read(a/'condition.json')
        s,d,donors,src,seed,selected,info=native_scene(k)
        assert info['entity_sha256']==meta['mesh']['entity_sha256']
        assert np.array_equal(load(a/'layers.npz')['target'],selected)
        old=load(a/'trajectory.npz')
        V=s['model']['vertices_source']
        st=s['state']
        tool=frame_mesh(s,old,15)['vertices']
        tr,report=retract(old,tool,d['target'],V,st['T_plate'],st['intrinsics'],s['W'],s['distance_to_other'])
        check=evidence(s,tr)
        assert check['min_clearance_W']>.0003 and all(x['ready'] for x in check['frames'][14:])
        assert check['reverse_px']<1e-5 and check['lift_backslide_W']<1e-5
        print('3D',k,report,flush=True)
        cam=camera_model(s,d,tr,src,donors)
        assert np.array_equal(cam['target'],selected)
        exposure=meta['shutter_half_in_12fps_samples']
        assert exposure==.12 and sha(a/'frames.npz')==meta['archive_sha256']
        parent_rgb=np.bitwise_xor.accumulate(load(a/'frames.npz')['xor'],axis=0)
        rgb=parent_rgb.copy()
        labs=load(a/'layers.npz')
        times=np.linspace(0,32,n)
        # The exposure of the binding instant includes a small interval after binding.
        changed=np.where(times>=15)[0]
        for i in changed:
            rgb[i],labs['labels'][i]=frame(cam,times[i],exposure)
        assert not labs['labels'][-1,selected].any()
        assert np.all((labs['labels'][changed]==2).any((1,2))) and np.all((labs['labels'][changed]==1).any((1,2)))
        dif=np.mean(np.abs(rgb.astype(np.int16)-parent_rgb),axis=(1,2,3))
        assert not np.any(dif[times<15]) and np.all(dif[times>=17]>0)
        print('first changed RGB frame',np.flatnonzero(dif)[0],'mean delta_l1 after binding',dif[changed].mean())
        store_native(dest,k,rgb,dict(parent=parent,parent_layout_sha256=meta['layout_sha256'],mesh=info,
                                     withdrawal=report,shutter_half_in_12fps_samples=exposure))
        p=dest/'conditions'/k
        save(p/'motion.json',check)
        save(p/'per_frame_delta.json',dif.tolist())
        np.savez_compressed(p/'layers.npz',**labs)
        np.savez_compressed(p/'trajectory.npz',**tr)
        np.savez_compressed(p/'model.npz',**s['model'])
        Image.fromarray(cam['clean'].round().astype('uint8')).save(p/'receiver.png')
        assert sha(a/'receiver.png')==sha(p/'receiver.png')


if __name__=='__main__':
    assert __debug__
    build_controls(sys.argv[1],sys.argv[2])
