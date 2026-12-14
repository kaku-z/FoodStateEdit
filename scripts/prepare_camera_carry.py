"""Run the camera-constrained withdrawal with the calibrated response and identical exposure."""
from prepare_projected_pickup import (KEYS,OUT,save,read,sha,load,np,sys,frame_mesh,evidence,Image,cv2)
from prepare_native_scene import native_scene,camera_model,frame
from prepare_native_pickup import init,store_native
from foodstateedit.utensils.camera_carry import plan_camera
from foodstateedit.video.pickup_environment import calibrate


def build():
    parent=OUT/'optical24'
    init(OUT/'framed24',65,24,'Wrist displacement and full working end in camera')
    init(OUT/'framed640',33,12,'Every second pose of framed24')
    for key in KEYS:
        a=parent/'conditions'/key
        meta=read(a/'condition.json')
        s,d,donors,src,seed,mask,info=native_scene(key)
        assert info['entity_sha256']==meta['mesh']['entity_sha256']
        old=load(a/'trajectory.npz')
        tr,report=plan_camera(s['kind'],old,frame_mesh(s,old,15),s['model'],d['target'],s['state'],s['W'],s['distance_to_other'])
        check=evidence(s,tr)
        assert check['min_clearance_W']>.0003 and check['binding_error']<1.e-9
        assert all(x['ready'] for x in check['frames'][14:])
        assert check['reverse_px']<1e-5 and check['lift_backslide_W']<1e-5
        print('plan',key,report,flush=True)
        cam=camera_model(s,d,tr,src,donors)
        optical=calibrate(cam,cv2.resize(donors.astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0)
        assert np.array_equal(cam['target'],mask) and np.array_equal(np.asarray(Image.open(a/'receiver.png')),np.rint(cam['clean']).astype('uint8'))
        assert meta['shutter_half_in_12fps_samples']==.12 and sha(a/'frames.npz')==meta['archive_sha256']
        base=np.bitwise_xor.accumulate(load(a/'frames.npz')['xor'],axis=0)
        clip=base.copy()
        layers=load(a/'layers.npz')
        labels=layers['labels']
        for i in range(30,65):
            clip[i],labels[i]=frame(cam,i*.5,.12)
        assert not np.any(labels[-1,mask]) and np.array_equal(clip[:30],base[:30])
        assert all((labels[30:]==q).any((1,2)).all() for q in (1,2))
        delta=np.mean(np.abs(clip.astype(np.int16)-base),axis=(1,2,3))
        assert np.all(delta[:30]==0) and np.all(delta[34:]>0)
        print('input delta_l1',key,np.mean(delta[30:]),flush=True)
        for arm,stride in [('framed24',1),('framed640',2)]:
            p=OUT/arm/'conditions'/key
            store_native(OUT/arm,key,clip[::stride],dict(mesh=info,camera_plan=report,optics=optical,
                parent_layout_sha256=meta['layout_sha256'],shutter_half_in_12fps_samples=.12))
            save(p/'motion.json',check)
            save(p/'per_frame_delta.json',delta[::stride].tolist())
            np.savez_compressed(p/'layers.npz',**dict(layers,labels=labels[::stride]))
            np.savez_compressed(p/'trajectory.npz',**tr)
            np.savez_compressed(p/'model.npz',**s['model'])
            Image.fromarray(cam['clean'].round().astype('uint8')).save(p/'receiver.png')
            assert sha(a/'receiver.png')==sha(p/'receiver.png')


if __name__=='__main__':
    assert __debug__
    build()
