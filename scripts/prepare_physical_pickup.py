"""Development controls: one-radius withdrawal, matched reflective camera, even/odd shutter."""
from prepare_projected_pickup import (KEYS,OUT,save,read,load,np,sys,evidence,Image,cv2)
from prepare_native_scene import native_scene,camera_model,frame
from prepare_native_pickup import init,store_native
from foodstateedit.utensils.pickup_timing import retime
from foodstateedit.video.pickup_environment import calibrate


def prepare(variants):
    recipes={'paced640':(33,'motion clock only'),'optical640':(33,'motion clock and scene irradiance'),
             'optical24':(65,'motion clock and scene irradiance')}
    for v in variants:
        count,note=recipes[v]
        init(OUT/v,count,12*((count-1)//32),note)
    for k in KEYS:
        s,d,donors,src,seed,selected,mesh=native_scene(k)
        src_dir=OUT/'return640'/'conditions'/k
        meta=read(src_dir/'condition.json')
        assert meta['mesh']['entity_sha256']==mesh['entity_sha256']
        prev=load(src_dir/'trajectory.npz')
        st=s['state']
        K=np.diag([5/3,5/3,1.])@st['intrinsics']
        tr,clock=retime(prev,s['model']['vertices_source'],int(selected.sum()),K,st['T_plate'][:3,2],s['W'],.34)
        checks=evidence(s,tr)
        assert checks['binding_error']<1e-10 and checks['min_clearance_W']>.0003
        assert all(v['ready'] for v in checks['frames'][14:]) and checks['reverse_px']<1e-5
        assert checks['lift_backslide_W']<1e-5
        print(k,clock,'binding',checks['binding_error'],flush=True)
        trmeta=dict(mesh=mesh,timing=clock,withdrawal=meta['withdrawal'],shutter_half_in_12fps_samples=.12)
        for v in variants:
            cam=camera_model(s,d,tr,src,donors)
            assert np.array_equal(cam['target'],selected)
            count,note=recipes[v]
            settings=dict(trmeta)
            if v in ('optical640','optical24'):
                mask=cv2.resize(donors.astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
                cfg=calibrate(cam,mask)
                settings.update(optics=cfg)
                print('measured profiles',cfg['profiles'],'effective PSF',cfg['psf_px'],flush=True)
            t=np.linspace(0,32,count)
            clip=np.empty((count,480,640,3),np.uint8)
            labels=np.empty((count,480,640),np.uint8)
            if v=='optical24':
                even=OUT/'optical640'/'conditions'/k
                clip[::2]=np.bitwise_xor.accumulate(load(even/'frames.npz')['xor'],axis=0)
                labels[::2]=load(even/'layers.npz')['labels']
                for name,data in load(even/'trajectory.npz').items():
                    assert np.array_equal(tr[name],data)
                indices=range(1,count,2)
            else:
                indices=range(count)
            for i in indices:
                clip[i],labels[i]=frame(cam,t[i],.12)
            assert not np.any(labels[0]==2) and not np.any(labels[-1,selected])
            assert (labels[t>=15]==1).any((1,2)).all() and (labels[t>=15]==2).any((1,2)).all()
            clip[0]=src
            if v=='paced640':
                base=np.bitwise_xor.accumulate(load(src_dir/'frames.npz')['xor'],axis=0)
                assert np.array_equal(base[:15],clip[:15]) and np.array_equal(base[32],clip[32])
                delta=np.abs(base[15:31].astype(float)-clip[15:31]).mean()
                assert delta>0
                print('timing delta_l1',delta,flush=True)
            if v=='optical640':
                base=OUT/'paced640'/'conditions'/k
                prior=np.bitwise_xor.accumulate(load(base/'frames.npz')['xor'],axis=0)
                assert np.array_equal(load(base/'layers.npz')['labels'],labels)
                delta=float(np.abs(clip.astype(float)-prior)[labels==2].mean())
                assert delta>0 and np.isfinite(delta)
                print('optical delta_l1 (tool)',delta,flush=True)
                settings.update(utensil_delta_l1=delta)
            store_native(OUT/v,k,clip,settings)
            p=OUT/v/'conditions'/k
            save(p/'motion.json',checks)
            np.savez_compressed(p/'layers.npz',labels=labels,target=selected,old_target=seed,receiver=cam['region'])
            np.savez_compressed(p/'trajectory.npz',**tr)
            np.savez_compressed(p/'model.npz',**s['model'])
            Image.fromarray(cam['clean'].round().astype('uint8')).save(p/'receiver.png')


if __name__=='__main__':
    assert __debug__
    prepare(sys.argv[1:])
