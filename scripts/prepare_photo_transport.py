"""Measured optical support and light distribution on the camera-constrained path."""
from prepare_projected_pickup import KEYS,OUT,save,read,sha,load,np,sys,frame_mesh,evidence,Image,cv2
from prepare_native_scene import native_scene,camera_model,frame
from prepare_native_pickup import init,store_native
from foodstateedit.video.pickup_environment import calibrate
from foodstateedit.video.photo_transport import foreground,source_light


def residual(c,layers,high,clean):
    # Project an uncovered static edge onto its own colour direction, after
    # dividing out achromatic brightness; no brightness-only shadow counts.
    def uv(im):
        x=im.astype(float)
        return x/np.maximum(x.sum(2,keepdims=True),1.)
    d=cv2.distanceTransform((~layers['target']).astype('uint8'),2,5)
    v=uv(high)-uv(clean)
    edge=(d>0)&(d<=1.45)&layers['receiver']&(np.linalg.norm(v,axis=-1)>.032)
    assert edge.sum()>20
    trace=[]
    for i in range(13,44):
        coverage=cv2.dilate((layers['labels'][i]>0).astype('uint8'),np.ones((3,3),np.uint8))
        observe=edge&(coverage==0)
        count=np.count_nonzero(observe)
        if count>0:
            e=uv(c[i])-uv(clean)
            signal=np.sum(v[observe]*e[observe],1)/np.sum(v[observe]**2,1)
            trace.append(dict(frame=i,n=int(count),projected=float(np.mean(signal))))
    assert len(trace)>0
    return trace


def build():
    init(OUT/'photo24',65,24,'A mixed boundary belongs to the lifted foreground. Fit the illumination to the receiver.')
    init(OUT/'photo640',33,12,'Even indices of photo24')
    for k in KEYS:
        s,d,donors,src,seed,mask,info=native_scene(k)
        p=OUT/'framed24/conditions'/k
        a=read(p/'condition.json')
        assert a['mesh']['entity_sha256']==info['entity_sha256'] and a['archive_sha256']==sha(p/'frames.npz')
        tr=load(p/'trajectory.npz')
        cam=camera_model(s,d,tr,src,donors)
        optics=calibrate(cam,cv2.resize(donors.astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0)
        assert np.array_equal(mask,cam['target'])
        material=foreground(cam)
        light=source_light(cam)
        print(k,'material',material,'light',light,flush=True)
        base=np.bitwise_xor.accumulate(load(p/'frames.npz')['xor'],axis=0)
        layers=load(p/'layers.npz')
        clip=np.empty_like(base)
        clip[0]=src
        for i in range(1,65):
            clip[i],label=frame(cam,i*.5,.12)
            assert np.array_equal(label,layers['labels'][i])
        assert np.array_equal(clip[0],base[0]) and not layers['labels'][-1,mask].any()
        dif=np.abs(clip.astype(np.int16)-base)
        texture_error=float(dif[layers['labels']==1].mean())
        assert texture_error>0
        samples=dict(before=residual(base,layers,src,cam['clean']),after=residual(clip,layers,src,cam['clean']))
        print(k,'food delta_l1',texture_error,'probe counts',len(samples['before']),len(samples['after']),flush=True)
        for arm,stride in [('photo24',1),('photo640',2)]:
            q=OUT/arm/'conditions'/k
            store_native(OUT/arm,k,clip[::stride],dict(mesh=info,camera_plan=a['camera_plan'],optics=optics,
                material=material,light_fit=light,food_delta_l1=texture_error,shutter_half_in_12fps_samples=.12,
                parent_layout_sha256=a['layout_sha256']))
            save(q/'motion.json',read(p/'motion.json'))
            save(q/'sensor_edge_24fps.json',samples)
            np.savez_compressed(q/'layers.npz',**dict(layers,labels=layers['labels'][::stride]))
            np.savez_compressed(q/'trajectory.npz',**tr)
            np.savez_compressed(q/'model.npz',**s['model'])
            Image.fromarray(cam['clean'].round().astype('uint8')).save(q/'receiver.png')
            assert sha(p/'receiver.png')==sha(q/'receiver.png')


if __name__=='__main__':
    assert __debug__
    build()
