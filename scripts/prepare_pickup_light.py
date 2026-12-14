"""Isolate receiver reconstruction and moving illumination from motion and material."""
from prepare_projected_pickup import (read, save, load, sha, setup, store, scene, frame_mesh, apply,
                                      polygon, HIST, OUT, KEYS, Image, sys, cv2, np)
from foodstateedit.video.pickup_illumination import plate_without_contact, plate_camera, shadow_fraction
from foodstateedit.utensils.contact_actions import smooth


def shade(s,d,tr,original,labels,depths,donor,folder):
    # The missing piece and the penumbra are different unknowns. Only the
    # former is a hole in the observed surface; its old shadow must recede.
    W=s['W']
    model=s['model']
    rgb=d['rgb']
    target=d['target']
    clean,region=plate_without_contact(rgb,target,donor)
    Image.fromarray(np.rint(clean).astype('uint8')).save(folder/'receiver.png')
    origin,frame,base,lights=plate_camera(s['state'],W,target)
    y,x=np.mgrid[:288,:384]
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(s['state']['intrinsics']).T
    receiver=[]; shaded=[]; opacity=[]
    height=[]; shadow_l1=[]
    center=model['vertices_source'].mean(0)
    for i in range(33):
        P=tr['poses_camera'][i]
        M=tr['material_poses_camera'][i]
        mesh=frame_mesh(s,tr,i)
        food=(apply(M,model['vertices_source'])-origin)@frame/W
        tool=(apply(P,mesh['vertices'])-origin)@frame/W
        points=base.copy()
        f=labels[i]==1
        u=labels[i]==2
        # Rays to visible food are not plate samples. Replace them by the
        # actual surface points to put the utensil shadow on the food too.
        positions=(rays[f]*depths[i,f,None]-origin)@frame/W
        coverage=shadow_fraction(points,food,model['faces'],tool,mesh['faces'],lights)
        exposure=cv2.GaussianBlur(coverage,(0,0),.92)
        if i==0:
            A0=exposure.copy()
        displacement=np.linalg.norm(apply(M,center)-center)/W
        free=smooth(displacement/.064)
        # Relative illumination on intact neighbours; absolute illumination
        # in the previously occluded area. All factors are in log RGB.
        T=np.exp(-.40*exposure)
        ratio=np.exp(.40*(A0-exposure))
        bg=rgb*ratio[...,None]
        m=free*region
        m[target]=1.
        bg+=m[...,None]*(clean*T[...,None]-bg)
        receiver.append(np.rint(np.clip(bg,0,255)).astype('uint8'))
        opacity.append(exposure.astype(np.float16))
        shadow_l1.append(float(np.sum(exposure[~(f|u|target)])))
        height.append(float(displacement))
        out=bg.copy()
        # Compare against the original camera texture until the bite moves.
        assert f.any()
        contact=shadow_fraction(positions[None],food,model['faces'][:0],tool,mesh['faces'],lights)
        intrinsic=original[i,f] if displacement>1e-7 else rgb[f]
        out[f]=intrinsic*np.exp(-.29*contact[0,:,None])
        out[u]=original[i,u]
        if i==0:
            assert not u.any() and np.max(contact)==0
            out=rgb.copy()
        shaded.append(np.rint(np.clip(out,0,255)).astype('uint8'))
    result=np.stack(shaded)
    assert np.array_equal(result[labels==2],original[labels==2])
    delta=float(np.abs(result[1:].astype(float)-original[1:]).mean())
    assert delta>0 and np.max(shadow_l1)>0 and np.max(height)>.10
    print('receiver',s['kind'],'L1 vs motion',delta,'light area',np.round(shadow_l1[::5]),flush=True)
    np.savez_compressed(folder/'optics.npz',receiver=np.stack(receiver),coverage=np.stack(opacity),region=region)
    return result,dict(delta_l1_vs_motion=delta,shadow_area_px=shadow_l1,receiver_region=int(region.sum()),
                       displacement_W=height,light_samples=len(lights))


def run(dest):
    setup(dest)
    for k in KEYS:
        s,d=scene(k)
        source=OUT/'motion'/'conditions'/k
        folder=dest/'conditions'/k
        meta=read(source/'condition.json')
        assert meta['layout_sha256']==sha(source/'layout.npy')
        tr=load(source/'trajectory.npz')
        original=np.load(source/'layout.npy',allow_pickle=False)
        layers=load(source/'layers.npz')
        spec=next(c for c in read(HIST/'frozen/protocol.json')['cases'] if c['id']==k)
        plate=polygon(d['target'].shape,spec['support_polygon'])
        out,metrics=shade(s,d,tr,original,layers['labels'],layers['z'],plate,folder)
        store(dest,k,d,tr,out,layers['labels'],layers['z'],dict(lighting=metrics))
        assert sha(folder/'trajectory.npz')==sha(source/'trajectory.npz')
    save(dest/'run_info.json',dict(cases=KEYS,seeds=[11,23],changed='old penumbra removal, moving shadows, initial observed texture',
        shared='motion trajectory, geometry, depth labels, utensil shader, prompt and VACE settings',control='motion'))


if __name__=='__main__':
    assert __debug__
    run(OUT/sys.argv[1])
