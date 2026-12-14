"""Isolate the tool's radiance and pixel response on fixed pickup controls."""
from prepare_projected_pickup import (read,save,load,sha,setup,store,scene,frame_mesh,apply,OUT,
                                      KEYS,Image,sys,cv2,np)
from foodstateedit.video.pickup_optics import integrate
from foodstateedit.video.contour_render import raster_depth_normal
from foodstateedit.conservation.rigid_state import render_payload


def expose(s,d,tr,frames,layers,receiver,selected):
    K=s['state']['intrinsics']
    W=s['W']; food=s['model']; bg=s['state']['after_depth']
    env=cv2.GaussianBlur((d['rgb'].astype('float32')/255)**2.2,(0,0),8)
    result=frames.copy()
    metrics=[]
    for i in selected:
        m=layers['labels'][i]==2
        if not m.any():
            v=apply(tr['poses_camera'][i],frame_mesh(s,tr,i)['vertices'])@K.T
            assert i<=2 and np.min(v[:,0]/v[:,2])>=383.5, ('unexpected invisibility',s['kind'],i)
            continue
        pose=tr['poses_camera'][i]
        M=tr['material_poses_camera'][i]
        mesh=frame_mesh(s,tr,i)
        z,_=raster_depth_normal(apply(M,food['vertices_source']),food['faces'],K,384,288)
        under=frames[i].copy()
        under[m]=receiver[i,m]
        behind=m&(z<bg+.001*W)
        if behind.any():
            rgb,_,_=render_payload(dict(food,transform=M),d['rgb'],K,384,288)
            under[behind]=rgb[behind]
        out,alpha=integrate(under,mesh,pose,s['kind'],W,K,np.minimum(z,bg),env)
        l1=float(np.abs(out[m].astype(float)-frames[i,m]).mean())
        assert l1>0 and np.max(alpha)>0 and np.array_equal(out[alpha==0],frames[i,alpha==0])
        metrics.append(dict(frame=int(i),active_pixels=int(m.sum()),effective_pixels=float(alpha.sum()),
                            delta_l1=l1,before_std=float(frames[i,m].mean(1).std()),after_std=float(out[m].mean(1).std())))
        result[i]=out
    assert metrics
    print(s['kind'],len(metrics),'tool delta',np.mean([m['delta_l1'] for m in metrics]),metrics[-1],flush=True)
    return result,metrics


def run(dest):
    setup(dest)
    for k in KEYS:
        s,d=scene(k)
        folder=OUT/'light'/'conditions'/k
        tr=load(folder/'trajectory.npz')
        layers=load(folder/'layers.npz')
        assert sha(folder/'layout.npy')==read(folder/'condition.json')['layout_sha256']
        frames=np.load(folder/'layout.npy',allow_pickle=False)
        receiver=load(folder/'optics.npz')['receiver']
        result,metrics=expose(s,d,tr,frames,layers,receiver,range(33))
        store(dest,k,d,tr,result,layers['labels'],layers['z'],dict(response=metrics))
        assert sha(dest/'conditions'/k/'trajectory.npz')==sha(folder/'trajectory.npz')
    save(dest/'run_info.json',dict(cases=KEYS,seeds=[11,23],changed='tool material, analytic normal, coverage and PSF',
        shared='light trajectory, geometry, receiver, contact, prompt and VACE settings',control='light'))


if __name__=='__main__':
    assert __debug__
    run(OUT/sys.argv[1])
