"""Bidirectional surface maps between source photograph points and visible image pixels."""
from prepare_projected_pickup import KEYS,OUT,save,read,sha,load,np,sys,cv2,apply,project
from prepare_native_scene import native_scene,camera_model
from foodstateedit.video.native_pickup import state_at,projected
from foodstateedit.video.contour_render import raster_depth_normal


def correspondence(cam,labels,pose_at=state_at):
    n,h,w=labels.shape
    assert n in (33,65) and (h,w)==(480,640)
    K=cam['K'];V=cam['food']['vertices_source'];F=cam['food']['faces']
    observed=cam['food']['observed_faces']
    z,_=raster_depth_normal(V,F[observed],K,w,h)
    mask=np.isfinite(z)
    assert np.array_equal(mask,cam['target'])
    origin=cv2.erode(mask.astype('uint8'),np.ones((3,3),np.uint8))>0
    cloud=projected(origin,z,K)
    N=len(cloud)
    lookup=np.full((h,w),-1,np.int64)
    lookup[origin]=np.arange(N)
    rays=[];valid=[];samples=[];weights=[];loc=[];reproj=[]
    for i,t in enumerate(np.linspace(0.,32.,n)):
        tool,P,M=pose_at(cam,t)
        pts=apply(M,cloud)
        uv=project(pts,K)
        assert np.all(uv>1) and np.all(uv<[w-1,h-1])
        front,_=raster_depth_normal(apply(M,V),F[observed],K,w,h)
        back,_=raster_depth_normal(apply(M,V),F[~observed],K,w,h)
        tz,_=raster_depth_normal(apply(P,tool['vertices']),tool['faces'],K,w,h)
        seen=(front<np.minimum(tz,back))&(labels[i]==1)
        healthy=cv2.erode(seen.astype('uint8'),np.ones((3,3),np.uint8))>0
        x,y=uv.astype(int).T
        active=healthy[y,x]&(np.abs(front[y,x]-pts[:,2])<.004*cam['W'])
        assert active.sum()>.1*N,(t,active.sum(),N)
        valid.append(active)
        rays.append(uv/[w,h]*2-1)
        # Inverse projection is restricted to visible, photographed faces.
        a=projected(seen,front,K)
        orig=(a-M[:3,3])@np.linalg.inv(M[:3,:3]).T
        assert np.abs(apply(M,orig)-a).max()<1.e-7*cam['W']
        coords=project(orig,K)-.5
        x0,y0=np.floor(coords).astype(int).T
        sx,sy=(coords-np.floor(coords)).T
        ix=x0[:,None]+[0,1,0,1]
        iy=y0[:,None]+[0,0,1,1]
        assert np.all(ix>=0) and np.all(ix<w) and np.all(iy>=0) and np.all(iy<h)
        ids=lookup[iy,ix]
        b=np.column_stack([(1-sx)*(1-sy),sx*(1-sy),(1-sx)*sy,sx*sy])
        assert np.allclose(b.sum(1),1.)
        b*=((ids>=0)&active[ids])
        usable=b.sum(1)>.55
        assert usable.sum()>80,(i,usable.sum())
        if i>0:
            # Zero-weight entries are never sampled. Keep the actual visibility fraction at the boundary.
            picked=ids[usable]
            weights.append(b[usable])
            samples.append(i*N+np.where(b[usable]>0,picked,0))
            pixels=np.flatnonzero(seen)[usable]
            loc.append(i*h*w+pixels)
            xy=np.column_stack([pixels%w,pixels//w])
            reproject=(uv[picked]-.5)
            estimate=(reproject*b[usable,:,None]).sum(1)/b[usable].sum(1,keepdims=True)
            reproj.extend(np.linalg.norm(estimate-xy,axis=1))
    valid=np.stack(valid)
    pix=np.concatenate(loc)
    ids=np.concatenate(samples)
    b=np.concatenate(weights)
    assert len(pix)==len(np.unique(pix)) and pix[0]>=w*h and (labels.ravel()[pix]==1).all()
    assert np.all(valid.ravel()[ids[b>0]]) and (valid[:-1]&valid[1:]).any(axis=1).all()
    assert np.percentile(reproj,95)<.8
    out=dict(grid=np.asarray(rays,np.float32),valid=valid,indices=ids,pixels=pix,weights=b.astype(np.float32))
    info=dict(points=N,valid_points=valid.sum(axis=1).tolist(),consecutive_edges=int((valid[:-1]&valid[1:]).sum()),
        superseded_by_occlusion=int((valid[:-1]&~valid[1:]).sum()),pixel_sites=len(pix),
        photo_cycle_error_px_p50_p95_p99=np.percentile(reproj,[50,95,99]).tolist())
    return out,info


def prepare(dst,parents):
    dest=OUT/dst
    dest.mkdir()
    facts={}
    for name in parents:
        d=dest/name
        d.mkdir()
        facts[name]={}
        for key in KEYS:
            s,m,donors,image,seed,mask,mesh=native_scene(key)
            q=OUT/name/'conditions'/key
            info=read(q/'condition.json')
            assert info['mesh']['entity_sha256']==mesh['entity_sha256']
            tr=load(q/'trajectory.npz')
            cal=camera_model(s,m,tr,image,donors)
            l=load(q/'layers.npz')
            assert np.array_equal(l['target'],mask)
            tracks,details=correspondence(cal,l['labels'])
            p=d/(key+'.npz')
            np.savez_compressed(p,labels=l['labels'],target=mask,**tracks)
            facts[name][key]=dict(sha256=sha(p),layout_sha256=info['layout_sha256'],**details)
            print(name,key,'points',details['points'],'edges',details['consecutive_edges'],
                  'cycle px',details['photo_cycle_error_px_p50_p95_p99'],flush=True)
    save(dest/'masks.json',facts)


if __name__=='__main__':
    assert __debug__
    prepare(sys.argv[1],sys.argv[2:])
