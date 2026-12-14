"""Depth-only perturbation: re-observe the SAME photo, hold the trajectory and intrinsics fixed."""
from solve_ray_motion import DATA,read,load,save,sha,Path,np,cv2,raster_depth_normal,project,sys
from ray_batch import prior


def depth(p):
    x=load(p/'scene.npz')
    f=load(p/'surface.npz')
    K=np.diag([5/3,5/3,1.])@x['K']
    top=raster_depth_normal(f['vertices_source'],f['faces'][f['observed_faces']],K,640,480)[0]
    return x,K,top


def compare(q,click,new):
    a,K,z=depth(Path(q['src']))
    b,K2,z2=depth(click)
    assert np.array_equal(a['photo'],b['photo'])
    support=a['support']&b['support']
    assert support.sum()>100
    scale=np.median(a['depth'][support]/b['depth'][support])
    common=a['target']&b['target']&np.isfinite(z)&np.isfinite(z2)
    # Fix crop, pixel centre and bearing; the only perturbation is depth.
    y,x=np.where(common)
    ray=np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(K).T
    p=ray*z[common,None]
    alternate=ray*(z2[common,None]*scale)
    dz=(alternate-p)[:,2]/float(a['W'])
    assert len(x)>100 and np.max(np.abs(project(p,K)-project(alternate,K)))<1.e-8
    assert np.isfinite(dz).all() and np.abs(dz).mean()>0.
    metrics={}
    for name,plan in [('old',Path(q['base'])),('new',new)]:
        M=load(plan/'motion.npz')['material_poses_camera'][31:61]
        def project_all(X):
            d=X@M[:,:3,:3].transpose(0,2,1)+M[:,None,:3,3]
            assert d[...,2].min()>0
            return project(d,K)
        diff=np.linalg.norm(project_all(p)-project_all(alternate),axis=-1)
        assert diff.shape==(30,len(p)) and np.isfinite(diff).all()
        metrics[name]=dict(sha=sha(plan/'motion.npz'),rms_px=float(np.mean(diff**2)**.5),
                           p95_px=float(np.percentile(diff,95)),max_px=float(diff.max()),
                           curve=np.sqrt(np.mean(diff**2,axis=1)).tolist())
    return dict(key=q['key'],n=len(p),support=int(support.sum()),scale=float(scale),
                depth_mae_W=float(np.abs(dz).mean()),**metrics)


def evaluate(tag):
    out=DATA/tag
    mapping=read(DATA/'click_key.json')
    rows=[]
    for q in prior():
        src=Path(q['src'])
        code,=[k for k,v in mapping.items() if (DATA/v['src']).parent==src]
        r=compare(q,DATA/'click/inputs'/code,out/q['key'])
        rows.append(r)
        print(r['key'],r['n'],round(r['old']['rms_px'],4),round(r['new']['rms_px'],4),flush=True)
    old,new=[np.array([r[k]['rms_px'] for r in rows]) for k in ['old','new']]
    stats=dict(mean_before=float(old.mean()),mean_after=float(new.mean()),median_before=float(np.median(old)),
               median_after=float(np.median(new)),decreased=int(np.sum(new<old)))
    print(stats)
    save(out/'depth_shift.json',dict(common='both observations at the same pixel; no occlusion selection after lift',
        unit='pixels on 640 by 480, fixed K, f31 to f60 inclusive',rows=rows,stats=stats))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    evaluate(sys.argv[1])
