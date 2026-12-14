"""A photo cutout with one constant inverse-depth plane and a fixed material anchor."""
from pathlib import Path
from hashlib import sha256
import os
import sys
from time import perf_counter
if not __debug__:
    raise RuntimeError('Assertions are required')
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
OUT = ROOT/'outputs/pickup_paper_20261214/flat'
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
cache = ('\\\\?\\' if os.name=='nt' else '')+str(OUT/'numba')
os.environ['NUMBA_CACHE_DIR'] = cache
import numba
from coupled_pickup import (np,cv2,T,prepare,calibrated_scene,read,load,save,sha,motion_state)
from foodstateedit.utensils.natural_motion import apply,project
from foodstateedit.utensils.rolling_contact import solid_center
from foodstateedit.video.contour_render import raster_depth_normal
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
assert cv2.getNumThreads()==1 and numba.config.CACHE_DIR==cache and numba.config.NUMBA_NUM_THREADS==1
BASE = T/'coupled1'


def frozen():
    cfg = read(BASE/'inputs.json')
    assert cfg['code']==sha(HERE/'coupled_pickup.py')
    assert cfg['ambient']==sha(HERE/'receiver_ambient.py')
    assert cfg['time']==sha(T/'beat3/clock.json')
    jobs = cfg['cases']
    assert len(jobs)==len({a['key'] for a in jobs})==10
    assert {r['key']:r['exit_code'] for r in read(BASE/'outcomes.json')}=={j['key']:0 for j in jobs}
    for j in jobs:
        assert j['path_type']=='arc' and Path(j['carry']).name==j['key']
        assert all(Path(j[k]).resolve().is_relative_to(T.resolve()) for k in ('src','carry','base','reference'))
    return jobs


def stage(job,dest):
    k = job['key']
    parent = Path(job['carry'])
    rec = read(BASE/k/'complete.json')
    carry = read(parent/'complete.json')
    assert dest.name==k and not dest.exists() and dest.resolve().is_relative_to(OUT.resolve())
    assert rec['parent']==job and rec['request']==carry['request'] and rec['tool']==carry['tool']
    assert rec['control_sha256']==sha(BASE/k/'control.npz')
    assert rec['pose_sha256']==sha(parent/'motion.npz') and rec['orientation']==sha(parent/'orientation.json')
    assert rec['binding']['bind_frame']==28 and rec['relative_volume_error']<1.e-8
    if rec['tool'] in ('spoon','chopsticks'):
        assert read(parent/'after_force.json')['peak_required_normal_mg']<=5.
    keys,x,s,target = prepare(Path(job['src']),rec['tool'],dest)
    assert keys==rec['request']
    cam = calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    assert np.array_equal(cam['target'],x['target'])
    m = load(parent/'motion.npz')
    assert np.array_equal(m['load_attached'],np.arange(65)>=28)
    assert m['poses_camera'].shape==m['material_poses_camera'].shape==(65,4,4)
    assert m['poses_camera'].dtype==m['material_poses_camera'].dtype==np.float64
    assert np.max(np.abs(m['tool_vertices'][28:]-m['tool_vertices'][28]))<1.e-8*cam['W']
    control = load(BASE/k/'control.npz')
    rgb = np.bitwise_xor.accumulate(control['xor'],axis=0)
    labels = control['labels']
    assert rgb.shape==(65,480,640,3) and labels.shape==(65,480,640)
    assert rgb.dtype==labels.dtype==np.uint8
    assert np.array_equal(rgb[0],x['photo']) and np.array_equal(labels[0],x['target'])
    return rec,x,s,cam,m,rgb,labels


def fit(cam,anchor):
    F,K = cam['food'],cam['K']
    C = solid_center(F)
    V = F['vertices_source']
    top = F['faces'][F['observed_faces']]
    base = F['faces'][F['bottom_faces']]
    assert np.array_equal(V[:len(F['top_source'])],F['top_source'])
    assert len(top)==len(base) and top.min()==0 and top.max()==len(F['top_source'])-1
    assert len(V)==2*len(F['top_source'])
    assert np.max(abs(project(F['top_source'],K)-project(F['underside_source'],K)))<1.e-8
    z = raster_depth_normal(V,top,K,640,480)[0]
    valid = cam['target']&np.isfinite(z)
    assert valid.sum()>.95*cam['target'].sum()
    yy,xx = np.nonzero(valid)
    rays = np.c_[xx+.5,yy+.5,np.ones(len(xx))]@np.linalg.inv(K).T
    inv = 1./z[valid].astype(float)
    assert np.max(abs(rays[:,2]-1.))<1.e-12
    if anchor=='center':
        q0 = C/(C@C)
        B = np.linalg.svd(C[None])[2][1:].T
        coeff,_,rank,_ = np.linalg.lstsq(rays@B,inv-rays@q0,rcond=None)
        assert rank==2
        q = q0+B@coeff
        assert abs(C@q-1.)<1.e-12
    else:
        assert anchor=='front'
        q,_,rank,_ = np.linalg.lstsq(rays,inv,rcond=None)
        assert rank==3
    assert np.isfinite(q).all() and (rays@q).min()>0.
    # Use the mask-defining base triangulation, projected along the source rays.
    ids,idx = np.unique(base.ravel(),return_inverse=True)
    r = V[ids]/V[ids,2,None]
    assert (r@q).min()>0.
    v = r/(r@q)[:,None]
    f = idx.reshape(-1,3).astype(np.int64)
    normal = -q/np.linalg.norm(q)
    assert np.max(abs(v@q-1.))<1.e-12
    plane = dict(vertices_source=v,faces=f,observed_faces=np.ones(len(f),bool),
                 corner_normals_source=np.tile(normal,(len(f),3,1)))
    check = raster_depth_normal(v,f,K,640,480)[0]
    assert np.array_equal(np.isfinite(check),cam['target'])
    raw = rays*inv[:,None]**-1
    flat = rays/(rays@q)[:,None]
    info = dict(model=anchor,q=q.tolist(),center=C.tolist(),plane_center_residual=float(C@q-1.),
        sample_pixels=len(raw),target_pixels=int(cam['target'].sum()),rms_inverse_depth=float(np.sqrt(np.mean((rays@q-inv)**2))),
        rms_axial_W=float(np.sqrt(np.mean((raw[:,2]-flat[:,2])**2))/cam['W']))
    return plane,q,C,raw,flat,info


def homographies(K,M,q):
    H = K@(M[:,:3,:3]+M[:,:3,3,None]*q[None,None])@np.linalg.inv(K)
    assert H.shape==(len(M),3,3) and np.isfinite(H).all()
    return H


def transport(cam,m,plane,q,C,raw,flat):
    M = m['material_poses_camera'][28:]
    K = cam['K']
    H = homographies(K,M,q)
    C0 = K@C
    expected = project(M[:,:3,:3]@C+M[:,:3,3],K)
    predicted = project(H@C0,np.eye(3))
    drift = np.linalg.norm(predicted-expected,axis=1)
    uv = np.c_[project(raw,K),np.ones(len(raw))]
    shift,depth,normal_angle,clearance = [],[],[],[]
    for A,h in zip(M,H,strict=True):
        view = apply(A,plane['vertices_source'])
        depth.append(float(view[:,2].min()))
        n = np.linalg.solve(A[:3,:3].T,-q)
        center = apply(A,C)
        normal_angle.append(float(-(n@center)/np.linalg.norm(n)/np.linalg.norm(center)))
        clearance.append(float(((view-cam['origin'])@cam['axes'][:,2]).min()/cam['W']))
        exact = project(apply(A,raw),K)
        mapped = project(uv@h.T,np.eye(3))
        assert np.max(np.abs(mapped-project(apply(A,flat),K)))<1.e-7
        shift.append(float(np.sqrt(np.mean(((exact-mapped)**2).sum(1)))))
    return H,dict(center_drift_px=drift.tolist(),minimum_depth=min(depth),min_facing_cos=min(normal_angle),
        reprojection_rms_px=shift,min_clearance_W=min(clearance),clearance_W=clearance,
        min_determinant=float(np.linalg.det(H).min()))


def masks(cam,food,tool,P,M):
    # The native 2x z test, restricted to the bounding box of the working area.
    K,W = cam['K'],cam['W']
    vf = apply(M,food['vertices_source'])
    vu = apply(P,tool['vertices'])
    uv = project(np.vstack([vf,vu]),K)
    x0,y0 = np.maximum(0,np.floor(uv.min(0)-4).astype(int))
    x1,y1 = np.minimum([640,480],np.ceil(uv.max(0)+4).astype(int))
    w,h = x1-x0,y1-y0
    assert min(w,h)>0
    Kh = np.array([[2.,0.,-2*x0],[0.,2.,-2*y0],[0.,0.,1.]])@K
    z0 = cv2.resize(cam['bg_depth'][y0:y1,x0:x1],(2*w,2*h),interpolation=cv2.INTER_NEAREST)
    zf = raster_depth_normal(vf,food['faces'],Kh,2*w,2*h)[0]
    zt = raster_depth_normal(vu,tool['faces'],Kh,2*w,2*h)[0]
    b = (zf<=z0+.001*W)&(zf<=zt)
    a = (zt<=z0+.001*W)&(zt<zf)
    labels = np.zeros((480,640),np.uint8)
    labels[y0:y1,x0:x1] = cv2.resize(b.astype(np.uint8)+2*a.astype(np.uint8),
                                     (w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    hits = np.isfinite(zf)&np.isfinite(zt)
    return labels,dict(food=int(b.sum()),full=int(np.isfinite(zf).sum()),overlap=int(hits.sum()),
                       tool_in_front=int((a&hits).sum()),blocked=int((zf>z0+.001*W)[np.isfinite(zf)].sum()))


def probe(tag):
    folder = OUT/tag
    folder.mkdir(parents=True)
    jobs = frozen()
    results = []
    for j in jobs:
        k = j['key']
        rec,x,s,cam,m,rgb,labels = stage(j,folder/k)
        tool = motion_state(m,28)[0]
        for anchor in ('center','front'):
            plane,q,C,raw,flat,info = fit(cam,anchor)
            H,test = transport(cam,m,plane,q,C,raw,flat)
            samples = {}
            for frame in (28,29,38,59,64):
                P,M = m['poses_camera'][frame],m['material_poses_camera'][frame]
                label,report = masks(cam,plane,tool,P,M)
                base = labels[frame]
                orig = int((base==1).sum())
                visible = int((label==1).sum())
                report.update(original=orig,visible=visible,area_ratio=visible/orig,
                    xor_food=int(((label==1)^(base==1)).sum()),xor_tool=int(((label==2)^(base==2)).sum()),
                    open_target=int((cam['target']&(label==0)).sum()),target_pixels=int(cam['target'].sum()))
                samples[str(frame)] = report
            rec = dict(key=k,**info,**test,labels=samples)
            results.append(rec)
            save(folder/k/(anchor+'.json'),rec)
            print(k,anchor,'rmsW',round(info['rms_axial_W'],4),'floor',round(test['min_clearance_W'],4),
                  'view',round(test['min_facing_cos'],3),'anchor',round(max(test['center_drift_px']),3),
                  'f29 food/tool',samples['29']['xor_food'],samples['29']['xor_tool'],
                  'area64',round(samples['64']['area_ratio'],2),'late covered',samples['64']['target_pixels']-samples['64']['open_target'])
    assert len(results)==20
    save(folder/'summary.json',results)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isidentifier()
    probe(sys.argv[1])

