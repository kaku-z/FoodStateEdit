"""Per-frame, two-sided visibility floor on the three authorised development inputs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

if not __debug__:
    raise RuntimeError('Assertions required')
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'outputs/pickup_transfer_20261213'
OUT = DATA/'pinch_floor1'
OLD = DATA/'pinch_approach'
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
cache = '\\\\?\\'+str(OUT/'numba')
os.environ['NUMBA_CACHE_DIR'] = cache
import numba
import force_grip
import pinch_approach
os.environ['NUMBA_CACHE_DIR'] = cache
force_grip.T = OUT
pinch_approach.OUT = OUT
assert numba.config.CACHE_DIR==cache
from pinch_approach import np,cv2,qmc,read,save,sha,LO,HI,STEP,H,MU,BUDGET,PRESS,OPENING
from pinch_approach_geometry import screen,candidate
from foodstateedit.utensils.support_wrench import shafts
from foodstateedit.utensils.natural_motion import apply,project
from foodstateedit.video.contour_render import raster_depth_normal
from force_balance import compressed,cone_for_grasp,_beta,pressure_clear
from com_margin import box_margin


def prepare(scene,tag,parameters):
    assert scene in ('potato','broccoli','pineapple') and tag.isidentifier()
    src = DATA/'cross/inputs'/scene
    folder,keys,x,d,distance = force_grip.prepare_case(src,tag)
    assert folder.parent.parent==OUT and keys=={k:sha(src/k) for k in ('scene.npz','surface.npz')}
    d.raw[13] = (d.cloud-d.base)/d.W
    assert np.linalg.norm(d.raw[13],axis=1).max()<.45
    assert (H,MU,BUDGET,PRESS,OPENING)==(.0005,.4,5.,.08,.252)
    modules = sorted((ROOT/'scripts').glob('pinch_floor*.py'))+sorted((ROOT/'scripts').glob('pinch_approach*.py'))
    save(folder/'settings.json',dict(inputs=keys,parameters=parameters,h_W=H,mu=MU,budget=BUDGET,
         press=PRESS,opening=OPENING,code={p.name:sha(p) for p in modules},native=force_grip.provenance(),
         photo_sha256=sha256(x['photo'].tobytes()).hexdigest(),
         target_sha256=sha256(x['target'].tobytes()).hexdigest()))
    print('shell sizes',[len(d.raw[i]) for i in (2,9,13)],'neighbours',len(d.Q))
    return folder,keys,x,d,distance


def centers(d,held):
    tool,P,M = held
    local = apply(np.linalg.solve(P,M),d.cloud)/d.W
    patches = shafts(local,tool,d.W,.001)
    return np.stack([p.mean(0) for p,n in patches])*d.W


def footprint(d,held,centres):
    """Exact 2x contact raster of apparent_contact, retaining sub-threshold areas too."""
    mesh,P,M = held
    food,K = d.cam['food'],d.K
    v = apply(M,food['vertices_source'])
    rod = apply(P,mesh['vertices'])
    uv = project(apply(P,centres),K)
    axis = uv[1]-uv[0]
    assert np.linalg.norm(axis)>1.
    axis /= np.linalg.norm(axis)
    jaw = mesh['faces'][:,0]//62
    offsets = np.arange(0.,6.01,.5)
    y,x = np.mgrid[:96,:96]
    disk = (x-47.5)**2+(y-47.5)**2<32**2
    area = []
    for j,mid in enumerate(uv):
        A = np.array([[2.,0,48.-2*mid[0]],[0,2.,48.-2*mid[1]],[0.,0.,1.]])
        z = raster_depth_normal(v,food['faces'],A@K,96,96)[0]
        g = raster_depth_normal(rod,mesh['faces'][jaw==j],A@K,96,96)[0]
        core = np.isfinite(z)&disk
        assert core.any() and np.isfinite(g).any()
        yy,xx = np.nonzero(core)
        shift = (2*j-1)*axis[:,None,None]*offsets[None,:,None]*2.
        coverage = cv2.remap(np.isfinite(g).astype('float32'),(xx-shift[0]).astype('float32'),
                            (yy-shift[1]).astype('float32'),cv2.INTER_LINEAR)
        area.append(coverage.sum(1)/4.)
    area = np.array(area)
    assert area.shape==(2,13) and np.isfinite(area).all()
    return (offsets*np.cumprod(area>=1.,axis=1)).max(1),area


def statics(d,batch,i):
    geom = candidate(d,batch,i)
    held,row = compressed(d,geom)
    if held is None:
        return row
    C,patches,G = cone_for_grasp(d,held)
    b = np.r_[d.n@held[1][:3,:3],np.zeros(3)]
    beta = _beta(G,b)
    centres = centers(d,held)
    margin,area = footprint(d,held,centres)
    normals = np.array([n.mean(0)/np.linalg.norm(n.mean(0)) for p,n in patches])
    rays = apply(held[1],centres)
    rays /= np.linalg.norm(rays,axis=1,keepdims=True)
    alignment = (normals*(rays@held[1][:3,:3])).sum(1)
    up = normals@b[:3]
    row.update(beta=beta,margin_px=margin.tolist(),area_px2=area[:,:3].tolist(),
               normal_ray=alignment.tolist(),normal_up=up.tolist(),
               samples=[len(p) for p,n in patches],touch_neighbour_W=batch['neighbour'][i].tolist())
    if beta>.2:
        cert = box_margin(G,b,BUDGET)
        assert cert['radius_W']>0.
        safe = pressure_clear(d,geom,row['pressure_angle'])
        row.update(radius_W=cert['radius_W'],closing_clearance_W=safe)
        if safe<.001:
            row['rejected']='neighbour_during_press'
    return row


def run_batch(folder,d,pool):
    stats = Counter()
    rows = []
    with (folder/'static.jsonl').open('x',encoding='utf8') as log:
        for i,q in enumerate(pool['q']):
            row = dict(id=f'g{i}',q=q.tolist(),**statics(d,pool,i))
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if 'rejected' in row:
                stats[row['rejected']] += 1
                continue
            key = ('supported' if row['beta']>.2 else 'unsupported')+('_both' if min(row['margin_px'])>0. else '_weak')
            stats[key] += 1
            rows.append(row)
            if i%100==0 or key=='supported_both':
                print('static',i,dict(stats),perf_counter()-d.start)
    save(folder/'ranked.json',sorted(rows,key=lambda r:-r['beta']))
    save(folder/'summary.json',dict(counts=dict(stats),elapsed_s=perf_counter()-d.start))
    print(dict(stats),perf_counter()-d.start)


def explore(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    trial = pinch_approach.propose(a.level,a.seed)
    batch,trace = pinch_approach.dense(d,trial)
    save(folder/'counts.json',trace)
    assert batch is not None
    np.savez_compressed(folder/'dense.npz',**batch)
    run_batch(folder,d,batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','pineapple','broccoli'))
    p.add_argument('tag')
    p.add_argument('--seed',type=int,default=8451)
    p.add_argument('--level',type=int,default=18)
    explore(p.parse_args())
