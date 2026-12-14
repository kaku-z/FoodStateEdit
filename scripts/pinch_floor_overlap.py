"""Prefer nominal tip projections with actual inward room at both surface patches."""
from pinch_floor import (np,cv2,OUT,read,save,sha,prepare,argparse,project,raster_depth_normal,run_batch)
from scipy.ndimage import map_coordinates


def approximate(d,b):
    # The original, uncompressed triangle silhouette only sets the test order.
    # Full pressure, geometry and wrench tests are still performed independently.
    s = 3
    food = d.cam['food']
    K = np.diag([s,s,1.])@d.K
    z = raster_depth_normal(food['vertices_source'],food['faces'],K,640*s,480*s)[0]
    outside = cv2.distanceTransform((~np.isfinite(z)).astype('uint8'),cv2.DIST_L2,5)/s
    inside = cv2.distanceTransform(np.isfinite(z).astype('uint8'),cv2.DIST_L2,5)/s
    signed = inside-outside
    R = b['R'].transpose(0,2,1)
    origin = b['X']
    pairs = project(b['contact']@R*d.W+origin[:,None],d.K)
    sep = pairs[:,1]-pairs[:,0]
    length = np.linalg.norm(sep,axis=1)
    assert length.min()>1.
    normal = sep/length[:,None]
    mid = project(d.center,d.K)-pairs.mean(1)
    line = mid-(mid*normal).sum(1)[:,None]*normal
    off = 2.*np.linalg.norm(line,axis=1)/length
    center = 2.*np.linalg.norm(mid,axis=1)/length
    t = np.linspace(0.,.10,32)
    margins = []
    for j in range(2):
        rod = b['rods'][:,j]
        points = rod[:,0,None,:]*(1.-t[None,:,None])+rod[:,1,None,:]*t[None,:,None]
        world = points@R*d.W+origin[:,None]
        diameter = (.009+.008*t)*d.W*d.K[0,0]/world[:,:,2]
        pixels = project(world,d.K)
        local = (np.linalg.norm(pixels-pairs[:,j,None,:],axis=2)<14.)
        shift = pixels+(j*2.-1.)*normal[:,None]*1.
        uv = (shift*s-.5).transpose(2,0,1)
        value = map_coordinates(signed,uv[::-1],order=1,mode='nearest')
        assert local.any(1).all()
        margins.append(np.where(local,value+diameter,-np.inf).max(1))
    overlap = np.column_stack(margins)
    assert np.isfinite(overlap).all()
    return overlap,off,center


def run(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    assert a.source.isidentifier()
    src = OUT/a.source/folder.name
    assert read(src/'settings.json')['inputs']==keys
    with np.load(src/'dense.npz') as raw:
        b = dict(raw)
    gap,off,mid = approximate(d,b)
    best = gap.min(1)
    score = best-.85*b['score']-1.25*off-.45*mid
    eligible = np.ones(len(score),bool)
    eligible[read(src/'pressure_ids.json')] = False
    ids = np.flatnonzero(eligible)
    assert len(ids)>0
    pick = ids[np.argsort(-score[ids])[:a.quota]]
    print('candidates',len(ids),'tests',len(pick),'overlap',np.quantile(best[pick],[0,.25,.5,1]))
    save(folder/'source.json',dict(sha256=sha(src/'dense.npz'),tested=pick.tolist(),
        predicted_overlap=gap[pick].tolist(),nominal_line_halfspan=off[pick].tolist(),
        nominal_midpoint_halfspan=mid[pick].tolist(),score=score[pick].tolist()))
    run_batch(folder,d,{k:v[pick] for k,v in b.items()})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--quota',type=int,default=220)
    run(p.parse_args())

