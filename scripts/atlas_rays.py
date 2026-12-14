"""Actual per-frame projection of sampled source ray segments, for the offline viewer only."""
from ray_batch import prior, T
from prepare_projected_pickup import sha, read, load, Path
from ray_lift import source_rays, endpoints, project, np
import json, sys


def spaced(uv,w,n):
    good=w>0
    assert good.sum()>=n
    d=np.sum((uv-w@uv)**2,axis=1)
    found=[int(np.argmin(np.where(good,d,np.inf)))]
    dist=np.full(len(uv),np.inf)
    for _ in range(1,n):
        dist=np.minimum(dist,np.sum((uv-uv[found[-1]])**2,axis=1))
        found.append(int(np.argmax(good*dist)))
    assert len(set(found))==n
    return found


def derive(q):
    key=q['key']
    src,old,new=Path(q['src']),Path(q['base']),T/'ray1'/key
    record=read(new/'orientation.json')
    k=np.diag([5./3.,5./3.,1.])@load(src/'scene.npz')['K']
    a,b,w=source_rays(load(src/'surface.npz'),k)
    ids=spaced(project(a,k),w,13)
    sides=[]
    for name,loc,phase in [('old',old,'pre'),('new',new,'post')]:
        assert record[name+'_sha256']==sha(loc/'motion.npz')
        m=load(loc/'motion.npz')['material_poses_camera']
        assert m.shape==(65,4,4)
        p,r=endpoints(a,m,k),endpoints(b,m,k)
        rms=np.sqrt(np.sum((p-r)**2,axis=-1)@w)
        assert np.max(np.abs(rms[31:61]-record[phase]['series_px']))<1.e-7
        assert np.max(abs(p[0]-r[0]))<1.e-5
        seg=np.concatenate([p[:,ids],r[:,ids]],axis=2)
        assert np.isfinite(seg).all() and seg.shape==(65,13,4)
        sides.append(dict(rms=rms.round(4).tolist(),lines=seg.round(3).tolist()))
    assert sides[0]['lines'][:31]==sides[1]['lines'][:31]
    return dict(ids=ids,count=len(w),sides=sides)


if __name__=='__main__':
    assert __debug__
    data={q['key']:derive(q) for q in prior()}
    assert len(data)==11
    with (T/sys.argv[1]).open('x',encoding='utf8') as f:
        f.write('const rays='+json.dumps(data,allow_nan=False,separators=(',',':'))+';')
    print('11 paired paths, 65 frames each, 13 representative rays, full-vertex RMS recomputed')
