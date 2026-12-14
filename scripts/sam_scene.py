"""Construct a single solid from RGB, one positive click, SAM3 and MoGe data. No old mask or pose."""
from pathlib import Path
import sys
from sam_pair import select,read,save,load,sha,np,cv2,Image
from decode_click_scene import dilate
from build_pickup_rgbd import build


def prepare(source,cache,name,dest):
    assert name==Path(name).name and not dest.exists()
    painter=read(cache/'completed.json')
    asks=read(source/'clicks.json')
    assert asks==painter['requests'] and painter['script_sha']==sha(Path(__file__).with_name('observe_click_scene.py'))
    q,=[r for r in asks if r['file']==name+'.png']
    reply,=[r for r in painter['rows'] if r['file']==q['file']]
    photo=source/q['file']
    p=cache/(name+'.npz')
    assert sha(photo)==q['sha256'] and sha(p)==reply['arrays_sha']
    a=load(p)
    xy=q['xy']
    mask,semantic,trace=select(a,xy)
    assert a['valid'][mask].mean()>.9 and semantic[tuple(xy[::-1])]
    assert a['depth'].shape==mask.shape==a['valid'].shape==(480,640) and a['K'].shape==(3,3)
    plates=a['plate']
    assert plates.shape[1:]==mask.shape and len(plates)>0 and plates.dtype==bool
    hulls=[cv2.convexHull(cv2.findNonZero(v.astype('uint8'))) for v in plates]
    covers=np.array([cv2.pointPolygonTest(h,tuple(xy),False)>=0 for h in hulls])
    assert covers.any(),'click must be enclosed by an observed plate'
    area=np.array([cv2.contourArea(h) for h in hulls])
    j=int(np.argmax(np.where(covers,a['plate_scores']*np.sqrt(area),-np.inf)))
    span=max(cv2.minAreaRect(hulls[j])[1])
    support=plates[j]&a['valid']&~dilate(~plates[j],6)&~dilate(a['food'].any(0)|mask,7)
    assert support.sum()>350 and not (mask&support).any() and span>0
    dest.mkdir()
    obs=dest/'measurement'
    obs.mkdir()
    Image.open(photo).save(obs/'photo.png')
    Image.fromarray(mask.astype('uint8')*255).save(obs/'target.png')
    Image.fromarray(support.astype('uint8')*255).save(obs/'plate.png')
    with (obs/'camera.npz').open('xb') as f:
        np.savez_compressed(f,depth=a['depth'],K=a['K'],plate_span_px=span)
    save(obs/'choice.json',dict(request=q,answers=reply,selection=trace,plate=j,plate_pixels=int(support.sum())))
    build(obs,dest/'scene')
    z=load(dest/'scene/scene.npz')
    report=read(dest/'scene/reconstruction.json')
    assert np.array_equal(z['photo'],np.asarray(Image.open(photo))) and not (mask&~z['target']).any()
    extra=int((z['target']&~mask).sum())
    assert extra==report['holes']['added']
    save(dest/'complete.json',dict(photo=q['sha256'],click=xy,point=trace['point'],food=trace['food'],
        input_mask=int(mask.sum()),filled=extra,final_mask=int(z['target'].sum()),
        identifiers=read(dest/'scene/identity.json'),script=sha(Path(__file__))))
    print(name,'index',trace['point'],'pixels',int(mask.sum()),'depth-confirmed internal holes filled',extra,
          'volume error',report['mesh']['relative_gap'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5,'sam_scene.py INPUTS OBSERVATIONS STEM OUTPUT'
    cv2.setNumThreads(1)
    prepare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
