"""Generic one-click to RGB-D scene adapter, one request, no upstream annotations."""
import sys
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
from prepare_projected_pickup import sha, read, save, load
from build_pickup_rgbd import build


def region(m,xy):
    assert m.shape==(480,640) and m.dtype==bool
    n,c=cv2.connectedComponents(m.astype('uint8'))
    code=c[xy[1],xy[0]]
    return (c==code) & (code>0)


def dilate(m,r):
    return cv2.dilate(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0


def infer(source,obs,name,output):
    spec,=[r for r in read(source/'clicks.json') if r['file']==name+'.png']
    record,=[r for r in read(obs/'completed.json')['rows'] if r['file']==name+'.png']
    image=source/spec['file']
    cache=obs/(name+'.npz')
    assert sha(image)==spec['sha256'] and sha(cache)==record['arrays_sha']
    a=load(cache)
    assert a['instances'].shape==(3,480,640) and a['scores'].shape==(3,)
    xy=spec['xy']
    # A single piece. Score alternatives purely from SAM confidence within
    # the admissible footprint. Do not choose by an earlier annotated target.
    parts=np.stack([region(m,xy) for m in a['instances']])
    pixels=parts.sum(axis=(1,2))
    eligible=(pixels>150)&(pixels<.09*480*640)
    print(name,'instance pixels',pixels,'rank',a['scores'],flush=True)
    assert eligible.any(),'no point-containing, bite-sized component'
    j=int(np.argmax(np.where(eligible,a['scores'],-np.inf)))
    target=parts[j]
    assert target[xy[1],xy[0]] and a['valid'][target].mean()>.90
    dest=output/'measurements'/name
    dest.mkdir(parents=True)
    Image.open(image).save(dest/'photo.png')
    Image.fromarray(target.astype('uint8')*255).save(dest/'target.png')
    save(dest/'selection.json',dict(request=spec,ans_sha=sha(cache),areas=pixels.tolist(),
         scores=a['scores'].tolist(),candidate=j,points=int(target.sum())))
    # Distinguish the visible plate from the full footprint. Close inner
    # food holes for the containment test only; use measured plate pixels for depth.
    bank=a['plate']
    print('plate',a['plate_scores'],'food',a['food_scores'],flush=True)
    assert len(bank)>0 and len(a['food'])>0,'need visible plate and food instances'
    hulls=[cv2.convexHull(cv2.findNonZero(m.astype('uint8'))) for m in bank]
    covers=np.array([cv2.pointPolygonTest(h,tuple(xy),False)>=0 for h in hulls])
    assert covers.any(),'no plate surrounds the target'
    k=int(np.argmax(np.where(covers,a['plate_scores']*np.sqrt([cv2.contourArea(h) for h in hulls]),-np.inf)))
    span=max(cv2.minAreaRect(hulls[k])[1])
    assert span>0
    food=a['food'].any(axis=0)|target
    support=bank[k] & a['valid'] & ~dilate(~bank[k],6) & ~dilate(food,7)
    print('visible evidence',support.sum(),'apparent span',span,flush=True)
    assert support.sum()>350 and not np.any(support & target),'visible plate evidence insufficient'
    Image.fromarray(support.astype('uint8')*255).save(dest/'plate.png')
    with (dest/'camera.npz').open('xb') as f:
        np.savez_compressed(f,depth=a['depth'],K=a['K'],plate_span_px=span)
    build(dest,output/'inputs'/name)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    infer(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
