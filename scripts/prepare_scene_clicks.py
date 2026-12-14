"""Propose one interior click per development target. Send only point + RGB to observation."""
from prepare_projected_pickup import ROOT, OUT, read, save, sha, load
from PIL import Image
import cv2
import numpy as np

T=ROOT/'outputs'/'pickup_transfer_20261213'
dst=OUT/'click_inputs'
dst.mkdir()
requests=[]
key={}
cases=read(T/'grid1'/'protocol.json')['attempts'][::3]
for i,spec in enumerate(cases,1):
    src=T/spec['group']/'inputs'/spec['name']/'scene.npz'
    s=load(src)
    mask,im=s['target'],s['photo']
    assert im.shape==(480,640,3) and mask.dtype==bool and mask.any()
    d=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    y,x=np.unravel_index(d.argmax(),mask.shape)
    assert mask[y,x] and d[y,x]>4
    p=dst/('s%02d.png'%i)
    Image.fromarray(im).save(p)
    requests.append(dict(file=p.name,sha256=sha(p),xy=[int(x),int(y)]))
    key[p.stem]=dict(name=spec['name'],src=src.relative_to(T).as_posix(),src_sha=sha(src),
        radius_px=float(d[y,x]),origin='center of the largest disk in the supplied development mask')
assert len(requests)==len(key)==6
save(dst/'clicks.json',requests)
save(T/'click_key.json',key)
print([q['xy'] for q in requests])
