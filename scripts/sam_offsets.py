"""Schedule a systematic sensitivity test. Uses the old method only for the displacement scale."""
from prepare_projected_pickup import cv2,np,sys,Path,save,load,sha,OUT,ROOT,read,Image
from build_transfer_gallery import BASE


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    source=OUT/'click_inputs'
    queries=read(source/'clicks.json')
    obs=read(OUT/'click_observations/completed.json')
    assert obs['requests']==queries and obs['script_sha']==sha(ROOT/'scripts/observe_click_scene.py')
    circle=np.arange(8)*np.pi/4
    unit=np.column_stack((np.cos(circle),np.sin(circle)))
    offsets=np.vstack([np.zeros(2),.5*unit,.8*unit])
    rows=[]
    for q in queries:
        name=Path(q['file']).stem
        x,y=q['xy']
        old=np.asarray(Image.open(BASE/'click/measurements'/name/'target.png'))>0
        r=float(cv2.distanceTransform(old.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[y,x])
        xy=np.rint(np.array([x,y])+r*offsets).astype(int)
        assert xy.shape==(17,2) and len(np.unique(xy,axis=0))==17
        assert old[xy[:,1],xy[:,0]].all()
        print(name,r)
        rows.append(dict(id=name,xy=xy.tolist(),radius=r))
    save(OUT/'sam_repeat_points.json',dict(requests=queries,coordinates=rows,sam_script=obs['script_sha'],
        algorithm=sha(ROOT/'scripts/sam_pair.py'),setup='point only vs point-food agreement. No image-specific edits.',
        design='8 directions at 0.5 and 0.8 local radii from central point, same coordinates for both methods',
        evidence='primary: same fixed development reference IoU per request and equal-photo mean, errors in both directions. Secondary: IoU vs own center choice.',
        nonresponse='If a click has no proposal in the allowed area range it is a rejection, no substituted mask. Report with denominator and pair coverage.',
        limitations='6 known photos and ideal simulated center clicks. Never label as independent or additional photos.'))
