"""Reconcile one point and one generic noun without access to annotations or the RGB-D planner."""
from prepare_projected_pickup import cv2,np,sys,Path,save,load,sha,OUT,ROOT,read,Image
from decode_click_scene import region


def select(a,xy):
    """Return a connected point mask, unchanged. A semantic region supplies an independent prompt."""
    A=a['instances']
    B=a['food']
    p=a['scores'].astype(float)
    q=a['food_scores'].astype(float)
    assert A.shape==(3,480,640) and B.shape[1:]==(480,640) and len(B)>0
    assert A.dtype==B.dtype==bool and p.shape==(3,) and q.shape==(len(B),)
    assert (p>=0).all() and (q>=0).all() and np.isfinite(p).all() and np.isfinite(q).all()
    x,y=xy
    assert 0<=x<640 and 0<=y<480
    hits=np.flatnonzero(B[:,y,x])
    assert len(hits)>0,'no text-prompted food region at this point'
    masks=np.stack([region(m,xy) for m in A])
    nouns=np.stack([region(B[b],xy) for b in hits])
    area=masks.sum((1,2))
    ok=(area>150)&(area<.09*480*640)
    assert ok.any() and nouns[:,y,x].all()
    intersect=(masks[:,None]&nouns).sum((2,3))
    union=area[:,None]+nouns.sum((1,2))
    agreement=intersect/(union-intersect)
    merit=ok[:,None]*p[:,None]*q[hits]*agreement
    i,j=np.unravel_index(merit.argmax(),merit.shape)
    assert merit[i,j]>0 and masks[i,y,x] and ok[i],'unresolved point and food agreement'
    return masks[i],nouns[j],dict(point=int(i),food=int(hits[j]),areas=area.tolist(),
        eligible=ok.tolist(),scores=p.tolist(),text_ids=hits.tolist(),noun_scores=q[hits].tolist(),
        noun_areas=nouns.sum((1,2)).tolist(),overlap=agreement.tolist(),joint=merit.tolist())


def main(source,observations,output):
    assert __debug__ and not output.exists()
    spec=read(source/'clicks.json')
    results=read(observations/'completed.json')
    assert spec==results['requests'] and len(spec)==len(results['rows'])>0
    output.mkdir()
    save(output/'protocol.json',dict(rule='maximize q(point) * q(food) * IoU over components containing the same click. Keep the point mask intact.',
         inputs=sha(source/'clicks.json'),observation=sha(observations/'completed.json'),
         code=sha(Path(__file__)),model=results['script_sha'],mode='development after seeing previous results'))
    records=[]
    for r,s in zip(spec,results['rows'],strict=True):
        pic=source/r['file']
        p=observations/(pic.stem+'.npz')
        assert sha(pic)==r['sha256'] and r['file']==s['file'] and s['arrays_sha']==sha(p)
        data=load(p)
        target,food,info=select(data,r['xy'])
        assert data['valid'][target].mean()>.90
        out=output/pic.stem
        out.mkdir()
        for img,name in [(target,'target'),(food,'food')]:
            Image.fromarray(img.astype('uint8')*255).save(out/(name+'.png'))
        info.update(target_sha=sha(out/'target.png'),food_sha=sha(out/'food.png'),src=r,file=pic.stem,obs_sha=s['arrays_sha'])
        save(out/'choice.json',info)
        records.append(info)
        print(pic.stem,'point',info['point'],'food',info['food'],'area',target.sum(),'agreement',float((target&food).sum()/(target|food).sum()),
              'score per point',np.max(info['joint'],axis=1),flush=True)
    save(output/'choices.json',records)


if __name__=='__main__':
    cv2.setNumThreads(1)
    assert len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
