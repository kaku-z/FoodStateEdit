"""Local registration in raw frames. Never applied to the movies themselves."""
from measure_pickup_sequence import OUT,KEYS,control,video,ltx_result,read,save,np,cv2,sys


def displacement(expected,observed,label):
    # Keep the tool and its nearest two pixels out of the food template.
    # Use the rim on the free side. Do not normalize an empty or blank patch.
    t=(label==1).astype('uint8')
    u=(label==2).astype('uint8')
    mask=cv2.dilate(t,np.ones((5,5),'uint8')) & (1-cv2.dilate(u,np.ones((5,5),'uint8')))
    assert mask.sum()>40
    y,x=np.where(mask)
    radius=9
    x0,x1=int(x.min()),int(x.max()+1)
    y0,y1=int(y.min()),int(y.max()+1)
    pad=radius+7
    assert x0>=pad and y0>=pad and x1+pad<=640 and y1+pad<=480
    def band(im):
        x=cv2.cvtColor(im[y0-pad:y1+pad,x0-pad:x1+pad],cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.GaussianBlur(x,(0,0),.65)-cv2.GaussianBlur(x,(0,0),2.3)
    target=band(expected)[pad:-pad,pad:-pad]
    region=band(observed)[7:-7,7:-7]
    m=mask[y0:y1,x0:x1]
    assert np.linalg.norm(target*m)>0
    Z=cv2.matchTemplate(region,target,cv2.TM_CCORR_NORMED,mask=m)
    assert Z.shape==(19,19) and np.isfinite(Z).all()
    # Fit the continuous vertex of the three neighbouring correlations
    # independently along either axis. The outermost ring is the fit halo.
    yy,xx=np.asarray(np.unravel_index(Z[1:-1,1:-1].argmax(),Z[1:-1,1:-1].shape))+1
    def refine(a,b,c):
        curvature=2.*float(b)-float(a)-float(c)
        assert np.isfinite(curvature) and curvature>0,(a,b,c)
        return .5*(float(c)-float(a))/curvature
    dx=xx-radius+refine(*Z[yy,xx-1:xx+2])
    dy=yy-radius+refine(*Z[yy-1:yy+2,xx])
    return dict(dx=float(dx),dy=float(dy),n=int(m.sum()),zero_score=float(Z[radius,radius]),
                peak=float(Z[yy,xx]),limit=bool(max(abs(xx-radius),abs(yy-radius))==radius-1))


def alignment(input_rgb,labels,raw):
    assert raw.shape==input_rgb.shape or raw.shape==(65,576,768,3)
    assert len(raw)==len(labels)==len(input_rgb)==65
    rows=[]
    for t in range(65):
        im=raw[t]
        if im.shape[1]==768:
            im=cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA)
        rows.append(displacement(input_rgb[t],im,labels[t]))
    group=rows[30:]
    xy=np.array([[r['dx'],r['dy']] for r in group])
    movement=np.linalg.norm(np.diff(xy,n=2,axis=0),axis=1)
    pos=np.linalg.norm(xy,axis=1)
    return dict(curve=rows,peak_med=float(np.median([r['peak'] for r in group])),
        shift_med=float(np.median(pos)),shift_p90=float(np.quantile(pos,.9)),jitter_med=float(np.median(movement)),
        bound_hits=int(sum(r['limit'] for r in group)))


def run(where,axes):
    d=OUT/where
    d.mkdir()
    clips=[]
    for k in ([KEYS[1]] if any('/roll' in x for x in axes) else KEYS):
        for arg in axes:
            model,a=arg.split('/')
            if model=='a100':
                parent=read(OUT/'a100'/a/('with_'+a)/'settings.json')['parent']
                seeds=[11,23]
            else:
                assert model.startswith('ltx_')
                parent=a
                seeds=[11]
            src,labels=control(k,parent)
            for seed in seeds:
                clip=video(a,k,seed) if model=='a100' else ltx_result(model,a,k,seed)
                result=alignment(src,labels,clip)
                clips.append(dict(model=model,arm=a,case=k,seed=seed,**result))
                print(k.split('_')[0],a,seed,*[round(result[c],3) for c in
                      ['peak_med','shift_med','shift_p90','jitter_med','bound_hits']],flush=True)
    save(d/'alignment.json',dict(clips=clips,pixel_scale=[640,480],measure_window=[30,64],
        search_px=8,fit='separable parabolic',definition='registration of visible food against its own control, not an identity score'))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>=3
    cv2.setNumThreads(2)
    run(sys.argv[1],sys.argv[2:])
