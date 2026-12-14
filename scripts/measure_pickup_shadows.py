"""Does a moving cast shadow on stationary surfaces reach the decoded video?"""
from measure_pickup_sequence import OUT,KEYS,control,ltx_result,video,save,read,cv2,np,sys
from scipy.ndimage import gaussian_filter


def log_luma(rgb):
    assert rgb.dtype==np.uint8 and len(rgb)==65
    y=np.empty((65,240,320),np.float32)
    for t,im in enumerate(rgb):
        y[t]=cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(320,240),interpolation=cv2.INTER_AREA)
    return np.log(y+3.)


def projection(control_y,labels,raw_y):
    # Discard every location seen behind moving geometry, even if visible now.
    # Smooth over a 3x3 neighbourhood to reduce codec noise on faint penumbras.
    all_time=np.any(labels>0,axis=0)
    source=labels[0]==1
    assert all_time.any() and source.any()
    background=(cv2.distanceTransform((~all_time).astype('uint8'),2,5)>7)&(
                cv2.distanceTransform((~source).astype('uint8'),2,5)>18)
    free=cv2.resize(background.astype('float32'),(320,240),interpolation=cv2.INTER_AREA)==1.
    free&=control_y[0]>np.log(48.)
    target,observed=[gaussian_filter(y[0][None]-y,sigma=(0.,1.,1.),radius=(0,2,2)) for y in (control_y,raw_y)]
    anchor=free&(np.abs(target).max(0)<.006)
    # Require actual shadow variation away from every tool/load silhouette.
    area=free&(target[15:].max(0)>.04)&(np.ptp(target[15:],axis=0)>.035)
    assert area.sum()>90 and anchor.sum()>2000,(area.sum(),anchor.sum())
    def residual(d):
        corrected=d[15:,area]-np.median(d[15:,anchor],axis=1,keepdims=True)
        return corrected-corrected.mean(0)
    s,x=residual(target),residual(observed)
    assert s.shape==x.shape==(50,area.sum()) and min(s.std(),x.std())>0
    def dot(x,y):
        return np.einsum('ij,ij->',x,y,dtype=np.float64)
    power=dot(s,s)
    denom=np.sqrt(power*dot(x,x))
    return dict(pixels=int(area.sum()),reference_pixels=int(anchor.sum()),
                gain=float(dot(s,x)/power),correlation=float(dot(s,x)/denom),
                reverse_correlation=float(dot(s,x[::-1])/denom),control_rms=float(s.std()),
                output_rms=float(x.std()),residual_rms=float((x-s).std()))


def paired(control_y,labels,raw_y):
    # A fixed camera permits a direct comparison to the same sensor location
    # one third of a second later, including sites obscured at other times.
    def free(mask,radius):
        d=cv2.distanceTransform((~mask).astype('uint8'),2,5)
        return cv2.resize((d>radius).astype('float32'),(320,240),interpolation=cv2.INTER_AREA)==1.
    background=free(labels[0]==1,18)&(control_y[0]>np.log(48.))
    valid=np.stack([background&free(m>0,7) for m in labels])
    light=[gaussian_filter(y[0][None]-y,sigma=(0.,1.,1.),radius=(0,2,2)) for y in (control_y,raw_y)]
    anchor=valid.all(0)&(np.abs(light[0]).max(0)<.006)
    assert anchor.sum()>2000
    def contrast(d):
        change=d[23:65]-d[15:57]
        return change-np.median(change[:,anchor],axis=1)[:,None,None]
    pred,seen=map(contrast,light)
    select=valid[15:57]&valid[23:65]&(np.abs(pred)>.02)&(np.maximum(light[0][15:57],light[0][23:65])>.025)
    x=seen[select].astype(float)
    s=pred[select].astype(float)
    count=select.any(0).sum()
    assert count>90 and len(x)>500 and min(x.std(),s.std())>0 and (s>0).any() and (s<0).any()
    return dict(pixels=int(count),pairs=len(s),reference_pixels=int(anchor.sum()),
                gain=float((s@x)/(s@s)),correlation=float(np.corrcoef(s,x)[0,1]),
                control_rms=float(np.sqrt((s@s)/len(s))),output_rms=float(np.sqrt((x@x)/len(x))),
                sign_agreement=float((x*s>0).mean()),residual_rms=float(np.sqrt(np.mean((x-s)**2))))


def run(dest,mode,variants):
    measure={'fixed':projection,'paired':paired}[mode]
    d=OUT/dest;d.mkdir()
    rows=[]
    for k in ([KEYS[1]] if any('/roll' in x for x in variants) else KEYS):
        for axis in variants:
            folder,config=axis.split('/')
            arm,sep,parent=config.partition('=')
            c=parent if sep else arm
            rgb,labels=control(k,c)
            assert labels.shape==(65,480,640) and rgb.shape==(*labels.shape,3)
            y=log_luma(rgb)
            if folder=='a100':
                seeds=[11,23]
            else:
                assert folder.startswith('ltx_') and arm==c
                seeds=[11]
            for seed in seeds:
                if folder=='a100':
                    f=OUT/'a100'/arm/('with_'+arm)/k/str(seed)/'complete.json'
                    assert read(f)['layout_sha256']==read(OUT/c/'conditions'/k/'condition.json')['layout_sha256']
                    movie=video(arm,k,seed)
                else:
                    movie=ltx_result(folder,arm,k,seed)
                result=measure(y,labels,log_luma(movie))
                rows.append(dict(model=folder,case=k,arm=arm,seed=seed,**result))
                print(k,arm,seed,result['pixels'],round(result['gain'],3),round(result['correlation'],3),flush=True)
    save(d/'shadow_motion.json',dict(rows=rows,frames=[15,64],resolution=[320,240],mode=mode,
         meaning='Within-pixel temporal transfer of planned attenuation at unoccupied positions. Not physical light truth.'))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>3
    run(sys.argv[1],sys.argv[2],sys.argv[3:])
