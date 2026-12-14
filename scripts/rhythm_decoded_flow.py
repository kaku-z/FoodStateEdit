"""Sparse point flow in decoded pixels; no pose, control, future mask, or guide enters this estimator."""
from rhythm_decoded_media import cv2,np,HW,CLOCKS

PARAMS=dict(fixed_clocks=list(CLOCKS),offset_frames=[2,5,10,14],fps=24,
            reference='Frame zero raw colour and texture on an interior grid. Static anchors outside target guard.',
            field='Observed median translation of a fixed cohort after frame-zero background registration.',
            track='Adjacent pyramidal LK; remove a point forever at first failed cycle, no imputation.',
            target_core_R=.10,grid_interval_R=1/5.,background_guard_R=.60,
            lk_primary='2*clip(round(.21R),6,14)+1',lk_check='2*clip(round(.33R),8,21)+1',
            cycle_px=1.25,photo_error=24.,hue_ab=24.,luma=60.,
            bg='>=16, majority, hull >= 6 percent frame, median inlier error <=.75px',
            continuity='All f0..44 cycles pass. Compare Lab to f0 in >=80% of f28..44.',
            support='At least max(8,20% of seeds), >=60% of colour-surviving, hull >=.13 of original area.',
            direction='Per-seed residual <=.20R+.16*median norm on >=80% of f28..44',
            coherent='Similarity fit to f28 as a diagnostic only. Median residual <=.15R, >=60% within .20R.',
            uncertain='Flag spatial scatter >.20R or scale/sector disagreement, do not silently replace tracks.',
            R='sqrt(first target pixels / pi) in native 768 by 576 pixels',
            onset='First of two successive samples at or above .10R',
            half='First sample at or above half the displacement after 14 frames',
            timing='Return adjacent-frame sampling brackets. No interpolation.')


def seeds(gray,mask,radius):
    inward=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    outward=cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5)
    y,x=np.nonzero(mask)
    center=np.array([x.mean(),y.mean()])
    # Uniform samples cover the same physical selection in either movie.
    grid=max(4,round(radius/5.))
    offset=np.rint(center).astype(int)%grid
    j,i=np.mgrid[offset[1]:HW[0]:grid,offset[0]:HW[1]:grid]
    keep=inward[j,i]>=.10*radius
    target=np.c_[i[keep],j[keep]].astype('float32')
    assert len(target)>=16 and mask[target[:,1].astype(int),target[:,0].astype(int)].all()
    outer=outward>=.60*radius
    outer[:14]=False; outer[-14:]=False; outer[:,:14]=False; outer[:,-14:]=False
    bg=cv2.goodFeaturesToTrack(gray,300,.001,18,mask=outer.astype('uint8')*255,blockSize=5)
    assert bg is not None and len(bg)>=24
    return target,bg[:,0]


def flow(gray,xy,win):
    n=len(xy)
    z=np.full((len(gray),n,2),np.nan,dtype=np.float32)
    z[0]=xy
    err=np.full((len(gray),n,2),np.nan,dtype=np.float32)
    params=dict(winSize=(win,win),maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.01),minEigThreshold=2.e-5)
    for t in range(1,len(gray)):
        where=np.flatnonzero(np.isfinite(z[t-1,:,0]))
        if not len(where):
            break
        start=z[t-1,where]
        new,ok,loss=cv2.calcOpticalFlowPyrLK(gray[t-1],gray[t],start,None,**params)
        prev,rev,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[t-1],new,None,**params)
        delta=np.linalg.norm(prev-start,axis=1)
        valid=(ok[:,0]>0)&(rev[:,0]>0)&(delta<=1.25)&(loss[:,0]<24.)
        valid&=((new>=2.)&(new<np.array(HW[::-1])-2.)).all(1)
        z[t,where[valid]]=new[valid]
        err[t,where[valid]]=np.c_[delta[valid],loss[valid,0]]
    assert np.all(np.diff(np.isfinite(z).all(2).sum(1))<=0)
    return z,err


def camera(gray,background):
    points,_=flow(gray,background,21)
    maps=np.full((len(gray),2,3),np.nan)
    stats=[]
    for t,frame in enumerate(points):
        use=np.isfinite(frame[:,0])
        info=dict(frame=t,tracked=int(use.sum()),inliers=0)
        stats.append(info)
        if use.sum()<16:
            continue
        cur=frame[use]
        ref=background[use]
        A,good=cv2.estimateAffinePartial2D(cur,ref,method=cv2.RANSAC,ransacReprojThreshold=1.50)
        if A is None:
            continue
        sel=good[:,0].astype(bool)
        info['inliers']=int(sel.sum())
        if sel.sum()<max(16,.50*use.sum()):
            continue
        area=cv2.contourArea(cv2.convexHull(ref[sel]))/np.prod(HW)
        residual=np.linalg.norm(cur[sel]@A[:,:2].T+A[:,2]-ref[sel],axis=1)
        info.update(hull=float(area),median_px=float(np.median(residual)),
                    p90_px=float(np.quantile(residual,.90)),map=A.tolist())
        if area>=.06 and info['median_px']<=.75:
            maps[t]=A
    return maps,stats


def crossing(d,value,extra=0):
    good=d>=value
    for j in range(1,len(d)-extra):
        if good[j:j+1+extra].all():
            return [j-1,j]
    return None


def values(p):
    assert p.shape==(15,2) and np.isfinite(p).all() and np.max(abs(p[0]))<1.e-8
    d=np.linalg.norm(p,axis=1)
    info=dict(displacement_R=d.tolist(),shift_R=p.tolist(),onset=crossing(d,.10,1))
    if d[-1]>=.25:
        info.update(fraction=(d[[2,5,10,14]]/d[-1]).tolist(),half=crossing(d,.50*d[-1]))
        assert info['half'] is not None
    return info


def color_consistency(video,points,valid):
    ids=np.flatnonzero(valid)
    good=np.zeros(points.shape[1],bool)
    if not len(ids):
        return good
    data=[]
    for t in (0,*range(28,45)):
        xy=points[t,ids]
        taps=np.array([[i,j] for i in (-1.,0.,1.) for j in (-1.,0.,1.)],np.float32)
        colors=cv2.remap(video[t],xy[:,None]+taps,None,interpolation=cv2.INTER_LINEAR)
        lab=cv2.cvtColor(colors,cv2.COLOR_BGR2LAB)
        data.append(np.median(lab,axis=1))
    delta=np.asarray(data[1:])-data[0]
    # Tolerate isolated lighting changes, never bridge dropped optical-flow observations.
    consistent=(np.linalg.norm(delta[:,:,1:],axis=2)<=24.)&(abs(delta[:,:,0])<=60.)
    good[ids]=consistent.mean(0)>=.80
    return good


def cluster(points,valid,radius):
    q=points[28:45,valid]
    delta=(q-q[0])/radius
    mid=np.median(delta,axis=1)
    residual=np.linalg.norm(delta-mid[:,None],axis=2)
    extent=np.linalg.norm(mid,axis=1)
    accepted=(residual<=(.20+.16*extent[:,None])).mean(0)>=.80
    ids=np.flatnonzero(valid)
    return ids[accepted]


def consistency(points,radius):
    # A turning object can preserve its texture pattern while raw displacements spread.
    # Compare locations to a similarity, but never use fitted centres for the clock itself.
    points=np.ascontiguousarray(points)
    a=points[28]
    values=[]
    for j in range(28,45):
        f=points[j]
        A,_=cv2.estimateAffinePartial2D(a,f,method=cv2.RANSAC,ransacReprojThreshold=.15*radius)
        if A is None:
            return None
        e=np.linalg.norm(a@A[:,:2].T+A[:,2]-f,axis=1)/radius
        values.append([float(np.median(e)),float(np.mean(e<=.20)),float(np.linalg.norm(A[0,:2]))])
    e,frac,scale=np.asarray(values).T
    return dict(worst_median_R=float(e.max()),minimum_support=float(frac.min()),
                scale=[float(scale.min()),float(scale.max())])


def estimate(video,radius,z,maps,win):
    assert z.shape[0]==45 and maps.shape==(45,2,3)
    base=z[0]
    info=dict(win=win,initial=len(base),at28=int(np.isfinite(z[28,:,0]).sum()),
              at30=int(np.isfinite(z[30,:,0]).sum()),at44=int(np.isfinite(z[44,:,0]).sum()))
    valid=color_consistency(video,z,np.isfinite(z[44,:,0]))
    info['appearance']=int(valid.sum())
    if not np.isfinite(maps[28:45]).all():
        return dict(info,rejected=['background_registration'])
    if not valid.any():
        return dict(info,rejected=['no_continuous_colour_support'])
    loc=(z@maps[:,:,:2].transpose(0,2,1)+maps[:,None,:,2])
    use=cluster(loc,valid,radius)
    info['cohort']=use.tolist()
    if len(use)<3:
        return dict(info,rejected=['no_consensus'])
    seed=base[use]
    coverage=float(cv2.contourArea(cv2.convexHull(seed))/(np.pi*radius**2))
    info.update(count=len(use),hull_ratio=coverage,retention=len(use)/len(base),consensus=len(use)/int(valid.sum()))
    reasons=[]
    if len(use)<max(8,.20*len(base)):
        reasons.append('insufficient_tracks')
    if coverage<.13:
        reasons.append('insufficient_area')
    if info['consensus']<.60:
        reasons.append('split_motion')
    diagnostic=consistency(loc[:,use],radius)
    info['similarity_check']=diagnostic
    if diagnostic is None or diagnostic['worst_median_R']>.15 or diagnostic['minimum_support']<.60:
        reasons.append('incoherent_surface')
    if len(use)<8:
        return dict(info,rejected=reasons)
    clocks={}
    for b in CLOCKS:
        p=(loc[b:b+15,use]-loc[b,use])/radius
        mid=np.median(p,axis=1)
        residual=np.linalg.norm(p-mid[:,None],axis=-1)
        d=values(mid)
        d.update(scatter_R=np.median(residual,axis=1).tolist(),
                 p90_R=np.quantile(residual,.9,axis=1).tolist())
        # Delete one initial spatial quadrant at a time, retaining the other point IDs unchanged.
        center=np.median(base,axis=0)
        s=(seed[:,0]>=center[0]).astype(int)+2*(seed[:,1]>=center[1])
        variants=[]
        for quadrant in sorted(set(s)):
            take=s!=quadrant
            if take.sum()>=4:
                v=values(np.median(p[:,take],axis=1))
                variants.append(dict(omit=int(quadrant),n=int(take.sum()),**v))
        d['omit_quadrant']=variants
        clocks[str(b)]=d
        if 'half' not in d:
            reasons.append('unresolved_14_frame_displacement')
    info['spread_flag']=max(max(c['scatter_R']) for c in clocks.values())>.20
    info.update(clocks=clocks)
    if reasons:
        info['rejected']=sorted(set(reasons))
    return info


def observe(video,mask,radius):
    assert video.shape==(65,*HW,3) and video.dtype==np.uint8
    assert mask.shape==HW and mask.dtype==bool and radius>0
    cv2.setRNGSeed(0)
    gray=[cv2.cvtColor(v,cv2.COLOR_BGR2GRAY) for v in video[:45]]
    food,background=seeds(gray[0],mask,radius)
    maps,registration=camera(gray,background)
    results=[]
    archive=dict(bg=background,similarity=maps,seeds=food)
    for k,(fraction,lo,hi) in enumerate(((.21,6,14),(.33,8,21))):
        win=2*int(np.clip(round(radius*fraction),lo,hi))+1
        points,uncertainty=flow(gray,food,win)
        result=estimate(video,radius,points,maps,win)
        results.append(result)
        archive['tracks_'+str(k)]=points
        archive['flow_error_'+str(k)]=uncertainty
    return dict(radius_px=radius,registration=registration,windows=results),archive

