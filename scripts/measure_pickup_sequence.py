"""Frame-aligned colour, surface detail and stability on the same 3 development photographs."""
from measure_pickup_transport import OUT,KEYS,video,np,cv2,read,save,load,sha,sys,common,terminal,rectified,corr,gray
from measure_pickup_color import difference,load_control
from prepare_native_pickup import first
from scipy.ndimage import map_coordinates
from hashlib import sha256
import csv

COHORT=('legacy','native640','return640','paced640','framed640')
GEOMETRY={'old640':'legacy','native640':'native640','smooth24':'native640','return640':'return640',
          'paced640':'paced640','optical640':'paced640','optical24':'paced640',
          'framed640':'framed640','framed24':'framed640','photo640':'framed640','photo24':'framed640',
          'seated24':'seated24','glide24':'glide24','yield24':'yield24','radiant24':'yield24',
          'clear24':'clear24','legible24':'legible24','arc24':'arc24','lift24':'lift24','panel24':'lift24','roll24':'roll24','balance24':'balance24'}


def control(k,arm):
    path=OUT/arm/'conditions'/k
    meta=read(path/'condition.json')
    if arm=='old640':
        clip=np.bitwise_xor.accumulate(load(path/'frames.npz')['xor'],axis=0)
        observed=load(OUT/'geometry_eval'/(k+'_legacy.npz'))['labels']
        ids=np.stack([cv2.resize(x,(640,480),interpolation=cv2.INTER_NEAREST_EXACT) for x in observed])
    else:
        clip,ids=load_control(k,arm)
    assert sha256(clip.tobytes()).hexdigest()==meta['layout_sha256']
    assert clip.shape[1:]==(480,640,3) and ids.shape==clip.shape[:3]
    return clip,ids


def ltx_result(folder,arm,k,seed):
    dest=OUT/folder/arm/k/str(seed)
    meta=read(dest/'complete.json')
    assert meta['raw_sha256']==sha(dest/'raw.mp4') and (meta['arm'],meta['case'],meta['seed'])==(arm,k,seed)
    v=cv2.VideoCapture(str(dest/'raw.mp4'))
    assert v.get(5)==24
    frames=[]
    for t in range(65):
        ok,im=v.read()
        assert ok and im.shape==(576,768,3)
        frames.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    assert not v.read()[0]
    v.release()
    return np.stack(frames)


def surface(x,t,grid,visible):
    # Pixel-centred sampling of the known source material. The visibility test
    # is conservative in the common 384x288 camera and re-used across resolutions.
    h,w=x.shape[:2]
    xy=(grid[t,visible]+.5)*(w/384)-.5
    assert np.isfinite(xy).all() and np.all(xy>0) and np.all(xy<[w-1,h-1])
    return cv2.remap(x,xy.reshape(-1,1,2),None,cv2.INTER_LINEAR)[:,0].astype(float)


def signals(src,generated,condition,ids,geometry,visible,background):
    stride=(len(condition)-1)//32
    assert stride in [1,2] and len(condition)==len(generated)
    C=condition[::stride]
    I=generated[::stride]
    L=ids[::stride]
    h,w=I.shape[1:3]
    assert I.shape==(33,h,w,3)
    grid=geometry['grid']
    assert background.shape==(480,640) and background.mean()>.3
    still=cv2.resize(background.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST_EXACT)>0
    if w==768:
        C=np.stack([cv2.resize(x,(w,h),interpolation=cv2.INTER_LANCZOS4) for x in C])
        L=np.stack([cv2.resize(x,(w,h),interpolation=cv2.INTER_NEAREST_EXACT) for x in L])
    assert C.shape==I.shape and L.shape==C.shape[:3]
    S=cv2.resize(src,(w,h),interpolation=cv2.INTER_LANCZOS4)
    indices=np.argwhere(visible[15:].any(0))
    assert len(indices)>0
    rows=[]
    for t in range(15,33):
        m=visible[t]
        assert m.sum()>35,(t,m.sum())
        a=surface(I[t],t,grid,m)
        b=surface(C[t],t,grid,m)
        uv=((np.argwhere(m)[:,::-1]+.5)*640/384-.5).astype('float32')
        pixels=cv2.remap(src,uv.reshape(-1,1,2),None,cv2.INTER_LINEAR)[:,0].astype(float)
        assert len(a)==len(b)==len(pixels)
        tensor=np.zeros((288,384),np.float32)
        support=cv2.GaussianBlur(m.astype('float32'),(0,0),2.)
        def high(x):
            y=gray(x)
            tensor[m]=y
            return y-cv2.GaussianBlur(tensor,(0,0),2.)[m]/support[m]
        hp,ha,hb=high(pixels),high(a),high(b)
        e=I[t,still].astype(float)-S[still]
        track=dict(frame=t,n_visible=int(m.sum()),visible_luma_error=float(np.abs(gray(a-b)).mean()),
            appearance_l1=float(np.abs(a-pixels).mean()),photo_texture_r=corr(hp,ha),condition_texture_r=corr(hp,hb),
            texture_ratio=float(np.std(ha)/np.std(hp)),protected_l1=float(np.abs(e).mean()),
            protected_psnr=float(10*np.log10(255.**2/np.mean(e**2))),
            **difference(C[t],I[t],L[t]))
        if t>15:
            common_visible=m&visible[t-1]
            assert common_visible.sum()>30
            delta=surface(I[t],t,grid,common_visible)-surface(I[t-1],t-1,grid,common_visible)
            planned=surface(C[t],t,grid,common_visible)-surface(C[t-1],t-1,grid,common_visible)
            track.update(surface_temporal_l1=float(np.abs(delta).mean()),
                         surface_temporal_excess=float(np.abs(delta-planned).mean()))
        rows.append(track)
    return rows


def measure(destination,axes):
    dest=OUT/destination
    dest.mkdir()
    present={GEOMETRY[name.split('/')[-1].split('=')[-1]] for name in axes}
    cohort=COHORT+tuple(x for x in ('seated24','glide24','yield24','clear24','legible24','arc24','lift24','roll24','balance24') if x in present)
    clips=[];trace=[]
    for k in ([KEYS[1]] if 'roll24' in present else KEYS):
        src=first(k)
        photo,plate,grids,groups=common(k,cohort)
        target=groups[0]['visible']|groups[0]['cavity']
        assert target.any()
        visible=np.logical_and.reduce([r['visible'] for r in grids.values()])
        footprint=np.logical_or.reduce([(r['labels']>0).any(0) for r in grids.values()])
        # Fixed region outside the union of moving geometry and a 24 px guard, at 384x288.
        bg=cv2.distanceTransform((~footprint).astype('uint8'),2,5)>24
        bg=cv2.resize(bg.astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
        for name in axes:
            folder,variant=name.split('/')
            arm,sep,c=variant.partition('=')
            if not sep:
                c=arm
            if folder=='a100':
                seeds=(11,23)
            else:
                assert folder.startswith('ltx_')
                assert arm==c
                seeds=(11,)
            frame_data,labels=control(k,c)
            g=grids[GEOMETRY[c]]
            for seed in seeds:
                if folder=='a100':
                    receipt=read(OUT/'a100'/arm/('with_'+arm)/k/str(seed)/'complete.json')
                    assert receipt['layout_sha256']==read(OUT/c/'conditions'/k/'condition.json')['layout_sha256']
                raw=video(arm,k,seed) if folder=='a100' else ltx_result(folder,arm,k,seed)
                matched=terminal(rectified(raw),photo,plate,g['grid'],groups)
                r=signals(src,raw,frame_data,labels,g,visible,bg)
                meta=dict(model=folder,arm=arm,control=c,case=k,seed=seed)
                trace.append(dict(meta,sequence=r,terminal=matched))
                avg=lambda z:float(np.mean([v[z] for v in r[1:]]))
                row=dict(meta,source_projection=float(np.median([v['source_projection'] for v in matched])),
                    terminal_photo_r=float(np.median([v['surface_luma_corr'] for v in matched])),
                    tool_ab19_25=float(np.mean([v['tool_ab'] for v in r if 19<=v['frame']<=25])),
                    **{key:avg(key) for key in ('tool_ab','food_ab','surround_ab','photo_texture_r',
                       'condition_texture_r','texture_ratio','visible_luma_error','appearance_l1',
                       'surface_temporal_excess','surface_temporal_l1','protected_l1','protected_psnr')})
                clips.append(row)
                print(name,k.split('_')[0],seed,*[f'{field}={row[field]:.3f}' for field in
                     ('source_projection','tool_ab','photo_texture_r','surface_temporal_excess')],flush=True)
    save(dest/'measures.json',dict(cohort=list(cohort),clips=clips,trace=trace))
    with (dest/'clips.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(clips[0]))
        w.writeheader();w.writerows(clips)


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(2)
    measure(sys.argv[1],sys.argv[2:])
