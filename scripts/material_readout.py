"""Measure paired controls and decodes at identical known material points, with no fitted alignment."""
from carry_contrast import (T,OUT,FRAMES,st,vc,sha,sha256,control,protocol,track,report,
                            Path,sys,np,cv2,load,read,json,utc)
from prepare_projected_pickup import save
from prepare_pickup_ltx import scale

KEYS=['potato_fork','pineapple_spoon','broccoli_chopsticks']


def signature(photo,rgb,uv,keep,ref):
    i,j,sign,w,maxdist=ref
    dist=((uv[i]-uv[j])**2).sum(1)
    good=(dist>=4.) & (dist<=maxdist) & keep[i] & keep[j]
    source=photo[j]-photo[i]
    assert np.all(np.abs(source)>=11.9999) and np.all(sign*source>0)
    # Unnormalised moments. Sum over time before taking a ratio.
    p=w*good
    rows=[]
    for frame in rgb:
        q=uv*(frame.shape[1]/640.)-.5
        y=st.map_coordinates(st.grey(frame),q[:,::-1].T,order=1)
        d=y[j]-y[i]
        rows.append([p@np.abs(source-d),p@np.abs(source),p@(source*d),p@(source**2)])
    return rows


def summary(raw):
    a,b,c,d=np.sum(np.array(raw),axis=0).T
    assert (b>0).all() and (d>0).all()
    return dict(relative_error=(a/b).tolist(),contrast_slope=(c/d).tolist())


def measure(folder,q,mode):
    key=q['key']
    source=T/q['scene']
    ids,data=st.scene(source)
    scene=load(source/'scene.npz')
    photo=scene['photo']
    assert ids==q['source_sha256']
    ref,den=vc.denominator(photo,data)
    f=st.grey(photo)[np.nonzero(data[-3])]
    parent=T/q['carry']
    old=T/q['coupled']
    new=T/'band_a'/key
    clips=[]
    for p in (old,new):
        rec,batch,labels=control(p,ids,key.split('_')[1],photo,28)
        assert rec['pose_sha256']==q['carry_motion_sha256']
        clips.append((rec,batch,labels))
    assert np.array_equal(clips[0][2],clips[1][2]) and np.array_equal(clips[0][1][:29],clips[1][1][:29])
    assert clips[1][0]['prior_sha256']==clips[0][0]['control_sha256']
    uv,active,guard=track(data,parent,q['carry_motion_sha256'],clips[0][2],28)
    media=[]
    if mode=='ltx':
        settings=[]
        records=[]
        for (r,images,_),tag in zip(clips,['ltx_carry','ltx_band'],strict=True):
            arm=OUT/tag
            root=OUT/(tag+'_input')
            config=read(arm/'settings.json')
            rec=read(arm/'planned'/key/'11/complete.json')
            movie=arm/'planned'/key/'11/raw.mp4'
            assert config['protocol_sha256']==sha(root/'protocol.json') and config['project_hooks']==[]
            inputs,=[m for m in read(root/'protocol.json')['cases'] if m['key']==key]
            assert inputs['condition_sha']==r['control_sha256'] and rec['layout_sha256']==[sha(root/key/'planned.mp4')]
            assert sha256(np.stack([scale(a) for a in images])).hexdigest()==inputs['control']['rgb_sha256']
            assert rec['raw_sha256']==sha(movie) and rec['seed']==11
            settings.append({k:v for k,v in config.items() if k not in ('input','uuid','protocol_sha256')})
            records.append({k:rec[k] for k in ['first_sha256','prompt','seed','frames','fps','tiling']})
            media.append(st.decode(movie))
        assert settings[0]==settings[1] and records[0]==records[1]
    else:
        assert mode=='control'
        media=[x[1] for x in clips]
    rows=[]
    moments=[]
    journal=sha256()
    for t,p,a,g in zip(FRAMES,uv,active,guard,strict=True):
        imgs=[video[t] for video in media]
        metric=vc.measure(ref,np.stack([p,p]),np.stack([a,a]),np.stack([g,g]),imgs,journal)
        assert (metric['single_count']==0).all()
        rows.append(metric)
        moments.append(signature(f,imgs,p,g,ref))
    means=report(vc.mean(rows),True)
    end=report(rows[-1],True)
    fixed=read(T/'carry_contrast'/(mode+'.json'))['cases'][key]
    assert abs(fixed['mean']['carry']['J']-means['baseline']['J'])<1.e-10
    base=dict(J=[means[s]['J'] for s in ['baseline','carry']],delta_J=means['delta_J'],
              same_shift2=means['sensitivity']['2']['common_shift'],C=means['common_C'],**summary(moments))
    final=dict(J=[end[s]['J'] for s in ['baseline','carry']],delta_J=end['delta_J'],C=end['common_C'],**summary(moments[-1:]))
    print(key,mode,base,'terminal',final,flush=True)
    save(folder/(key+'.json'),dict(key=key,mode=mode,point_support=den,selection=journal.hexdigest(),
                                 sample=list(map(int,FRAMES)),moments=moments,mean=base,terminal=final))
    return base


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    mode,tag=sys.argv[1:]
    cv2.setNumThreads(1)
    folder=T/'band_measures'/tag
    assert mode in ('control','ltx') and folder.parent==T/'band_measures'
    folder.mkdir(parents=True)
    cases={q['key']:q for q in protocol()}
    save(folder/'measurements.json',dict(model=mode,time=utc(),keys=KEYS,script=sha(Path(__file__)),
         intent='same projected points on both sides. Source contrast slope target 1, weighted relative error lower, fixed J higher.'))
    data={k:measure(folder,cases[k],mode) for k in KEYS}
    save(folder/'summary.json',dict(cases=data,mean={f:np.mean([r[f] for r in data.values()],0).tolist()
                                      for f in ('J','contrast_slope','relative_error')}))
