"""Measure the same surface pairs with the two VACE clips. No retiming or registration."""
from surface_trace import (T,OUT,ROOT,SCENES,read,load,sha,tracks,score,project,source_pairs,scene,
                           support,summary,summarize,cv2,FRAMES,sha256,json,Path,np)


def decode(path):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened() and cap.get(5)==24.
    frames=[]
    for i in range(65):
        ok,img=cap.read()
        assert ok and img.shape==(480,640,3) and abs(cap.get(cv2.CAP_PROP_POS_MSEC)-i*1000/24)<1.
        frames.append(img[...,::-1])
    assert not cap.read()[0]
    cap.release()
    return np.stack(frames)


def case(key,src,keys,data,old_data,ltx,protocol,records):
    tool=key.split('_')[1]
    new=T/'ray1'/key
    base=T/('cross/equilibrium4' if tool=='spoon' else 'grid1')/key
    photo=load(src/'scene.npz')['photo']
    pairs=source_pairs(photo,data)
    controls=[tracks(p,keys,data,photo,tool,h) for p,h in
              ((base,old_data['motion_sha256']),(new,read(new/'orientation.json')['new_sha256']))]
    uv,active,guarded=[np.stack([a[i] for a in controls]) for i in (1,2,3)]
    arms=[]
    hashes=[]
    pair,=[row for row in protocol['pairs'] if row['key']==key]
    for a,ctrl in zip(['old','ray'],controls,strict=True):
        src=OUT/'vace_ray'/a/key/'11'
        r=read(src/'complete.json')
        assert r in records and r['seed']==11 and r['case']==key and r['arm']==a and r['prompt']==pair['prompt']
        assert sha256(photo.tobytes()).hexdigest()==r['source_sha256']==pair['source']
        assert r['control_sha256']==ctrl[-1]['control']==pair[a]
        assert sha(src/'raw.mp4')==r['raw_sha256']
        arms.append(decode(src/'raw.mp4'))
        hashes.append(r['raw_sha256'])
    item=dict(hashes=hashes)
    for scope,selected in [('terminal',FRAMES[-1:]),('persistent',FRAMES)]:
        idx=selected-30
        stats,sample=support(pairs,uv[:,idx],active[:,idx],guarded[:,idx])
        assert sample is not None and stats['pairs_sha256']==ltx[scope]['support']['pairs_sha256']
        anchor=[score(arm[0],project(data[-2],data[0]),sample)[0] for arm in arms]
        v=np.array([[score(arm[t],q[t-30],sample) for t in selected] for arm,q in zip(arms,uv,strict=True)])
        assert v.shape==(2,len(selected),11)
        compare=summarize(v.mean(1),anchor)
        compare['frames']=[dict(frame=int(i),baseline=float(a),ray1=float(b),delta=float(b-a))
                           for i,(a,b) in zip(selected,v[:,:,0].T,strict=True)]
        item[scope]=dict(support=stats,scores={'vace':compare})
        print(key,scope,stats['pairs'],round(compare['delta'],4),flush=True)
    return item


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    fixed=read(T/'flux/baseline.json')
    ltx=read(T/'surface_trace/ltx.json')
    cfg=read(OUT/'vace_ray/settings.json')
    jobs=read(OUT/'vace_ray/finished.json')
    protocol=OUT/'vace_ray_input/protocol.json'
    assert sha(protocol)==cfg['protocol'] and len(jobs)==22
    assert sha(ROOT/'scripts/surface_trace.py')==ltx['script_sha256']
    assert sha(ROOT/'scripts/run_ray_vace.py')==cfg['script']
    registry=read(protocol)
    cases={}
    for group,names in SCENES.items():
        for name in names:
            src=T/group/'inputs'/name
            keys,data=scene(src)
            assert keys==fixed['inputs'][name]['sha256']
            for k,old in fixed['cases'].items():
                if k.startswith(name+'_'):
                    cases[k]=case(k,src,keys,data,old,ltx['cases'][k],registry,jobs)
    assert len(cases)==11
    result=dict(means={v:summary(cases,v) for v in ['terminal','persistent']},cases=cases,
        code=sha(Path(__file__)),original_measure=ltx['script_sha256'],vace=cfg)
    with (T/'surface_trace/vace.json').open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
