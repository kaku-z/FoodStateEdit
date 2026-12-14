"""Secondary readouts on already paired LTX outputs, from their unretouched videos."""
from parts_latest import GROUPS,setup,DEST
from carry_contrast import T,OUT,FRAMES,st,vc,sha,sha256,control,protocol,track,report,Path,sys,np,cv2,load,read,utc
from prepare_projected_pickup import save
from sam_decoded_effect import sample


def visible(group,row,clips,videos):
    key=row['key']
    user=group=='selection'
    if user:
        root=T/'sam_pair1/inputs/s04'
    elif key=='potato_chopsticks':
        root=T/'cross/inputs/potato'
    else:
        q,=[e for e in protocol() if e['key']==key]
        root=T/q['scene']
    ids,data=st.scene(root)
    photo=load(root/'scene.npz')['photo']
    ref,den=vc.denominator(photo,data)
    assert np.all(vc.response(photo,st.project(data[-2],data[0]),ref)[0]==1)
    trace=[]
    for v in clips:
        p=T/v['path']
        rec=read(p/'complete.json')
        bind=rec['binding']['bind_frame']
        cfg,images,labels=control(p,ids,key.split('_')[1],photo,bind)
        pose=Path(cfg['parent']['carry']) if p.parent.name=='coupled1' else p
        signature=sha(pose/'motion.npz')
        if group=='skewer':
            assert signature==cfg['pose_sha256']
        trace.append(track(data,pose,signature,labels,bind))
    uv,active,safe=[np.stack(u) for u in zip(*trace,strict=True)]
    assert uv.shape==(2,35,len(data[-2]),2)
    if group=='skewer':
        assert np.array_equal(uv[0],uv[1])
    sig=sha256()
    scores=[vc.measure(ref,uv[:,i],active[:,i],safe[:,i],[v[f] for v in videos],sig)
            for i,f in enumerate(FRAMES)]
    result=dict(denominator=den,support=sig.hexdigest(),mean=report(vc.mean(scores),True),
                late=report(vc.mean(scores[-10:]),True),end=report(scores[-1],True))
    if group=='skewer':
        fixed=read(T/'skewer_view1/contrast.json')['cases'][key]
        assert fixed['support_sha256']==sig.hexdigest()
        expected=read(T/'carry_contrast/ltx.json')['cases'][key]
        assert abs(expected['mean']['carry']['J']-result['mean']['baseline']['J'])<1.e-9
    if user:
        base=T/'sam_coverage1'
        assert sha(base/'basis.npz')==read(base/'binding.json')['cache']
        panel=load(base/'basis.npz')
        assert np.array_equal(uv[0],panel['uv'])
        assert (safe[0]==panel['safe']).all()
        feature=panel['idx']
        assert np.array_equal(feature,panel['recovered'][np.nonzero(data[-3])])
        # Only compare the same recovered source points that remain clear in both poses.
        ext=[]
        for j,t in enumerate(FRAMES):
            hits=feature&safe[:,j].all(0)
            e=dict(t=int(t),independent_safe=(feature&safe[:,j]).sum(1).tolist(),shared=int(hits.sum()))
            if hits.any():
                p=photo[panel['core']][hits].astype(float)
                e.update(l1=[float(abs(p-sample(v[t],uv[i,j,hits])).mean()) for i,v in enumerate(videos)])
            ext.append(e)
        final=read(T/'sam_edge1/visibility.json')['methods']
        assert ext[-1]['independent_safe']==[r['curves'][-1]['safe'] for r in final]
        result['added_patch']=ext
    return result


def shine(row,videos):
    k=row['key']
    p=T/'glint_steel1'/k
    assert sha(p/'rays.npz')==read(p/'complete.json')['metrics']['maps_sha256']
    head=load(p/'rays.npz')['head']
    assert head.shape==(65,480,640) and head.dtype==bool
    outputs=[]
    for v in videos:
        area=[]
        streak=np.zeros((480,640),np.int16)
        peak=streak.copy()
        for t in range(28,65):
            target=head[t]
            y,x=np.nonzero(target)
            assert len(y)>0
            Y=sample(v[t],np.c_[x+.5,y+.5])@np.array([.2126,.7152,.0722])
            active=np.zeros_like(target)
            active[y,x]=Y>=215.
            streak=(streak+1)*active
            peak=np.maximum(peak,streak)
            components,idx,stats,_=cv2.connectedComponentsWithStats(active.astype('uint8'),connectivity=8)
            longest=0.
            if components>1:
                tag=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
                longest=float(max(cv2.minAreaRect(cv2.findNonZero((idx==tag).astype('uint8')))[1]))
            area.append([float(Y.mean()),float(Y.std()),float(active.sum()/len(Y)),longest])
        outputs.append(dict(average_Y_std_fraction_length=np.mean(area,0).tolist(),rows=area,
                            peak=int(peak.max()),fixed12=int((peak>=12).sum())))
    return outputs


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    group,tag=sys.argv[1:]
    assert group in ('selection','skewer','floor','glint')
    cv2.setNumThreads(1)
    out=T/tag
    out.mkdir()
    src=DEST/group
    rows=read(src/'data.json')
    assert [r['key'] for r in rows]==GROUPS[group]
    answer={}
    for r in rows:
        # The additional third clip for the wedge uses the improved wrist as its direct comparison.
        clips=r['clips'][-2:]
        videos=[]
        for x in clips:
            assert sha(src/x['clip'])==x['receipt']['raw_sha256']
            videos.append(st.decode(src/x['clip']))
        k=r['key']
        if group=='glint':
            answer[k]=shine(r,videos)
            print(k,[q['average_Y_std_fraction_length'] for q in answer[k]],[q['fixed12'] for q in answer[k]])
        else:
            answer[k]=visible(group,r,clips,videos)
            for span in ('mean','late','end'):
                b=answer[k][span]
                print(k,span,*[round(b[a]['J'],5) for a in ['baseline','carry']],
                      round(b['common_delta'],5),round(b['net_single'],5),flush=True)
        save(out/(k+'.json'),answer[k])
    save(out/'summary.json',dict(arms=[r['labels'][-2:] for r in rows],cases=answer,group=group,measured=utc(),
         inputs=sha(src/'data.json'),code=sha(Path(__file__))))
