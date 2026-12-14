"""Matched natural-time diagnostics on observed target tracks and projected control material."""
from rhythm_real import (Path,T,ROOT,SOURCE,CLOCK,DEST,HORIZONS,sys,np,cv2,sha,read,output,
                         records)
from ray_batch import prior
import traceback
from collections import Counter

# Two identity vetoes made on observed_b/observations.jpg before reading any control displacement.
# The remaining clips still have to pass support and coherence checks on each time interval.
VETO={'fork_19023509':'observed points remain on cake icing while fork carries a different portion',
      'chopsticks_3296573':'mixed points on moving bite and stationary garnish, ambiguous identity'}
CONTACT={'fork':'onset12','chopsticks':'pressure_begin12','spoon':'start_contact'}
Q=(.25,.5,.75)
RULES=dict(visual_veto=VETO,contact_keys=CONTACT,
           observed_confidence_strict=.20,minimum_tracks=12,registration_minimum=4,
           registration_inlier_fraction=.5,maximum_bg_median_R=.05,maximum_median_scatter_R=.25,
           shape_minimum_endpoint_R=.25,onset_R=.10,minimum_pause_s=1/6,pause_diameter_R=.05,
           horizons_s=list(HORIZONS),fractions=list(Q),control_fps=24,
           cases='ray_batch.prior plus their ray1, real clock only, no generated clips')


def controls():
    items=prior()
    assert len(items)==11 and len(set(r['key'] for r in items))==11
    for r in items:
        k=r['key']
        kind=k.split('_')[-1]
        src=Path(r['src'])
        base=Path(r['base'])
        phase=read(base/'engage.json')
        onset=float(phase[CONTACT[kind]])/12.
        assert 0.<onset<30/24.
        identity=read(src/'identity.json')
        assert identity=={k:sha(src/k) for k in ('scene.npz','surface.npz')}
        with np.load(src/'scene.npz',allow_pickle=False) as scene, np.load(src/'surface.npz',allow_pickle=False) as surface:
            K=np.diag([5/3,5/3,1.])@scene['K']
            target=scene['target']
            X=surface['top_source']
            assert K.shape==(3,3) and target.shape==(480,640) and target.dtype==bool
            assert X.ndim==2 and X.shape[1]==3 and X.dtype==np.float64 and np.isfinite(X).all()
            assert np.array_equal(surface['vertices_source'][:len(X)],X)
            hom=X@K.T
            assert hom[:,2].min()>0.
            uv=hom[:,:2]/hom[:,2,None]
            assert np.max(abs(uv-surface['source_uv'][:len(X)]))<1.e-7
            x,y=uv.astype(int).T
            assert 0<=x.min()<=x.max()<640 and 0<=y.min()<=y.max()<480
            rad=float(np.sqrt(target.sum()/np.pi))
            inner=cv2.distanceTransform(target.astype('uint8'),cv2.DIST_L2,5)[y,x]>=.10*rad
            X=X[inner]
            assert len(X)>=24
        refs={}
        for mode,folder in [('prior',base),('ray1',T/'ray1'/k)]:
            summary=read(folder/'complete.json')
            assert summary['tool']==kind and summary['request']==identity and summary['binding']['bind_frame']==30
            assert read(folder/'request.json')==dict(kind=kind,input_sha256=identity)
            assert sha(folder/'control.npz')==summary['control_sha256']
            with np.load(folder/'motion.npz',allow_pickle=False) as dat:
                M=dat['material_poses_camera']
                assert M.shape==(65,4,4) and M.dtype==np.float64 and np.isfinite(M).all()
                assert np.max(abs(M[:,3]-[0,0,0,1]))<1.e-9
                assert dat['load_attached'].dtype==bool and np.array_equal(dat['load_attached'],np.arange(65)>=30)
                assert np.max(abs(M[0]-np.eye(4)))<1.e-8
            if mode=='prior':
                refs=dict(contact=M[:31],checksum=summary['control_sha256'])
            else:
                assert refs['checksum']==summary['prior_sha256']
                assert np.max(abs(refs['contact']-M[:31]))<1.e-8
            z=(X@M[:,:3,:3].transpose(0,2,1)+M[:,None,:3,3])@K.T
            assert z[:,:,2].min()>0 and np.isfinite(z).all()
            projected=z[:,:,:2]/z[:,:,2,None]/rad
            sources={f.relative_to(ROOT).as_posix():sha(f) for f in
                     (folder/'motion.npz',folder/'complete.json',folder/'request.json',base/'engage.json',src/'identity.json')}
            sources[(folder/'control.npz').relative_to(ROOT).as_posix()]=summary['control_sha256']
            for f,v in identity.items():
                sources[(src/f).relative_to(ROOT).as_posix()]=v
            yield dict(key=k,kind=kind,xy=projected,ts=np.arange(65)/24.,fps=24.,
                       attach=30/24.,contact=onset,radius=rad,mode=mode,begin=0,source=sources)


def nearest(t,value):
    dev=abs(t-value)
    # Roundoff of archived 32-bit seconds must not flip equidistant frames.
    return int(np.flatnonzero(dev<=dev.min()+2.e-6)[0])


def bracket(t,value):
    near=nearest(t,value)
    if abs(t[near]-value)<2.e-6:
        return near,near
    lower=int(np.searchsorted(t,value)-1)
    assert 0<=lower<len(t)-1 and t[lower]<value<t[lower+1]
    return lower,lower+1


def first_sustained(t,d,level,following=1):
    reached=d>=level
    assert t.shape==d.shape and len(t)>following and level>0
    for j in range(1,len(t)-following):
        if reached[j:j+following+1].all():
            return [float(max(0.,t[j-1])),float(t[j])]
    return None


def plateau(t,p,d):
    # A pause must be a stationary patch of the 2-D path after a confirmed departure.
    onset=first_sustained(t,d,.10)
    if onset is None:
        return None
    for j in range(len(t)):
        if t[j]<onset[1]:
            continue
        end=np.flatnonzero(t>=t[j]+1/6-2.e-6)
        if not len(end):
            break
        k=int(end[0])
        a=p[j:k+1]
        if np.linalg.norm(a[None]-a[:,None],axis=2).max()<=.05:
            return [float(t[j]),float(t[k])]
    return []


def interval(rec,clock,horizon):
    t=rec['ts']-rec[clock]
    isreal=rec['mode']=='real'
    # For sampled contacts in the controls the reference is the last pose at or before contact.
    start=int(np.flatnonzero(t<=2.e-6)[-1])
    end=nearest(t,horizon)
    assert abs(t[end]-horizon)<=.51/rec['fps'] and end>start
    idx=slice(start,end+1)
    z=rec['xy'][idx]
    valid=np.isfinite(z).all(axis=(0,2))
    reasons=[]
    info=dict(horizon_s=horizon,time_s=float(t[end]),reference_s=float(t[start]),
              first=start+rec['begin'],last=end+rec['begin'],tracks=int(valid.sum()))
    if isreal:
        if rec['key'] in VETO:
            reasons.append('visual_identity')
        ok=rec['fg_valid'][idx].all(0)
        bg=rec['noise'][idx]
        info.update(visible_all=int(ok.sum()),min_bg_inliers=int(rec['support'][idx,1].min()),
                    registration_lost=int((~np.isfinite(bg)).sum()))
        if ok.sum()<12:
            reasons.append('insufficient_food_support')
        if not np.isfinite(bg).all():
            reasons.append('unstable_background_consensus')
        else:
            info['max_bg_median_R']=float(bg.max())
            if bg.max()>.05:
                reasons.append('background_residual')
    if reasons:
        return dict(info,rejected=reasons)
    assert valid.sum()>=12
    vectors=z[:,valid]-z[0,valid]
    pos=np.median(vectors,axis=1)
    d=np.linalg.norm(pos,axis=1)
    assert np.isfinite(d).all() and d[0]==0.
    scatter=np.median(np.linalg.norm(vectors-pos[:,None],axis=2),axis=1)
    info['max_scatter_R']=float(scatter.max())
    if isreal and scatter.max()>.25:
        return dict(info,rejected=['mixed_motion'])
    time=t[idx]
    at=[nearest(time,u) for u in HORIZONS if u<=horizon]
    assert at[-1]==len(time)-1
    info.update(observed_s=time[at].tolist(),displacement_R=d[at].tolist())
    if horizon<.6:
        return info
    info.update(time_series_s=time.tolist(),translation_R=pos.tolist(),norm_R=d.tolist(),
                onset_010R=first_sustained(time,d,.1),cross_050R=first_sustained(time,d,.50,following=0),
                pause_s=plateau(time,pos,d),ids=np.flatnonzero(valid).tolist())
    if d[-1]>=.25:
        info['fraction']=list(map(float,d[at]/d[-1]))
        info['passage_s']=[first_sustained(time,d,q*d[-1],following=0) for q in Q]
        assert all(p is not None for p in info['passage_s'])
    return info


def stages(rec):
    out={k:rec[k] for k in ('key','kind','mode','source','radius','begin','fps','contact','attach')}
    out['contact_to_attach_s']=rec['attach']-rec['contact']
    if rec['mode']=='real':
        out['attach_to_lift_annotation_s']=float(rec['ts'][rec['events'][3]]-rec['attach'])
    for anchor in ('contact','attach'):
        out[anchor+'_windows']=[interval(rec,anchor,u) for u in HORIZONS]
    if rec['mode']!='real':
        z=rec['xy'][30:]
        p=np.median(z-z[0],axis=1)
        t=rec['ts'][30:]-rec['attach']
        d=np.linalg.norm(p,axis=1)
        assert d[-1]>.25
        out['control_full_endpoint_R']=float(d[-1])
        out['control_full_half_s']=first_sustained(t,d,.5*d[-1],following=0)
    return out


def med(rows):
    if not len(rows):
        return None
    return np.median(np.asarray(rows),axis=0).tolist()


def overview(rows,anchor):
    result=dict(total=len(rows),per_horizon=[])
    sets=[r[anchor+'_windows'] for r in rows]
    for j,u in enumerate(HORIZONS):
        valid=[windows[j] for windows in sets if 'rejected' not in windows[j]]
        result['per_horizon'].append(dict(seconds=u,n=len(valid),median_R=med([k['displacement_R'][-1] for k in valid])))
    ok=[r for r in rows if 'rejected' not in r[anchor+'_windows'][-1]]
    stable=[r[anchor+'_windows'][-1] for r in ok]
    pace=[k for k in stable if 'fraction' in k]
    result.update(complete_keys=[r['key'] for r in ok],
                  median_time_s=med([k['observed_s'] for k in stable]),
                  median_R=med([k['displacement_R'] for k in stable]),
                  shape_n=len(pace),median_fraction=med([k['fraction'] for k in pace]),
                  median_passage_s=med([k['passage_s'] for k in pace]),
                  annotated_contact_to_attach_s=med([r['contact_to_attach_s'] for r in ok]),
                  pauses=sum(bool(k['pause_s']) for k in stable),
                  pause_eligible=sum(k['pause_s'] is not None for k in stable))
    for key in ('onset_010R','cross_050R'):
        obs=[k[key] for k in stable if k[key] is not None]
        result[key]=dict(n=len(obs),median_interval=med(obs))
    return result


def report(work):
    with (work/'protocol.json').open('x',encoding='utf8') as f:
        import json
        files=[Path(__file__),ROOT/'scripts/rhythm_real.py',ROOT/'scripts/ray_batch.py',
               ROOT/'scripts/pickup_real_clock.py',SOURCE/'used_sources.json',CLOCK/'windows.json',
               DEST/'observed_b/observations.jpg']
        checksums={p.relative_to(ROOT).as_posix():sha(p) for p in files}
        json.dump(dict(rules=RULES,sources=checksums),f,indent=2,allow_nan=False)
    rows=[]
    for rec in records():
        rec['mode']='real'
        rec['contact'],rec['attach']=map(float,rec['ts'][rec['events'][1:3]])
        rows.append(stages(rec))
    for rec in controls():
        rows.append(stages(rec))
    assert Counter(r['mode'] for r in rows)==dict(real=12,prior=11,ray1=11)
    output(work/'measurements.json',rows)
    summary={}
    for anchor in ('contact','attach'):
        summary[anchor]={}
        for mode in ('real','prior','ray1'):
            summary[anchor][mode]={}
            for kind in ('all','chopsticks','fork','spoon'):
                selected=[r for r in rows if r['mode']==mode and (kind=='all' or kind==r['kind'])]
                summary[anchor][mode][kind]=overview(selected,anchor)
            print(anchor,mode,summary[anchor][mode]['all'])
    output(work/'summary.json',summary)
    assert all(sha(ROOT/f)==s for f,s in checksums.items())


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isidentifier()
    work=DEST/sys.argv[1]
    work.mkdir(parents=True)
    try:
        report(work)
    except Exception:
        output(work/'failure.json',dict(traceback=traceback.format_exc()))
        raise

