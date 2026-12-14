"""Typed fixed-photo observations and RGB-only scoring of the four registered pose cells."""
from hashlib import sha256
from types import SimpleNamespace
from ablation_pose_setup import ROOT, T, DEST, ARMS, KEYS, read, sha
import carry_contrast as cc
import visible_contrast as vc
import surface_trace as st
from surface_trace import np, cv2, FRAMES, SHIFTS

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

OBS=DEST/'observations'
EDGES=(('angle_t0','a0t0','a1t0'),('angle_t1','a0t1','a1t1'),
       ('time_a0','a0t0','a0t1'),('time_a1','a1t0','a1t1'),('joint','a0t0','a1t1'))
CONTRASTS=dict(angle=np.array([-.5,.5,-.5,.5]),time=np.array([-.5,-.5,.5,.5]),
               interaction=np.array([1.,-1.,-1.,1.]),joint=np.array([-1.,0.,0.,1.]))
PAIR_FIELDS=('exact','guarded','C','count','J','weak','flipped')
REF_FIELDS=('i','j','s','weight','max_dist2')


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def material(key,filespec):
    path=OBS/(key+'.npz')
    assert filespec['key']==key and sha(path)==filespec['sha256']
    with np.load(path,allow_pickle=False) as f:
        arr={k:f[k] for k in f.files}
    expected={'arms','frames','shifts','source_xyz','source_weights','source_xy','offsets','direction',
              'uv','active','guarded',*REF_FIELDS}
    assert set(arr)==expected and arr['arms'].tolist()==list(ARMS)
    assert arr['frames'].dtype==arr['shifts'].dtype==np.int64
    assert np.array_equal(arr['frames'],FRAMES) and np.array_equal(arr['shifts'],SHIFTS)
    den=filespec['denominator']
    n=den['core_points']
    uv,active,guarded=arr['uv'],arr['active'],arr['guarded']
    assert uv.shape==(4,35,n,2) and uv.dtype==np.float64 and np.isfinite(uv).all()
    assert active.shape==guarded.shape==(4,35,n) and active.dtype==guarded.dtype==bool
    assert np.all(guarded<=active)
    assert arr['source_xyz'].shape==(n,3) and digest(arr['source_xyz'])==den['source_points_sha256']
    w=arr['source_weights']
    assert w.shape==(3,n) and w.dtype==arr['source_xyz'].dtype==np.float64
    assert (w>=0).all() and abs(w.sum(1)-1.).max()<1.e-10
    ref=tuple(arr[k] for k in REF_FIELDS)
    i,j,s,p,r=ref
    assert i.dtype==j.dtype==s.dtype==np.int64 and p.dtype==r.dtype==np.float64
    assert all(x.shape==(den['weighted_pairs'],) for x in ref)
    assert min(i.min(),j.min())>=0 and max(i.max(),j.max())<n and np.all(abs(s)==1)
    assert p.min()>0 and abs(p.sum()-1.)<1.e-10 and np.isfinite(r).all() and np.all(r>4.)
    assert np.array_equal(arr['offsets'],st.OFFSETS) and arr['offsets'].dtype==np.int64
    xy=arr['source_xy']
    d=arr['direction']
    assert xy.shape==(n,2) and xy.dtype==np.float64 and d.dtype==np.int64 and d.shape==i.shape
    assert np.array_equal(xy[j]-xy[i],arr['offsets'][d])
    assert digest(np.c_[i,j,d,s])==den['pair_sha256'] and digest(p*s)==den['weight_sha256']
    assert set(filespec['arrays'])==expected
    assert all(digest(arr[k])==v for k,v in filespec['arrays'].items())
    return SimpleNamespace(key=key,arms=ARMS,frames=arr['frames'],shifts=arr['shifts'],
        uv=uv,active=active,guarded=guarded,ref=ref,source_xyz=arr['source_xyz'],source_weights=w,
        source_xy=xy,direction=d,offsets=arr['offsets'],denominator=den,metadata=filespec)


def load_cache(key):
    """Load the four arms for one case. Only verified original data and typed numeric arrays."""
    assert key in KEYS
    index=read(OBS/'index.json')
    assert tuple(index['arms'])==ARMS and index['measurement_sha256']==sha(OBS/'protocol.json')
    plan=read(OBS/'protocol.json')
    for name,value in plan['scoring_files'].items():
        assert sha(ROOT/name)==value,name
    return material(key,index['cases'][key])


def validate_clip(clip):
    assert isinstance(clip,np.ndarray) and clip.dtype==np.uint8
    assert clip.shape in ((65,480,640,3),(65,576,768,3))
    return clip.shape


def pair_report(raw,left,right,summary=True):
    r=cc.report(raw,summary=summary)
    for d in (r,r['shifts']):
        for before,after in (('baseline','left'),('carry','right'),('carry_only','right_only'),
                             ('minus_baseline_only','minus_left_only')):
            d[after]=d.pop(before)
    return dict(left_arm=left,right_arm=right,**r)


def score_pair(cache,left,right,clip0,clip1):
    """Historical pair measure for RGB uint8 clips from a single backend, in the supplied order."""
    assert left!=right and validate_clip(clip0)==validate_clip(clip1)
    indices=[cache.arms.index(k) for k in (left,right)]
    h=sha256()
    rows=[vc.measure(cache.ref,cache.uv[indices,i],cache.active[indices,i],cache.guarded[indices,i],
                     [clip0[f],clip1[f]],h) for i,f in enumerate(cache.frames)]
    assert len(rows)==35
    for name,a,b in EDGES:
        if (left,right)==(a,b):
            assert h.hexdigest()==cache.metadata['pair_support_sha256'][name]
    return dict(key=cache.key,left_arm=left,right_arm=right,support_sha256=h.hexdigest(),
        mean=pair_report(vc.mean(rows),left,right),terminal=pair_report(rows[-1],left,right),
        frames=[dict(frame=int(f),**pair_report(v,left,right,False))
                for f,v in zip(cache.frames,rows,strict=True)])


def frame_terms(cache,k,images,h):
    """Extend visible_contrast.measure to the four-arm intersection and five named pairs."""
    assert 0<=k<len(cache.frames) and len(images)==4
    i,j,_,w,max2=cache.ref
    uv,active,guarded=cache.uv[:,k],cache.active[:,k],cache.guarded[:,k]
    exact=active[:,i]&active[:,j]
    enough=guarded[:,i]&guarded[:,j]
    d2=((uv[:,i]-uv[:,j])**2).sum(2)
    use=enough&(d2>=4.)&(d2<=max2)
    assert not (enough&~exact).any()
    for mask in (exact,enough,use):
        h.update(np.packbits(mask))
    y=np.stack([vc.response(im,q,cache.ref) for im,q in zip(images,uv,strict=True)])
    assert y.dtype==np.int8 and y.shape==(4,9,len(w))
    common=use.all(0)
    out=dict(C=use@w,J=(y*use[:,None])@w,exact=exact@w,guarded=enough@w,count=use.sum(1),
        weak=((y[:,0]==0)&use)@w,flipped=((y[:,0]==-1)&use)@w,
        common4_C=common@w,common4_count=common.sum(),common4_J=y@(w*common),
        visible=active@cache.source_weights.T,guarded_points=guarded.mean(1))
    assert abs(out['J'][:,0]-out['C']+out['weak']+2*out['flipped']).max()<1.e-10
    for name,left,right in EDGES:
        inds=[cache.arms.index(left),cache.arms.index(right)]
        both=use[inds].all(0)
        alone=use[inds]&~both
        assert np.all(common<=both)
        out[name+'_common_C']=both@w
        out[name+'_single_C']=alone@w
        out[name+'_shared_count']=both.sum()
        out[name+'_single_count']=alone.sum(1)
        out[name+'_shared']=y[inds]@(w*both)
        out[name+'_single']=(y[inds]*alone[:,None])@w
        assert abs(out['J'][inds]-out[name+'_shared']-out[name+'_single']).max()<1.e-10
    return out


def as_pair(data,name,left,right):
    inds=[ARMS.index(left),ARMS.index(right)]
    row={field:data[field][inds] for field in PAIR_FIELDS}
    for field in ('common_C','single_C','shared_count','single_count','shared','single'):
        row[field]=data[name+'_'+field]
    return row


def named_effects(v):
    a=np.asarray(v,dtype=float)
    assert a.shape==(4,) and np.isfinite(a).all()
    return {name:float(z@a) for name,z in CONTRASTS.items()}


def report_terms(data,*,detail=True):
    cells={}
    for i,arm in enumerate(ARMS):
        c,j=float(data['C'][i]),float(data['J'][i,0])
        common=float(data['common4_J'][i,0])
        assert abs(common)<=data['common4_C']+1.e-10
        cells[arm]=dict(C=c,J=j,Q=vc.conditional(j,c),exact=float(data['exact'][i]),
            guarded=float(data['guarded'][i]),count=float(data['count'][i]),
            weak=float(data['weak'][i]),reversed=float(data['flipped'][i]),
            source_visible=float(data['visible'][i,0]),edge_visible=float(data['visible'][i,1]),
            spot_visible=float(data['visible'][i,2]),source_guarded=float(data['guarded_points'][i]),
            common4_J=common,other_J=j-common,shift_J=data['J'][i].tolist())
    pairs={}
    for name,left,right in EDGES:
        row=as_pair(data,name,left,right)
        if detail:
            pairs[name]=pair_report(row,left,right)
        else:
            delta=float(row['J'][1,0]-row['J'][0,0])
            both=float(row['shared'][1,0]-row['shared'][0,0])
            pairs[name]=dict(left_arm=left,right_arm=right,delta_J=delta,
                delta_C=float(row['C'][1]-row['C'][0]),common_C=float(row['common_C']),
                common_delta=both,right_only=float(row['single'][1,0]),
                minus_left_only=-float(row['single'][0,0]),net_single=delta-both)
    effects={k:named_effects([cells[a][k] for a in ARMS]) for k in
             ('J','C','source_visible','source_guarded','edge_visible','spot_visible','common4_J','other_J')}
    for name in CONTRASTS:
        assert abs(effects['J'][name]-effects['common4_J'][name]-effects['other_J'][name])<1.e-10
    assert abs(effects['J']['interaction']-pairs['angle_t1']['delta_J']+pairs['angle_t0']['delta_J'])<1.e-10
    return dict(cells=cells,pairs=pairs,effects=effects,common4_C=float(data['common4_C']),
                common4_count=float(data['common4_count']))


def aggregate_terms(key,rows,support_hash):
    assert len(rows)==35
    return dict(key=key,arms=list(ARMS),support_sha256=support_hash,
        frames=[dict(frame=int(f),**report_terms(row,detail=False)) for f,row in zip(FRAMES,rows,strict=True)],
        mean=report_terms(vc.mean(rows)),terminal=report_terms(rows[-1]))


def score_cached(cache,clips):
    """Score one 4-cell RGB dict. Inputs are decoded RGB, no pose fitting or resampling."""
    assert set(clips)==set(cache.arms)
    assert len({validate_clip(clips[a]) for a in cache.arms})==1
    h=sha256()
    rows=[frame_terms(cache,k,[clips[a][t] for a in cache.arms],h) for k,t in enumerate(cache.frames)]
    assert h.hexdigest()==cache.metadata['support_sha256']
    return aggregate_terms(cache.key,rows,h.hexdigest())
