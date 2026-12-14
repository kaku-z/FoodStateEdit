"""Fixed-photo paired measurements and reusable point tracks. Flat first, full second."""
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys
if not __debug__:
    raise RuntimeError('Assertions are required')
sys.dont_write_bytecode = True
import carry_contrast as cc
import surface_trace as st
import visible_contrast as vc
from surface_trace import np,cv2,read,sha,load,T,ROOT

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
assert cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()
HERE = Path(__file__).resolve().parent
BASE = T/'coupled1'
OUT = ROOT/'outputs/pickup_paper_20261214/flat'

FRAMES = st.FRAMES
ARMS = ('flat','full')
DEFAULT = OUT/'tracks1'
HISTORICAL = T/'carry_contrast/control.json'
REF_NAMES = ('i','j','sign','weight','max_dist2')


def save(path,values):
    with path.open('x',encoding='utf8') as f:
        json.dump(values,f,ensure_ascii=False,indent=2,allow_nan=False)


def flat_track(data,folder,labels):
    K,W,_,_,_,_,bg,core,source,weights = data
    model = load(folder/'plane.npz')
    assert np.array_equal(K,model['K']) and np.array_equal(model['frames'],np.arange(28,65))
    assert np.array_equal(model['mask'],labels[0])
    q,rho = model['q'],float(model['depth_scale'])
    v,f = model['vertices_source'],model['faces']
    top = model['observed_faces']
    assert 0.<rho<=1. and top.all() and len(f)==len(top)
    assert np.max(abs(v@q-1.))<1.e-12 and np.all(source@q>0.)
    x = source/(source@q)[:,None]
    assert np.max(abs(x@q-1.))<1.e-12
    # Only z-buffer geometry is optically scaled. Exact tests at each source
    # point and the independent 2x raster verification both use that geometry.
    optical = (K,W,rho*v,f,top,~top,bg,core,rho*x,weights)
    motion = load(folder/'motion.npz')
    M,P,U,F = [motion[k] for k in ('material_poses_camera','poses_camera','tool_vertices','tool_faces')]
    uv,active,guarded = [],[],[]
    ref = np.c_[st.project(source,K),np.ones(len(source))]
    for t in FRAMES:
        G = M[t].copy()
        G[:3,3] *= rho
        row,ok = st.frame(optical,G,P[t],U[t],F,labels[t])
        assert row['photo']==1. and row['side']==row['bottom']==0.
        p = st.project(st.apply(G,rho*x),K)
        h = model['homographies'][t-28]
        expected = st.project(ref@h.T,np.eye(3))
        assert np.max(abs(p-expected))<1.e-7
        # Exact same four-pixel interpolation and 3-px buffer as cc.track.
        ix,iy = np.floor(p-.5).astype(np.int64).T
        assert min(ix.min(),iy.min(),638-ix.max(),478-iy.max())>=3
        inside = cv2.erode((labels[t]==1).astype(np.uint8),np.ones((7,7),np.uint8))>0
        keep = inside[iy,ix]&inside[iy+1,ix]&inside[iy,ix+1]&inside[iy+1,ix+1]
        uv.append(p)
        active.append(ok)
        guarded.append(keep&ok)
    return (np.stack(uv),np.stack(active),np.stack(guarded)),x


def check(bundle):
    uv,active,guarded = [bundle[name] for name in ('uv','active','guarded')]
    source = bundle['source_uv']
    n = len(source)
    assert tuple(bundle['arms'])==ARMS and np.array_equal(bundle['frames'],FRAMES)
    assert uv.shape==(2,35,n,2) and active.shape==guarded.shape==uv.shape[:-1]
    assert source.shape==(n,2) and source.dtype==uv.dtype==np.float64
    assert active.dtype==guarded.dtype==bool and not np.any(guarded&~active)
    assert np.isfinite(uv).all() and np.isfinite(source).all() and n>150
    for name in ('flat_xyz','full_xyz'):
        assert bundle[name].shape==(n,3) and bundle[name].dtype==np.float64
        assert np.max(abs(st.project(bundle[name],bundle['K'])-source))<1.e-8
    i,j,s,w,d = [bundle[name] for name in REF_NAMES]
    assert i.shape==j.shape==s.shape==w.shape==d.shape
    assert i.dtype==j.dtype==s.dtype==np.int64 and np.isin(s,[-1,1]).all()
    assert min(i.min(),j.min())>=0 and max(i.max(),j.max())<n and len(i)>=32
    assert abs(w.sum()-1.)<1.e-10 and np.all(w>0) and np.all(d>=4)
    assert np.array_equal(bundle['shifts'],st.SHIFTS)
    return bundle


def load_tracks(key,root=DEFAULT):
    """Verify and load a single case. Axis 0 is (flat, full), axis 1 is f30..64."""
    root = Path(root)
    control = read(root/'control.json')
    assert control['arms']==list(ARMS) and control['frames']==FRAMES.tolist()
    row = control['cases'][key]
    path = root/(key+'.npz')
    assert sha(path)==row['hashes']['tracks']
    data = check(load(path))
    assert str(data['support_sha256'])==row['support_sha256']
    assert sha256(data['full_xyz'].tobytes()).hexdigest()==row['denominator']['source_points_sha256']
    return data


def report(row,summary=False):
    # Keep all historical algebra, including both common and independent shifts.
    r = cc.report(row,summary=summary)
    for a in (r,r['shifts']):
        a['flat'] = a.pop('baseline')
        a['full'] = a.pop('carry')
        a['full_only'] = a.pop('carry_only')
        a['minus_flat_only'] = a.pop('minus_baseline_only')
    assert abs(r['delta_J']-r['common_delta']-r['net_single'])<1.e-10
    return r


def measure(bundle,flat,full):
    assert flat.dtype==full.dtype==np.uint8 and flat.shape==full.shape
    assert flat.shape in ((65,480,640,3),(65,576,768,3))
    uv,active,guarded = [bundle[name] for name in ('uv','active','guarded')]
    ref = tuple(bundle[name] for name in REF_NAMES)
    digest = sha256()
    terms = [vc.measure(ref,uv[:,k],active[:,k],guarded[:,k],[flat[t],full[t]],digest)
             for k,t in enumerate(FRAMES)]
    rows = [dict(frame=int(t),**report(v)) for t,v in zip(FRAMES,terms,strict=True)]
    agg = dict(mean=vc.mean(terms),terminal=terms[-1])
    result = dict(frames=rows,support_sha256=digest.hexdigest())
    for name,a in agg.items():
        result[name] = report(a,summary=True)
    return agg,result


def score_pair(key,flat,full,root=DEFAULT):
    """Score already authenticated RGB videos with the frozen control support."""
    data = load_tracks(key,root)
    agg,result = measure(data,flat,full)
    assert result['support_sha256']==str(data['support_sha256'])
    return agg,result


def aggregate(aggs,root=DEFAULT):
    """Aggregate score_pair's first return value by action and by photo."""
    reference = read(Path(root)/'control.json')
    photos = {k:v['denominator']['photo_sha256'] for k,v in reference['cases'].items()}
    return totals(aggs,photos)


def totals(aggs,photos):
    assert set(aggs)==set(photos) and len(aggs)==10 and len(set(photos.values()))==6
    rows = {}
    for scope in ('mean','terminal'):
        by_photo = [vc.mean([aggs[k][scope] for k in photos if photos[k]==photo]) for photo in sorted(set(photos.values()))]
        for key,values in ((scope,[aggs[k][scope] for k in photos]),('photo_'+scope,by_photo)):
            row = report(vc.mean(values),summary=True)
            delta = np.array([a['J'][1,0]-a['J'][0,0] for a in values])
            assert abs(delta.mean()-row['delta_J'])<1.e-10
            row['positive_tied_negative'] = [int((delta>1.e-10).sum()),int((abs(delta)<=1.e-10).sum()),
                                              int((delta< -1.e-10).sum())]
            rows[key] = row
    return rows


def case(q,donor,dest,old,manifest):
    k = q['key']
    src,full,carry,flat = T/q['scene'],T/q['coupled'],T/q['carry'],donor/k
    keys,data = st.scene(src)
    assert keys==q['source_sha256'] and full==BASE/k
    scene = load(src/'scene.npz')
    photo = scene['photo']
    tool = read(full/'complete.json')['tool']
    rf,xf,lf = cc.control(flat,keys,tool,photo,28)
    rg,xg,lg = cc.control(full,keys,tool,photo,28)
    assert rf['freeze_sha256']==sha(donor/'inputs.json')
    assert sha(flat/'complete.json')==manifest['metadata'] and rf['control_sha256']==manifest['control']
    assert rf['prior_sha256']==rg['control_sha256']==old['hashes']['carry']
    assert sha(flat/'motion.npz')==rf['pose_sha256']==rg['pose_sha256']==q['carry_motion_sha256']
    assert rf['orientation']==rg['orientation']==q['orientation_sha256']
    assert rf['plane_sha256']==sha(flat/'plane.npz') and rf['display_volume'] is None
    assert np.array_equal(xf[:29],xg[:29]) and np.array_equal(lf[:29],lg[:29])
    delta = abs(xf.astype(np.int16)-xg)
    assert delta.mean()==rf['mean_delta_l1'] and delta.mean()>0
    assert delta.any(-1).sum((1,2)).tolist()==rf['changed']
    assert (scene['target']&(lf==0)).sum((1,2)).tolist()==rf['exposed']
    ref,den = vc.denominator(photo,data)
    source_uv = st.project(data[-2],data[0])
    assert (vc.response(photo,source_uv,ref)[0]==1).all()
    den.update(core_points=len(data[-2]),source_points_sha256=sha256(data[-2].tobytes()).hexdigest(),
               photo_sha256=sha256(photo.tobytes()).hexdigest())
    assert den==old['denominator'] and den['photo_sha256']==rf['source_photo_u8_sha256']
    assert sha256(scene['target'].tobytes()).hexdigest()==rf['source_mask_bool_sha256']
    i,j,s,w,max_dist2 = ref
    diff = np.rint(source_uv[j]-source_uv[i]).astype(np.int64)
    lookup = {tuple(offset):d for d,offset in enumerate(st.OFFSETS)}
    d = np.array([lookup[tuple(offset)] for offset in diff],np.int64)
    pairs = np.c_[i,j,d,s]
    assert sha256(pairs.tobytes()).hexdigest()==den['pair_sha256']
    assert sha256((s*w).tobytes()).hexdigest()==den['weight_sha256']
    assert np.array_equal(max_dist2,6.25*np.square(st.OFFSETS).sum(1)[d])
    tr_full = cc.track(data,carry,q['carry_motion_sha256'],lg,28)
    tr_flat,xyz = flat_track(data,flat,lf)
    uv,active,guarded = [np.stack(a) for a in zip(tr_flat,tr_full,strict=True)]
    bundle = dict(arms=np.array(ARMS),frames=FRAMES,shifts=st.SHIFTS,uv=uv,active=active,guarded=guarded,
        source_uv=source_uv,K=data[0],flat_xyz=xyz,full_xyz=data[-2],pairs=pairs,
        i=i,j=j,sign=s,weight=w,max_dist2=max_dist2)
    agg,result = measure(check(bundle),xf,xg)
    for now,before in zip(result['frames'],old['frames'],strict=True):
        assert now['frame']==before['frame']
        for metric in ('C','exact','guarded','count','J','weak','reversed'):
            assert abs(now['full'][metric]-before['carry'][metric])<1.e-10,(k,now['frame'],metric)
        assert np.max(abs(np.array(now['shifts']['full'])-before['shifts']['carry']))<1.e-10
    track_path = dest/(k+'.npz')
    bundle.update(support_sha256=np.array(result['support_sha256']))
    np.savez_compressed(track_path,**bundle)
    archive = check(load(track_path))
    assert set(archive)==set(bundle) and all(np.array_equal(archive[name],v) for name,v in bundle.items())
    hashes = dict(flat=rf['control_sha256'],full=rg['control_sha256'],motion=rf['pose_sha256'],
                  plane=rf['plane_sha256'],tracks=sha(track_path),flat_labels=sha256(lf.tobytes()).hexdigest(),
                  full_labels=sha256(lg.tobytes()).hexdigest(),projection=sha256(uv.tobytes()).hexdigest())
    assert hashes['full_labels']==old['hashes']['carry_labels']
    result.update(hashes=hashes,denominator=den)
    row = result['mean']
    print(k,'f30-64 J flat/full, delta, common, net single, delta C',
          *(round(value,6) for value in (row['flat']['J'],row['full']['J'],row['delta_J'],
            row['common_delta'],row['net_single'],row['delta_C'])),flush=True)
    return agg,result


def table(result,dest):
    def values(name,scope,r):
        fields = ('C','J','Q','common_J','common_Q','single_C','single_J','weak','reversed')
        row = dict(key=name,scope=scope)
        row.update({arm+'_'+metric:r[arm][metric] for arm in ARMS for metric in fields})
        row.update({m:r[m] for m in ('delta_C','delta_J','common_C','common_delta','full_only','minus_flat_only','net_single')})
        return row
    rows = [values(k,scope,v[scope]) for k,v in result['cases'].items() for scope in ('mean','terminal')]
    rows.extend(values('aggregate',scope,result[scope]) for scope in ('mean','photo_mean','terminal','photo_terminal'))
    with (dest/'summary.csv').open('x',newline='',encoding='utf8') as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(donor,dest):
    jobs = cc.protocol()
    names = [q['key'] for q in jobs]
    old = read(HISTORICAL)
    assert old['mode']=='control' and old['protocol_sha256']==cc.FROZEN
    assert sha(HERE/'carry_contrast.py')==old['script_sha256']
    assert old['frames']==FRAMES.tolist() and list(old['cases'])==names
    manifest = {q['key']:q for q in read(donor/'outcomes.json')}
    assert set(names)==set(manifest) and len(manifest)==10
    dest.mkdir()
    code = {k:sha(HERE/k) for k in ('ablation_flat_contrast.py','ablation_flat_geometry.py',
                'ablation_flat_depth.py','carry_contrast.py','surface_trace.py','visible_contrast.py','visible_flux.py')}
    spec = dict(mode='control',started_utc=cc.utc(),arms=list(ARMS),frames=FRAMES.tolist(),
        shifts_px=st.SHIFTS.tolist(),offsets_px=st.OFFSETS,cases=names,source=donor.name,
        historical_measurement_sha256=sha(HISTORICAL),parent_protocol_sha256=cc.FROZEN,
        freeze_sha256=sha(donor/'inputs.json'),manifest_sha256=sha(donor/'outcomes.json'),code=code)
    save(dest/'inputs.json',spec)
    result = dict(spec,cases={})
    aggs = {}
    for q in jobs:
        key = q['key']
        aggs[key],result['cases'][key] = case(q,donor,dest,old['cases'][key],manifest[key])
    photos = {k:v['denominator']['photo_sha256'] for k,v in result['cases'].items()}
    result.update(totals(aggs,photos))
    for k in ('mean','photo_mean','terminal','photo_terminal'):
        row = result[k]
        print(k,'J flat/full, delta, common, net single, delta C',
            *(round(x,6) for x in (row['flat']['J'],row['full']['J'],row['delta_J'],
                                   row['common_delta'],row['net_single'],row['delta_C'])),flush=True)
    for scope in ('mean','terminal'):
        for metric in ('C','J'):
            assert abs(old[scope]['carry'][metric]-result[scope]['full'][metric])<1.e-10
    assert code=={k:sha(HERE/k) for k in code} and cc.protocol()==jobs
    assert spec['historical_measurement_sha256']==sha(HISTORICAL)
    result['finished_utc'] = cc.utc()
    table(result,dest)
    save(dest/'control.json',result)
    for key in names:
        load_tracks(key,dest)
    assert aggregate(aggs,dest)=={k:result[k] for k in ('mean','photo_mean','terminal','photo_terminal')}
    print('saved tracks',len(names),sha(dest/'control.json'),flush=True)


if __name__=='__main__':
    assert len(sys.argv)==3 and all(arg.isidentifier() for arg in sys.argv[1:])
    run(OUT/sys.argv[1],OUT/sys.argv[2])

