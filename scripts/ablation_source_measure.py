"""Frozen source-return colour projection for the three registered controls, f55..64 inclusive.
Use score(key, clips) on three uint8 RGB arrays. Return measurements without writing videos.
"""
from ablation_source_run import ROOT, DEST, REF, Path, sys, os, read, save, sha, stamp
for prefix in ('OMP','MKL','OPENBLAS','NUMBA','BLIS','NUMEXPR'):
    os.environ[prefix+'_NUM_THREADS']='1'
import csv, hashlib, traceback
import source_return as metric
from source_return import np, cv2, HW, decode
from carry_return import manifest

ARMS=('full','no_ambient','keep_photo')
WINDOW=(55,64)
SHAPE=(65,*HW,3)
HERE=DEST/'measure'
SCRIPT=Path(__file__).resolve()
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
assert __debug__ and cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def pin():
    return dict(script=sha(SCRIPT),source_lock=sha(DEST/'lock.json'),source_summary=sha(DEST/'summary.json'),
                carry_return=manifest(),window=list(WINDOW),arms=list(ARMS),
                definition='source_return.regions and paired on identical labels across all three arms. '
                'Use f54..64 for 5-pixel visibility guard and f55..64 for scores. '
                'Retain the per-arm donor median for the original beta. Also report a common per-frame '
                'reference equal to the componentwise median of the three donor estimates. '
                'If any arm fails, withhold all triplet comparisons. Positive deltas are intervention minus full.')


def inputs(item,record):
    k=item['key']
    src=Path(item['job']['src'])
    assert item['request']==read(src/'identity.json') and all(sha(src/f)==h for f,h in item['request'].items())
    with np.load(src/'scene.npz',allow_pickle=False) as scene:
        photo,target,plate=(scene[g] for g in ('photo','target','support'))
    assert photo.shape==SHAPE[1:] and photo.dtype==np.uint8 and digest(photo)==record['photo_sha256']
    assert target.shape==HW and plate.shape==(288,384) and target.dtype==plate.dtype==bool
    assert digest(target)==record['mask_sha256']
    support=cv2.resize(plate.astype(np.uint8),HW[::-1],interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    clips,labels,hashes={},{},{}
    for arm in ARMS:
        folder=(REF if arm=='full' else DEST/arm)/k
        rec=read(folder/'complete.json')
        code=record['full'] if arm=='full' else record['arms'][arm]['control_sha256']
        assert rec['request']==item['request'] and rec['pose_sha256']==item['motion']
        assert code==rec['control_sha256']==sha(folder/'control.npz')
        hashes[arm]=code
        with np.load(folder/'control.npz',allow_pickle=False) as data:
            lab,x=data['labels'],data['xor']
        assert lab.shape==SHAPE[:3] and lab.dtype==np.uint8 and lab.max()==2
        assert np.array_equal(lab[0],target) and digest(lab)==record['labels_sha256']
        assert x.shape==SHAPE and x.dtype==np.uint8 and np.array_equal(x[0],photo)
        np.bitwise_xor.accumulate(x,axis=0,out=x)
        clips[arm],labels[arm]=x,lab
    assert len(set(hashes.values()))==3
    assert all(np.array_equal(labels['full'],labels[arm]) for arm in ARMS[1:])
    pairs=[metric.regions(photo,target,support,[labels['full'],labels[b]],*WINDOW) for b in ARMS[1:]]
    facts,reasons,masks=pairs[0]
    assert pairs[1][:2]==(facts,reasons)
    assert all(np.array_equal(m,pairs[1][2][n]) for n,m in masks.items())
    # The original routine accepts two arms. Check its exact equivalence to all three.
    union=np.logical_or.reduce([metric.spread(m[54:65].any(0),5) for m in labels.values()])
    assert np.array_equal(masks['exposed'],masks['core']&~union)
    assert not (masks['donors']&(union|target)).any()
    assert not (masks['selected']&~masks['exposed']).any()
    refs=masks['donors']
    assert all(np.array_equal(clips['full'][55:,refs],clips[b][55:,refs]) for b in ARMS[1:])
    arr=dict(photo=photo,target=target,support=support,excluded=union,**masks)
    if facts['donors']>=128:
        plate0=np.median(metric.chroma(photo[refs]),axis=0)
        d=metric.chroma(photo[masks['selected']])-plate0
        assert d.shape==(facts['source_pixels'],3)
        arr.update(reference_chroma=plate0,d=d,energy=np.array((d*d).sum()))
    info=dict(key=k,controls=hashes,photo_sha256=digest(photo),labels_sha256=digest(labels['full']),
              mask=facts,reasons=reasons,all_visible_per_arm={n:int((masks['core']&~metric.spread(m[54:].any(0),5)).sum())
                     for n,m in labels.items()})
    return arr,info,clips


def check(arr,info):
    assert arr['photo'].shape==SHAPE[1:] and arr['photo'].dtype==np.uint8
    assert digest(arr['photo'])==info['photo_sha256']
    masks={k:arr[k] for k in ('core','exposed','selected','donors')}
    for k,m in masks.items():
        assert m.dtype==bool and m.shape==HW and digest(m)==info['mask']['mask_sha256'][k]
    if not info['reasons']:
        assert int(masks['selected'].sum())>=info['mask']['require_source']
        assert int(masks['donors'].sum())>=128
        p=np.median(metric.chroma(arr['photo'][masks['donors']]),axis=0)
        d=metric.chroma(arr['photo'][masks['selected']])-p
        assert np.array_equal(p,arr['reference_chroma']) and np.array_equal(d,arr['d'])
        assert arr['energy']==(d*d).sum()>0
    return masks

def evaluate(arr,info,clips,controls):
    assert set(clips)==set(ARMS)
    assert all(x.dtype==np.uint8 and x.shape==SHAPE for x in clips.values())
    masks=check(arr,info)
    rec=dict(key=info['key'],mask=info['mask'],reasons=list(info['reasons']),arms=None,deltas=None,
             observations=None)
    if rec['reasons']:
        return rec
    obs={}
    for b in ARMS[1:]:
        pair=metric.paired(arr['photo'],[clips['full'],clips[b]],WINDOW,info['mask'],[],masks,controls)
        v=pair['observations']
        if obs:
            assert v['original']==obs['full']
        obs['full'],obs[b]=v['original'],v['ray1']
        assert all(r in ('original_dark_frame','ray1_dark_frame') for r in pair['reasons'])
        if not pair['reasons']:
            assert pair['delta']==pair['arms']['ray1']['beta']-pair['arms']['original']['beta']
    rec['observations']=obs
    for b in ARMS:
        bad=[x['frame'] for x in obs[b]['series'] if x['beta'] is None]
        if bad:
            rec['reasons'].append(dict(arm=b,reason='dark_frame',frames=bad))
    if rec['reasons']:
        return rec
    # The coefficients and original reference are common. The legacy projection permits a different
    # donor median per movie. Record the exact correction to a shared per-frame plate, too.
    d=arr['d']
    denom=float(arr['energy'])
    for i,t in enumerate(range(WINDOW[0],WINDOW[1]+1)):
        plates={b:np.median(metric.chroma(clips[b][t][masks['donors']]),axis=0) for b in ARMS}
        shared=np.median(np.stack(list(plates.values())),axis=0)
        for b in ARMS:
            r=obs[b]['series'][i]
            assert r['frame']==t
            c=metric.chroma(clips[b][t][masks['selected']])
            beta_common=float(((c-shared)*d).sum()/denom)
            beta_photo=float(((c-arr['reference_chroma'])*d).sum()/denom)
            correction=float(((plates[b]-shared)*d).sum()/denom)
            assert abs(beta_common-r['beta']-correction)<1.e-12
            if controls:
                assert np.array_equal(plates[b],shared) and beta_common==r['beta']
            r.update(donor_median=plates[b].tolist(),common_median=shared.tolist(),beta_common=beta_common,
                     beta_photo=beta_photo,offset_from_donor=correction)
    fields=('beta','beta_common','beta_photo','offset_from_donor','residual','luma_ratio')
    rec['arms']={b:{k:float(np.mean([x[k] for x in obs[b]['series']])) for k in fields} for b in ARMS}
    rec['deltas']={}
    for b in ARMS[1:]:
        diff={k:rec['arms'][b][k]-rec['arms']['full'][k] for k in fields}
        assert abs(diff['beta_common']-diff['beta_photo'])<1.e-12
        rec['deltas'][b]=diff
    return rec


def score(key,clips):
    """Use full, no_ambient, keep_photo arrays on the locked native 65-frame RGB grid. No I/O writes."""
    receipt=read(HERE/'complete.json')
    path=HERE/receipt['summary']
    assert sha(path)==receipt['sha256']
    out=read(path)
    assert out['protocol']==pin()
    info=out['cases'][key]['inputs']
    file=HERE/info['cache']
    assert info['key']==key and sha(file)==info['cache_sha256']
    with np.load(file,allow_pickle=False) as data:
        arr={k:data[k] for k in data.files}
    return evaluate(arr,info,clips,False)


def score_movies(key,paths,model):
    """Read the parent's three raw videos after external file and condition verification."""
    assert model in ('ltx','vace') and set(paths)==set(ARMS)
    hw=(576,768) if model=='ltx' else HW
    clips={b:decode(Path(paths[b]),hw) for b in ARMS}
    return score(key,clips)

def aggregate(records):
    """Complete triplets and equal-photo means for either controls or video score() results."""
    measured={k:r for k,r in records.items() if not r['reasons']}
    missing={k:r['reasons'] for k,r in records.items() if r['reasons']}
    assert all((r['arms'] is None)==(r['deltas'] is None)==bool(r['reasons']) for r in records.values())
    out=dict(triplets=len(measured),missing=missing,action_mean=None,photo_mean=None)
    if not measured:
        return out
    def values(r):
        t={a:r['arms'][a]['beta'] for a in ARMS}
        for a in ARMS[1:]:
            t['delta_'+a]=r['deltas'][a]['beta']
            t['common_delta_'+a]=r['deltas'][a]['beta_common']
        return t
    def mean(rows):
        return {n:float(np.mean([r[n] for r in rows])) for n in rows[0]}
    photos=sorted({k.split('_')[0] for k in measured})
    grouped={p:mean([values(r) for k,r in measured.items() if k.split('_')[0]==p]) for p in photos}
    return dict(out,action_mean=mean([values(r) for r in measured.values()]),by_photo=grouped,
                photo_mean=mean(list(grouped.values())))


def run(folder):
    protocol=pin()
    save(folder/'protocol.json',protocol)
    data=read(DEST/'summary.json')
    plan=read(DEST/'lock.json')
    cases,results={},{}
    for item in plan['cases']:
        key=item['key']
        arr,info,clips=inputs(item,data['cases'][key])
        path=folder/(key+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,**arr)
        info.update(cache=path.relative_to(HERE).as_posix(),cache_sha256=sha(path))
        with np.load(path,allow_pickle=False) as file:
            recovered={k:file[k] for k in file.files}
        assert arr.keys()==recovered.keys() and all(np.array_equal(a,recovered[k]) for k,a in arr.items())
        record=evaluate(recovered,info,clips,True)
        assert record==evaluate(arr,info,clips,False)
        cases[key]=dict(inputs=info,control=record)
        save(folder/(key+'.json'),cases[key])
        results[key]=record
        print(key,info['mask']['source_pixels'],record['reasons'],
              [record['arms'][b]['beta'] for b in ARMS] if not record['reasons'] else None,flush=True)
        del clips
    assert len(cases)==10 and protocol==pin()
    stats=aggregate(results)
    fields=['key','selected','donors','reasons',*ARMS,'delta_no_ambient','delta_keep_photo']
    with (folder/'controls.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for k,r in results.items():
            row=dict(key=k,selected=r['mask']['source_pixels'],donors=r['mask']['donors'],reasons=str(r['reasons']))
            if not r['reasons']:
                row.update({b:r['arms'][b]['beta'] for b in ARMS})
                row.update({'delta_'+b:r['deltas'][b]['beta'] for b in ARMS[1:]})
            w.writerow(row)
    path=folder/'summary.json'
    save(path,dict(protocol=protocol,cases=cases,summary=stats,table_sha256=sha(folder/'controls.csv')))
    save(HERE/'complete.json',dict(utc=stamp(),summary=path.relative_to(HERE).as_posix(),sha256=sha(path)))
    print(stats['triplets'],stats['missing'],stats['action_mean'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1].isalnum()
    assert not (HERE/'complete.json').exists()
    folder=HERE/sys.argv[1]
    folder.mkdir(parents=True)
    save(folder/'start.json',dict(utc=stamp(),script=sha(SCRIPT)))
    with (folder/'script.py.txt').open('xb') as f:
        f.write(SCRIPT.read_bytes())
    try:
        run(folder)
    except Exception:
        save(folder/'failure.json',dict(utc=stamp(),traceback=traceback.format_exc()))
        raise
