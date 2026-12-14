"""Replay public cache functions at both supported input sizes, using only rendered controls."""
from ablation_pose_setup import ARMS,KEYS,ROOT,DEST,settings,read,save,sha,utc,short
settings(0)
from ablation_pose_cache import load_cache,score_cached,score_pair,OBS,np,cv2,digest
from threadpoolctl import threadpool_info


def clips_for(cache):
    result={}
    for arm in ARMS:
        rec=cache.metadata['sources'][arm]
        path=ROOT/rec['control']
        assert sha(path)==rec['control_sha256']
        with np.load(path,allow_pickle=False) as f:
            v=f['xor']
            np.bitwise_xor.accumulate(v,axis=0,out=v)
        result[arm]=v
    return result


def verify(key,case):
    cache=load_cache(key)
    clips=clips_for(cache)
    for arm in ARMS:
        assert digest(clips[arm][0])==cache.denominator['photo_sha256']
    normal=score_cached(cache,clips)
    assert normal['support_sha256']==case['support_sha256']
    assert normal['mean']==case['mean'] and normal['terminal']==case['terminal']
    assert normal['frames']==case['frames']
    pair=score_pair(cache,'a0t0','a1t1',clips['a0t0'],clips['a1t1'])
    worst=0.
    for name in ('mean','terminal'):
        for field in ('delta_J','common_delta','delta_C','net_single','right_only','minus_left_only'):
            worst=max(worst,abs(pair[name][field]-case[name]['pairs']['joint'][field]))
    assert worst<1.e-10
    # LTX-size smoke check. The RGB arrays here are scaled controls, never a model output.
    high={a:np.stack([cv2.resize(im,(768,576),interpolation=cv2.INTER_LANCZOS4) for im in v])
          for a,v in clips.items()}
    large=score_cached(cache,high)
    assert large['support_sha256']==normal['support_sha256']
    for big,small in zip(large['frames'],normal['frames'],strict=True):
        assert big['common4_C']==small['common4_C']
        for arm in ARMS:
            for field in ('exact','guarded','count','C','source_visible'):
                assert big['cells'][arm][field]==small['cells'][arm][field]
    print(key,'core',len(cache.source_xyz),'pairs',len(cache.ref[0]),'pair error',worst,flush=True)
    return dict(key=key,frames=cache.frames.size,points=len(cache.source_xyz),pairs=len(cache.ref[0]),
                pair_check=worst,support_sha256=large['support_sha256'])


def main():
    assert all(x['num_threads']==1 for x in threadpool_info() if x['user_api']=='blas')
    assert cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()
    idx=read(OBS/'index.json')
    assert sha(OBS/'control.json')==idx['control_sha256'] and sha(OBS/'timing.json')==idx['timing_sha256']
    assert sha(DEST/'manifest.json')==read(OBS/'protocol.json')['manifest_sha256']
    ref=read(OBS/'control.json')
    assert tuple(ref['cases'])==KEYS
    checks=[verify(key,ref['cases'][key]) for key in KEYS]
    out=OBS/'verification.json'
    save(out,dict(utc=utc(),script_sha256=sha(__file__),input_sha256=sha(OBS/'index.json'),
                  source='native RGB controls and their Lanczos 768 by 576 rescaling',checks=checks))
    print(short(out),sha(out),flush=True)


if __name__=='__main__':
    main()
