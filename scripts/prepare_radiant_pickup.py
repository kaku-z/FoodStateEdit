"""Matched yield controls with changed illumination only, before inference."""
from prepare_yield_pickup import prepare,develop,OUT,KEYS,np,read,save,load
from foodstateedit.video.pickup_radiance import illumination


def confirm():
    stats={}
    for k in KEYS:
        output=OUT/'radiant24/conditions'/k
        old=OUT/'yield24/conditions'/k
        for name in ('motion65.npz','model.npz','layers.npz'):
            a=load(output/name)
            b=load(old/name)
            assert set(a)==set(b)
            for x in a:
                assert np.array_equal(a[x],b[x]),(k,name,x)
        r=read(output/'condition.json')['light_fit']['radiance']
        assert r['samples']>0
        if k.startswith('chopsticks_'):
            assert r['metal_rays']==0 and r['shaded_samples']>0
        else:
            assert r['metal_rays']==5*r['samples'] and r['food_intersections']>0
        labels=load(output/'layers.npz')['labels']
        def frames(folder):
            return np.bitwise_xor.accumulate(load(folder/'frames.npz')['xor'],axis=0)
        change=np.abs(frames(old).astype(float)-frames(output))
        diff=[float(change[labels==idx].mean()) for idx in (0,1,2)]
        assert change[0].max()==0 and min(diff)>0
        stats[k]=dict(radiance=r,identical_motion=True,identical_layers=True,
                      rgb_delta_l1=dict(zip(('receiver','load','tool'),diff,strict=True)))
        print(k,stats[k],flush=True)
    save(OUT/'radiant24'/'lighting_difference.json',stats)


if __name__=='__main__':
    assert __debug__
    prepare('radiant24','Same pressing and lifting poses. Local reflections from actual moving triangles.',develop,illumination)
    confirm()
