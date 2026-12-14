"""Isolate the appearance of moving tools, on the exact lift24 path including shutter samples."""
from prepare_yield_pickup import prepare,develop,OUT,KEYS,load,save,read,np
from prepare_arc_pickup import arc
from foodstateedit.utensils.equilibrium_pinch import equilibrium
from foodstateedit.video.pickup_finish import finish


def motion(cam,s,folder):
    # The arrival and withdrawal use different continuous paths. Evaluate at
    # the actual sub-frame shutter times on either side of the 29/30 boundary.
    attack,acquire=develop(cam,s,folder,press=lambda c:equilibrium(c,s,True))
    withdraw,carry=arc(cam,s,folder)
    def sample(t):
        if t<14.75:
            return attack(t)
        return withdraw(t)
    return sample,dict(acquisition=acquire,lift=carry['lift'])


def confirm():
    reports={}
    for k in KEYS:
        parent=OUT/'lift24/conditions'/k
        case=OUT/'panel24/conditions'/k
        for filename in ('model.npz','layers.npz','motion65.npz'):
            a,b=load(parent/filename),load(case/filename)
            assert set(a)==set(b)
            for key in a:
                assert np.array_equal(a[key],b[key]),(k,filename,key)
        labels=load(case/'layers.npz')['labels']
        old,new=[np.bitwise_xor.accumulate(load(p/'frames.npz')['xor'],axis=0) for p in (parent,case)]
        delta=np.abs(new.astype(np.int16)-old)
        assert not np.any(delta[0]) and (delta[labels==2].mean()>0)
        stats=read(case/'condition.json')['light_fit']
        count=stats['finish']
        assert count['samples']==count['steel']+count['wood']>0
        if k.startswith('chopsticks'):
            assert count['wood']==count['samples'] and stats['radiance']['shaded_samples']>0
        else:
            assert k.startswith(('fork','spoon')) and count['steel']==count['samples']
            assert stats['radiance']['metal_rays']==7*count['samples'] and stats['radiance']['food_intersections']>0
        reports[k]=dict(unchanged_geometry=True,first_frame_unchanged=True,
             rgb_l1=[float(delta[labels==i].mean()) for i in range(3)],rays=stats['radiance'],samples=count)
        print('lighting',k,reports[k],flush=True)
    save(OUT/'panel24/observations.json',reports)


if __name__=='__main__':
    assert __debug__
    prepare('panel24','Same motion as lift24. Incident highlights, wood grain and gloss.',motion,finish)
    confirm()
