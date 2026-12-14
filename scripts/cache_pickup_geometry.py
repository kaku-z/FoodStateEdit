"""Add new geometric visibility maps without replacing prior measurements."""
from measure_pickup_transport import geometry,OUT,KEYS,common,np,sys
from measure_pickup_sequence import COHORT


def cache(names):
    dest=OUT/'geometry_eval'
    for k in ([KEYS[1]] if names==['roll24'] else KEYS):
        for tag in names:
            q=dest/(k+'_'+tag+'.npz')
            assert not q.exists()
            labels,grid,visible=geometry(k,tag)
            assert labels.shape==(33,288,384) and visible.shape==labels.shape
            np.savez_compressed(q,labels=labels,grid=grid,visible=visible)
        photo,plate,g,groups=common(k,tuple(dict.fromkeys((*COHORT,*names))))
        v=np.logical_and.reduce([z['visible'] for z in g.values()])[15:]
        sizes=v.sum((1,2))
        assert sizes.min()>35 and (v[1:]&v[:-1]).sum((1,2)).min()>30
        print(k,names,'minimum',int(sizes.min()),'terminal sample',groups[-1]['visible'].sum(),flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>1
    cache(sys.argv[1:])
