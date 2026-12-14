"""Make a VACE reference matching the same spoon segmentation as the new plan."""
from prepare_ray_vace import BASE,OUT,sha,read,save,copy,sha256,np
import tarfile

if __name__=='__main__':
    assert __debug__
    info=read(OUT/'ltx_force_input/protocol.json')
    base=OUT/'vace_ray_input'
    dest=OUT/'vace_seat_input'
    dest.mkdir()
    prior=read(base/'protocol.json')['pairs']
    rows=[]
    for k in ('potato_spoon','pineapple_spoon'):
        p,=[v for v in prior if v['key']==k]
        r,=[v for v in info['cases'] if v['key']==k]
        a=base/'old'/(k+'.npz')
        b=BASE/r['from_dir']/'control.npz'
        assert p['prompt']==r['prompt'] and sha(a)==p['old']
        assert sha(b)==r['condition_sha']==read(b.parent/'complete.json')['control_sha256']
        x,y=[np.bitwise_xor.accumulate(np.load(f)['xor'],axis=0) for f in (a,b)]
        assert x.shape==y.shape==(65,480,640,3) and np.array_equal(x[0],y[0])
        assert sha256(y[0].tobytes()).hexdigest()==p['source']
        original,new,integrated=[np.load(f)['labels'][0] for f in (a,b,BASE/'carry_support1'/k/'control.npz')]
        delta=int((new!=original).sum())
        assert delta>0 and np.array_equal(new,integrated)
        diff=abs(x.astype(np.int16)-y)
        assert diff.mean()>0
        copy(b,dest/(k+'.npz'))
        rows.append(dict(key=k,source=p['source'],old=p['old'],seat=sha(b),prompt=p['prompt'],
                initial_mask_difference=delta,changed_pixels=int(diff.any(-1).sum()),delta_l1=float(diff.mean())))
        print(k,'vs unrelated masks',delta,'same vs carry',np.array_equal(new,integrated))
    save(dest/'protocol.json',dict(parent=sha(base/'protocol.json'),pairs=rows,
          purpose='Use single-click seated control as spoon baseline. Do not compare to previous masks.'))
    pack=dest.with_suffix('.tar')
    with tarfile.open(pack,'x') as f:
        f.add(dest,arcname=dest.name)
    print(len(rows),sha(pack))
