"""Send the identical integrated physical plans to Wan VACE at native resolution."""
from prepare_ray_vace import BASE,OUT,sha,read,save,copy,sha256,np
import tarfile

if __name__=='__main__':
    assert __debug__
    info=read(OUT/'ltx_carry_input/protocol.json')
    base=OUT/'vace_ray_input'
    dest=OUT/'vace_carry_input'
    dest.mkdir()
    assert sha(base/'protocol.json')=='4f4baf0fa4ba6537d7d3834b164e78a1d74005b938afa7799fb6d5c31f6322b4'
    prior=read(base/'protocol.json')['pairs']
    rows=[]
    for r in info['cases']:
        k=r['key']
        p,=[v for v in prior if v['key']==k]
        src=BASE/r['from_dir']
        b=src/'control.npz'
        if k.endswith('_spoon'):
            a=OUT/'vace_seat_input'/(k+'.npz')
            old,=[v for v in read(OUT/'vace_seat_input/protocol.json')['pairs'] if v['key']==k]
            assert sha(a)==old['seat']
        else:
            a=base/'old'/(k+'.npz')
            assert sha(a)==p['old']
        assert p['prompt']==r['prompt']
        assert sha(b)==r['condition_sha']==read(src/'complete.json')['control_sha256']
        x,y=[np.bitwise_xor.accumulate(np.load(f)['xor'],axis=0) for f in (a,b)]
        assert x.shape==y.shape==(65,480,640,3) and x.dtype==y.dtype==np.uint8
        assert np.array_equal(x[0],y[0]) and sha256(y[0].tobytes()).hexdigest()==p['source']
        assert np.array_equal(np.load(a)['labels'][0],np.load(b)['labels'][0])
        diff=abs(x.astype(np.int16)-y)
        assert diff.mean()>0
        copy(b,dest/(k+'.npz'))
        rows.append(dict(key=k,source=p['source'],old=sha(a),carry=sha(b),prompt=p['prompt'],
                    changed_pixels=int(diff.any(-1).sum()),delta_l1=float(diff.mean())))
        print(k,rows[-1]['changed_pixels'],rows[-1]['delta_l1'])
    assert len(set(r['key'] for r in rows))==len(rows)==10
    save(dest/'protocol.json',dict(parent=sha(base/'protocol.json'),pairs=rows,seat_protocol=sha(OUT/'vace_seat_input/protocol.json'),
          ltx_protocol=sha(OUT/'ltx_carry_input/protocol.json')))
    pack=dest.with_suffix('.tar')
    with tarfile.open(pack,'x') as f:
        f.add(dest,arcname=dest.name)
    print(len(rows),sha(pack))
