"""Export identical 640x480 plans to the unmodified Wan-VACE sampler."""
from build_transfer_gallery import BASE,OUT,sha,read,save,copy
from ray_batch import prior
from pathlib import Path
from hashlib import sha256
import numpy as np


if __name__=='__main__':
    assert __debug__
    out=OUT/'vace_ray_input'
    out.mkdir()
    prompt=read(OUT/'ltx_ray_input/protocol.json')['cases']
    pairs=prior()
    rows=[]
    for pair in pairs:
        k=pair['key']
        info,=[r for r in prompt if r['key']==k]
        old,new=Path(pair['base']),BASE/'ray1'/k
        assert info['condition_sha']==sha(new/'control.npz')
        clips=[]
        for arm,p in [('old',old),('ray',new)]:
            ctrl=p/'control.npz'
            dest=out/arm/(k+'.npz')
            assert read(p/'complete.json')['control_sha256']==sha(ctrl)
            copy(ctrl,dest)
            clips.append(np.bitwise_xor.accumulate(np.load(dest)['xor'],axis=0))
        a,b=clips
        assert a.shape==b.shape==(65,480,640,3) and np.array_equal(a[:31],b[:31])
        diff=np.abs(a.astype(np.int16)-b)
        assert diff[31:].mean()>0.
        rows.append(dict(key=k,prompt=info['prompt'],old=sha(old/'control.npz'),ray=sha(new/'control.npz'),
                    source=sha256(a[0].tobytes()).hexdigest(),changed_pixels=int(np.any(diff,axis=-1).sum()),
                    delta_l1=float(diff.mean())))
    assert len(rows)==11
    save(out/'protocol.json',dict(pairs=rows,backend='Wan2.1-VACE-1.3B',seed=11,steps=20,guide=5,
            solver='unipc',fps=24,shape=[65,480,640,3],project_hooks=[]))
    print(len(rows),'pairs',sha(out/'protocol.json'))
