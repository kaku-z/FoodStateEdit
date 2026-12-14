"""Do not count a third condition when a receiver estimate equals the previous receiver."""
from prepare_transfer_ltx import BASE,OUT,read,save,sha,np,scale,cv2
from hashlib import sha256


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    base=BASE/'ambient_control1'
    table=[]
    roster=read(OUT/'ltx_receiver_input/protocol.json')['cases']
    assert len(roster)==6
    for r in roster:
        k=r['key']
        before=BASE/r['from_dir']/'control.npz'
        after=base/k/'control.npz'
        assert sha(before)==r['condition_sha'] and sha(after)==read(after.with_name('complete.json'))['control_sha256']
        a,b=[np.load(f) for f in (before,after)]
        lab=a['labels']
        assert np.array_equal(lab,b['labels'])
        x,y=[np.bitwise_xor.accumulate(e['xor'],axis=0) for e in (a,b)]
        d=abs(x.astype(np.int16)-y)
        assert not d[:31].any() and not d[(lab!=0)|(lab[0]!=1)].any()
        gain=read(BASE/'ambient11'/(k+'.json'))['params']['reliability']['information_gain']
        assert (gain>0)==bool(d.any())
        hashes=[]
        for seq in (x,y):
            h=sha256()
            for f in seq:
                h.update(scale(f).tobytes())
            hashes.append(h.hexdigest())
        assert hashes[0]==r['control']['rgb_sha256']
        assert (hashes[0]!=hashes[1])==(gain>0)
        state='distinct' if gain>0 else 'identical_control_no_new_request'
        rec=dict(key=k,status=state,information_gain=gain,delta_l1=float(d.mean()),
                original=sha(before),computed=sha(after),scaled=hashes)
        print(k,state,round(gain,8),float(d.mean()))
        table.append(rec)
    save(BASE/'ambient_admission.json',dict(rows=table))
