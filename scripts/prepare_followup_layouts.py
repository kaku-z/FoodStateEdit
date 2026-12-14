"""Plan-only follow-up. Freeze the photo and prompt of the earlier image-only request."""
from prepare_transfer_ltx import BASE,OUT,read,save,sha,np,rgb_layout,scale,Image,sys,cv2
from shutil import copyfile


def compile_inputs(tag,spec):
    target=OUT/tag
    target.mkdir()
    prior=OUT/'ltx_transfer_input'
    roster=read(prior/'requests.json')['requests']
    protocol=read(prior/'protocol.json')
    assert sha(prior/'requests.json')==protocol['request_sha256']
    records=[]
    for arg in spec:
        src,key=arg.split(':')
        folder=BASE/src
        assert folder.resolve().is_relative_to(BASE.resolve()) and folder.is_dir()
        initial,=[e for e in roster if e['id']==key]
        meta,=[e for e in protocol['cases'] if e['key']==key]
        p=target/key
        p.mkdir()
        copyfile(prior/key/'first.png',p/'first.png')
        info=read(folder/'complete.json')
        assert info['tool']==initial['tool'] and sha(p/'first.png')==meta['first_sha256']
        assert info['relative_volume_error']<1e-8 and info['mean_delta_l1']>0
        a=folder/'control.npz'
        assert sha(a)==info['control_sha256']
        x=np.bitwise_xor.accumulate(np.load(a)['xor'],axis=0)
        assert x.shape==(65,480,640,3)
        rgb=np.stack([scale(f) for f in x])
        assert np.array_equal(rgb[0],np.asarray(Image.open(p/'first.png')))
        report=rgb_layout(p/'planned.mp4',rgb)
        print(key,src,report['sha256'])
        records.append(dict(key=key,from_dir=src,first_sha256=meta['first_sha256'],prompt=initial['prompt'],
            condition_sha=sha(a),control=report,prior_image_only_protocol=sha(prior/'protocol.json')))
    assert len(records)==len(set(q['key'] for q in records))>0
    save(target/'protocol.json',dict(cases=records,reference_dir='ltx_transfer_input',
          purpose='separate development follow-up; do not revise frozen grid1',seed=11))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>2
    cv2.setNumThreads(1)
    compile_inputs(sys.argv[1],sys.argv[2:])
