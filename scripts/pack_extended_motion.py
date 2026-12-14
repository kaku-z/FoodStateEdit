"""Match a later control to the exact photo, text and seed of the additional two-photo cohort."""
from extended_pairs import D,OUT,BASE,read,save,sha,Image,rgb_layout,scale,cv2,np,sys
from shutil import copyfile


def pack(tag,items):
    dest=OUT/(tag+'_input')
    dest.mkdir()
    rows=read(D/'protocol.json')['cases']
    assert len(rows)==6
    out=[]
    for arg in items:
        src,key=arg.split(':')
        base=BASE/src
        row,=[q for q in rows if q['key']==key]
        folder=dest/key
        folder.mkdir()
        copyfile(D/key/'first.png',folder/'first.png')
        assert sha(folder/'first.png')==row['first_sha256']
        meta=read(base/'complete.json')
        assert meta['tool']==key.split('_')[1] and meta['relative_volume_error']<1.e-8 and meta['mean_delta_l1']>0
        assert sha(base/'control.npz')==meta['control_sha256']
        clip=np.bitwise_xor.accumulate(np.load(base/'control.npz')['xor'],axis=0)
        assert clip.shape==(65,480,640,3) and clip.dtype==np.uint8
        frames=np.stack([scale(f) for f in clip])
        assert np.array_equal(np.asarray(Image.open(folder/'first.png')),frames[0])
        archive=rgb_layout(folder/'planned.mp4',frames)
        out.append(dict(key=key,from_dir=src,first_sha256=row['first_sha256'],prompt=row['prompt'],
                condition_sha=meta['control_sha256'],control=archive,prior_image_only_protocol=sha(D/'protocol.json')))
        print(key,archive['sha256'])
    assert len(out)==len({r['key'] for r in out})>0
    save(dest/'protocol.json',dict(cases=out,seed=11,reference_dir=D.name))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>2
    cv2.setNumThreads(1)
    pack(sys.argv[1],sys.argv[2:])
