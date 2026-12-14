"""Native 640x480 development controls. All camera inputs are lossless temporal differences."""
from prepare_projected_pickup import (read,save,sha,picture,HIST,OUT,KEYS,DEV,sys,cv2,np,Image,Path,sha256)
from shutil import copyfile


def first(k):
    p=HIST/'frozen'/k/'source_original.png'
    case=next(c for c in read(HIST/'frozen/protocol.json')['cases'] if c['id']==k)
    assert sha(p)==case['source_sha256']
    photo=picture(p)
    assert photo.shape==(480,640,3)
    return photo


def restore_camera(a,photo):
    """Use the original sensor detail on a stationary patch, never on a moving patch."""
    assert a.shape==(33,288,384,3)
    low=np.asarray(Image.fromarray(photo).resize((384,288),Image.Resampling.LANCZOS))
    assert np.array_equal(a[0],low)
    up=lambda x:cv2.resize(x,(640,480),interpolation=cv2.INTER_CUBIC)
    detail=photo.astype('float32')-up(low.astype('float32'))
    result=[]
    for x in a:
        moving=cv2.dilate(np.max(cv2.absdiff(x,low),axis=-1),np.ones((5,5),np.uint8))
        weight=np.clip(1.-moving.astype('float32')/10,0.,1.)
        rgb=up(x.astype('float32'))+detail*np.clip(up(weight),0,1)[...,None]
        result.append(np.clip(np.rint(rgb),0,255).astype('uint8'))
    return np.stack(result)


def init(dest,count,fps,source,cases=KEYS):
    dest.mkdir()
    (dest/'conditions').mkdir()
    copyfile(HIST/'frozen/protocol.json',dest/'baseline.json')
    save(dest/'config.json',dict(arm=dest.name,source=source,frames=count,fps=fps,height=480,width=640,
        seeds=[11,23],cases=cases,baseline_sha256=sha(dest/'baseline.json'),codec='uint8 temporal XOR, zlib',
        mask='RGB first frame known, generate all subsequent frames',model='Wan2.1-VACE-1.3B'))


def store_native(dest,k,rgb,info):
    photo=first(k)
    n=read(dest/'config.json')['frames']
    assert np.array_equal(rgb[0],photo) and rgb.shape==(n,480,640,3) and rgb.dtype==np.uint8
    change=float(np.abs(rgb[1:].astype(np.int16)-photo).mean())
    assert change>0
    p=dest/'conditions'/k
    p.mkdir()
    diff=np.concatenate([rgb[:1],rgb[1:]^rgb[:-1]])
    np.savez_compressed(p/'frames.npz',xor=diff)
    assert np.array_equal(np.bitwise_xor.accumulate(np.load(p/'frames.npz',allow_pickle=False)['xor'],axis=0),rgb)
    meta=dict(case=k,source_sha256=sha(HIST/'frozen'/k/'source_original.png'),
              first_pixels_sha256=sha256(rgb[0].tobytes()).hexdigest(),layout_sha256=sha256(rgb.tobytes()).hexdigest(),
              delta_l1=change,archive_sha256=sha(p/'frames.npz'),**info)
    save(p/'condition.json',meta)
    print(dest.name,k,'delta_l1',change,'lossless kB',(p/'frames.npz').stat().st_size//1024,flush=True)
    Image.fromarray(np.vstack([np.hstack(rgb[np.array(v)*(n-1)//32]) for v in [[7,12],[15,19],[23,30]]])).save(p/'preview.jpg',quality=95)


def rescale(dest,which):
    assert which in ('legacy','transfer')
    init(dest,33,12,which)
    for k in KEYS:
        path=(DEV if which=='legacy' else OUT/'transfer')/'conditions'/k/'layout.npy'
        for seed in (11,23):
            meta=read(OUT/'a100'/which/('with_'+which)/k/str(seed)/'complete.json')
            assert sha(path)==meta['layout_sha256']
        rgb=restore_camera(np.load(path,allow_pickle=False),first(k))
        store_native(dest,k,rgb,dict(source_layout_sha256=sha(path),interpolation='bicubic and static camera detail'))


if __name__=='__main__':
    assert __debug__
    rescale(OUT/sys.argv[1],sys.argv[2])
