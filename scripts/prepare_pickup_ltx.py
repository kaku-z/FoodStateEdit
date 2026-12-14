"""Render the identical controls at the 4:3 LTX target, without event keyframes."""
from prepare_native_pickup import OUT,HIST,KEYS,read,save,sha,sha256,np,cv2,Image,sys,first
import subprocess

W,H=768,576


def rgb_layout(path,x):
    assert x.shape==(65,H,W,3) and x.dtype==np.uint8 and not path.exists()
    run=['ffmpeg','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
         '-video_size',f'{W}x{H}','-framerate','24','-i','pipe:0','-an','-threads','4',
         '-c:v','libx264rgb','-crf','0','-preset','fast','-movflags','+faststart',str(path)]
    subprocess.run(run,input=x.tobytes(),check=True)
    back=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(path),
           '-map','0:v:0','-threads','1','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    assert len(back)==x.nbytes,(path,len(back),x.nbytes)
    assert sha256(back).digest()==sha256(x.tobytes()).digest(),(path,sha256(back).hexdigest(),sha256(x.tobytes()).hexdigest())
    return dict(file=path.name,sha256=sha(path),rgb_sha256=sha256(back).hexdigest())


def scale(x):
    return cv2.resize(x,(W,H),interpolation=cv2.INTER_LANCZOS4)


def convert(folder,arms):
    dest=OUT/folder
    dest.mkdir()
    frozen=HIST/'frozen/protocol.json'
    meta=dict(arms=arms,seed=11,width=W,height=H,fps=24,frames=65,cases=[],
              size_input=[640,480],resize='OpenCV Lanczos4',source_manifest_sha256=sha(frozen))
    cases=read(OUT/arms[0]/'config.json')['cases']
    assert cases==([KEYS[1]] if arms==['roll24'] else list(KEYS))
    for key in cases:
        p=dest/key
        p.mkdir()
        photo=first(key)
        shot=scale(photo)
        Image.fromarray(shot).save(p/'first.png')
        case=next(c for c in read(frozen)['cases'] if c['id']==key)
        item=dict(key=key,prompt=case['prompt'],first_sha256=sha(p/'first.png'),controls={})
        for j,arm in enumerate(arms):
            d=OUT/arm/'conditions'/key
            cfg=read(d/'condition.json')
            assert sha(d/'frames.npz')==cfg['archive_sha256']
            rgb=np.bitwise_xor.accumulate(np.load(d/'frames.npz',allow_pickle=False)['xor'],axis=0)
            assert rgb.shape==(65,480,640,3) and np.array_equal(rgb[0],photo)
            assert sha256(rgb.tobytes()).hexdigest()==cfg['layout_sha256']
            assert cfg['source_sha256']==case['source_sha256']
            changed=np.stack([scale(im) for im in rgb])
            assert np.array_equal(shot,changed[0])
            if j==0:
                base=changed
            else:
                delta=float(np.abs(changed.astype('int16')-base).mean())
                assert delta>0 and np.array_equal(base[0],changed[0])
                item['rgb_delta_L1_vs_first_arm_'+arm]=delta
            entry=rgb_layout(p/(arm+'.mp4'),changed)
            entry.update(original_640_rgb_sha256=cfg['layout_sha256'])
            item['controls'][arm]=entry
            print(key,arm,'RGB roundtrip exact',entry['rgb_sha256'],flush=True)
        meta['cases'].append(item)
    save(dest/'protocol.json',meta)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>2
    convert(sys.argv[1],sys.argv[2:])
