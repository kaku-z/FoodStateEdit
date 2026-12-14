"""Collect the ten matched poses from the same development sources. No video is edited."""
from build_transfer_gallery import (BASE,OUT,sha,NAMES,TYPE,np,cv2,subprocess,sys,read,save,copy,inspect_movie)
from ray_sheets import label,crop,viewport,Image,ImageDraw
from intervention_cases import open_media
from prepare_pickup_ltx import scale
from hashlib import sha256
from pathlib import Path

HUB=BASE/'carry_gallery'
SELECT='pineapple_spoon broccoli_chopsticks sausage_fork potato_fork pineapple_fork chicken_fork broccoli_fork potato_spoon pineapple_chopsticks roast_fork'.split()
SAMPLES=[0,21,28,33,39,46,54,64]
LABELS={'control':'三维控制','ltx':'LTX-2.5','vace':'Wan2.1 VACE'}


def controls(k):
    spoon=k.endswith('_spoon')
    tag='ltx_force' if spoon else 'ltx_transfer'
    inp=OUT/(tag+'_input')
    entry,=[r for r in read(inp/'protocol.json')['cases'] if r['key']==k]
    first=BASE/entry['from_dir'] if spoon else BASE/'grid1'/k
    last=BASE/'coupled1'/k
    r0,r1=[read(p/'complete.json') for p in (first,last)]
    assert r0['request']==r1['request'] and r0['tool']==r1['tool']==k.split('_')[1]
    assert 0<=r1['relative_volume_error']<1.e-8 and r1['binding']['bind_frame']==28
    frames=[]
    labels=[]
    hashes=[]
    for p in [first,last]:
        path=p/'control.npz'
        hashes.append(sha(path))
        assert hashes[-1]==read(p/'complete.json')['control_sha256']
        arr=np.load(path,allow_pickle=False)
        rgb=np.bitwise_xor.accumulate(arr['xor'],axis=0)
        assert rgb.shape==(65,480,640,3) and rgb.dtype==np.uint8
        frames.append(rgb)
        labels.append(arr['labels'])
    assert np.array_equal(frames[0][0],frames[1][0]) and np.array_equal(labels[0][0],labels[1][0])
    assert np.all((labels[1]==1).any((1,2))) and not labels[1][-1,labels[0][0]==1].any()
    assert np.array_equal(scale(frames[0][0]),np.array(Image.open(inp/k/'first.png')))
    assert all((a[0]==1).any() for a in labels)
    mass=[int((a[0]==1).sum()) for a in labels]
    diff=abs(frames[1].astype(np.int16)-frames[0])
    assert mass[0]==mass[1]>0 and diff.mean()>0
    boxes=[viewport(labels,i).tolist() for i in range(65)]
    kernel=Path(r1['parent']['carry'])
    assert r1['pose_sha256']==sha(kernel/'motion.npz')
    force=None if k.endswith('_fork') else read(kernel/'after_force.json')['peak_required_normal_mg']
    return frames,dict(key=k,box=boxes,prompt=entry['prompt'],ltx_source=tag,mass=mass[0],force=force,
            initial=sha(inp/k/'first.png'),hashes=hashes,delta_l1=float(diff.mean()),request=r1['request'],
            changed=int(diff.any(-1).sum()),identity=sha256(frames[0][0].tobytes()).hexdigest(),
            rotation=r1['rotation_eta'],rate=r1['time_eta'],volume_error=r1['relative_volume_error'],
            max_rates=r1['maxima'],exposed=r1['exposed'])


def play_controls():
    HUB.mkdir()
    folder=HUB/'control'
    folder.mkdir()
    data=[]
    assert len(set(SELECT))==len(SELECT)==10
    for k in SELECT:
        panels,r=controls(k)
        m=folder/k
        m.mkdir()
        Image.fromarray(panels[0][0]).save(m/'photo.png')
        crop(panels[0][0],np.array(r['box'][0]),272).save(m/'target.png')
        hashes=[]
        for z,clip in enumerate(panels):
            movie=m/(str(z)+'.mp4')
            subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
                  '-video_size','640x480','-framerate','24','-i','pipe:0','-an','-threads','2','-c:v','libx264',
                  '-crf','13','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],input=clip.tobytes(),check=True)
            inspect_movie(movie,640,480)
            hashes.append(sha(movie))
        assert hashes[0]!=hashes[1]
        r['display_sha']=hashes
        data.append(r)
        print('controller',k,r['delta_l1'],'force',r['force'],flush=True)
    save(folder/'data.json',data)


def raw(mode,r):
    k=r['key']
    assert mode in ('ltx','vace')
    if mode=='ltx':
        paths=[(r['ltx_source'],'planned'),('ltx_carry','planned')]
        w,h=768,576
    else:
        prev=('vace_seat','seat') if k.endswith('_spoon') else ('vace_ray','old')
        paths=[prev,('vace_carry','carry')]
        w,h=640,480
    dest=HUB/mode/k
    dest.mkdir()
    footage=[]
    cfg=[]
    for i,(name,arm) in enumerate(paths):
        p=OUT/name/arm/k/'11'
        rec=read(p/'complete.json')
        assert rec in read(OUT/name/'finished.json') and rec['raw_sha256']==sha(p/'raw.mp4')
        assert rec['case']==k and rec['prompt']==r['prompt'] and rec['seed']==11
        assert rec['fps']==24 and rec['frames']==65 and rec['arm']==arm
        s=read(OUT/name/'settings.json')
        if mode=='ltx':
            assert rec['first_sha256']==r['initial'] and rec['layout_sha256']==[sha(OUT/(name+'_input')/k/'planned.mp4')]
            assert not s['project_hooks']
            cfg.append({f:s[f] for f in ['sdk_sha256','sigmas','layout_stages','guide_strength','guide_frames','reference_scale',
                'reference_temporal_scale','frame_rate','num_frames','width','height','seed','extra_event_references','quantization']})
        else:
            assert rec['control_sha256']==r['hashes'][i] and rec['source_sha256']==r['identity']
            cfg.append({f:s[f] for f in ['backend','settings']})
        dst=dest/(str(i)+'.mp4')
        copy(p/'raw.mp4',dst)
        inspect_movie(dst,w,h)
        assert sha(dst)==rec['raw_sha256']
        footage.append(rec)
    assert cfg[0]==cfg[1] and footage[0]['raw_sha256']!=footage[1]['raw_sha256']
    return dict(key=k,files=footage,settings=cfg[0])


def collect(mode):
    group=HUB/mode
    group.mkdir()
    data=[]
    for r in read(HUB/'control/data.json'):
        record=raw(mode,r)
        print(mode,r['key'],[f['raw_sha256'][:10] for f in record['files']],flush=True)
        data.append(record)
    save(group/'data.json',data)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    if sys.argv[1]=='control':
        play_controls()
    else:
        collect(sys.argv[1])
