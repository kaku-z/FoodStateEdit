"""Immutable 13 photo/target pairs for two external backends. All original sources are read-only."""
from pathlib import Path
from hashlib import sha256
import json,sys,subprocess,os,time
import numpy as np

root=Path(__file__).resolve().parent
assert __debug__
def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def write(p,data):
    with p.open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False)

lock=root/'p14v/lock.json'
protocol=root/'p14v/protocol.json'
assert sha(lock)=='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4'
assert sha(protocol)=='3fc97b8bbd8b6d330ec5cd4e911e13daede1dba517c01701a82de13c729d8e93'
manifest=json.loads(protocol.read_text())
assert manifest['lock']==sha(lock) and manifest['model']=='vace'
spec=json.loads(lock.read_text())
order=['lower_left','upper','lower_right','potato_spoon','broccoli_fork','pineapple_chopsticks',
       'potato_fork','pineapple_fork','roast_fork','chicken_fork','sausage_fork','broccoli_chopsticks','pineapple_spoon']
matched=[q for q in spec['table'] if q['model']=='vace' and q['seed']==11 and q['arm'] in ('image','full','locate','locate3d')]
assert len(matched)==26 and len(set(order))==13
def cases(keys):
    assert keys and len(set(keys))==len(keys)
    tasks=[]
    for k in keys:
        a,b=sorted([q for q in matched if q['key']==k],key=lambda x:bool(x['control']))
        assert a['prompt']==b['prompt'] and not a['control'] and b['control']
        def asset(q):
            return manifest['assets'][q['photo_path']+'|'+q['control']]
        assert asset(a)['rgb0']==asset(b)['rgb0'] and asset(a)['file']==asset(b)['file']
        tasks.extend([a,b])
    return tasks

def controls(tasks):
    for q in tasks:
        assert q['model']=='vace' and q['seed'] in (11,23)
        asset=manifest['assets'][q['photo_path']+'|'+q['control']]
        p=root/asset['file']
        assert p.resolve().is_relative_to(root) and sha(p)==asset['control_sha256']
        with np.load(p,allow_pickle=False) as z:
            u=z['xor']
            assert u.shape==(65,480,640,3) and u.dtype==np.uint8
            assert sha256(u[0].tobytes()).hexdigest()==asset['rgb0']
            if q['arm'] in ('neutral','locate','image'):
                assert q['control']==''
                clip=u[:1].copy()
            else:
                assert q['control'] and asset['changed']>0
                clip=np.bitwise_xor.accumulate(u,axis=0)
                pixel_delta=float(np.abs(clip[1:].astype(np.int16)-clip[0]).mean())
                assert abs(pixel_delta-asset['delta_l1'])<1.e-9 and pixel_delta>0
        print('input',q['arm'],q['key'],q['seed'],clip.shape,asset['rgb0'],flush=True)
        yield q,clip,asset


def check_space():
    assert root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==root/'runtime_cache/tmp'
    assert Path(os.environ['HF_HOME']).resolve()==root/'runtime_cache/hf'
    assert Path(os.environ['HOME']).resolve().is_relative_to(root)
    assert os.environ['HF_HUB_OFFLINE']=='1'
    
def pids(gpu):
    output=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return set(map(int,output.split()))

def cold(gpu,name):
    card=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=name,memory.used,utilization.gpu,temperature.gpu',
                                  '--format=csv,noheader,nounits'],text=True)
    model,mem,use,temp=card.strip().split(', ')
    print('preflight',gpu,card.strip(),flush=True)
    assert model==name and int(mem)<10 and int(use)==0 and int(temp)<55 and not pids(gpu),card

def safe(gpu):
    other=pids(gpu)-{os.getpid()}
    assert not other,('Another user has started work on this GPU',gpu,other)
    temp=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True))
    assert temp<84,(gpu,temp)
    return temp

def encode(rgb,raw,fps):
    n,h,w,c=rgb.shape
    assert c==3 and n>1 and rgb.dtype==np.uint8 and not raw.exists()
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
        '-video_size',f'{w}x{h}','-framerate',str(fps),'-i','pipe:0','-threads','2','-c:v','libx264','-crf','14',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(raw)],input=rgb.tobytes(),check=True)
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
       'stream=width,height,nb_frames,avg_frame_rate','-of','json',str(raw)]))['streams'][0]
    assert stream==dict(width=w,height=h,nb_frames=str(n),avg_frame_rate=str(fps)+'/1'),stream
