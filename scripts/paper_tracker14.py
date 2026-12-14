"""Post-hoc measurement from decoded frames only. Never used as a generator input."""
import json,sys,subprocess,os,time
from pathlib import Path
from hashlib import sha256
import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
TRACK=ROOT.parent/'event_primitives_v2_20261206'
sys.path.insert(0,str(TRACK/'co-tracker'))
from cotracker.predictor import CoTrackerPredictor
import cotracker.predictor
LOCK='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4'

def sha(p):
    assert p.is_file(),p
    return sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def save(p,r):
    with p.open('x') as f:
        json.dump(r,f,indent=2,allow_nan=False)

def inputs(groups):
    p=ROOT/'p14s/lock.json'
    assert sha(p)==LOCK
    spec=read(p)
    assert len(groups)==len(set(groups))>0
    jobs=[]
    for tag in groups:
        if tag=='archive':
            scope=[q for q in spec['table'] if q['prior']]
            for q,old in zip(scope,spec['archive'],strict=True):
                src=ROOT/q['prior']/q['key']/str(q['seed'])/'raw.mp4'
                assert str(src).endswith(old['file'].split('pickup_contact_20261213/')[1])
                assert sha(src)==old['sha']
                jobs.append((q,src,old['sha']))
        else:
            assert tag.isalnum() and tag.startswith('p14')
            entries=read(ROOT/tag/'protocol.json')
            assert sha(ROOT/tag/'lock.json')==LOCK==entries['lock']
            scope=[q for q in spec['table'] if q['group'] in entries['groups'] and not q['prior']]
            target=ROOT/(tag+'_out')
            assert scope==entries['tasks'] and scope and '\nexit=0 ' in (ROOT/(tag+'.log')).read_text()
            for q,r in zip(scope,read(target/'finished.json'),strict=True):
                assert (q['arm'],q['key'],q['seed'],q['prompt'])==(r['arm'],r['case'],r['seed'],r['prompt'])
                src=target/q['arm']/q['key']/str(q['seed'])/'raw.mp4'
                assert sha(src)==r['raw_sha256']
                jobs.append((q,src,r['raw_sha256']))
    ids=[(q['model'],q['part'],q['arm'],q['key'],q['seed']) for q,_,_ in jobs]
    assert len(set(ids))==len(ids)>0
    return jobs,spec['measure']['sites']

def positions(centers):
    d=np.array([-5,0,5],np.float32)
    slots=np.stack(np.meshgrid(d,d),-1).reshape(9,2)
    marks=np.array(centers,np.float32)[:,None,:]+slots[None]
    anchors=np.stack(np.meshgrid(np.arange(40,640,80),np.arange(40,480,80)),-1).reshape(48,2).astype(np.float32)
    points=np.vstack((marks.reshape(27,2),anchors))
    assert points.shape==(75,2) and (points>=0).all() and (points<[640,480]).all()
    return points

def frames(path,model):
    v=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    assert v.isOpened() and v.get(cv2.CAP_PROP_FPS)==24 and v.get(cv2.CAP_PROP_FRAME_COUNT)==65
    size={'ltx':(576,768,3),'vace':(480,640,3)}[model]
    a=np.empty((65,480,640,3),dtype=np.uint8)
    for t in range(65):
        ok,img=v.read()
        assert ok and img.shape==size
        a[t]=cv2.resize(img,(640,480),interpolation=cv2.INTER_AREA)[...,::-1]
    assert not v.read()[0]
    v.release()
    return a

def card(gpu):
    x=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=name,memory.used,utilization.gpu,temperature.gpu',
                               '--format=csv,noheader,nounits'],text=True)
    name,busy,usage,temp=x.strip().split(', ')
    assert name=='NVIDIA A100 80GB PCIe'
    return int(busy),int(usage),int(temp)

@torch.inference_mode()
def main(dest,groups):
    assert __debug__ and ROOT==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==ROOT/'runtime_cache/tmp'
    assert torch.__version__=='2.4.0+cu121' and cv2.__version__=='4.12.0'
    assert sha(Path(cotracker.predictor.__file__))=='783536d6c77790fa6c8e005f2df1d6bd4f0d8955c2c67d464bfb4e64d366375f'
    w=TRACK/'scaled_offline.pth'
    assert sha(w)=='2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834'
    assert dest.isalnum() and dest.startswith('ct14')
    jobs,sites=inputs(groups)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    print('inputs',groups,len(jobs),flush=True)
    model=CoTrackerPredictor(checkpoint=None,window_len=60,v2=False)
    model.model.load_state_dict(torch.load(w,weights_only=True,map_location='cpu'),strict=True)
    if dest=='ct14preflight':
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
        img=frames(jobs[0][1],jobs[0][0]['model'])
        print('CPU validated',img.shape,positions(sites['broccoli']).shape,model.interp_shape,flush=True)
        return
    out=ROOT/dest
    out.mkdir()
    name=os.environ['CUDA_VISIBLE_DEVICES']
    assert name.startswith('GPU-') and ',' not in name
    busy,use,temp=card(name)
    print('GPU',name,busy,use,temp,flush=True)
    assert busy<10 and use==0 and temp<55 and torch.cuda.device_count()==1
    torch.manual_seed(11)
    model=model.eval().cuda()
    save(out/'settings.json',dict(groups=groups,lock=LOCK,torch=torch.__version__,opencv=cv2.__version__,
         predictor=sha(Path(cotracker.predictor.__file__)),weights=sha(w),script=sha(Path(__file__)),gpu=name,resize=model.interp_shape))
    rows=[]
    for i,(q,p,digest) in enumerate(jobs):
        start=time.monotonic()
        image=frames(p,q['model'])
        video=torch.from_numpy(image).permute(0,3,1,2)[None].float().cuda()
        key='broccoli' if q['part']=='choice' else q['key'].split('_')[0]
        xy=positions(sites[key])
        queries=torch.from_numpy(np.column_stack((np.zeros(75,np.float32),xy)))[None].cuda()
        assert video.device==queries.device==next(model.parameters()).device and video.dtype==queries.dtype==torch.float32
        assert video.shape==(1,65,3,480,640) and queries.shape==(1,75,3)
        temp=card(name)[2]
        while temp>73:
            assert temp<=85 and time.monotonic()-start<300
            time.sleep(3)
            temp=card(name)[2]
        pos,seen=model(video,queries=queries)
        assert pos.device==seen.device==video.device and pos.dtype==torch.float32 and seen.dtype==torch.bool
        assert pos.shape==(1,65,75,2) and seen.shape==(1,65,75) and torch.isfinite(pos).all()
        assert seen[0,0].all() and torch.max(abs(pos[0,0]-queries[0,:,1:]))<.001
        t=pos[0].cpu().numpy();s=seen[0].cpu().numpy()
        result=out/(str(i)+'.npz')
        with result.open('xb') as f: np.savez_compressed(f,xy=xy,tracks=t,visible=s)
        row=dict(task=q,raw=p.relative_to(ROOT).as_posix(),raw_sha256=digest,file=result.name,sha=sha(result),
             slots=s.size,seen=int(s.sum()),visible_items=int(s[55:,:27].sum()),elapsed=time.monotonic()-start)
        rows.append(row)
        print('complete',i,q['arm'],q['key'],q['seed'],'late_visible',row['visible_items'],'/270',round(row['elapsed'],2),flush=True)
    assert len(rows)==len(jobs)
    save(out/'finished.json',rows)

if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
