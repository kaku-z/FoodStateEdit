"""Additional VACE gray and outline conditions on the locked exposures. No hooks, upscaler or decoded-frame changes."""
from pathlib import Path
from hashlib import sha256
import json,sys,subprocess,os,time
import numpy as np
from run_icip_paired_vace import write,build,sha

root=Path(__file__).resolve().parent
assert __debug__ and len(sys.argv)==4
tag,label,digest=sys.argv[1:]
assert tag=='p14x' and label in ('preflight',tag+'_out')
protocol=root/tag/'protocol.json'
lock=protocol.parent/'lock.json'
assert sha(lock)=='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4' and sha(protocol)==digest
spec=json.loads(lock.read_text())
manifest=json.loads(protocol.read_text())
assert manifest['lock']==sha(lock) and manifest['model']=='vace' and manifest['tag']==tag
tasks=manifest['tasks']
assert manifest['extension']=='68b4b476d8a7ba3cb436eea90afc70238ee9eae1f82b85af3d6b89b29ebd819d'
assert sha(root/'PICKUP_VACE_INPUTS_20261214.md')==manifest['extension']
assert sha(root/'paper_formats_prepare14.py')==manifest['script']
assert sha(root/tag/'inputs_f51.png')==manifest['panel']
assert sha(root/'p14v/protocol.json')=='3fc97b8bbd8b6d330ec5cd4e911e13daede1dba517c01701a82de13c729d8e93'
base=json.loads((root/'p14v/protocol.json').read_text())
full=[q for q in spec['table'] if q['model']=='vace' and q['part']=='paired' and q['arm']=='full']
assert tasks==[dict(t,arm=a,group='formats',control=a,prior='') for t in full for a in ['outline','gray']]
expected=len(tasks)
assert expected==len(set((q['arm'],q['key'],q['seed']) for q in tasks))==40

def controls():
    for q in tasks:
        assert q['model']=='vace' and q['seed'] in (11,23) and q['arm']==q['control']
        asset=manifest['assets'][q['photo_path']+'|'+q['control']]
        parent=base['assets'][q['photo_path']+'|full']
        assert parent['rgb0']==asset['rgb0'] and asset['parent']==parent['control_sha256']==sha(root/parent['file'])
        assert asset['trace']==sha(root/tag/(q['key']+'.json'))
        p=root/asset['file']
        assert p.resolve().is_relative_to(root/'p14x_inputs') and sha(p)==asset['control_sha256']
        with np.load(p,allow_pickle=False) as z:
            u=z['xor']
            assert u.shape==(65,480,640,3) and u.dtype==np.uint8
            assert sha256(u[0].tobytes()).hexdigest()==asset['rgb0']
            assert asset['changed']>0
            clip=np.bitwise_xor.accumulate(u,axis=0)
            assert np.all(clip[1:,:,:,0]==clip[1:,:,:,1]) and np.all(clip[1:,:,:,1]==clip[1:,:,:,2])
            pixel_delta=float(np.abs(clip[1:].astype(np.int16)-clip[0]).mean())
            assert abs(pixel_delta-asset['delta_l1'])<1.e-9 and pixel_delta>0
        print('input',q['arm'],q['key'],q['seed'],clip.shape,asset['rgb0'],flush=True)
        yield q,clip,asset

def run():
    import torch
    from paired_v15 import cool
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    card=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=name,memory.used,utilization.gpu',
                               '--format=csv,noheader,nounits'],text=True)
    model,mem,use=card.strip().split(', ')
    print('preflight',gpu,card.strip(),flush=True)
    assert model=='NVIDIA A100 80GB PCIe' and int(mem)<10 and int(use)==0
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==model
    torch.set_num_threads(4)
    backend,h=build(root.parents[1])
    assert h=='d65ff2024131913602f999212263b2d212b710d59ded924ae854eca85afa0e01'
    assert torch.__version__=='2.4.0+cu121' and backend.vae_stride==(4,8,8) and backend.patch_size==(1,2,2)
    out=root/label
    out.mkdir()
    cfg=dict(size=(640,480),frame_num=65,context_scale=1,shift=5,sample_solver='unipc',
             sampling_steps=20,guide_scale=5.,seed=11,offload_model=False)
    write(out/'settings.json',dict(backend=h,reference_11=cfg,seeds=sorted(set(q['seed'] for q in tasks)),script=sha(Path(__file__)),protocol=sha(protocol),gpu=gpu))
    parent=json.loads((root/'vace_ray/settings.json').read_text())
    assert json.loads(json.dumps(cfg))==parent['settings'] and h==parent['backend']
    rows=[]

    for row,clip,asset in controls():
        cool(gpu)
        key=row['key']
        arm,seed=row['arm'],row['seed']
        cfg['seed']=seed
        dest=out/arm/key/str(seed)
        dest.mkdir(parents=True)
        start=time.monotonic()
        print('start',key,arm,seed,flush=True)
        frames=torch.from_numpy(clip).permute(3,0,1,2).contiguous().to('cuda',torch.float32)/127.5-1
        ref=frames[:,:1].contiguous()
        if row['control']=='':
            assert frames.shape==(3,1,480,640)
            frames=torch.cat((ref,ref.new_zeros(3,64,480,640)),dim=1)
            assert torch.count_nonzero(frames[:,1:])==0
        else:
            assert frames.shape==(3,65,480,640) and torch.count_nonzero(frames[:,1:])>0
        assert torch.equal(frames[:,:1],ref) and torch.isfinite(frames).all()
        mask=torch.ones((1,65,480,640),device='cuda',dtype=torch.float32)
        mask[:,0]=0
        assert frames.shape==(3,65,480,640) and ref.shape==(3,1,480,640)
        assert frames.device==mask.device==backend.device and frames.dtype==mask.dtype==torch.float32
        m=backend.vace_encode_masks([mask],[[ref]])[0]
        assert m.shape==(64,18,60,80) and torch.all(m[:,0]==0) and torch.all(m[:,1:]==1)
        delta=float((frames[:,1:]-ref).abs().mean())
        assert np.isfinite(delta) and delta>0.
        print('mask',m.shape,'delta_l1 from frame0',delta,flush=True)
        generated=backend.generate(row['prompt'],[frames],[mask],[[ref]],**cfg)
        assert generated.shape==(3,65,480,640) and torch.isfinite(generated).all()
        rgb=((generated.float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().contiguous().numpy()
        raw=dest/'raw.mp4'
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-video_size','640x480','-framerate','24','-i','pipe:0','-threads','2','-c:v','libx264','-crf','14',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(raw)],input=rgb.tobytes(),check=True)
        elapsed=time.monotonic()-start
        record=dict(arm=arm,case=key,seed=seed,frames=65,fps=24,prompt=row['prompt'],
                source_sha256=asset['rgb0'],control_sha256=asset['control_sha256'] if row['control'] else None,raw_sha256=sha(raw),elapsed=elapsed)
        write(dest/'complete.json',record)
        rows.append(record)
        print('complete',key,arm,seed,round(elapsed,2),flush=True)
    assert len(rows)==expected
    write(out/'finished.json',rows)


if __name__=='__main__':
    assert Path(os.environ['TMPDIR']).resolve().is_relative_to(root)
    assert root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==root/'runtime_cache/tmp'
    if label=='preflight':
        assert sum(1 for _ in controls())==expected
        print('CPU input preflight OK')
    else:
        assert label==tag+'_out'
        run()
