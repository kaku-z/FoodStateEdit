"""Development-only VACE comparators. Use original model components and decoded videos."""
from paper_dual_clock15b import dual_clock,nearest_mask,solver
import torch
from pathlib import Path
from hashlib import sha256
import json,sys,subprocess,os,time
import numpy as np
from run_icip_paired_vace import write,build,sha

root=Path(__file__).resolve().parent
assert __debug__ and len(sys.argv)==4
tag,label,digest=sys.argv[1:]
assert tag=='p15v2' and label in ('preflight',tag+'_out')
protocol=root/tag/'protocol.json'
assert sha(protocol)==digest
manifest=json.loads(protocol.read_bytes())
assert manifest['lock']==sha(root/'p14v/lock.json')=='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4'
assert manifest['model']=='vace' and manifest['tag']==tag and manifest['policy']==sha(root/'PICKUP_MOTION_COMPARATORS_20261214.md')
tasks=manifest['tasks']
expected=len(tasks)
assert len({(r['key'],r['arm']) for r in tasks})==expected==52

def controls():
    for q in tasks:
        assert q['model']=='vace' and q['seed']==11 and q['arm'] in ('sprite','box','ttm_sprite','ttm_plan')
        asset=manifest['assets'][q['photo_path']+'|'+q['arm']]
        p=root/asset['file']
        assert p.resolve().is_relative_to(root/tag) and sha(p)==asset['control_sha256']
        with np.load(p,allow_pickle=False) as z:
            clip=np.bitwise_xor.accumulate(z['xor'],axis=0)
            binary=torch.from_numpy(z['mask'])
        assert clip.shape==(65,480,640,3) and clip.dtype==np.uint8 and sha256(clip[0]).hexdigest()==asset['rgb0']
        assert abs(np.abs(clip[1:].astype(np.int16)-clip[0]).mean()-asset['delta_l1'])<1.e-9 and asset['delta_l1']>0
        if q['arm'].startswith('ttm_'):
            print('motion mask',q['key'],q['arm'],int(nearest_mask(binary).sum()),flush=True)
        yield q,clip,asset,binary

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

    for row,clip,asset,binary in controls():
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
        if arm in ('ttm_sprite','ttm_plan'):
            generated,ttm=dual_clock(backend,row['prompt'],frames,mask,ref,binary)
            write(dest/'telemetry.json',ttm)
        else:
            assert arm in ('sprite','box')
            generated=backend.generate(row['prompt'],[frames],[mask],[[ref]],**cfg)
        assert generated.shape==(3,65,480,640) and torch.isfinite(generated).all()
        rgb=((generated.float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().contiguous().numpy()
        raw=dest/'raw.mp4'
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-video_size','640x480','-framerate','24','-i','pipe:0','-threads','2','-c:v','libx264','-crf','14',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(raw)],input=rgb.tobytes(),check=True)
        elapsed=time.monotonic()-start
        record=dict(arm=arm,case=key,seed=seed,frames=65,fps=24,prompt=row['prompt'],
                source_sha256=asset['rgb0'],control_sha256=asset['control_sha256'],raw_sha256=sha(raw),elapsed=elapsed)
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
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
        sys.path.insert(0,str(root.parents[1]/'Wan2.1'))
        clock=solver(torch.device('cpu'))
        print('schedule',clock.sigmas[:4].tolist(),clock.timesteps[:4].tolist(),flush=True)
        assert sum(1 for _ in controls())==expected
        print('CPU input preflight OK')
    else:
        assert label==tag+'_out'
        run()
