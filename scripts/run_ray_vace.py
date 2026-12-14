"""Same orientation pair as in LTX. No sampling modification or score hook."""
from pathlib import Path
from hashlib import sha256
import json,sys,subprocess,os,time
import numpy as np
from run_icip_paired_vace import write,build,sha

root=Path(__file__).resolve().parent
inputs=root/'vace_ray_input'
protocol=inputs/'protocol.json'


def controls():
    assert sha(protocol)=='4f4baf0fa4ba6537d7d3834b164e78a1d74005b938afa7799fb6d5c31f6322b4'
    meta=json.loads(protocol.read_text())
    assert len(meta['pairs'])==11 and not meta['project_hooks']
    for row in meta['pairs']:
        pair=[]
        for arm in ['old','ray']:
            p=inputs/arm/(row['key']+'.npz')
            assert sha(p)==row[arm],p
            x=np.bitwise_xor.accumulate(np.load(p,allow_pickle=False)['xor'],axis=0)
            assert x.shape==(65,480,640,3) and x.dtype==np.uint8
            assert sha256(x[0].tobytes()).hexdigest()==row['source']
            pair.append(x)
        a,b=pair
        assert np.array_equal(a[:31],b[:31])
        diff=np.abs(a.astype(np.int16)-b)
        changed=int((diff>0).any(-1).sum())
        assert changed==row['changed_pixels']>0 and abs(row['delta_l1']-diff.mean())<1.e-8
        print('input',row['key'],'changed pixels',changed,'delta_l1',diff.mean(),flush=True)
        yield row,pair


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
    out=root/'vace_ray'
    out.mkdir()
    cfg=dict(size=(640,480),frame_num=65,context_scale=1,shift=5,sample_solver='unipc',
             sampling_steps=20,guide_scale=5.,seed=11,offload_model=False)
    write(out/'settings.json',dict(backend=h,settings=cfg,script=sha(Path(__file__)),protocol=sha(protocol),gpu=gpu))
    rows=[]
    for row,pair in controls():
        for arm,clip in zip(('old','ray'),pair):
            cool(gpu)
            key=row['key']
            dest=out/arm/key/'11'
            dest.mkdir(parents=True)
            start=time.monotonic()
            print('start',key,arm,flush=True)
            frames=torch.from_numpy(clip).permute(3,0,1,2).contiguous().to('cuda',torch.float32)/127.5-1
            ref=frames[:,:1].contiguous()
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
            record=dict(arm=arm,case=key,seed=11,frames=65,fps=24,prompt=row['prompt'],
                    source_sha256=row['source'],control_sha256=row[arm],raw_sha256=sha(raw),elapsed=elapsed)
            write(dest/'complete.json',record)
            rows.append(record)
            print('complete',key,arm,round(elapsed,2),flush=True)
    assert len(rows)==22
    write(out/'finished.json',rows)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    assert root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==root/'runtime_cache/tmp'
    if sys.argv[1]=='preflight':
        assert sum(1 for _ in controls())==11
        print('CPU input preflight OK')
    else:
        assert sys.argv[1]=='run'
        run()
