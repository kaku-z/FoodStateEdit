"""Compare identical inputs with and without visible source retention. No modified sampling, hooks or composites."""
from pathlib import Path
from hashlib import sha256
import json,sys,time,subprocess,os
import numpy as np
import torch
from run_icip_paired_vace import build,sha,write


def main(stages):
    root=Path(__file__).resolve().parent
    device=os.environ['CUDA_VISIBLE_DEVICES']
    q=subprocess.check_output(['nvidia-smi','-i',device,'--query-gpu=name,memory.used,utilization.gpu',
                               '--format=csv,noheader,nounits'],text=True)
    model,mem,use=q.strip().split(', ')
    print('preflight',device,q.strip(),flush=True)
    assert __debug__ and model=='NVIDIA A100 80GB PCIe' and int(mem)<10 and int(use)==0
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==model
    torch.set_num_threads(4)
    p=root/'legacy/frozen/protocol.json'
    assert sha(p)==p.with_suffix('.sha256').read_text().strip()
    s=json.loads(p.read_text())
    assert (s['checkpoint'],s['seeds'],s['solver'],s['steps'],s['cfg'],s['shift'],s['context_scale'])==(
        'Wan2.1-VACE-1.3B',[11,23],'unipc',20,5,5,1)
    backend,h=build(root.parents[1])
    assert h=='d65ff2024131913602f999212263b2d212b710d59ded924ae854eca85afa0e01'
    assert torch.__version__=='2.4.0+cu121' and backend.vae_stride==(4,8,8) and backend.patch_size==(1,2,2)
    print('resident VACE ready',flush=True)
    n,fps=33,12
    for arm in stages:
        parent={'reveal384':'transfer','native640':'native640','reveal640':'native640'}[arm]
        mask_dir=root/('reveal384' if parent=='transfer' else 'reveal640')
        d=root/parent
        details=json.loads((mask_dir/'reveal.json').read_text())
        assert (details['control'],details['frames'],details['fps'],details['seeds'])==(parent,n,fps,[11,23])
        keys=details['keys']
        assert keys==['fork_1562172600','chopsticks_1561405332','spoon_1560444892']
        w,height=(384,288) if parent=='transfer' else (640,480)
        out=root/'a100'/arm/('with_'+arm)
        out.mkdir(parents=True)
        write(out/'settings.json',dict(arm=arm,control=parent,width=w,height=height,device=model,uuid=device,
              protocol_sha256=sha(p),torch_version=torch.__version__,vace_source_sha256=h,
              mask_spec_sha256=sha(mask_dir/'reveal.json'),script_sha256=sha(Path(__file__))))
        for k in keys:
            case=next(x for x in s['cases'] if x['id']==k)
            src=d/'conditions'/k
            r=json.loads((src/'condition.json').read_text())
            info=details['cases'][k]
            assert r['layout_sha256']==info['parent_sha256']
            if parent=='transfer':
                assert sha(d/'frozen/protocol.json')==sha(p)
                assert sha(src/'layout.npy')==r['layout_sha256'] and r['source_sha256']==case['first_sha256']
                clip=np.load(src/'layout.npy',allow_pickle=False)
            else:
                assert parent=='native640' and sha(d/'baseline.json')==sha(p)
                assert sha(src/'frames.npz')==r['archive_sha256'] and r['source_sha256']==case['source_sha256']
                clip=np.bitwise_xor.accumulate(np.load(src/'frames.npz',allow_pickle=False)['xor'],axis=0)
                assert sha256(clip.tobytes()).hexdigest()==r['layout_sha256']
                assert sha256(clip[0].tobytes()).hexdigest()==r['first_pixels_sha256']
            assert clip.dtype==np.uint8 and clip.shape==(n,height,w,3)
            frames=torch.from_numpy(clip).permute(3,0,1,2).contiguous().to('cuda',torch.float32)/127.5-1
            ref=frames[:,:1].contiguous()
            clean=torch.ones((1,n,height,w),device='cuda',dtype=torch.float32)
            clean[:,0]=0
            mask=clean.clone()
            assert frames.shape==(3,n,height,w) and ref.shape==(3,1,height,w)
            assert frames.device==mask.device==backend.device and frames.dtype==mask.dtype==torch.float32
            flags=mask_dir/(k+'.npz')
            assert sha(flags)==info['mask_sha256']
            known=np.load(flags,allow_pickle=False)['known']
            assert known.shape==clip.shape[:3] and known.dtype==np.bool_ and not known[:16].any() and known[16:].any()
            if arm!='native640':
                mask[0,torch.from_numpy(known).to('cuda')]=0.
            m0=backend.vace_encode_masks([clean],[[ref]])[0]
            m=backend.vace_encode_masks([mask],[[ref]])[0]
            assert m.shape==m0.shape==(64,10,height//8,w//8)
            assert torch.all(m0[:,0]==0) and torch.all(m0[:,1:]==1)
            changed=int(torch.count_nonzero(m0-m))
            channel_delta=float(((mask-clean)*frames).abs().mean())
            if arm=='native640':
                assert changed==0 and channel_delta==0
            else:
                assert changed==info['mask_delta_elements']>0 and channel_delta>0
            print('condition',arm,k,'changed_encoded_mask_elements',changed,'input_split_delta_l1',channel_delta,
                  'rgb_delta_vs_still',float((frames[:,1:]-ref).abs().mean()),flush=True)
            for seed in s['seeds']:
                dest=out/k/str(seed)
                dest.mkdir(parents=True)
                start=time.monotonic()
                print('start',arm,k,seed,flush=True)
                generated=backend.generate(case['prompt'],[frames],[mask],[[ref]],size=(w,height),frame_num=n,
                    context_scale=s['context_scale'],shift=s['shift'],sample_solver=s['solver'],
                    sampling_steps=s['steps'],guide_scale=s['cfg'],seed=seed,offload_model=False)
                assert generated.shape==(3,n,height,w) and torch.isfinite(generated).all()
                rgb=((generated.float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().contiguous().numpy()
                raw=dest/'raw.mp4'
                subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
                    '-video_size',f'{w}x{height}','-framerate',str(fps),'-i','pipe:0','-threads','2','-c:v','libx264','-crf','14',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(raw)],input=rgb.tobytes(),check=True)
                elapsed=time.monotonic()-start
                write(dest/'complete.json',dict(arm=arm,case=k,seed=seed,frames=n,fps=fps,
                    source_sha256=r['source_sha256'],layout_sha256=r['layout_sha256'],raw_sha256=sha(raw),
                    changed_mask_elements=changed,channel_delta_l1=channel_delta,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,elapsed=elapsed))
                print('complete',arm,k,seed,round(elapsed,2),flush=True)
        write(out/'finished.json',dict(stages=stages,cases=keys,arm=arm))
if __name__=='__main__':
    main(sys.argv[1:])
