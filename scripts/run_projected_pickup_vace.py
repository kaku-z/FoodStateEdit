"""Run matched arms in one model process. No hooks or decoded pixel corrections."""
from pathlib import Path
import json,sys,time,subprocess,os
import numpy as np
import torch
from PIL import Image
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
    assert (s['checkpoint'],s['seeds'],s['width'],s['height'],s['frames'],s['fps'])==('Wan2.1-VACE-1.3B',[11,23],384,288,33,12)
    assert (s['solver'],s['steps'],s['cfg'],s['shift'],s['context_scale'])==('unipc',20,5,5,1)
    backend,h=build(root.parents[1])
    assert h=='d65ff2024131913602f999212263b2d212b710d59ded924ae854eca85afa0e01'
    assert torch.__version__=='2.4.0+cu121' and backend.vae_stride==(4,8,8) and backend.patch_size==(1,2,2)
    print('resident VACE ready',flush=True)
    for arm in stages:
        d=root/arm
        assert sha(d/'frozen/protocol.json')==sha(p)
        out=root/'a100'/arm/('with_'+arm)
        out.mkdir(parents=True)
        keys=['fork_1562172600','chopsticks_1561405332']
        if arm!='entity':
            keys.append('spoon_1560444892')
        write(out/'settings.json',dict(arm=arm,model=s['checkpoint'],device=model,uuid=device,
            protocol_sha256=sha(p),torch_version=torch.__version__,vace_source_sha256=h,script_sha256=sha(Path(__file__))))
        for k in keys:
            case=next(x for x in s['cases'] if x['id']==k)
            src=d/'frozen'/k/'first.png'
            layout=d/'conditions'/k/'layout.npy'
            r=json.loads((layout.parent/'condition.json').read_text())
            assert sha(src)==r['source_sha256']==case['first_sha256'] and sha(layout)==r['layout_sha256']
            clip=np.load(layout,allow_pickle=False)
            assert clip.dtype==np.uint8 and clip.shape==(33,288,384,3) and np.array_equal(clip[0],np.asarray(Image.open(src).convert('RGB')))
            frames=torch.from_numpy(clip).permute(3,0,1,2).contiguous().to('cuda',torch.float32)/127.5-1
            ref=frames[:,:1].contiguous()
            mask=torch.ones((1,33,288,384),device='cuda')
            mask[:,0]=0
            assert frames.device==mask.device==backend.device and frames.dtype==mask.dtype==torch.float32
            assert frames.shape==(3,33,288,384) and ref.shape==(3,1,288,384)
            m=backend.vace_encode_masks([mask],[[ref]])[0]
            assert m.shape==(64,10,36,48) and torch.all(m[:,0]==0) and torch.all(m[:,1:]==1)
            delta=float((frames[:,1:]-ref).abs().mean())
            assert np.isfinite(delta) and delta>0
            print('condition',arm,k,'delta_l1_vs_static',delta,'mask_slots',m.shape,flush=True)
            for seed in s['seeds']:
                dest=out/k/str(seed)
                dest.mkdir(parents=True)
                start=time.monotonic()
                print('start',arm,k,seed,flush=True)
                generated=backend.generate(case['prompt'],[frames],[mask],[[ref]],size=(384,288),frame_num=33,
                    context_scale=s['context_scale'],shift=s['shift'],sample_solver=s['solver'],
                    sampling_steps=s['steps'],guide_scale=s['cfg'],seed=seed,offload_model=False)
                assert generated.shape==(3,33,288,384) and torch.isfinite(generated).all()
                rgb=((generated.float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().contiguous().numpy()
                raw=dest/'raw.mp4'
                subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
                    '-video_size','384x288','-framerate','12','-i','pipe:0','-threads','2','-c:v','libx264','-crf','14',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(raw)],input=rgb.tobytes(),check=True)
                elapsed=time.monotonic()-start
                write(dest/'complete.json',dict(arm=arm,case=k,seed=seed,frames=33,source_sha256=sha(src),
                    layout_sha256=sha(layout),raw_sha256=sha(raw),elapsed=elapsed))
                print('complete',arm,k,seed,round(elapsed,2),flush=True)
        write(out/'finished.json',dict(stages=stages,cases=keys,arm=arm))
if __name__=='__main__':
    main(sys.argv[1:])
