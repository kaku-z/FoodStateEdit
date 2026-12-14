"""Receiver-only and complete-input runs. Both keep the prior Wan VACE sampler."""
from pathlib import Path
from hashlib import sha256
import json,sys,subprocess,os,time
import numpy as np
from run_icip_paired_vace import write,build,sha

root=Path(__file__).resolve().parent
assert __debug__ and len(sys.argv)==3
arm=sys.argv[2]
expected={'ambient':2,'carry':10,'seat':2}[arm]
base={'ambient':'ray','carry':'old','seat':'old'}[arm]
inputs=root/('vace_'+arm+'_input')
protocol=inputs/'protocol.json'
prior=root/'vace_ray_input'


def controls():
    record=json.loads(protocol.read_text())
    assert sha(prior/'protocol.json')==record['parent']=='4f4baf0fa4ba6537d7d3834b164e78a1d74005b938afa7799fb6d5c31f6322b4'
    rows=record['pairs']
    assert len(rows)==len({q['key'] for q in rows})==expected
    if arm=='ambient':
        assert [q['key'] for q in rows]==['sausage_fork','chicken_fork']
    elif arm=='seat':
        assert [q['key'] for q in rows]==['potato_spoon','pineapple_spoon']
    else:
        assert [sum(q['key'].endswith(suffix) for q in rows) for suffix in ('_fork','_spoon','_chopsticks')]==[6,2,2]
    for row in rows:
        key=row['key']
        old,=[e for e in json.loads((prior/'protocol.json').read_text())['pairs'] if e['key']==key]
        assert old['source']==row['source'] and old['prompt']==row['prompt']
        if arm=='carry' and key.endswith('_spoon'):
            seat=root/'vace_seat_input'
            assert sha(seat/'protocol.json')==record['seat_protocol']
            reference,=[e for e in json.loads((seat/'protocol.json').read_text())['pairs'] if e['key']==key]
            assert row[base]==reference['seat']
            f0=seat/(key+'.npz')
        else:
            assert old[base]==row[base]
            f0=prior/base/(key+'.npz')
        f1=inputs/(key+'.npz')
        assert sha(f0)==row[base] and sha(f1)==row[arm]
        a,b=[np.load(f,allow_pickle=False) for f in (f0,f1)]
        x,y=[np.bitwise_xor.accumulate(q['xor'],axis=0) for q in (a,b)]
        assert x.shape==y.shape==(65,480,640,3) and x.dtype==y.dtype==np.uint8
        z=a['labels']
        assert z.shape==b['labels'].shape==x.shape[:-1]
        if arm=='seat':
            assert int((z[0]!=b['labels'][0]).sum())==row['initial_mask_difference']>0
        else:
            assert np.array_equal(z[0],b['labels'][0])
        assert sha256(x[0].tobytes()).hexdigest()==row['source'] and np.array_equal(x[0],y[0])
        d=np.abs(x.astype(np.int16)-y)
        change=d.any(-1)
        if arm=='ambient':
            assert np.array_equal(z,b['labels']) and not change[:31].any()
            assert not change[(z!=0)|(z[0]!=1)].any()
        else:
            assert not np.array_equal(z,b['labels']) and int(change[29:].sum())>0
        assert int(change.sum())==row['changed_pixels']>0
        assert d.mean()>0. and abs(row['delta_l1']-d.mean())<1.e-9
        print('input',key,'changed pixels',change.sum(),'delta_l1',d.mean(),'on changed RGB',d[change].mean(),flush=True)
        yield row,y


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
    out=root/('vace_'+arm)
    out.mkdir()
    cfg=dict(size=(640,480),frame_num=65,context_scale=1,shift=5,sample_solver='unipc',
             sampling_steps=20,guide_scale=5.,seed=11,offload_model=False)
    write(out/'settings.json',dict(backend=h,settings=cfg,script=sha(Path(__file__)),protocol=sha(protocol),gpu=gpu))
    parent=json.loads((root/'vace_ray/settings.json').read_text())
    assert json.loads(json.dumps(cfg))==parent['settings'] and h==parent['backend']
    rows=[]

    for row,clip in controls():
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
    assert len(rows)==expected
    write(out/'finished.json',rows)


if __name__=='__main__':
    assert sys.argv[1] in ('preflight','run')
    assert root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==root/'runtime_cache/tmp'
    if sys.argv[1]=='preflight':
        assert sum(1 for _ in controls())==expected
        print('CPU input preflight OK')
    else:
        assert sys.argv[1]=='run'
        run()
