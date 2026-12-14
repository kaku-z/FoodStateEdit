"""Matched VACE experiments with optional intermediate UniPC corrections."""
from pathlib import Path
from hashlib import sha256
import json,sys,time,subprocess,os
import numpy as np
import torch
from run_icip_paired_vace import build,sha,write


DESIGN={'old640':('old640',5.),'scale640':('scale640',5.),
        'native640':('native640',5.),'smooth24':('smooth24',5.),
        'unit640':('native640',1.),'unit24':('smooth24',1.),
        'return640':('return640',5.),'return24':('return24',5.),
        'paced640':('paced640',5.),'optical640':('optical640',5.),
        'optical24':('optical24',5.),'cone640':('native640',5.),
        'optical_cone640':('optical640',5.),'optical_cone24':('optical24',5.),
        'framed640':('framed640',5.),'framed24':('framed24',5.),
        'seated24':('seated24',5.),'seated_cone24':('seated24',5.),'seated_surface24':('seated24',5.),
        'glide24':('glide24',5.),'glide_cone24':('glide24',5.),'glide_surface24':('glide24',5.),
        'yield24':('yield24',5.),'yield_cone24':('yield24',5.),'yield_surface24':('yield24',5.),
        'balance24':('balance24',5.),'balance_cone24':('balance24',5.),'balance_surface24':('balance24',5.),
        'clear24':('clear24',5.),'clear_cone24':('clear24',5.),'clear_surface24':('clear24',5.),
        'legible24':('legible24',5.),'legible_cone24':('legible24',5.),'legible_surface24':('legible24',5.),
        'arc24':('arc24',5.),'arc_cone24':('arc24',5.),'arc_surface24':('arc24',5.),
        'roll24':('roll24',5.),'roll_surface24':('roll24',5.),
        'panel24':('panel24',5.),'panel_surface24':('panel24',5.),
        'lift24':('lift24',5.),'lift_cone24':('lift24',5.),'lift_surface24':('lift24',5.),
        'radiant24':('radiant24',5.),'radiant_cone24':('radiant24',5.),'radiant_surface24':('radiant24',5.),
        'photo640':('photo640',5.),'photo24':('photo24',5.),
        'photo_cone24':('photo24',5.),'photo_surface24':('photo24',5.),
        'photo_cone640':('photo640',5.),'photo_surface640':('photo640',5.),
        'paced_cone640':('paced640',5.),'paced_surface640':('paced640',5.)}

SURFACE={'photo_surface24','photo_surface640','paced_surface640','seated_surface24','glide_surface24',
         'yield_surface24','radiant_surface24','clear_surface24','legible_surface24','arc_surface24','lift_surface24','panel_surface24','roll_surface24','balance_surface24'}
CONE={'cone640','optical_cone640','optical_cone24','photo_cone24','photo_cone640','paced_cone640',
      'seated_cone24','glide_cone24','yield_cone24','radiant_cone24','clear_cone24','legible_cone24','arc_cone24','lift_cone24','balance_cone24'}|SURFACE


def cool(device):
    start=time.monotonic()
    while True:
        temp=int(subprocess.check_output(['nvidia-smi','-i',device,'--query-gpu=temperature.gpu',
                                          '--format=csv,noheader,nounits'],text=True).strip())
        elapsed=time.monotonic()-start
        assert temp<=85 and elapsed<300,(temp,elapsed)
        if temp<=68:
            print('start_temperature',temp,'cooldown_s',round(elapsed,1),flush=True)
            return
        time.sleep(3)


def main(stages):
    root=Path(__file__).resolve().parent
    assert root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==root/'runtime_cache/tmp'
    assert (root/'a100').resolve(strict=True)==root/'a100'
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
    for arg in stages:
        arm,sep,idx=arg.partition(':')
        start_at=int(idx) if sep else 0
        assert 0<=start_at<6
        parent,weight=DESIGN[arm]
        d=root/parent
        cfg=json.loads((d/'config.json').read_text())
        assert sha(d/'baseline.json')==sha(p)==cfg['baseline_sha256']
        expected=['chopsticks_1561405332'] if parent=='roll24' else ['fork_1562172600','chopsticks_1561405332','spoon_1560444892']
        assert parent==cfg['arm'] and cfg['cases']==expected
        assert cfg['seeds']==[11,23] and (cfg['width'],cfg['height'])==(640,480)
        n,fps=cfg['frames'],cfg['fps']
        assert (n,fps) in ((33,12),(65,24))
        out=root/'a100'/arm/('with_'+arm)
        print('variant',arm,'RGB source',parent,'guide_scale',weight,flush=True)
        run=dict(arm=arm,parent=parent,guide_scale=weight,config=cfg,device=model,uuid=device,protocol_sha256=sha(p),
                 torch_version=torch.__version__,vace_source_sha256=h,script_sha256=sha(Path(__file__)))
        if arm in CONE:
            from foodstateedit.video.pickup_chroma import sample_constrained
            package=root/'foodstateedit/video'
            link_tables={'photo640':'surface_links','photo24':'surface_links','paced640':'surface_links',
                         'native640':'chromatic_masks','optical640':'chromatic_masks','optical24':'chromatic_masks',
                         'seated24':'contact_links','glide24':'glide_links',
                         'yield24':'yield24_links','radiant24':'radiant24_links','clear24':'clear24_links',
                         'legible24':'legible24_links',
                         'arc24':'arc24_links',
                         'lift24':'lift24_links','panel24':'panel24_links','roll24':'roll24_links',
                         'balance24':'balance24_links'}
            masksdir=root/link_tables[parent]
            mode='surface' if arm in SURFACE else 'cone'
            run.update(projector_sha256=sha(package/'pickup_chroma.py'),masks_sha256=sha(masksdir/'masks.json'),
                       surface_sha256=sha(package/'pickup_surface.py'),mode=mode)
        order=[(k,seed) for k in cfg['cases'] for seed in cfg['seeds']]
        if sep:
            previous=json.loads((out/'settings.json').read_text())
            assert not (out/'finished.json').exists()
            assert all(previous[k]==v for k,v in run.items() if k not in ('uuid','script_sha256'))
            assert {f.parent for f in out.glob('*/*/complete.json')}=={out/k/str(i) for k,i in order[:start_at]}
            for k,i in order[:start_at]:
                folder=out/k/str(i)
                last=json.loads((folder/'complete.json').read_text())
                assert (last['case'],last['seed'],last['raw_sha256'])==(k,i,sha(folder/'raw.mp4'))
                assert last['layout_sha256']==json.loads((d/'conditions'/k/'condition.json').read_text())['layout_sha256']
                print('verified existing',k,i,last['raw_sha256'],flush=True)
            write(out/f'resume_{start_at}.json',run)
        else:
            out.mkdir(parents=True)
            write(out/'settings.json',run)
        for k in cfg['cases']:
            case=next(x for x in s['cases'] if x['id']==k)
            src=d/'conditions'/k
            r=json.loads((src/'condition.json').read_text())
            assert sha(src/'frames.npz')==r['archive_sha256'] and r['source_sha256']==case['source_sha256']
            clip=np.bitwise_xor.accumulate(np.load(src/'frames.npz',allow_pickle=False)['xor'],axis=0)
            assert clip.dtype==np.uint8 and clip.shape==(n,480,640,3)
            assert sha256(clip.tobytes()).hexdigest()==r['layout_sha256']
            assert sha256(clip[0].tobytes()).hexdigest()==r['first_pixels_sha256']
            frames=torch.from_numpy(clip).permute(3,0,1,2).contiguous().to('cuda',torch.float32)/127.5-1
            ref=frames[:,:1].contiguous()
            mask=torch.ones((1,n,480,640),device='cuda',dtype=torch.float32)
            mask[:,0]=0
            assert frames.shape==(3,n,480,640) and ref.shape==(3,1,480,640)
            assert frames.device==mask.device==backend.device and frames.dtype==mask.dtype==torch.float32
            m=backend.vace_encode_masks([mask],[[ref]])[0]
            assert m.shape==(64,(n-1)//4+2,60,80) and torch.all(m[:,0]==0) and torch.all(m[:,1:]==1)
            delta=float((frames[:,1:]-ref).abs().mean())
            assert np.isfinite(delta) and delta>0 and abs(delta*127.5-r['delta_l1'])<.0001
            print('condition',arm,k,'delta_l1_vs_static',delta,'mask_slots',m.shape,flush=True)
            if arm in CONE:
                paths=json.loads((masksdir/'masks.json').read_text())[parent][k]
                packed=masksdir/parent/(k+'.npz')
                assert paths['sha256']==sha(packed) and paths['layout_sha256']==r['layout_sha256']
                with np.load(packed,allow_pickle=False) as data:
                    labels=torch.from_numpy(data['labels']).to(backend.device)
                    target=torch.from_numpy(data['target']).to(backend.device)
                    tracks={}
                    if arm in SURFACE:
                        tracks={j:torch.from_numpy(data[j]).to(backend.device)
                                for j in ('grid','valid','pixels','indices','weights')}
                        assert torch.all(labels.reshape(-1)[tracks['pixels']]==1)
                        assert len(tracks['pixels'])==paths['pixel_sites']
                assert labels.shape==(n,480,640) and target.shape==(480,640)
            for seed in [i for key,i in order[start_at:] if key==k]:
                cool(device)
                dest=out/k/str(seed)
                dest.mkdir(parents=True)
                start=time.monotonic()
                print('start',arm,k,seed,flush=True)
                options=dict(size=(640,480),frame_num=n,
                    context_scale=s['context_scale'],shift=s['shift'],sample_solver=s['solver'],
                    sampling_steps=s['steps'],guide_scale=weight,seed=seed,offload_model=False)
                if arm in CONE:
                    generated=sample_constrained(backend,frames,mask,ref,labels,target,case['prompt'],options,dest,mode,tracks)
                else:
                    generated=backend.generate(case['prompt'],[frames],[mask],[[ref]],**options)
                assert generated.shape==(3,n,480,640) and torch.isfinite(generated).all()
                rgb=((generated.float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().contiguous().numpy()
                raw=dest/'raw.mp4'
                subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
                    '-video_size','640x480','-framerate',str(fps),'-i','pipe:0','-threads','2','-c:v','libx264','-crf','14',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(raw)],input=rgb.tobytes(),check=True)
                elapsed=time.monotonic()-start
                write(dest/'complete.json',dict(arm=arm,parent=parent,guide_scale=weight,case=k,seed=seed,frames=n,fps=fps,
                    source_sha256=r['source_sha256'],layout_sha256=r['layout_sha256'],raw_sha256=sha(raw),
                    peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,elapsed=elapsed))
                print('complete',arm,k,seed,round(elapsed,2),flush=True)
        write(out/'finished.json',dict(stages=stages,cases=cfg['cases'],arm=arm))
if __name__=='__main__':
    main(sys.argv[1:])
