"""Independent Wan2.2-VACE-Fun-A14B pair. Native public VACE interface; TTM disabled."""
from paper_addons14 import *
from PIL import Image

check_space()
tag,label=sys.argv[1:]
assert tag=='p14z' and label in ('preflight',tag+'_out')
tasks=cases(order)
base=root.parents[1]
backend=base/'GeoEdit'
code=backend/'diffsynth/pipelines/wan_video.py'
loader=backend/'geoedit/inference.py'
assert sha(code)=='28a1b5e3939983139e2dcd4a7f19d085fcec0017434793bac163767b7ae29c00'
assert sha(loader)=='f78488216536e70744e839c0294319f334d541adc36f9e76136c14e7ffd328fa'
assert Path(os.environ['DIFFSYNTH_MODEL_BASE_PATH'])==base/'models' and os.environ['DIFFSYNTH_SKIP_DOWNLOAD']=='true'
for part in ['high_noise_model','low_noise_model']:
    path=base/'models/PAI/Wan2.2-VACE-Fun-A14B'/part
    assert (path/'diffusion_pytorch_model.safetensors').stat().st_size>30*1024**3
    meta=json.loads((path/'config.json').read_text())
    assert meta['num_layers']==40 and meta['vace_in_dim']==96 and meta['in_dim']==16 and len(meta['vace_layers'])==8

cfg=dict(height=480,width=640,num_frames=65,num_inference_steps=20,seed=11,cfg_scale=5.,
         vace_scale=1.,sigma_shift=5.,tiled=True,enable_ttm=False,switch_DiT_boundary=.875)
def run():
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    cold(gpu,'NVIDIA A40')
    sys.path.insert(0,str(backend))
    import torch
    from geoedit import inference
    assert torch.__version__=='2.4.0+cu121' and Path(inference.__file__).resolve()==loader
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA A40'
    torch.set_num_threads(3)
    out=root/label
    out.mkdir()
    engine=inference.load_pipeline(40)
    assert engine.dit is not None and engine.dit2 is not None and engine.vae is not None
    assert engine.vace is not None and engine.vace2 is not None
    assert torch.device(engine.device)==torch.device('cuda:0') and engine.torch_dtype==torch.bfloat16
    negative=inference.DEFAULT_NEGATIVE_PROMPT
    print('loaded',len(tasks),'tasks',cfg,flush=True)
    write(out/'settings.json',dict(backend=sha(code),reference_11=cfg,negative=negative,script=sha(Path(__file__)),
          common=sha(root/'paper_addons14.py'),protocol=sha(protocol),tasks=tasks,gpu=gpu,neutral_rgb=128))
    masks=np.full((65,480,640,3),255,np.uint8)
    masks[0]=0
    assert np.count_nonzero(masks)==64*480*640*3
    m=engine.preprocess_video(list(map(Image.fromarray,masks)),min_value=0,max_value=1)
    assert m.shape==(1,3,65,480,640) and m.dtype==torch.bfloat16 and m.device==torch.device('cuda:0')
    lm=torch.nn.functional.interpolate(m[:,0:1],size=(17,60,80),mode='nearest-exact')
    assert lm.shape==(1,1,17,60,80) and (65-1)//4+1==17 and (m[:,:,0]==0).all() and (m[:,:,1:]==1).all()
    print('mask check',tuple(m.shape),tuple(lm.shape),'latent first sample',float(lm[0,0,0,0,0]),flush=True)
    del lm,m
    rows=[]
    for row,clip,asset in controls(tasks):
        key,arm,seed=row['key'],row['arm'],row['seed']
        dest=out/arm/key/str(seed)
        dest.mkdir(parents=True)
        start=time.monotonic()
        print('start',key,arm,seed,'temp',safe(gpu),flush=True)
        if not row['control']:
            assert len(clip)==1
            clip=np.concatenate([clip,np.full((64,480,640,3),128,np.uint8)])
        assert clip.shape==(65,480,640,3) and sha256(clip[0].tobytes()).hexdigest()==asset['rgb0']
        delta=float(np.abs(clip[1:].astype(np.int16)-clip[0]).mean())
        assert delta>0
        video=list(map(Image.fromarray,clip))
        ref=video[0]
        steps=[]
        def progress(t):
            assert len(t)==20
            for i,ts in enumerate(t):
                temperature=safe(gpu)
                steps.append(float(ts))
                print('step',i+1,round(float(ts),3),temperature,round(time.monotonic()-start,1),flush=True)
                yield ts
        with torch.inference_mode():
            result=engine(prompt=row['prompt'],negative_prompt=negative,vace_video=video,
                         vace_video_mask=list(map(Image.fromarray,masks)),vace_reference_image=ref,
                         progress_bar_cmd=progress,**cfg)
        assert len(steps)==20 and min(steps)<875<max(steps) and engine.debug_global_step==19
        rgb=np.stack([np.asarray(im) for im in result])
        assert rgb.shape==(65,480,640,3) and rgb.dtype==np.uint8
        output_l1=float(np.abs(rgb[1:].astype(np.int16)-rgb[0]).mean())
        assert output_l1>0
        raw=dest/'raw.mp4'
        encode(rgb,raw,24)
        elapsed=time.monotonic()-start
        record=dict(arm=arm,case=key,seed=seed,frames=65,fps=24,prompt=row['prompt'],steps=steps,
              input_delta_l1=delta,output_delta_l1=output_l1,source_sha256=asset['rgb0'],
              control_sha256=asset['control_sha256'] if row['control'] else None,raw_sha256=sha(raw),elapsed=elapsed)
        write(dest/'complete.json',record)
        rows.append(record)
        print('complete',key,arm,seed,round(elapsed,2),round(output_l1,4),flush=True)
        del rgb,result,clip,video
    assert len(rows)==len(tasks)==26
    write(out/'finished.json',rows)

if __name__=='__main__':
    if label=='preflight':
        assert sum(1 for _ in controls(tasks))==26
        print('CPU input preflight OK')
    else:
        run()
