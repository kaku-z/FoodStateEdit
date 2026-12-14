"""The same rendered endpoint, with or without a full motion condition. No output edits."""
from paper_ltx14 import sha,save
from hashlib import sha256
from pathlib import Path
import json,os,sys,subprocess,time,inspect,logging

LOCK='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4'
POLICY='f1a0b19faa47bd3c49987de9a09d1f2c08fd1480b1b9a8897f453802c503ec49'
def files(root,name):
    import av,numpy as np
    from PIL import Image
    from ltx_pipelines.utils.types import ImageConditioningInput,ImageGuide
    assert name=='p14e' and root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==root/'runtime_cache/tmp'
    assert sha(root/'paper_ltx14.py')=='2d3d98a1c5722f236d102402e1ff08ca3f49a071683b628858ab3e3e12bf2da3'
    assert sha(root/'PICKUP_ENDPOINT_20261214.md')==POLICY==sys.argv[3]
    assert sha(root/'p14s/lock.json')==LOCK
    assert sha(root/'p14s/protocol.json')=='968b717f22b8c43a35d0f9cbd573538bb8729723f0da37135a1ffdb107a4d634'
    assert sha(root/'p14m/protocol.json')=='2931af3532be85e0f4126666482b9bd224c99be2bf45fa145921183b6d90aec0'
    inputs={}
    for tag in ('p14s','p14m'):
        inputs.update(json.loads((root/tag/'protocol.json').read_text())['assets'])
    original=json.loads((root/'p14s/lock.json').read_text())['table']
    selected=[q for q in original if q['model']=='ltx' and q['seed']==11 and q['arm'] in ('locate3d','full')]
    assert len(selected)==len({t['key'] for t in selected})==13
    d=root/name
    if sys.argv[2]=='preflight':
        d.mkdir()
    roster=[];assets=[];tasks=[]
    for q in selected:
        key=q['key']
        ref=inputs[q['photo_path']+'|'+q['control']]
        first=root/q['photo_path']/'first.png'
        clip=root/ref['file']
        assert sha(first)==ref['first'] and sha(clip)==ref['sha256']
        photo=np.array(Image.open(first))
        assert photo.shape==(576,768,3) and photo.dtype==np.uint8
        h=sha256()
        with av.open(str(clip)) as v:
            stream=v.streams.video[0]
            assert (stream.width,stream.height,stream.average_rate,stream.frames)==(768,576,24,65)
            for i,picture in enumerate(v.decode(video=0)):
                rgb=picture.to_ndarray(format='rgb24')
                h.update(rgb.tobytes())
                if i==0:
                    assert np.array_equal(rgb,photo)
        assert i==64 and h.hexdigest()==ref['rgb_sha256']
        end=d/(key+'.png')
        if sys.argv[2]=='preflight':
            with end.open('xb') as f:Image.fromarray(rgb).save(f,format='PNG')
        delta=float(np.abs(rgb.astype(np.int16)-photo).mean())
        assert delta>0 and np.array_equal(rgb,np.asarray(Image.open(end)))
        terminal=ImageConditioningInput.guide(str(end),64,1.,crf=0)
        assert isinstance(terminal.binding,ImageGuide) and terminal.binding.frame_idx==64 and terminal.strength==1. and terminal.crf==0
        print('asset',key,'f64 vs f0',delta,'end',sha(end),flush=True)
        assets.append(dict(key=key,source=ref,end=sha(end),delta_l1=delta))
        for arm in ('end','end_plan'):
            cond=[(str(clip),1.)] if arm=='end_plan' else []
            roster.append((key,arm,q['prompt'],first,end,cond,11))
            tasks.append(dict(q,arm=arm,control=q['control'] if cond else '',group='endpoint',prior=''))
    config=dict(lock=LOCK,policy=POLICY,tasks=tasks,assets=assets,guide=dict(frame=64,crf=0,strength=1.))
    if sys.argv[2]=='preflight':
        save(d/'protocol.json',config)
    assert json.loads((d/'protocol.json').read_text())==config and len(roster)==26
    return roster,sha(d/'protocol.json')

def main():
    assert __debug__ and not any(k.startswith('FSE_') or k=='LTX_PAGEABLE_HOST' for k in os.environ)
    root=Path(__file__).resolve().parent
    name,label=sys.argv[1:3]
    assert label in ('preflight',name+'_out') and len(sys.argv)==4
    import torch,av
    from ltx_core.loader import LoraPathStrengthAndSDOps,LTXV_LORA_COMFY_RENAMING_MAP
    from ltx_pipelines.ic_lora import ICLoraPipeline,ICLoraStageConfig
    from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES,STAGE_2_DISTILLED_SIGMA_VALUES
    from ltx_pipelines.utils.media_io import encode_media_segments
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.quantization_factory import QuantizationKind
    from ltx_pipelines.utils.types import ImageConditioningInput,OffloadMode
    sdk=Path(inspect.getfile(ICLoraPipeline))
    assert sha(sdk)=='62694073edae53c7ecb385a07f7d1090271551fcefaa182477bef99a7f1c949e'
    assert sha(sdk.parent/'utils/types.py')=='7747ab8b4f19e77de2284d650cc01c032dd20d6d2a04f00c6e9ed03c713ddf20'
    assert sha(sdk.parent/'chunks/conditionings.py')=='b0382a3a1b785fa897eab7030f8a97b0b24cdf5a4e673171d2de022e598cdc4c'
    assert torch.__version__=='2.9.1+cu128'
    schedule=(1.,.99375,.9875,.98125,.975,.909375,.725,.421875,0.)
    sr=(.909375,.725,.421875,0.)
    assert tuple(DISTILLED_SIGMA_VALUES)==schedule and tuple(STAGE_2_DISTILLED_SIGMA_VALUES)==sr
    models=root.parents[1]/'models/LTX-2.5'
    paths=dict(transformer_path=models/'diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors',
               text_encoder_path=models/'text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors',
               video_vae_path=models/'vae/ltx-2.5-video-vae-bf16.safetensors',
               audio_vae_path=models/'vae/ltx-2.5-audio-vae-bf16.safetensors')
    lora=models/'layout/ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors'
    upscale=models/'latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors'
    assert all(p.is_file() for p in (*paths.values(),lora,upscale))
    ck=ModelPaths.from_split(**{k:str(v) for k,v in paths.items()})
    policy=QuantizationKind.FP8_CAST.to_policy(checkpoint_path=str(paths['transformer_path']))
    adapter=LoraPathStrengthAndSDOps(str(lora),1.,LTXV_LORA_COMFY_RENAMING_MAP)
    stages=[ICLoraStageConfig(2,True,schedule),ICLoraStageConfig(1,True,sr)]
    roster,inputs=files(root,name)
    if label=='preflight':
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
        print('CPU input and SDK preflight',len(roster),inputs,flush=True)
        return
    torch.set_num_threads(4)
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    before=subprocess.check_output(['nvidia-smi','-i',gpu,
         '--query-gpu=name,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True)
    model,mem,util,temp=before.strip().split(', ')
    available=int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:')))
    assert model=='NVIDIA A100 80GB PCIe' and int(mem)<10 and int(util)==0 and int(temp)<55,(gpu,before)
    assert available>105*1024**2,available
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==model
    print('preflight',gpu,before.strip(),'host_available_GiB',available/1024**2,flush=True)
    dest=root/label
    dest.mkdir()
    import shutil
    shutil.copytree(root/name,dest/'conditions')
    pipe=ICLoraPipeline(model_paths=ck,spatial_upsampler_path=str(upscale),loras=[adapter],
                quantization=policy,offload_mode=OffloadMode.CPU,stages=stages)
    assert pipe.device.type=='cuda' and pipe.dtype==torch.bfloat16
    save(dest/'settings.json',dict(device=model,uuid=gpu,torch=torch.__version__,sdk_sha256=sha(sdk),input=name,
         protocol_sha256=inputs,script_sha256=sha(Path(__file__)),quantization='FP8_CAST',offload='cpu',
         sigmas=[schedule,sr],layout_stages=[True,True],guide_strength=1.,guide_frames=[-1,0,64],terminal_crf=0,
         reference_scale=pipe.reference_downscale_factor,reference_temporal_scale=pipe.reference_temporal_scale_factor,
         project_hooks=[],frame_rate=24,num_frames=65,width=768,height=576,seeds=sorted(set(x[-1] for x in roster)),extra_event_references=1))
    rows=[]
    for key,a,prompt,img,end,condition,seed in roster:
        assert seed==11 and len(condition)==int(a=='end_plan') and sha(end)==sha(dest/'conditions'/end.name)
        t0=time.monotonic()
        while True:
            temp=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=temperature.gpu',
                                             '--format=csv,noheader,nounits'],text=True))
            assert temp<=85 and time.monotonic()-t0<300
            if temp<=74:
                break
            time.sleep(3)
        start=time.monotonic()
        out=dest/a/key/str(seed)
        out.mkdir(parents=True)
        raw=out/'raw.mp4'
        print('start',key,a,seed,'temp',temp,'cooldown',round(start-t0,1),flush=True)
        images=[ImageConditioningInput.guide(str(img),-1,1.),ImageConditioningInput.replace(str(img),0,1.),
                ImageConditioningInput.guide(str(end),64,1.,crf=0)]
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            chunks,_,tiling=pipe.stream_chunks(prompt=prompt,seed=seed,height=576,width=768,num_frames=65,
                frame_rate=24.,images=images,video_conditioning=condition,enhance_prompt=False,
                enhance_static_cache=False,vae_dtype=torch.bfloat16,generated_keyframes=0,decode_with_keyframes=False)
            encode_media_segments(chunks,fps=24,output_path=raw,video_chunks_number=None,
                         thread_count=3,crf=14,color_space=None,video_marker=None,audio_marker=None)
        with av.open(str(raw)) as container:
            s=container.streams.video[0]
            assert (s.width,s.height,s.average_rate)==(768,576,24)
            assert sum(1 for _ in container.decode(video=0))==65
        record=dict(arm=a,case=key,prompt=prompt,raw_sha256=sha(raw),first_sha256=sha(img),end_sha256=sha(end),reference_videos=len(condition),layout_sha256=[sha(Path(path)) for path,_ in condition],
                 frames=65,fps=24,seed=seed,width=768,height=576,elapsed=time.monotonic()-start,
                 peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,tiling=repr(tiling))
        save(out/'complete.json',record)
        rows.append(record)
        print('complete',key,a,seed,round(record['elapsed'],2),record['raw_sha256'],flush=True)
    assert len(rows)==len(roster)
    save(dest/'finished.json',rows)


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    main()
