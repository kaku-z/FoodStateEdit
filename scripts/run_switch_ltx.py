"""Neutral-location fork control. Same sampling loop as run_followup_layouts.py."""
from hashlib import sha256
from pathlib import Path
import json,os,sys,subprocess,time,inspect,logging


def sha(p):
    assert p.is_file(),p
    return sha256(p.read_bytes()).hexdigest()


def save(p,x):
    with p.open('x') as f:
        json.dump(x,f,indent=2,allow_nan=False)


def files(root,input_name):
    import av
    from PIL import Image
    paths=root/input_name
    p=paths/'protocol.json'
    cfg=json.loads(p.read_text())
    assert cfg['seed']==11 and cfg['reference_dir']=='ltx_transfer_input' and input_name=='ltx_switch_input'
    req=paths/'switch.json'
    assert sha(req)==cfg['frozen']
    point=json.loads(req.read_text())
    assert point['prompt']=='A steady close-up of a meal. From the right, a stainless steel fork enters the frame, pierces a single broccoli floret and lifts it clear of the plate. The same piece stays on the utensil and the space it occupied becomes visible. The camera remains still.' and point['seed']==11
    assert [e['key'] for e in cfg['cases']]==[Path(e['file']).stem for e in point['files']]==['lower_left','upper','lower_right']
    prior=root/cfg['reference_dir']/'protocol.json'
    cohort=json.loads(prior.read_text())['cases']
    tasks=cfg['cases']
    assert len(tasks)==len(set(q['key'] for q in tasks))>0
    roster=[]
    for q in tasks:
        assert sha(prior)==q['prior_image_only_protocol']
        key=q['key']
        expected,=[e for e in cohort if e['key']=='broccoli_fork']
        image=paths/key/'first.png'
        assert expected['first_sha256']==q['first_sha256']==sha(image)
        assert q['prompt']==point['prompt'] and q['xy']==point['files'][len(roster)]['xy']
        shot=Image.open(image)
        assert shot.mode=='RGB' and shot.size==(768,576)
        rec=q['control']
        clip=paths/key/rec['file']
        assert sha(clip)==rec['sha256']
        h=sha256()
        with av.open(str(clip)) as v:
            s=v.streams.video[0]
            assert (s.width,s.height,s.average_rate,s.frames)==(768,576,24,65)
            for i,frame in enumerate(v.decode(video=0)):
                rgb=frame.to_ndarray(format='rgb24').tobytes()
                if i==0:
                    assert rgb==shot.tobytes()
                h.update(rgb)
        assert i==64 and h.hexdigest()==rec['rgb_sha256']
        print('follow-up',key,h.hexdigest(),flush=True)
        roster.append((key,'planned',q['prompt'],image,[(str(clip),1.)]))
    return roster,sha(p)


def main():
    assert __debug__ and not any(k.startswith('FSE_') or k=='LTX_PAGEABLE_HOST' for k in os.environ)
    root=Path(__file__).resolve().parent
    name,label=sys.argv[1:3]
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
    pipe=ICLoraPipeline(model_paths=ck,spatial_upsampler_path=str(upscale),loras=[adapter],
                quantization=policy,offload_mode=OffloadMode.CPU,stages=stages)
    assert pipe.device.type=='cuda' and pipe.dtype==torch.bfloat16
    save(dest/'settings.json',dict(device=model,uuid=gpu,torch=torch.__version__,sdk_sha256=sha(sdk),input=name,
         protocol_sha256=inputs,script_sha256=sha(Path(__file__)),quantization='FP8_CAST',offload='cpu',
         sigmas=[schedule,sr],layout_stages=[True,True],guide_strength=1.,guide_frames=[-1,0],
         reference_scale=pipe.reference_downscale_factor,reference_temporal_scale=pipe.reference_temporal_scale_factor,
         project_hooks=[],frame_rate=24,num_frames=65,width=768,height=576,seed=11,extra_event_references=0))
    rows=[]
    for key,a,prompt,img,condition in roster:
        assert (a,len(condition)) in [('image_only',0),('planned',1)]
        t0=time.monotonic()
        while True:
            temp=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=temperature.gpu',
                                             '--format=csv,noheader,nounits'],text=True))
            assert temp<=85 and time.monotonic()-t0<300
            if temp<=74:
                break
            time.sleep(3)
        start=time.monotonic()
        out=dest/a/key/'11'
        out.mkdir(parents=True)
        raw=out/'raw.mp4'
        print('start',key,a,'temp',temp,'cooldown',round(start-t0,1),flush=True)
        images=[ImageConditioningInput.guide(str(img),-1,1.),ImageConditioningInput.replace(str(img),0,1.)]
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            chunks,_,tiling=pipe.stream_chunks(prompt=prompt,seed=11,height=576,width=768,num_frames=65,
                frame_rate=24.,images=images,video_conditioning=condition,enhance_prompt=False,
                enhance_static_cache=False,vae_dtype=torch.bfloat16,generated_keyframes=0,decode_with_keyframes=False)
            encode_media_segments(chunks,fps=24,output_path=raw,video_chunks_number=None,
                         thread_count=3,crf=14,color_space=None,video_marker=None,audio_marker=None)
        with av.open(str(raw)) as container:
            s=container.streams.video[0]
            assert (s.width,s.height,s.average_rate)==(768,576,24)
            assert sum(1 for _ in container.decode(video=0))==65
        record=dict(arm=a,case=key,prompt=prompt,raw_sha256=sha(raw),first_sha256=sha(img),reference_videos=len(condition),layout_sha256=[sha(Path(path)) for path,_ in condition],
                 frames=65,fps=24,seed=11,width=768,height=576,elapsed=time.monotonic()-start,
                 peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,tiling=repr(tiling))
        save(out/'complete.json',record)
        rows.append(record)
        print('complete',key,a,round(record['elapsed'],2),record['raw_sha256'],flush=True)
    save(dest/'finished.json',rows)


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    main()
