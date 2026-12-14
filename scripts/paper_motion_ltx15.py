"""Frozen development ablation, sampling loop from run_switch_ltx.py."""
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
    assert root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==root/'runtime_cache/tmp'
    assert input_name=='p15l2'
    p=root/input_name/'protocol.json'
    cfg=json.loads(p.read_text())
    lock=root/'p14v/lock.json'
    assert sha(lock)==cfg['lock']=='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4'
    assert sha(p)==sys.argv[3]
    fixed=json.loads(lock.read_text())
    assert cfg['tag']==input_name and cfg['model']=='ltx'
    tasks=cfg['tasks']
    assert cfg['policy']==sha(root/'PICKUP_MOTION_COMPARATORS_20261214.md')
    selected={q['key']:q for q in fixed['table'] if q['model']=='ltx' and q['arm'] in ('locate3d','full') and q['seed']==11}
    assert len(tasks)==len(selected)==13
    for q in tasks:
        assert q==dict(selected[q['key']],group='compare15',arm='sprite',control='sprite',prior='')
    assert len(tasks)==len(set((q['arm'],q['key'],q['seed']) for q in tasks))>0
    inputs={}
    for tag,c in cfg['assets'].items():
        path,control=tag.split('|')
        image=root/path/'first.png'
        assert image.resolve().is_relative_to(root) and sha(image)==c['first']
        shot=Image.open(image)
        assert shot.mode=='RGB' and shot.size==(768,576)
        refs=[]
        if control:
            clip=root/c['file']
            assert clip.resolve().is_relative_to(root) and sha(clip)==c['sha256']
            h=sha256()
            with av.open(str(clip)) as v:
                s=v.streams.video[0]
                assert (s.width,s.height,s.average_rate,s.frames)==(768,576,24,65)
                for i,frame in enumerate(v.decode(video=0)):
                    rgb=frame.to_ndarray(format='rgb24').tobytes()
                    if i==0:
                        assert rgb==shot.tobytes()
                    h.update(rgb)
            assert i==64 and h.hexdigest()==c['rgb_sha256'] and c['delta_l1']>0 and c['changed']>0
            print('input',tag,h.hexdigest(),'changed',c['changed'],'delta_l1',c['delta_l1'],flush=True)
            refs=[(str(clip),1.)]
        inputs[tag]=(image,refs)
    roster=[]
    for q in tasks:
        image,refs=inputs[q['photo_path']+'|'+q['control']]
        assert q['model']=='ltx' and len(refs)==int(q['arm'] not in ('neutral','locate','image'))
        roster.append((q['key'],q['arm'],q['prompt'],image,refs,q['seed']))
    return roster,sha(p)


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
         project_hooks=[],frame_rate=24,num_frames=65,width=768,height=576,seeds=sorted(set(x[-1] for x in roster)),extra_event_references=0))
    rows=[]
    for key,a,prompt,img,condition,seed in roster:
        assert seed in (11,23,47) and len(condition) in (0,1)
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
        images=[ImageConditioningInput.guide(str(img),-1,1.),ImageConditioningInput.replace(str(img),0,1.)]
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
        record=dict(arm=a,case=key,prompt=prompt,raw_sha256=sha(raw),first_sha256=sha(img),reference_videos=len(condition),layout_sha256=[sha(Path(path)) for path,_ in condition],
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
