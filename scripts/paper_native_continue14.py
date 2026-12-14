"""Stock distilled LTX-2.5, zero LoRAs. Fixed photo, seed, guide, prompt and native 8+3 schedule."""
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
    from PIL import Image
    assert root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
    assert Path(os.environ['TMPDIR']).resolve()==root/'runtime_cache/tmp'
    assert input_name=='p14n'
    combined={}
    for tag,digest in [('p14s','968b717f22b8c43a35d0f9cbd573538bb8729723f0da37135a1ffdb107a4d634'),
                       ('p14m','2931af3532be85e0f4126666482b9bd224c99be2bf45fa145921183b6d90aec0')]:
        p=root/tag/'protocol.json'
        assert sha(p)==digest and sha(p.parent/'lock.json')==sys.argv[3]
        combined.update({k:c for k,c in json.loads(p.read_text())['assets'].items() if k.endswith('|')})
    lock=root/'p14m/lock.json'
    assert sha(lock)=='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4'
    tasks=[q for q in json.loads(lock.read_text())['table'] if q['model']=='ltx' and q['arm'] in ('locate','image')]
    assert len(tasks)==len(set((q['key'],q['seed']) for q in tasks))==39 and len(combined)==13
    roster=[]
    for q in tasks:
        image=root/q['photo_path']/'first.png'
        assert image.resolve().is_relative_to(root) and sha(image)==combined[q['photo_path']+'|']['first']
        assert not q['control'] and Image.open(image).size==(768,576)
        roster.append((q['key'],q['arm'],q['prompt'],image,q['seed']))
    return roster,sha(lock)


def verified_prefix(dest,roster,av):
    assert sha(dest/'settings.json')=='73a06b71422ba7b7e2fecf69bba5e78e87a4f66a84f5de3a2e769824ebd72a1c'
    assert sha(dest.parent/'paper_native_ltx14.py')=='f70880b82b12d6a72be588b59b626f53e44cd07c40cb513eec81c8123390b7b9'
    assert not (dest/'finished.json').exists()
    logs=sorted((dest/'interruptions').glob('attempt*.log'))
    assert sha(logs[0])=='e6623d6af88a2f87e36e8f7c819807ed5e591564a2913fcfecb9968c1e552db5'
    records=[s.split() for s in logs[-1].read_text().splitlines() if s.startswith('complete ')]
    n=len(records)
    assert 5<=n<len(roster) and len(list(dest.glob('*/*/*/complete.json')))==len(list(dest.rglob('raw.mp4')))==n
    assert set(dest.glob('*/*/*'))=={dest/a/k/str(seed) for k,a,_,_,seed in roster[:n]}
    rows=[]
    print('revalidated completed prefix only',n,'of',len(roster),'previous log',sha(logs[-1]),flush=True)
    for (key,a,prompt,img,seed),item in zip(roster[:n],records,strict=True):
        d=dest/a/key/str(seed)
        r=json.loads((d/'complete.json').read_text())
        assert (r['case'],r['arm'],r['prompt'],r['first_sha256'],r['seed'])==(key,a,prompt,sha(img),seed)
        assert (r['frames'],r['fps'],r['width'],r['height'],r['reference_videos'],r['layout_sha256'])==(65,24,768,576,0,[])
        assert item[1:4]==[key,a,str(seed)] and item[-1]==r['raw_sha256']==sha(d/'raw.mp4')
        with av.open(str(d/'raw.mp4')) as c:
            s=c.streams.video[0]
            assert (s.width,s.height,s.average_rate)==(768,576,24) and sum(1 for _ in c.decode(video=0))==65
        rows.append(r)
        print('complete',key,a,seed,'verified_from_disk',r['raw_sha256'],flush=True)
    return rows

def main():
    assert __debug__ and not any(k.startswith('FSE_') or k=='LTX_PAGEABLE_HOST' for k in os.environ)
    root=Path(__file__).resolve().parent
    name,label=sys.argv[1:3]
    assert label in ('preflight',name+'_out') and len(sys.argv)==4
    import torch,av
    from ltx_pipelines.distilled import DistilledPipeline
    from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES,STAGE_2_DISTILLED_SIGMA_VALUES
    from ltx_pipelines.utils.media_io import encode_media_segments
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.quantization_factory import QuantizationKind
    from ltx_pipelines.utils.types import ImageConditioningInput,OffloadMode
    sdk=Path(inspect.getfile(DistilledPipeline))
    assert sha(sdk)=='9344ccb83aed607cb87159e2d49e109a41eb71890f037f1dc075f754e7da3b2f'
    assert torch.__version__=='2.9.1+cu128'
    schedule=(1.,.99375,.9875,.98125,.975,.909375,.725,.421875,0.)
    sr=(.909375,.725,.421875,0.)
    assert tuple(DISTILLED_SIGMA_VALUES)==schedule and tuple(STAGE_2_DISTILLED_SIGMA_VALUES)==sr
    models=root.parents[1]/'models/LTX-2.5'
    paths=dict(transformer_path=models/'diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors',
               text_encoder_path=models/'text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors',
               video_vae_path=models/'vae/ltx-2.5-video-vae-bf16.safetensors',
               audio_vae_path=models/'vae/ltx-2.5-audio-vae-bf16.safetensors')
    upscale=models/'latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors'
    assert all(p.is_file() for p in (*paths.values(),upscale))
    ck=ModelPaths.from_split(**{k:str(v) for k,v in paths.items()})
    policy=QuantizationKind.FP8_CAST.to_policy(checkpoint_path=str(paths['transformer_path']))
    roster,inputs=files(root,name)
    dest=root/(name+'_out')
    rows=verified_prefix(dest,roster,av)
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
    assert dest==root/label
    pipe=DistilledPipeline(model_paths=ck,spatial_upsampler_path=str(upscale),loras=[],
                quantization=policy,offload_mode=OffloadMode.CPU)
    assert pipe.device.type=='cuda' and pipe.dtype==torch.bfloat16
    save(dest/'interruptions'/('run_%02d.json'%len(list((dest/'interruptions').glob('attempt*.log')))),dict(prefix=len(rows),device=model,uuid=gpu,torch=torch.__version__,sdk_sha256=sha(sdk),input=name,
         protocol_sha256=inputs,script_sha256=sha(Path(__file__)),quantization='FP8_CAST',offload='cpu',
         sigmas=[schedule,sr],layout_stages=[False,False],loras=[],guide_strength=1.,guide_frames=[-1,0],
         project_hooks=[],frame_rate=24,num_frames=65,width=768,height=576,seeds=sorted(set(x[-1] for x in roster)),extra_event_references=0))
    for key,a,prompt,img,seed in roster[len(rows):]:
        assert seed in (11,23,47)
        t0=time.monotonic()
        while True:
            temp=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=temperature.gpu',
                                             '--format=csv,noheader,nounits'],text=True))
            assert temp<=85 and time.monotonic()-t0<300
            if temp<=74:
                break
            time.sleep(3)
        other={int(p) for p in subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()}-{os.getpid()}
        if other:
            print('GPU_PREEMPTED_AT_BOUNDARY',len(rows),sorted(other),flush=True)
            raise SystemExit(75)
        assert not other,other
        start=time.monotonic()
        out=dest/a/key/str(seed)
        out.mkdir(parents=True)
        raw=out/'raw.mp4'
        print('start',key,a,seed,'temp',temp,'cooldown',round(start-t0,1),flush=True)
        images=[ImageConditioningInput.guide(str(img),-1,1.),ImageConditioningInput.replace(str(img),0,1.)]
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            chunks,_,tiling=pipe.stream_chunks(prompt=prompt,seed=seed,height=576,width=768,num_frames=65,
                frame_rate=24.,images=images,enhance_prompt=False,
                enhance_static_cache=False,vae_dtype=torch.bfloat16,generated_keyframes=0,decode_with_keyframes=False)
            encode_media_segments(chunks,fps=24,output_path=raw,video_chunks_number=None,
                         thread_count=3,crf=14,color_space=None,video_marker=None,audio_marker=None)
        with av.open(str(raw)) as container:
            s=container.streams.video[0]
            assert (s.width,s.height,s.average_rate)==(768,576,24)
            assert sum(1 for _ in container.decode(video=0))==65
        record=dict(arm=a,case=key,prompt=prompt,raw_sha256=sha(raw),first_sha256=sha(img),reference_videos=0,layout_sha256=[],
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
