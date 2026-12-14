"""MiniMax-H3 stock Ref2VA and FL2VA. Aligned input references and common initial AV noise."""
from paper_addons14 import *
import gc
from PIL import Image

check_space()
tag,label=sys.argv[1:]
workflow={'p14h':'ref2va','p14i':'fl2va'}[tag]
assert label in ('preflight',tag+'_out')
tasks=cases(order)
if workflow=='fl2va':
    tasks=tasks[::2]
    assert all(not q['control'] for q in tasks)
indices=np.rint(np.linspace(0,64,124)).astype(int)
assert np.array_equal(np.unique(indices),np.arange(65)) and 124==7*17+5
deployment=root.parent/'minimax_h3_20261117/deployment'
assert sha(deployment/'modular_model_index.json')=='023f42e9f58557466778178fe37244d552d26c31af64a4715813e11f4564ae2e'
stages=['before_encode','text_encoder','vae_encoder','denoise.prepare_layout','denoise.prepare_condition_latents',
        'denoise.prepare_latents','denoise.prepare_latents_'+workflow,'denoise.set_timesteps','denoise.denoise',
        'denoise.after_denoise','decode.video']
if label!='preflight':
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    cold(gpu,'NVIDIA A100 80GB PCIe')

import torch,transformers,diffusers
from diffusers import ModularPipeline,MiniMaxH3ModularPipeline
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference,MiniMaxH3VideoReference
from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import video_latent_num_frames,audio_latent_num_frames
assert (torch.__version__,transformers.__version__,diffusers.__version__)==('2.9.1+cu128','5.14.1','0.40.0.dev0')
assert Path(diffusers.__file__).resolve()==root/'h3_deps14/diffusers-f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/__init__.py'
assert video_latent_num_frames(124,17,5)==37 and audio_latent_num_frames(124)==207
torch.set_num_threads(4)
full=ModularPipeline.from_pretrained(str(deployment),workflow=workflow,local_files_only=True)
assert list(full.blocks.sub_blocks)==stages+['decode.audio']
config={'ref2va':dict(reference_image_short_edge=768,canvas_short_edge=512),'fl2va':dict(canvas_short_edge=768)}[workflow]
full.update_components(**config)
cfg=dict(height=768,width=1024,num_frames=124,num_inference_steps=12,output_type='pil')

# Separate PhasePipeline instances only schedule which original module sits on the GPU.
class PhasePipeline(MiniMaxH3ModularPipeline):
    @property
    def _execution_device(self):
        return torch.device('cuda:0')

def request(clip,row):
    assert (len(clip)==65)==bool(row['control'])
    prompt=row['prompt']
    if workflow=='ref2va':
        ref=[MiniMaxH3ImageReference(image=Image.fromarray(clip[0]))]
        if row['control']:
            ref.append(MiniMaxH3VideoReference(frames=clip[indices],fps=24.))
            assert ref[1].frames.shape==(124,480,640,3) and np.array_equal(ref[1].frames[-1],clip[64])
        return dict(prompt=prompt,references=ref,**cfg)
    assert workflow=='fl2va' and not row['control']
    return dict(prompt=prompt,image=Image.fromarray(clip[0]),**cfg)

def initial_noise(seed):
    assert seed==11
    g=torch.Generator(device='cpu').manual_seed(seed)
    v=torch.randn((1,24,37,48,64),device='cpu',dtype=torch.float32,generator=g)
    a=torch.randn((414,32),device='cpu',dtype=torch.float32,generator=g).reshape(2,207,32).transpose(1,2).contiguous()
    return v,a

def digest(t):
    return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def wait_ready():
    temperature=safe(gpu)
    while temperature>=77:
        print('temperature',temperature,'cooling',flush=True)
        time.sleep(10)
        temperature=safe(gpu)
    return temperature

# Verified against this deployment's safetensor headers and upstream _keep_in_fp32_modules.
def check_precision(stage,module,device):
    layers={'proj_in','audio_proj_in','time_embedder','proj_out','audio_proj_out'}
    assert stage in ('text_encoder','vae_encoder','denoise.denoise','decode.video')
    counts={torch.bfloat16:0,torch.float32:0}
    for name,p in module.named_parameters():
        fp32=stage in ('vae_encoder','decode.video') or (stage=='denoise.denoise' and name.split('.')[0] in layers)
        want=torch.float32 if fp32 else torch.bfloat16
        assert p.device==device and p.dtype==want,(stage,name,p.device,device,p.dtype,want)
        counts[p.dtype]+=1
    bf,fp=counts[torch.bfloat16],counts[torch.float32]
    assert bf+fp>0
    if stage=='denoise.denoise':
        assert (bf,fp)==(626,12),(bf,fp)
    print('checked_params',stage,str(device),'bf16',bf,'fp32',fp,flush=True)

def generate(phases,heavy,req,video,audio):
    db={}
    state=None
    q=dict(req,generator=torch.Generator(device='cpu').manual_seed(1011))
    for name,phase in phases.items():
        print('stage',name,safe(gpu),flush=True)
        start=time.monotonic()
        block=full.blocks.sub_blocks[name]
        inputs={v.name:q[v.name] for v in block.inputs if v.name in q}
        if name=='denoise.prepare_latents':
            dims=tuple(state.get(n) for n in ['num_latent_frames','latent_height','latent_width','num_audio_latents'])
            assert dims==(37,48,64,207),dims
            inputs.update(latents=video,audio_latents=audio)
        if name in heavy:
            model=heavy[name]
            assert next(model.parameters()).device.type=='cpu'
            cpu=model.state_dict()
            model.to('cuda:0')
            assert next(model.parameters()).device==torch.device('cuda:0')
            check_precision(name,model,torch.device('cuda:0'))
        if name=='denoise.denoise':
            assert len(state.get('timesteps'))==len(state.get('audio_timesteps'))==11
            rows=state.get('num_condition_video_rows')
            packed=state.get('latents')
            assert rows>0 and packed.shape==(rows+28416,96), (rows,packed.shape)
            assert packed.device==torch.device('cuda:0') and packed.dtype==torch.float32
            assert torch.equal(packed[rows:],patchify_video_latents(video.to('cuda:0'),(1,2,2)))
            assert torch.equal(state.get('audio_latents'),audio.permute(0,2,1).reshape(414,32).to('cuda:0'))
            db.update(condition_rows=int(rows),packed_initial_sha256=digest(packed[rows:]),evaluations=11)
            print('condition',rows,'target',packed.shape,db['packed_initial_sha256'],flush=True)
            del packed
        with torch.inference_mode():
            state=phase(state=state,**inputs)
        if name in heavy:
            model.load_state_dict(cpu,strict=True,assign=True)
            assert next(model.parameters()).device.type=='cpu'
            del cpu
            gc.collect()
            torch.cuda.empty_cache()
        if name=='denoise.after_denoise':
            lat=state.get('latents')
            assert lat.shape==video.shape and state.get('audio_latents').shape==audio.shape
            delta=float((lat.float()-video.to('cuda:0')).abs().mean())
            assert np.isfinite(delta) and delta>0
            db['delta_l1']=delta
            print('denoised',tuple(lat.shape),'delta_l1',delta,flush=True)
        db[name]=round(time.monotonic()-start,3)
    frames=state.get('videos')[0]
    assert len(frames)==124 and all(im.size==(1024,768) for im in frames)
    rgb=np.stack([np.asarray(im) for im in frames])
    assert rgb.dtype==np.uint8 and rgb.shape==(124,768,1024,3)
    return rgb,db

def run():
    out=root/label
    out.mkdir()
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_properties(0).total_memory>=80000000000
    full.load_components(dtype=torch.bfloat16,local_files_only=True)
    if workflow=='ref2va':
        dit=full.transformer_ref
    else:
        dit=full.transformer
    heavy={'text_encoder':full.text_encoder,'vae_encoder':full.vae,'denoise.denoise':dit,'decode.video':full.vae}
    for model in heavy.values():
        model.requires_grad_(False).eval()
    assert len(full.text_encoder.model.language_model.layers)==64 and len(dit.transformer_blocks)==50
    assert (full.vae_spatial_compression_ratio,full.vae_frames_per_chunk,full.vae_latents_per_chunk,full.vae_latent_channels)==(16,17,5,24)
    assert full.patch_size==(1,2,2) and full.audio_channels==2 and full.audio_latent_channels==32
    for name,model in heavy.items():
        check_precision(name,model,torch.device('cpu'))
    phases={}
    for name in stages:
        phase=PhasePipeline(blocks=full.blocks.sub_blocks[name],pretrained_model_name_or_path=str(deployment))
        phase.update_components(**{n:full.components[n] for n in phase.components})
        if name=='before_encode':
            phase.update_components(**config)
        phases[name]=phase
    video,audio=initial_noise(11)
    hashes=dict(video=digest(video),audio=digest(audio))
    write(out/'settings.json',dict(model='MiniMax-H3',workflow=workflow,config=config,native=cfg,
         script=sha(Path(__file__)),common=sha(root/'paper_addons14.py'),protocol=sha(protocol),
         tasks=tasks,gpu=gpu,noise=hashes,seed=11,condition_seed=1011,ref_indices=indices.tolist()))
    results=[]
    for row,clip,asset in controls(tasks):
        key,arm,seed=row['key'],row['arm'],row['seed']
        dest=out/arm/key/str(seed)
        dest.mkdir(parents=True)
        print('start',key,arm,seed,'temp',wait_ready(),flush=True)
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        rgb,st=generate(phases,heavy,request(clip,row),video,audio)
        assert hashes==dict(video=digest(video),audio=digest(audio))
        raw=dest/'raw.mp4'
        encode(rgb,raw,24)
        record=dict(arm=arm,case=key,seed=seed,frames=124,fps=24,prompt=row['prompt'],workflow=workflow,
             stages=st,source_sha256=asset['rgb0'],control_sha256=asset['control_sha256'] if row['control'] else None,
             raw_sha256=sha(raw),elapsed=round(time.monotonic()-start,1),peak_bytes=torch.cuda.max_memory_allocated())
        write(dest/'complete.json',record)
        results.append(record)
        print('complete',key,arm,seed,record['elapsed'],record['peak_bytes'],flush=True)
        del rgb,clip
        gc.collect()
        torch.cuda.empty_cache()
    assert len(results)==len(tasks)
    write(out/'finished.json',results)

if __name__=='__main__':
    if label=='preflight':
        assert not torch.cuda.is_available()
        print(workflow,stages)
        video,audio=initial_noise(11)
        packed=patchify_video_latents(video,(1,2,2))
        assert packed.shape==(28416,96) and audio.shape==(2,32,207)
        count=0
        for row,clip,asset in controls(tasks):
            req=request(clip,row)
            assert req['prompt']==row['prompt'] and req['num_frames']==124
            count+=1
        assert count==len(tasks)
        print('CPU input preflight OK',digest(packed),digest(audio))
    else:
        run()
