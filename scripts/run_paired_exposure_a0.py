"""A0 real-codec channel audit, and paired-photo-assisted source-only denoising.

CPU and GPU audits use a labelled artificial color intervention; neither counts
as a real before/after experiment. The real-pair run requires a registered
real-capture manifest. No food constructor or automatic bite selection is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodstateedit.paired_exposure.core import (
    accept_generated, explicit_scheduler, flow_state, paired_canvas,
    projection_weights, seam_perturbation,
)

VENDOR = Path(os.environ.get('FOODSTATEEDIT_QWEN21_RUNTIME',
    '/mnt/tmp/guo-z_first_bite_structure_20260930_runtime')) / 'vendor'
MODEL = Path(os.environ.get('FOODSTATEEDIT_QWEN21_MODELS',
    '/mnt/tmp/guo-z_first_bite_structure_20260930_models')) / 'qwen-image-2.1'
PROMPT = ('A natural photograph of the same remaining meal and plate after one edge portion '
          'has been removed. Preserve the missing portion and the exposed plate or existing '
          'cut surface. Integrate only local appearance and contact shading. Keep the camera, '
          'remaining food and background unchanged. No utensil or hand in this source-only view.')
NEGATIVE = 'refilled food, extra ingredient, utensil, hand, person, text, flat painted patch, black hole'


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(value):
    return hashlib.sha256(value.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def resize_inputs(before, mask, longest, after=None):
    size = tuple(max(32, round(v * longest / max(before.size) / 32) * 32) for v in before.size)
    original_size = before.size
    if mask.size != original_size or (after is not None and after.size != original_size):
        raise ValueError('Before, registered after, and operation mask must have equal dimensions.')
    source = np.asarray(before.convert('RGB').resize(size, Image.Resampling.LANCZOS)).copy()
    region = np.asarray(mask.convert('L').resize(size, Image.Resampling.NEAREST)) >= 128
    if not region.any():
        raise ValueError('Operation mask is empty at model resolution.')
    target = None if after is None else np.asarray(after.convert('RGB').resize(size, Image.Resampling.LANCZOS)).copy()
    return source, region, target


def runtime():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false', VIDEOX_ATTENTION_TYPE='SDPA', OMP_NUM_THREADS='4')
    sys.path.insert(0, str(VENDOR))
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.image_processor import VaeImageProcessor
    from videox_fun.models import AutoencoderKLQwenImage21
    from videox_fun.pipeline.pipeline_qwenimage21_reference_control import QwenImage21ControlPipeline
    torch.set_num_threads(4)
    return torch, FlowMatchEulerDiscreteScheduler, VaeImageProcessor, AutoencoderKLQwenImage21, QwenImage21ControlPipeline


def encode(rgb, handle, processor, pipeline_class, torch, device, dtype):
    tensor = processor.preprocess(Image.fromarray(rgb), height=rgb.shape[0], width=rgb.shape[1]).to(device, dtype)
    rgba = torch.cat([tensor, torch.ones_like(tensor[:, :1])], dim=1).unsqueeze(2)
    with torch.inference_mode():
        grid = pipeline_class._encode_vae_image(handle, rgba, torch.Generator(device).manual_seed(41))
    packed = pipeline_class._pack_latents(grid, 1, grid.shape[1], grid.shape[-2], grid.shape[-1])
    return packed, grid.shape[-2:]


def decode(prior, handle, processor, pipeline_class, torch, width, height):
    grid = pipeline_class._unpack_latents(prior, height, width, 16)
    mean = torch.tensor(handle.vae.config.latents_mean, device=grid.device, dtype=grid.dtype).view(1, -1, 1, 1, 1)
    std = torch.tensor(handle.vae.config.latents_std, device=grid.device, dtype=grid.dtype).view(1, -1, 1, 1, 1)
    with torch.inference_mode():
        decoded = handle.vae.decode(grid * std + mean, return_dict=False)[0][:, :, 0]
    return processor.postprocess(decoded, output_type='pil')[0]


def channel_audit(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    torch, Scheduler, Processor, VAE, Pipeline = runtime()
    source, operation, _ = resize_inputs(Image.open(args.source), Image.open(args.mask), args.resolution)
    a = source.copy(); b = source.copy()
    a[operation] = [185, 65, 40]; b[operation] = [35, 110, 200]
    for name, value in [('source', source), ('technical_A', a), ('technical_B', b)]:
        Image.fromarray(value).save(args.output / (name + '.png'))
    Image.fromarray(operation.astype(np.uint8) * 255).save(args.output / 'operation_mask.png')
    write(args.output/'status.json', {'status': 'loading_cpu_vae', 'not_a_real_removal_pair': True})
    print('Loading only the VAE on CPU; no transformer or text-encoder weights.', flush=True)
    vae = VAE.from_pretrained(str(MODEL), subfolder='vae', torch_dtype=torch.float32, local_files_only=True).eval()
    handle = SimpleNamespace(vae=vae, latent_channels=vae.config.z_dim, vae_scale_factor=16)
    processor = Processor(vae_scale_factor=16, vae_latent_channels=vae.config.z_dim)
    pa, shape = encode(a, handle, processor, Pipeline, torch, 'cpu', torch.float32)
    pb, _ = encode(b, handle, processor, Pipeline, torch, 'cpu', torch.float32)
    difference = float((pa - pb).abs().max())
    assert difference > 0
    # Execute the actual vendor's RGB-zeroing expression before VAE encoding.
    ma = processor.preprocess(Image.fromarray(a)) * torch.from_numpy(~operation)[None, None]
    mb = processor.preprocess(Image.fromarray(b)) * torch.from_numpy(~operation)[None, None]
    assert torch.equal(ma, mb)
    generator = torch.Generator('cpu').manual_seed(41)
    noise = torch.randn(pa.shape, generator=generator)
    config = json.loads((MODEL/'scheduler/scheduler_config.json').read_text())
    schedules = []
    for start in [.25, .5, .75, 1.]:
        scheduler, sigmas, record = explicit_scheduler(Scheduler, config, pa.shape[1], start)
        actual_start = float(scheduler.sigmas[0])
        za, zb = flow_state(pa, noise, actual_start), flow_state(pb, noise, actual_start)
        got, refs = Pipeline.prepare_latents(handle, None, 1, pa.shape[-1], a.shape[0], a.shape[1],
                                             torch.float32, 'cpu', generator, latents=za)
        assert refs is None and torch.equal(got, za)
        torch.testing.assert_close(za - zb, (1 - actual_start) * (pa - pb), rtol=2e-5, atol=2e-6)
        if start == 1:
            assert torch.equal(za, zb) and torch.equal(za, noise)
        # Real Euler scheduler steps, zero vector field: tests scheduling, not model behavior.
        z = za.clone()
        scheduler.set_begin_index(0)
        for timestep in scheduler.timesteps:
            z = scheduler.step(torch.zeros_like(z), timestep, z, return_dict=False)[0]
        assert torch.equal(z, za)
        record.update(initial_A_sha256=tensor_sha(za), initial_B_sha256=tensor_sha(zb),
                      initial_A_B_max_difference=float((za-zb).abs().max()),
                      vendor_prepare_latents_preserves_input=True, zero_field_euler_updates=40)
        schedules.append(record)
    decoded = decode(pa, handle, processor, Pipeline, torch, a.shape[1], a.shape[0])
    decoded.save(args.output/'technical_A_vae_roundtrip.png')
    rgb = np.asarray(decoded.convert('RGB'))
    report = dict(status='codec_and_scheduler_checks_passed', pair_kind='technical_color_intervention',
        real_before_after_experiment=False, transformer_forward_executed=False,
        device='cpu', dtype='float32', dimensions=[a.shape[1], a.shape[0]],
        masked_RGB_A_B_identical=True, encoded_prior_A_B_max_difference=difference,
        prior_A_sha256=tensor_sha(pa), prior_B_sha256=tensor_sha(pb), noise_sha256=tensor_sha(noise),
        reference_images_enabled=False, control_image_enabled=False,
        projection_weights={m: projection_weights(m).tolist() for m in ['none','early','late']},
        source_sha256=sha(args.source), mask_sha256=sha(args.mask), schedules=schedules,
        VAE_roundtrip_RGB_MAE=float(np.abs(rgb.astype(float)-a).mean()),
        limitation='No real paired photos and no diffusion transformer were evaluated. GPU/bfloat16 forward audit is separate.')
    write(args.output/'channel_audit.json', report)
    write(args.output/'status.json', {'status':report['status']})
    print(json.dumps({k:report[k] for k in ['status','device','masked_RGB_A_B_identical','encoded_prior_A_B_max_difference','VAE_roundtrip_RGB_MAE']}), flush=True)


def run_pair(args, loaded_pipeline=None):
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    real_pair = manifest['pair_kind'] in ['real_capture', 'real_capture_reverse_addition']
    technical_probe = args.mode == 'gpu-audit' and manifest['pair_kind'] == 'technical_color_intervention'
    if not technical_probe and (not real_pair or not manifest['registration_reviewed']):
        raise ValueError('A1 requires reviewed registered real captures; use audit for technical fixtures.')
    paths = {k:(args.manifest.parent/manifest[k]).resolve() for k in ['before','after_source_only','operation_mask']}
    source, operation, after = resize_inputs(Image.open(paths['before']), Image.open(paths['operation_mask']),
                                           args.resolution, Image.open(paths['after_source_only']))
    canvas = paired_canvas(source, after, operation)
    perturbation = None
    if args.perturb_seam:
        clean_canvas = canvas.copy()
        canvas, band = seam_perturbation(canvas, operation)
        Image.fromarray(band.astype(np.uint8)*255).save(args.output/'perturbation_band.png')
        rgb = clean_canvas.astype(np.float32)/255
        linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        perturbation = dict(band_pixels=int(band.sum()), clipped_channels=int((linear[band]*1.10>1).sum()),
            effective_band_rgb_mae=float(np.abs(canvas.astype(float)-clean_canvas).mean(axis=2)[band].mean()))
    for name, value in [('source',source),('registered_after',after),('initial_canvas',canvas)]:
        Image.fromarray(value).save(args.output/(name+'.png'))
    Image.fromarray(operation.astype(np.uint8)*255).save(args.output/'operation_mask.png')
    # Do not compete with an already occupied GPU or alter anyone else's job.
    import subprocess
    gpu_state = subprocess.check_output(['nvidia-smi',f'--id={args.gpu}',
        '--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    free, busy = [int(v.strip()) for v in gpu_state.split(',')]
    if loaded_pipeline is None and (free < 44000 or busy > 5):
        raise RuntimeError(f'GPU {args.gpu} is occupied: free={free} MiB, utilization={busy}%.')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch, Scheduler, _, _, Pipeline = runtime()
    import probe_mld3_metal_conditioning as backend
    backend.VENDOR = VENDOR
    backend.MODELS = MODEL.parent
    write(args.output/'status.json', {'status':'loading_model' if loaded_pipeline is None else 'reusing_model'})
    if loaded_pipeline is None:
        pipe, adapter = backend.load_pipeline()
        original_config = dict(pipe.scheduler.config)
    else:
        pipe, adapter, original_config = loaded_pipeline
    device = torch.device('cuda'); dtype = torch.bfloat16
    prior, shape = encode(canvas, pipe, pipe.image_processor, Pipeline, torch, device, dtype)
    decode(prior, pipe, pipe.image_processor, Pipeline, torch, source.shape[1], source.shape[0]).save(args.output/'vae_roundtrip.png')
    weight = torch.from_numpy(operation.astype(np.float32))[None,None].to(device)
    weight = torch.nn.functional.interpolate(weight, size=shape, mode='area').flatten(2).transpose(1,2)
    common = dict(case_id=manifest['case_id'], input_sha256={k:sha(p) for k,p in paths.items()},
                  mask_source=manifest['mask_source'], paired_annotation_assisted=real_pair,
                  pair_kind=manifest['pair_kind'], real_before_after_experiment=real_pair,
                  actual_photographed_removal=manifest.get('actual_photographed_removal',real_pair),
                  dataset=manifest.get('dataset'), scene_group=manifest.get('scene_group'),
                  references=None, control_image=None, adapter=adapter,
                  true_cfg_scale=3., control_context_scale=.7, steps=40,
                  prompt=PROMPT, negative_prompt=NEGATIVE,
                  perturb_seam=args.perturb_seam, perturbation=perturbation,
                  dimensions=[source.shape[1],source.shape[0]])
    write(args.output/'protocol.json', common)
    for start in args.sigma_start:
        for seed in args.seeds:
            noise = torch.randn(prior.shape, generator=torch.Generator(device).manual_seed(seed), device=device, dtype=dtype)
            for mode in args.projection:
                out=args.output/f'sigma_{start:g}_{mode}_seed_{seed}';out.mkdir()
                pipe.scheduler, sigmas, schedule = explicit_scheduler(Scheduler, original_config, prior.shape[1], start, device)
                initial = flow_state(prior, noise, float(pipe.scheduler.sigmas[0]))
                strengths = projection_weights(mode); trace=[]; first={}
                def capture(module, inputs, kwargs):
                    if first:
                        return
                    actual=kwargs['hidden_states']
                    torch.testing.assert_close(actual, initial, rtol=0, atol=0)
                    actual_sigmas=pipe.scheduler.sigmas.detach().float().cpu().numpy()
                    np.testing.assert_allclose(actual_sigmas, schedule['actual_sigmas'],rtol=2e-6,atol=1e-7)
                    first.update(initial_matches_transformer=True, hidden_states_sha256=tensor_sha(actual),
                                 timestep=float(kwargs['timestep'][0]), control_context_sha256=tensor_sha(kwargs['control_context']))
                    write(out/'first_transformer_input.json', first)
                hook=pipe.transformer.register_forward_pre_hook(capture,with_kwargs=True)
                def callback(pipeline, index, timestep, values):
                    latent=values['latents'];sigma=float(pipeline.scheduler.sigmas[index+1])
                    delta=strengths[index]*weight*(flow_state(prior,noise,sigma).float()-latent.float())
                    values['latents']=(latent.float()+delta).to(latent.dtype)
                    trace.append(dict(step=index,sigma_next=sigma,strength=float(strengths[index]),
                                      correction_rms=float(delta.square().mean().sqrt())))
                    write(args.output/'status.json',dict(status='denoising',job=out.name,step=index))
                    return values
                write(out/'request.json',dict(**common,seed=seed,sigma_start=start,projection=mode,schedule=schedule,
                    initial_sha256=tensor_sha(initial),prior_sha256=tensor_sha(prior),noise_sha256=tensor_sha(noise)))
                started=time.monotonic()
                try:
                    with torch.inference_mode():
                        raw=pipe(prompt=PROMPT,negative_prompt=NEGATIVE,image=Image.fromarray(source),
                            mask_image=Image.fromarray(operation.astype(np.uint8)*255).convert('RGB'),
                            reference_images=None,control_image=None,control_context_scale=.7,true_cfg_scale=3.,
                            height=source.shape[0],width=source.shape[1],num_inference_steps=40,sigmas=sigmas,
                            generator=torch.Generator(device).manual_seed(seed),latents=initial,
                            callback_on_step_end=callback,use_kv_cache=False).images[0]
                finally:
                    hook.remove()
                assert first.get('initial_matches_transformer') and len(trace) == 40
                raw.save(out/'raw.png')
                generated=np.asarray(raw.convert('RGB'))
                final,alpha=accept_generated(source,generated,operation)
                Image.fromarray(final).save(out/'final.png')
                write(out/'result.json',dict(seconds=time.monotonic()-started,steps=trace,
                    first_transformer_input=first,conditioning_audit=pipe.last_conditioning_audit,
                    changed_outside_operation=int(np.any(final!=source,axis=-1)[~operation].sum()),
                    final_equals_generated_in_core=bool(np.array_equal(final[alpha==1],generated[alpha==1])),
                    raw_sha256=sha(out/'raw.png'),final_sha256=sha(out/'final.png'),visual_success='unreviewed'))
    write(args.output/'status.json',dict(status='gpu_pipeline_smoke_passed' if technical_probe else
        'generation_complete_visual_review_pending', real_before_after_experiment=real_pair))
    return pipe, adapter, original_config


def gpu_audit(args):
    """One full GPU denoising call with an explicitly artificial interior probe."""
    source, operation, _ = resize_inputs(Image.open(args.source), Image.open(args.mask), args.resolution)
    target = source.copy(); target[operation] = [185, 65, 40]
    fixture = args.output/'technical_fixture'; fixture.mkdir()
    Image.fromarray(source).save(fixture/'before.png')
    Image.fromarray(target).save(fixture/'technical_after.png')
    Image.fromarray(operation.astype(np.uint8)*255).save(fixture/'operation_mask.png')
    args.manifest = fixture/'manifest.json'
    write(args.manifest, dict(case_id='technical_gpu_channel_probe',
        pair_kind='technical_color_intervention', registration_reviewed=False,
        before='before.png', after_source_only='technical_after.png', operation_mask='operation_mask.png',
        mask_source='existing_technical_mask_not_real_after_annotation',
        limitation='Artificial color intervention; not a real food-removal pair or visual-quality evaluation.'))
    run_pair(args)
    print((args.output/'status.json').read_text(encoding='utf-8'), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['audit','gpu-audit','run'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path);parser.add_argument('--mask',type=Path)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--resolution',type=int)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--sigma-start',type=float,nargs='+')
    parser.add_argument('--projection',choices=['none','early','late'],nargs='+')
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--perturb-seam',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    if args.resolution is None:args.resolution=1024 if args.mode=='run' else 256
    if args.sigma_start is None:args.sigma_start=[.25,.5,.75,1.] if args.mode=='run' else [.5]
    if args.projection is None:args.projection=['none','early','late'] if args.mode=='run' else ['early']
    if args.seeds is None:args.seeds=[11,23,41,67,89] if args.mode=='run' else [41]
    os.environ['MPLCONFIGDIR']=str(args.output/'matplotlib_cache')
    write(args.output/'entry.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        model_path=str(MODEL), vendor_path=str(VENDOR),
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'foodstateedit/paired_exposure/core.py',
            ROOT/'scripts/probe_mld3_metal_conditioning.py']},
        vendor_sha256=sha(VENDOR/'videox_fun/pipeline/pipeline_qwenimage21_reference_control.py'),
        scheduler_config_sha256=sha(MODEL/'scheduler/scheduler_config.json')))
    try:
        {'audit':channel_audit, 'gpu-audit':gpu_audit, 'run':run_pair}[args.mode](args)
    except Exception as exc:
        write(args.output/'status.json',dict(status='technical_failure',error=repr(exc)))
        raise


if __name__=='__main__':main()
