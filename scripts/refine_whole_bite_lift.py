"""Depth-conditioned fusion from an explicit flow-noised target-state rendering."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from foodstateedit.paired_exposure.core import explicit_scheduler, flow_state, accept_generated
from run_paired_exposure_a0 import runtime, encode, decode, VENDOR, MODEL
import probe_mld3_metal_conditioning as backend


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--cases',nargs='+',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[11,23]);p.add_argument('--sigmas',nargs='+',type=float)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--seed-from-metadata',action='store_true',help='Use appearance_seed for a prepared per-seed harmonization input.')
    p.add_argument('--projection',type=float,default=.45);p.add_argument('--control-scale',type=float,default=.7)
    p.add_argument('--shape-anchor',type=float,default=0.,help='Early low-frequency food-layout projection; leaves high-frequency material channels free.')
    p.add_argument('--shape-stop-sigma',type=float,default=.35)
    p.add_argument('--rgb-layout',type=float,default=0.,help='Periodic coarse RGB correction of predicted clean appearance, followed by VAE re-encoding.')
    p.add_argument('--cut-material-weight',type=float,default=.35,help='Relative coarse RGB constraint on inferred cut faces; observed exterior retains full weight.')
    p.add_argument('--fidelity-prompt',action='store_true')
    p.add_argument('--food-anchor',type=float,default=0.,help='Persistent soft food-identity projection; independent of the early global projection.')
    p.add_argument('--food-anchor-surface',choices=['all','observed'],default='observed')
    p.add_argument('--food-anchor-band',type=float,default=0.,help='Protect the food silhouette and its immediate contact context in latent space; pixels outside this band remain free.')
    p.add_argument('--target-reference',action='store_true',help='Expose the complete target-state RGB through native reference conditioning, in addition to the noisy latent and depth.')
    p.add_argument('--food-reference',action='store_true',help='Use only isolated target-state food as appearance reference, leaving the metal material unreferenced.')
    p.add_argument('--source-reference',action='store_true',help='Use the original photographed food crop as appearance reference; depth supplies its destination pose.')
    p.add_argument('--scene-reference',action='store_true',help='Use the picked portion and same-scene category instances to provide observed casing and cut-face appearance.')
    p.add_argument('--scene-style-reference',action='store_true',help='Use the completed photographed background and observed food crop for final photographic harmonization.')
    p.add_argument('--reference-resolution',type=int,default=512)
    p.add_argument('--contour-context',type=float,default=0.,help='Keep a narrow target-state food silhouette band visible to the inpainting conditioner; leave the interior appearance free.')
    p.add_argument('--metal-appearance',choices=['polished','satin'],default='polished')
    p.add_argument('--observed-context',action='store_true',help='Keep confident observed food RGB visible to the inpainting conditioner; generated food is still softly projected, not pasted back.')
    p.add_argument('--region',choices=['all','foreground','metal'],default='all')
    p.add_argument('--output-name',default='qwen_depth');args=p.parse_args()
    torch,Scheduler,Processor,VAE,Pipeline=runtime();backend.VENDOR=VENDOR;backend.MODELS=MODEL.parent
    pipe,_=backend.load_pipeline(resident=True);config=dict(pipe.scheduler.config)
    if args.rgb_layout:pipe._callback_tensor_inputs=list(dict.fromkeys(list(pipe._callback_tensor_inputs)+['noise_pred']))
    for case in args.cases:
        folder=args.root/case;proxy=np.asarray(Image.open(folder/'proxy.png').convert('RGB'))
        geometry=json.loads((folder/'geometry.json').read_text());material=geometry.get('material')
        cut=geometry.get('operation')=='edge_cut'
        starts=args.sigmas or [json.loads((folder/'geometry.json').read_text()).get('fusion_sigma',.9)]
        prompt=(folder/'prompt.txt').read_text()
        references=[Image.fromarray(proxy)] if args.target_reference else None
        background_reference=(folder/'background_reference.png').exists()
        if background_reference:
            references=[Image.open(folder/'background_reference.png').convert('RGB')]
            prompt='The reference is an actual nearby patch of the background ingredients exposed after removal. Match its small-piece texture, cooking state, colours and image scale in the edited region. '+prompt
        if args.food_reference:
            food_mask=np.asarray(Image.open(folder/'food_mask.png'))>127
            yy,xx=np.where(food_mask);margin=max(8,int(.2*max(np.ptp(xx),np.ptp(yy))))
            box=(max(0,xx.min()-margin),max(0,yy.min()-margin),min(proxy.shape[1],xx.max()+margin+1),min(proxy.shape[0],yy.max()+margin+1))
            alpha=np.clip(distance_transform_edt(food_mask)/1.5,0,1)
            isolated=np.uint8(proxy*alpha[...,None]+127*(1-alpha[...,None]))
            ref=Image.fromarray(isolated).crop(box);ref.save(folder/'food_reference.png');references=[ref]
            prompt='The isolated food in the reference supplies food identity and appearance only. Render the complete plate photograph described below; do not reproduce the neutral reference background. '+prompt
        if args.source_reference:
            references=[Image.open(folder/'appearance_reference.png').convert('RGB')]
            if material and (folder/'category_reference.png').exists():
                references.append(Image.open(folder/'category_reference.png').convert('RGB'))
                prompt='The first reference is the selected portion; the second shows its parent food for material evidence at a larger scale. Keep only the small depth-defined spoonful, not the whole reference object. '+prompt
            prompt='The reference shows the actual food before lifting. Preserve its specific observed surface, material texture and colour, while using the depth condition for the new pose on the spoon. Do not reproduce the reference background. '+prompt
        if args.scene_reference:
            references=[Image.open(folder/name).convert('RGB') for name in ['appearance_reference.png','category_reference.png']]
            prompt=('The first reference shows the actual selected sausage portion before lifting. The second shows cooked sausage from the SAME plate, including its photographed casing and visible cut faces. '
                'Use these real examples for the cooked interior colour, grain and surface. Keep the single lifted portion at the depth-conditioned pose and size. '
                'Only ONE piece is on the spoon; the additional reference pieces supply material examples, not additional objects. Do not reproduce the grey reference backgrounds. '+prompt)
        if args.scene_style_reference:
            references=[Image.open(folder/name).convert('RGB') for name in ['scene_style_reference.png','appearance_reference.png']]
            prompt=('The first reference supplies the camera appearance and room illumination from this exact photograph; the picked portion is already absent from that plate. '
                'The second reference supplies the actual cooked food appearance. The noisy target image and depth supply the final raised-spoon arrangement. '
                'Keep that target arrangement, while matching the ordinary photographic appearance of these references. Do not reproduce a reference image layout. '+prompt)
        if args.fidelity_prompt and material:
            prompt=('Keep the exact observed '+geometry.get('food_name','food')+' material. '+geometry.get('appearance_hint','')+' Newly visible surfaces: '+geometry.get('interior_hint','Infer only a plausible continuation of this food, not a meat filling.')+' Keep the food solid where appropriate, preserve individual grains or strands for those materials, and keep it supported on the spoon. No extra portion. ')+prompt
        elif args.fidelity_prompt:
            prompt=(('The spoon carries one compact bite freshly cut from the reference cooked sausage. Preserve its observed browned exterior. '
                'The depth-defined new cut faces expose a realistic cooked minced-meat interior with fine irregular grain; they are not covered in shiny outer casing. '
                'This is a solid fully filled bite: every cut face is dense cooked meat through its full thickness, with no hollow centre, empty casing, peeled skin or steel showing through the food. '
                'Use the reference for the cooking state and photographed exposure. Do not add another piece, raw pink meat, black char or invented grill marks. ') if cut else
                ('Faithfully photograph this SAME cooked food portion after its rigid lift. The reference is authoritative for its cooking state, surface colour and fine texture. '
                'Preserve the relative area of its browned outer skin and its existing cut surfaces. Do not turn a slice into a longer cylinder. '
                'Do not add a new cut end, grill marks, black charred patches, a different filling or an extra food piece. '
                'Keep the subtle photographed texture and ordinary exposure; no beauty-shot lighting or artificial sharpening. '))+prompt
        source=np.asarray(Image.open(folder/'source.png').convert('RGB'));h,w=source.shape[:2]
        domain=np.asarray(Image.open(folder/'domain.png'))>127
        fg=(np.asarray(Image.open(folder/'food_mask.png'))>127)|(np.asarray(Image.open(folder/'spoon_mask.png'))>127)
        old=np.asarray(Image.open(folder/'old_region.png'))>127
        if args.region in ('foreground','metal'):
            shadow=np.asarray(Image.open(folder/'shadow.png').convert('L'))>0
            domain=binary_dilation(fg,iterations=18)|shadow
            base=proxy
        else:base=source
        if args.region=='metal':
            food_mask=np.asarray(Image.open(folder/'food_mask.png'))>127
            metal_mask=np.asarray(Image.open(folder/'spoon_mask.png'))>127
            domain=binary_dilation(metal_mask,iterations=12)&~binary_dilation(food_mask,iterations=2)
            prompt=('Refine only the bare metal of this stainless steel teaspoon in a real photograph. '
                'Keep its exact outline and diagonal orientation. Keep the food and the rest of the photo exactly unchanged. '
                'The metal is polished neutral silver steel, with smooth physically coherent reflections of the surrounding scene, '
                'a thin rim, and realistic dark contact reflection next to the food. Match the camera exposure and focus. '
                'No wood, no bronze, no food texture on the metal, no hand, no new food or utensil.')
            if args.metal_appearance=='satin':
                prompt=('A used satin-finish stainless steel teaspoon in this ordinary food photograph. Refine only the exposed metal. '
                    'The steel has subdued broad highlights, soft grey reflections and very fine shallow wear, like real everyday flatware. '
                    'Keep its exact silhouette, diagonal pose, thin rim and concavity. Keep the food and photograph unchanged. '
                    'Match this photograph\'s illumination, camera focus and texture. '
                    'No mirror chrome, no harsh white glare, no black painted bowl, no wood, no plastic, no hand, no additional food.')
        condition_domain=domain.copy()
        if args.contour_context>0:
            target_food=np.asarray(Image.open(folder/'food_mask.png'))>127
            signed_distance=distance_transform_edt(target_food)-distance_transform_edt(~target_food)
            condition_domain[np.abs(signed_distance)<=args.contour_context]=False
        if args.observed_context:
            observed=np.asarray(Image.open(folder/'observed_food_mask.png'))>127
            condition_domain[distance_transform_edt(observed)>3]=False
        Image.fromarray(condition_domain.astype('uint8')*255).save(folder/(args.output_name+'_condition_mask.png'))
        prior,grid=encode(proxy,pipe,pipe.image_processor,Pipeline,torch,'cuda',torch.bfloat16)
        weights=np.maximum(fg.astype(float),old.astype(float)*.45)
        weight=torch.as_tensor(np.asarray(Image.fromarray(weights.astype('float32')).resize((grid[1],grid[0]),Image.Resampling.BOX)).copy(),device='cuda').reshape(1,-1,1)
        food=np.asarray(Image.open(folder/'food_mask.png'))>127
        food_weight=np.clip(distance_transform_edt(food)/6,0,1).astype('float32')
        if args.food_anchor_surface=='observed' and (folder/'observed_food_mask.png').exists():
            observed=np.asarray(Image.open(folder/'observed_food_mask.png'))>127
            confidence=.15+.85*np.clip(distance_transform_edt(observed)/4,0,1)
            food_weight*=confidence
        if args.food_anchor_band>0:
            # A VAE token spans both food and spoon. Protecting only the eroded
            # centre lets the denoiser invent peel/skin in the unanchored rim.
            # Include a tapered contact band rather than pasting food pixels.
            distance=distance_transform_edt(~food)
            contact_weight=np.clip(1-distance/args.food_anchor_band,0,1).astype('float32')
            food_weight=np.maximum(food_weight,contact_weight)
        food_weight=torch.as_tensor(np.asarray(Image.fromarray(food_weight).resize((grid[1],grid[0]),Image.Resampling.BOX)).copy(),device='cuda').reshape(1,-1,1)
        shape_mask=binary_dilation(food,iterations=12).astype('float32')
        rgb_mask=shape_mask
        if cut:
            observed=np.asarray(Image.open(folder/'observed_food_mask.png'))>127
            rgb_mask=np.maximum(args.cut_material_weight*shape_mask,binary_dilation(observed,iterations=3).astype('float32'))
        shape_weight=torch.as_tensor(np.asarray(Image.fromarray(shape_mask).resize((grid[1],grid[0]),Image.Resampling.BOX)).copy(),device='cuda').reshape(1,-1,1)
        def smooth_tokens(value):
            import torch.nn.functional as F
            channels=value.shape[-1]
            field=value.reshape(1,grid[0],grid[1],channels).permute(0,3,1,2)
            field=F.avg_pool2d(F.pad(field,(2,2,2,2),mode='replicate'),5,stride=1)
            return field.permute(0,2,3,1).reshape_as(value)
        case_seeds=[json.loads((folder/'geometry.json').read_text())['appearance_seed']] if args.seed_from_metadata else args.seeds
        for seed in case_seeds:
            noise=torch.randn(prior.shape,generator=torch.Generator('cuda').manual_seed(seed),device='cuda',dtype=prior.dtype)
            for sigma in starts:
                out=folder/args.output_name/f'sigma{sigma:g}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
                pipe.scheduler,sigmas,schedule=explicit_scheduler(Scheduler,config,prior.shape[1],sigma,'cuda',steps=args.steps)
                layout_steps={round(k*(args.steps-1)/39) for k in (8,12,16,20,24)}
                trace=[]
                def callback(pipeline,index,timestep,values):
                    canonical_index=index*39/(args.steps-1)
                    strength=args.projection*max(0,1-canonical_index/12)**2
                    next_sigma=float(pipeline.scheduler.sigmas[index+1])
                    current=values['latents']
                    food_strength=args.food_anchor*(1-.5*canonical_index/39)
                    coefficient=torch.maximum(strength*weight,food_strength*food_weight)
                    # Preserve approximate projection dose as Euler intervals
                    # grow; early layout stays early at every sampling budget.
                    if args.steps!=40:coefficient=1-(1-coefficient).pow(40/args.steps)
                    delta=coefficient*(flow_state(prior,noise,next_sigma).float()-current.float())
                    shape_strength=args.shape_anchor*max(0.,min(1.,(next_sigma-args.shape_stop_sigma)/.25))
                    if shape_strength:
                        residual=flow_state(prior,noise,next_sigma).float()-current.float()-delta
                        delta+=shape_strength*shape_weight*smooth_tokens(residual)
                    rgb_layout_step=False
                    if args.rgb_layout and index in layout_steps:
                        # Spatial filtering VAE channels does not correspond to
                        # image frequency. Correct the predicted clean RGB, then
                        # return its codec-consistent residual to the flow state.
                        clean=(current.float()-next_sigma*values['noise_pred'].float()).to(current.dtype)
                        predicted=np.asarray(decode(clean,pipeline,pipeline.image_processor,Pipeline,torch,w,h).convert('RGB')).astype(float)
                        coarse=gaussian_filter(proxy.astype(float)-predicted,(max(w,h)/48,max(w,h)/48,0))
                        layout=np.clip(coarse,-70,70)*rgb_mask[...,None]*args.rgb_layout
                        corrected=np.uint8(np.clip(predicted+layout,0,255))
                        encoded,_=encode(corrected,pipeline,pipeline.image_processor,Pipeline,torch,'cuda',current.dtype)
                        roundtrip,_=encode(np.uint8(predicted),pipeline,pipeline.image_processor,Pipeline,torch,'cuda',current.dtype)
                        delta+=(1-next_sigma)*(encoded.float()-roundtrip.float())*shape_weight
                        rgb_layout_step=True
                    values['latents']=(current.float()+delta).to(current.dtype)
                    trace.append(dict(step=index,sigma=next_sigma,strength=strength,food_strength=food_strength,shape_strength=shape_strength,rgb_layout_step=rgb_layout_step))
                    return values
                started=time.monotonic()
                negative=(folder/'negative_prompt.txt').read_text()
                if args.fidelity_prompt and not material:
                    negative+=', added grill marks, burnt stripes, raw pink filling, extra food piece, oversharpened food, studio lighting'
                    if not cut:negative+=', extra cut face'
                    else:negative+=', hollow sausage, empty casing, peeled skin, hollow centre, metal inside meat, holes in food'
                with torch.inference_mode():
                    raw=pipe(prompt=prompt,negative_prompt=negative,
                        image=Image.fromarray(proxy),mask_image=Image.fromarray(condition_domain.astype('uint8')*255).convert('RGB'),
                        reference_images=references,reference_resolution=args.reference_resolution,
                        control_image=Image.open(folder/'depth.png').convert('RGB'),
                        control_context_scale=args.control_scale,true_cfg_scale=3.,height=h,width=w,num_inference_steps=args.steps,
                        sigmas=sigmas,generator=torch.Generator('cuda').manual_seed(seed),latents=flow_state(prior,noise,sigma),
                        callback_on_step_end=callback,callback_on_step_end_tensor_inputs=['latents','noise_pred'] if args.rgb_layout else ['latents'],use_kv_cache=False).images[0].convert('RGB')
                raw.save(out/'raw.png');final,alpha=accept_generated(base,np.asarray(raw),domain)
                Image.fromarray(final).save(out/'final.png')
                record=dict(case=case,seed=seed,sigma=sigma,projection=args.projection,food_anchor=args.food_anchor,food_anchor_surface=args.food_anchor_surface,food_anchor_band=args.food_anchor_band,target_reference=args.target_reference,food_reference=args.food_reference,observed_context=args.observed_context,condition_mask_pixels=int(condition_domain.sum()),control_scale=args.control_scale,region=args.region,
                    prompt=prompt,channels=['explicit target-state noisy initial latent','target-state depth ControlNet','masked RGB outside edit']+(['complete target-state native RGB reference'] if args.target_reference else [])+(['isolated target-state food appearance reference'] if args.food_reference else [])+(['original photographed food appearance reference'] if args.source_reference else [])+(['completed photographed background for scene appearance','original isolated food crop'] if args.scene_style_reference else []),
                    source_reference=args.source_reference,scene_reference=args.scene_reference,scene_style_reference=args.scene_style_reference,reference_resolution=args.reference_resolution,contour_context_pixels=args.contour_context,metal_appearance=args.metal_appearance,
                    background_reference=background_reference,
                    shape_anchor=args.shape_anchor,shape_stop_sigma=args.shape_stop_sigma,shape_filter='5x5 latent-token mean; food plus 12-pixel contact band; disabled in late denoising',
                    rgb_layout=args.rgb_layout,rgb_layout_steps=[8,12,16,20,24] if args.rgb_layout else [],
                    rgb_layout_surface=f'Observed exterior at full strength; solid hidden material at {args.cut_material_weight:g} strength' if cut else 'Full food shape and contact band',
                    cut_material_weight=args.cut_material_weight if cut else None,
                    fidelity_prompt=args.fidelity_prompt,negative_prompt=negative,
                    appearance_reference_origin='Completed photographed background and original isolated food crop' if args.scene_style_reference else ('Picked portion plus same-photo category instances' if args.scene_reference else ('Original input crop' if args.source_reference else ('Transported food crop' if args.food_reference else None))),
                    protected='Outside edit domain uses the completed target-state canvas for foreground mode, original photo for all mode. Generated food interior is not replaced.',
                    schedule=schedule,projection_trace=trace,seconds=time.monotonic()-started)
                (out/'result.json').write_text(json.dumps(record,indent=2));print(json.dumps({'completed':str(out),'seconds':record['seconds']}),flush=True)


if __name__=='__main__':main()
