"""One-sided chroma constraint on a flow model's clean prediction, before its ODE update."""
from hashlib import sha256
from pathlib import Path
import json
import torch
import torch.nn.functional as F


def limited_chroma(rgb,control,weight):
    """sRGB in [-1,1]. Keep luma and the model's texture. A grey input stays grey."""
    assert rgb.shape==control.shape and rgb.shape[0]==3 and weight.shape==rgb.shape[1:]
    assert rgb.dtype==control.dtype==weight.dtype==torch.float32
    assert rgb.device==control.device==weight.device
    def chroma(v):
        return v-(.299*v[0]+.587*v[1]+.114*v[2])[None]
    # Projection onto a line segment with an isotropic tolerance around it.
    a=chroma(rgb)
    b=chroma(control)
    ratio=((a*b).sum(0)/b.square().sum(0).clamp_min(1.e-9)).clamp(0.,1.15)
    residual=a-b*ratio
    gap=residual.square().sum(0).sqrt()
    remove=(1.-(14./255)/gap.clamp_min(1.e-9)).clamp_min(0.)
    direction=-weight*remove*residual
    # Keep the hue correction in gamut by scaling all three channels together.
    margin=1.-direction.sign()*rgb
    rate=(margin/direction.abs().clamp_min(1.e-9)).amin(0).clamp(0.,1.)
    delta=rate*direction
    changed=rgb+delta
    luma_err=(.299*delta[0]+.587*delta[1]+.114*delta[2]).abs().max()
    assert luma_err<2.e-6 and torch.isfinite(changed).all() and changed.abs().max()<=1.000001
    return changed.clamp(-1,1),float(luma_err)


def weights(labels,footprint):
    n,h,w=labels.shape
    assert n in (33,65) and (h,w)==(480,640) and labels.dtype==torch.uint8
    assert footprint.shape==(h,w) and footprint.dtype==torch.bool and footprint.any()
    assert labels.device==footprint.device and set(labels.unique().tolist())=={0,1,2}
    # The visible tool and load plus a narrow halo and the exposed plate.
    roi=(labels>0)|footprint[None]
    roi[0]=False
    mask=F.max_pool2d(roi.float().unsqueeze(1),13,1,6)
    band=F.avg_pool2d(mask,9,1,4,count_include_pad=False).squeeze(1)
    # Causal Wan VAE cell t sees pixel frames 4t-3 through 4t.
    latent=F.max_pool3d(band[None,None,1:],(4,8,8),stride=(4,8,8))
    latent=F.avg_pool3d(latent,(1,3,3),1,(0,1,1),count_include_pad=False)[0,0]
    assert latent.shape==((n-1)//4,60,80) and latent.amax((1,2)).min()>0
    assert not band[0].any() and 0<float((latent>0).float().mean())<.6
    return band,latent


def sample_constrained(backend,rgb,masks,ref,labels,target,prompt,options,logdir,mode,tracks):
    """A single process-local UniPC intervention. Leave the last solver call unconstrained."""
    import wan.utils.fm_solvers_unipc as unipc
    import wan.modules.vae as vae_module
    import vace.models.wan.wan_vace as vace
    from .pickup_surface import transport_prediction
    assert mode in ('cone','surface') and (mode=='surface')==bool(tracks)
    S=unipc.FlowUniPCMultistepScheduler
    assert S is vace.FlowUniPCMultistepScheduler
    hashes=[sha256(Path(module.__file__).read_bytes()).hexdigest() for module in (unipc,vae_module)]
    assert hashes==['41c29ab344cb7ef8e5ba735dee0d4aa66f0e8f50e52b280ec71f9af63763d513',
                    'cbc027878889f5a025a6ffe54ab9666a694fb5cd59769eee6e6e0841f020699f']
    n=options['frame_num']
    assert options['sampling_steps']==20 and options['sample_solver']=='unipc'
    assert rgb.shape==(3,n,480,640) and rgb.device==labels.device==backend.device
    assert rgb.dtype==backend.vae.dtype==torch.float32 and backend.vae_stride==(4,8,8)
    band,gate=weights(labels,target)
    original=S.convert_model_output
    seen=[]
    telemetry=[]
    selected=(13,14,15,16,17,18)

    @torch.no_grad()
    def constrain(solver,model_output,*,sample):
        x0=original(solver,model_output,sample=sample)
        i=solver.step_index
        assert i==len(seen) and solver.num_inference_steps==20
        assert solver.predict_x0 and solver.config.prediction_type=='flow_prediction'
        assert x0.shape==sample.shape==model_output.shape==(1,16,2+(n-1)//4,60,80)
        assert x0.device==rgb.device and x0.dtype==torch.float32
        seen.append(i)
        if i not in selected:
            return x0
        with torch.autocast('cuda',enabled=False):
            # Exclude both the leading photograph reference and the causal frame-0 cell.
            clean=x0[0,:,1:]
            x=backend.vae.decode([clean])[0]
            assert x.shape==rgb.shape and x.dtype==torch.float32
            revised,dy=limited_chroma(x,rgb,band)
            delta_rgb=float((revised-x).abs().mean())
            assert torch.equal(revised[:,0],x[:,0]) and delta_rgb>0
            extra={}
            if mode=='surface':
                adjusted,extra=transport_prediction(revised,rgb,tracks)
                assert extra['updated_rgb_pixels']>0
                e1,ec,e0=backend.vae.encode([adjusted,revised,x])
                assert ec.shape==e1.shape and ec.dtype==x0.dtype
            else:
                e1,e0=backend.vae.encode([revised,x])
            assert e1.shape==e0.shape==clean.shape and e1.dtype==e0.dtype==x0.dtype
            sigma=float(solver.sigmas[i])
            assert 0.<sigma<1.
            result=x0.clone()
            strength=(.70+.26*(1.-sigma))*gate
            result[0,:,2:]+=strength*(e1[:,1:]-e0[:,1:])
            if mode=='surface':
                cone_only=x0[0,:,2:]+strength*(ec[:,1:]-e0[:,1:])
                applied=(result[0,:,2:]-cone_only).abs()
                extra.update(track_delta_l1=float(applied.mean()),
                             track_sites=int((applied.sum(0)>0).sum()))
                if extra['track_sites']==0 or not torch.isfinite(applied).all() or extra['track_delta_l1']<=0:
                    raise RuntimeError(f'No visible-track contribution at solver step {i}')
            assert torch.equal(result[:,:,:2],x0[:,:,:2])
            difference=(result-x0).abs()
            loc=difference[0,:,2:].mean(0)
            support=loc>0
            assert not torch.any(support&(gate==0))
            l1=float(difference.mean())
            count=int(support.count_nonzero())
            if count==0 or not torch.isfinite(difference).all() or l1<=0.:
                raise RuntimeError(f'No finite x0 change at solver step {i}, n={count}, L1={l1}')
            row=dict(step=i,layer='FlowUniPC.convert_model_output',sigma=sigma,changed_latent_sites=count,
                     delta_l1=l1,local_l1=float(loc[support].mean()),rgb_proposal_l1=delta_rgb,
                     mode=mode,cone_luma_error_max=dy,**extra)
            print('actual projection',json.dumps(row),flush=True)
            telemetry.append(row)
            return result

    S.convert_model_output=constrain
    generated=backend.generate(prompt,[rgb],[masks],[[ref]],**options)
    S.convert_model_output=original
    if seen!=list(range(20)) or [r['step'] for r in telemetry]!=list(selected):
        raise RuntimeError(f'Incorrect solver visits: {seen}, changed={telemetry}')
    counts=dict(solver_calls=len(seen),solver_methods=1,transformer_layers_modified=0,updates=len(telemetry),
                step_numbering='zero-based',final_step_free=True,solver_and_vae_sha256=hashes,history=telemetry)
    with (logdir/'chroma.json').open('x') as fp:
        json.dump(counts,fp,indent=2,allow_nan=False)
    print('intervention',counts['solver_calls'],'calls',counts['updates'],'nonzero changes',flush=True)
    return generated
