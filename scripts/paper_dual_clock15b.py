"""Time-to-Move dual clock adapted to Wan2.1 VACE / UniPC, not Wan2.2 I2V."""
import torch
from pathlib import Path
from hashlib import sha256

def nearest_mask(binary):
    assert binary.shape==(65,480,640) and binary.dtype==torch.uint8 and int(binary.max())==1
    # Wan samples frame 0 followed by the first frame of each four-frame group.
    mask=torch.cat((binary[:1],binary[1::4]))[:,::8,::8].bool()
    assert mask.shape==(17,60,80) and mask.flatten(1).any(1).all()
    return mask

def solver(dev):
    import importlib.util
    path=Path('/host/space0/guo-z/Wan2.1/wan/utils/fm_solvers_unipc.py')
    assert sha256(path.read_bytes()).hexdigest()=='41c29ab344cb7ef8e5ba735dee0d4aa66f0e8f50e52b280ec71f9af63763d513'
    source=importlib.util.spec_from_file_location('wan_flow_unipc15',path)
    module=importlib.util.module_from_spec(source)
    source.loader.exec_module(module)
    obj=module.FlowUniPCMultistepScheduler(num_train_timesteps=1000,shift=1,use_dynamic_shifting=False)
    obj.set_timesteps(20,device=dev,shift=5)
    obj.set_begin_index(1)
    assert obj.timesteps.shape==(20,) and obj.timesteps.dtype==torch.int64
    assert obj.sigmas.shape==(21,) and (obj.sigmas[:-1]>obj.sigmas[1:]).all()
    return obj

@torch.no_grad()
def dual_clock(net,prompt,signal,mask,ref,binary):
    dev=net.device
    assert net.rank==0 and not net.t5_cpu and net.sp_size==1 and net.num_train_timesteps==1000
    assert signal.shape==(3,65,480,640) and signal.device==dev and signal.dtype==torch.float32
    assert torch.equal(ref,signal[:,:1]) and mask.shape==(1,65,480,640)
    assert not mask[:,0].any() and torch.all(mask[:,1:]==1)
    net.text_encoder.model.to(dev)
    pos=net.text_encoder([prompt],dev)
    neg=net.text_encoder([net.sample_neg_prompt],dev)
    empty=torch.zeros_like(signal)
    empty[:,:1]=ref
    z=net.vace_latent(net.vace_encode_frames([empty],[[ref]],masks=[mask]),net.vace_encode_masks([mask],[[ref]]))
    assert z[0].shape==(96,18,60,80) and z[0].device==dev
    target=net.vae.encode([signal])[0]
    assert target.shape==(16,17,60,80) and target.dtype==torch.float32 and target.device==dev
    fg=nearest_mask(binary).to(dev)
    n=int(fg.sum())
    sched=solver(dev)
    rng=torch.Generator(device=dev).manual_seed(11)
    noise=torch.randn(16,18,60,80,dtype=torch.float32,device=dev,generator=rng)
    log=[]
    def project(x,idx,region):
        sigma=float(sched.sigmas[idx])
        y=x.clone()
        proposal=(1-sigma)*target+sigma*noise[:,1:]
        y[:,1:]=torch.where(region[None],proposal,x[:,1:])
        diff=(y-x).abs()
        local=diff[:,1:][:,region].mean().item()
        count=int(region.sum())
        assert x.dtype==y.dtype==torch.float32 and y.device==dev
        assert count>0 and local>0 and torch.isfinite(diff).all() and not diff[:,0].any()
        assert int((diff[:,1:].sum(0)>0).sum())==count
        log.append(dict(index=idx,sigma=sigma,tokens=count,delta_l1=local,global_l1=diff.mean().item()))
        print('TTM applied',log[-1],flush=True)
        return y
    x=project(noise,1,torch.ones_like(fg))
    evaluations=0
    net.model.to(dev)
    with torch.autocast('cuda',dtype=net.param_dtype):
        for j in range(1,20):
            t=sched.timesteps[j]
            def predict(context):
                return net.model([x],t=t[None],vace_context=z,vace_context_scale=1.,context=context,seq_len=21600)[0]
            c=predict(pos)
            u=predict(neg)
            assert c.shape==u.shape==noise.shape and c.device==u.device==dev
            x=sched.step((u+5.*(c-u))[None],t,x[None],return_dict=False,generator=rng)[0][0]
            evaluations+=1
            assert sched.step_index==j+1 and x.shape==noise.shape and x.dtype==torch.float32
            if j<3:
                x=project(x,j+1,fg)
        rgb=net.decode_latent([x],[[ref]])[0]
    assert evaluations==19 and [item['tokens'] for item in log]==[17*60*80,n,n]
    print('TTM complete',evaluations,'updates, 1 init, 2 projections',flush=True)
    return rgb,dict(weak=1,strong=3,steps=evaluations,changes=log)
