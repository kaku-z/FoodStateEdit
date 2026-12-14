"""Round-trip layout through the VAE alone. No diffusion or temporal filtering."""
from pathlib import Path
import os,sys,json,subprocess,hashlib
import numpy as np
import torch


@torch.no_grad()
def main(arms):
    root=Path(__file__).resolve().parent
    server=root.parents[1]
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    line=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip()
    print('preflight',line,flush=True)
    name,use,mem=line.split(', ')
    assert __debug__ and name=='NVIDIA A100 80GB PCIe' and int(use)==0 and int(mem)<10
    torch.set_num_threads(3)
    assert torch.cuda.device_count()==1
    device=torch.device('cuda:0')
    sys.path.insert(0,str(server/'Wan2.1'))
    from wan.modules.vae import WanVAE
    path=server/'Wan2.1/wan/modules/vae.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='cbc027878889f5a025a6ffe54ab9666a694fb5cd59769eee6e6e0841f020699f'
    vae=WanVAE(vae_pth=str(server/'models/Wan2.1-VACE-1.3B/Wan2.1_VAE.pth'),device=device)
    for stage in arms:
        folder=root/'codec'/stage
        folder.mkdir(parents=True)
        rows=[]
        for key in ['fork_1562172600','chopsticks_1561405332','spoon_1560444892']:
            d=root/stage/'conditions'/key
            info=json.loads((d/'condition.json').read_text())
            if stage=='transfer':
                assert hashlib.sha256((d/'layout.npy').read_bytes()).hexdigest()==info['layout_sha256']
                data=np.load(d/'layout.npy',allow_pickle=False)
            else:
                assert stage in ('native640','scale640','smooth24')
                data=np.bitwise_xor.accumulate(np.load(d/'frames.npz',allow_pickle=False)['xor'],axis=0)
                assert hashlib.sha256(data.tobytes()).hexdigest()==info['layout_sha256']
            n,h,w,c=data.shape
            assert c==3 and data.dtype==np.uint8 and (n,h,w) in [(33,288,384),(33,480,640),(65,480,640)]
            im=torch.from_numpy(data).permute(3,0,1,2).contiguous().to(device,torch.float32)/127.5-1.
            z=vae.encode([im])[0]
            assert z.shape==(16,(n-1)//4+1,h//8,w//8) and z.device==device and z.dtype==im.dtype
            output=vae.decode([z])[0]
            assert output.shape==im.shape and torch.isfinite(output).all()
            error=((output-im).abs().mean((0,2,3))*127.5).cpu().tolist()
            assert min(error)>0
            ids=np.rint(np.array([0,7,10,13,15,17,19,20,21,22,23,24,25,27,30,32])*(n-1)/32).astype(int)
            rgb=((output[:,ids]+1)*127.5).round().byte().permute(1,2,3,0).cpu().numpy()
            dest=folder/(key+'.npz')
            np.savez_compressed(dest,indices=ids,rgb=rgb)
            rows.append(dict(key=key,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),shape=list(z.shape),delta_l1=error))
            print('codec',stage,key,z.shape,'delta_l1',np.mean(error),flush=True)
        with (folder/'stats.json').open('x') as f:json.dump(rows,f,indent=2)
if __name__=='__main__':
    main(sys.argv[1:])
