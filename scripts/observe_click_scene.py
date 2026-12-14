"""Single-frame observation from the RGB file and one point, with no saved scene read."""
from pathlib import Path
from hashlib import sha256
import os,sys,json,subprocess,time
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parent
SAM=Path('/host/space0/guo-z/Evol-SAM3')
GEO=ROOT.parent/'food3d_repair_20260928'
sys.path[:0]=[str(SAM),str(GEO/'moge'),str(GEO/'utils3d_moge')]
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from moge.model.v2 import MoGeModel


def ready():
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu.startswith('GPU-') and ',' not in gpu
    info=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=name,memory.used,utilization.gpu,temperature.gpu',
                                  '--format=csv,noheader,nounits'],text=True).strip()
    model,mem,util,temp=info.split(', ')
    print('GPU',gpu,info,flush=True)
    assert model=='NVIDIA A100 80GB PCIe' and int(mem)<10 and int(util)==0 and int(temp)<55,info
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==model


@torch.inference_mode()
def observe(src,dst):
    ready()
    dst.mkdir()
    torch.set_num_threads(4)
    torch.manual_seed(11)
    manifest=json.loads((src/'clicks.json').read_text())
    assert len(manifest)==len({q['file'] for q in manifest})>0
    sam=build_sam3_image_model(bpe_path=str(SAM/'assets/bpe_simple_vocab_16e6.txt.gz'),
        checkpoint_path=str(SAM/'sam3/sam3.pt'),load_from_HF=False,device='cuda',eval_mode=True,
        enable_segmentation=True,enable_inst_interactivity=True,compile=False)
    proc=Sam3Processor(sam,confidence_threshold=.30)
    data=torch.load(GEO/'models/model.pt',map_location='cpu',weights_only=True)
    camera=MoGeModel(**data['model_config'])
    camera.load_state_dict(data['model'],strict=True)
    del data
    camera=camera.eval().cuda()
    completed=[]
    for spec in manifest:
        start=time.monotonic()
        p=src/spec['file']
        assert p.parent==src and p.suffix=='.png' and sha256(p.read_bytes()).hexdigest()==spec['sha256']
        im=Image.open(p)
        assert im.mode=='RGB' and im.size==(640,480)
        xy=np.array([spec['xy']],np.float32)
        assert xy.shape==(1,2) and np.all((xy>=0)&(xy<[640,480]))
        result={}
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state=proc.set_image(im)
            hit,score,_=sam.predict_inst(state,point_coords=xy,point_labels=np.ones(1,dtype=np.int32),
                                  multimask_output=True,return_logits=False,normalize_coords=True)
            assert hit.shape==(3,480,640) and score.shape==(3,) and np.isfinite(score).all(),(hit.shape,score.shape)
            assert hit.dtype==score.dtype==np.float32 and np.all((hit==0.)|(hit==1.)) and hit.any()
            result.update(instances=hit.astype(bool),scores=score)
            for noun in ('plate','food'):
                proc.reset_all_prompts(state)
                resp=proc.set_text_prompt(prompt=noun,state=state)
                bank,scores=resp['masks'],resp['scores']
                assert bank.device.type==scores.device.type=='cuda' and bank.dtype==torch.bool
                assert scores.ndim==1 and bank.shape==(len(scores),1,480,640),(scores.shape,bank.shape)
                assert torch.isfinite(scores).all()
                result[noun]=bank[:,0].cpu().numpy()
                result[noun+'_scores']=scores.float().cpu().numpy()
        tensor=torch.as_tensor(np.array(im),device='cuda').permute(2,0,1).float()/255.
        assert tensor.shape==(3,480,640) and tensor.dtype==torch.float32 and tensor.device.type=='cuda'
        maps=camera.infer(tensor,resolution_level=9,apply_mask=False,use_fp16=True)
        z,valid,K=maps['depth'],maps['mask'],maps['intrinsics']
        assert z.shape==valid.shape==(480,640) and K.shape==(3,3)
        assert z.device.type==valid.device.type==K.device.type=='cuda'
        assert z.dtype==K.dtype==torch.float32 and valid.dtype==torch.bool
        assert torch.isfinite(z).all() and (z>0).all() and torch.isfinite(K).all() and valid.any()
        result.update(depth=z.cpu().numpy(),valid=valid.cpu().numpy(),K=np.array([[640.],[480.],[1.]])*K.cpu().numpy())
        file=dst/(p.stem+'.npz')
        with file.open('xb') as f:
            np.savez_compressed(f,**result)
        record=dict(file=p.name,arrays_sha=sha256(file.read_bytes()).hexdigest(),scores=score.tolist(),
            plate_instances=len(result['plate']),food_instances=len(result['food']),
            depth_support=float(valid.float().mean()),seconds=time.monotonic()-start)
        print(json.dumps(record),flush=True)
        completed.append(record)
    with (dst/'completed.json').open('x') as f:
        json.dump(dict(requests=manifest,rows=completed,script_sha=sha256(Path(__file__).read_bytes()).hexdigest()),f,indent=2)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and ROOT.resolve().is_relative_to('/host/space0/guo-z/')
    observe(ROOT/sys.argv[1],ROOT/sys.argv[2])
