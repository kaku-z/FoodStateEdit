"""Resident matched Wan2.1-VACE generation for the frozen first-bite test."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType
import logging

import numpy as np
from PIL import Image


def write(path,value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2)
        f.write("\n")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def build(server):
    sys.path.insert(0,str(server/"Wan2.1"))
    original=server/"VACE"
    # Import the official VACE generation package directly. Its top-level
    # initializer otherwise loads the separate ONNX pose annotator.
    for name in ("vace","vace.models","vace.models.wan","vace.models.utils"):
        pkg=ModuleType(name)
        pkg.__path__=[str(original.joinpath(*name.split(".")))]
        assert Path(pkg.__path__[0]).is_dir(),name
        sys.modules[name]=pkg
    from vace.models.wan.wan_vace import WanVace
    from vace.models.wan.configs import WAN_CONFIGS
    source=original/"vace/models/wan/wan_vace.py"
    return WanVace(WAN_CONFIGS["vace-1.3B"],str(server/"models/Wan2.1-VACE-1.3B"),device_id=0),sha(source)


def run(a):
    import torch

    assert a.surface_condition is None or a.arm=="with"
    if a.entity_protocol:
        assert a.arm=="with" and a.surface_condition is None
    torch.set_num_threads(4)
    used=subprocess.check_output(["nvidia-smi","-i",str(a.gpu),
                  "--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    vram,busy=map(int,used.strip().split(","))
    assert __debug__ and vram<10 and busy==0 and torch.cuda.device_count()==1,used
    p=a.root/"frozen"/"protocol.json"
    assert sha(p)==(p.with_suffix(".sha256")).read_text().strip()
    s=json.loads(p.read_text(encoding="utf-8"))
    if a.entity_protocol:
        entity=json.loads((a.root/"entity_protocol.json").read_text(encoding="utf-8"))
        assert set(a.cases)==set(entity["cases"]) and len(a.cases)==2
        assert entity["surface_condition"] is None and entity["seeds"]==s["seeds"]
        assert entity["historical_backend"]==dict(protocol_sha256=sha(p),model=s["checkpoint"],
            vace_source_sha256=sha(a.server/"VACE/vace/models/wan/wan_vace.py"),
            torch_version=torch.__version__,device=torch.cuda.get_device_name(0))
        for name in a.cases:
            path=a.root/"conditions"/name
            receipt=json.loads((path/"condition.json").read_text(encoding="utf-8"))
            assert sha(path/"entity.npz")==receipt["geometry_sha256"]
            assert sha(path/"trajectory_fixed.npz")==receipt["trajectory_sha256"]
            assert receipt["layout_sha256"]!=receipt["previous_layout_sha256"]
            assert sha(path/"layout.npy")==receipt["layout_sha256"]
    h,w,t,fps=s["height"],s["width"],s["frames"],s["fps"]
    device=torch.device("cuda")
    assert (t-1)%4==0 and h%16==w%16==0
    d=a.root/(a.arm+"_"+a.tag)
    d.mkdir(exist_ok=False)
    backend,sdk_sha=build(a.server)
    if a.surface_condition is not None:
        active=json.loads((a.root/"identity_protocol.json").read_text(encoding="utf-8"))
        assert set(a.cases)==set(active["cases"]) and len(a.cases)==3
        assert active["historical_backend"]==dict(protocol_sha256=sha(p),model=s["checkpoint"],
            vace_source_sha256=sdk_sha,torch_version=torch.__version__,device=torch.cuda.get_device_name(0))
    print("resident VACE ready",a.arm,a.tag,str(device),flush=True)
    mask=torch.ones((1,t,h,w),device=device)
    mask[:,0]=0
    assert backend.vae_stride==(4,8,8) and backend.patch_size==(1,2,2)
    write(d/"settings.json",dict(arm=a.arm,tag=a.tag,gpu=a.gpu,device=torch.cuda.get_device_name(0),protocol_sha256=sha(p),
                                model=s["checkpoint"],vace_source_sha256=sdk_sha,torch_version=torch.__version__,
                                photo_surface_condition=a.surface_condition))
    for case in s["cases"]:
        if a.cases and case["id"] not in a.cases:
            continue
        name=case["id"]
        source=a.root/"frozen"/name/"first.png"
        assert sha(source)==case["first_sha256"]
        img=np.array(Image.open(source).convert("RGB"))
        assert img.shape==(h,w,3)
        photo=torch.from_numpy(img).permute(2,0,1).float().to(device)/127.5-1
        frames=torch.zeros((3,t,h,w),device=device)
        frames[:,0]=photo
        ref=photo[:,None].contiguous()
        condition_dir=a.root/"conditions"/name
        condition_hash=None
        packet_hash=None
        supplied_hash=None
        edit_mask=mask
        if a.arm=="with":
            record=json.loads((condition_dir/"condition.json").read_text(encoding="utf-8"))
            if record["status"]=="infeasible":
                write(d/(name+"_planning_failure.json"),record)
                print("planned failure",record,flush=True)
                continue
            assert record["status"]=="ready",record
            condition=condition_dir/"layout.npy"
            condition_hash=sha(condition)
            assert condition_hash==record["layout_sha256"]
            proxy=np.load(condition,allow_pickle=False)
            assert proxy.dtype==np.uint8 and proxy.shape==(t,h,w,3) and np.array_equal(proxy[0],img)
            supplied_hash=condition_hash
            if a.surface_condition is not None:
                packet_path=condition_dir/"photo_identity.npz"
                receipt=json.loads((condition_dir/"photo_identity.json").read_text(encoding="utf-8"))
                layout_cache=condition_dir/"layout_resampled.npy"
                packet_hash,supplied_hash=sha(packet_path),sha(layout_cache)
                assert packet_hash==receipt["packet_sha256"] and supplied_hash==receipt["resampled_layout_sha256"]
                with np.load(packet_path,allow_pickle=False) as packet:
                    support=packet["known"]
                assert support.shape==(t,h,w) and support.dtype==np.bool_ and support.any() and not support[0].any()
                resampled=np.load(layout_cache,allow_pickle=False)
                assert resampled.dtype==np.uint8 and resampled.shape==proxy.shape
                assert np.array_equal(resampled[~support],proxy[~support])
                assert (resampled[support]!=proxy[support]).any()
                proxy=resampled
                if a.surface_condition=="preserve":
                    known=torch.from_numpy(support).to(device)
                    edit_mask=mask.clone()
                    edit_mask[0,known]=0
                    base_mask,known_mask=(backend.vace_encode_masks([m],[[ref]])[0] for m in (mask,edit_mask))
                    changed=int(torch.count_nonzero(base_mask-known_mask))
                    assert changed>0 and torch.all(known_mask<=base_mask)
                    print("identity_mask",name,"image_pixels",int(support.sum()),"encoded_mask_delta",changed,
                          "mask_delta_l1",float((base_mask-known_mask).abs().mean()),flush=True)
            guide=torch.from_numpy(proxy).permute(3,0,1,2).float().contiguous().to(device)/127.5-1
            frames[:,1:]=guide[:,1:]
            signal=float(frames[:,1:].abs().mean())
            assert signal>0
            print("applied RGB guidance",name,"future_l1_vs_neutral",signal,flush=True)
        else:
            assert torch.count_nonzero(frames[:,1:])==0
        for seed in s["seeds"]:
            dest=d/name/str(seed)
            dest.mkdir(parents=True,exist_ok=False)
            print("start",a.arm,name,seed,flush=True)
            then=time.monotonic()
            result=backend.generate(case["prompt"],[frames],[edit_mask],[[ref]],size=(w,h),frame_num=t,
                context_scale=s["context_scale"],shift=s["shift"],sample_solver=s["solver"],
                sampling_steps=s["steps"],guide_scale=s["cfg"],seed=seed,offload_model=False)
            assert result.shape==(3,t,h,w) and torch.isfinite(result).all()
            rgb=((result.float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().contiguous().numpy()
            raw=dest/"raw.mp4"
            subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24",
                "-video_size",f"{w}x{h}","-framerate",str(fps),"-i","pipe:0","-threads","2",
                "-c:v","libx264","-crf","14","-pix_fmt","yuv420p","-movflags","+faststart",str(raw)],
                input=rgb.tobytes(),check=True)
            write(dest/"complete.json",dict(arm=a.arm,case=name,seed=seed,frames=t,source_sha256=sha(source),
                layout_sha256=condition_hash,supplied_layout_sha256=supplied_hash,identity_packet_sha256=packet_hash,raw_sha256=sha(raw),elapsed=time.monotonic()-then))
            print("complete",a.arm,name,seed,round(time.monotonic()-then,1),flush=True)
    write(d/"finished.json",dict(arm=a.arm,tag=a.tag))


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--server",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--arm",choices=("without","with"),required=True)
    p.add_argument("--tag",required=True)
    p.add_argument("--surface-condition",choices=("resample","preserve"))
    p.add_argument("--entity-protocol",action="store_true")
    p.add_argument("--cases",nargs="*")
    run(p.parse_args())

