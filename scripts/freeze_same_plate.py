"""Three different clicks on the same plate. One neutral prompt, no location word."""
from sam_pair import ROOT,OUT,Path,read,save,sha,sys,np,cv2,Image,load
from shutil import copyfile
from datetime import datetime,timezone
import tarfile
D=ROOT/'outputs/pickup_transfer_20261213'/'three_clicks'
PLAN={'lower_left':[333,302],'upper':[456,160],'lower_right':[424,285]}
PHOTO='434765e2cc7f9e983f2caf207c7211280965f90c0b17d3c44fb6b81630ab47c8'
PROMPT='A steady close-up of a meal. From the right, a stainless steel fork enters the frame, pierces a single broccoli floret and lifts it clear of the plate. The same piece stays on the utensil and the space it occupied becomes visible. The camera remains still.'


def freeze():
    d=OUT/'switch_inputs'
    d.mkdir()
    D.mkdir()
    photo=OUT/'click_inputs/s02.png'
    assert sha(photo)==PHOTO
    manifest=[]
    for label,xy in PLAN.items():
        p=d/(label+'.png')
        copyfile(photo,p)
        assert sha(p)==PHOTO
        manifest.append(dict(file=p.name,sha256=PHOTO,xy=xy))
    save(d/'clicks.json',manifest)
    save(D/'protocol.json',dict(utc=datetime.now(timezone.utc).isoformat(),files=manifest,
            rule='three manual development clicks selected by the AI from the same photo. No per-target reference or previous mask passed to SAM. SAM point and food agreement, identical MoGe depth. No retry on another target.',
            clicks=sha(d/'clicks.json'),observer=sha(ROOT/'scripts/observe_click_scene.py'),
            selector=sha(ROOT/'scripts/sam_pair.py'),raw_image_only='without markers',tool='fork',seed=11,
            planning='unchanged run_joint_pickup.py',prompt=PROMPT,analysis='one column per target. Show all three source sites after release, labelled motion vs actual raw scene. Count requests and any explicit rejections. Not an independent test.'))
    with tarfile.open(OUT/'switch_inputs.tar','x') as stream:
        stream.add(d,arcname=d.name)
    print(PHOTO,manifest,sha(OUT/'switch_inputs.tar'))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==1
    freeze()
