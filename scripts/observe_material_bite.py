"""One SAM3 session for source-only material plans, with no annotation-mask input."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation,distance_transform_edt,label
from category_bite_policy import select_instance,OutsideScope


def scoop(masks,scores,plate,food,policy):
    h,w=plate.shape;area=plate.sum()
    if area<.1*h*w:raise OutsideScope('No visible dish support')
    # SAM may return separate beans, grains or strands. A spoonful is a local
    # aggregate of these instances, not necessarily one segmentation instance.
    if len(masks):
        keep=np.asarray(scores)>=.4
        if keep.any():masks=np.asarray([np.asarray(masks)[keep].any(0)]);scores=np.asarray([np.median(np.asarray(scores)[keep])])
    best=None;yy,xx=np.indices((h,w))
    for m,confidence in zip(masks,scores):
        if confidence<.4 or m.sum()<128:continue
        radius=np.sqrt(min(.017*area,.20*m.sum())/np.pi)
        y,x=np.where(m);points=np.c_[x,y][::max(1,len(x)//80)]
        for cx,cy in points:
            selected=m&((xx-cx)**2+(yy-cy)**2<=radius**2)
            if selected.sum()<128:continue
            rim=binary_dilation(selected,iterations=3)&~selected
            # Prefer a compact spoonful on an accessible edge of the main food.
            other=(food&~m&rim).sum()/max(1,rim.sum())
            fullness=selected.sum()/max(1,np.pi*radius**2)
            accessible=(rim&plate&~food).sum()/max(1,rim.sum())
            value=confidence+fullness+accessible-.8*other
            if best is None or value>best[0]:best=(value,selected,dict(confidence=float(confidence),pixels=int(selected.sum()),center=[int(cx),int(cy)],radius=float(radius),score=float(value)))
    if best is None:raise OutsideScope('No coherent visible spoonful')
    return best[1],dict(status='selected',action='scoop',material=policy['material'],chosen=best[2],selection='Automatic disk search on observed ingredient; no manual region')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--cases',nargs='+');a=p.parse_args()
    import torch
    torch.set_num_threads(4);sam=Path('/host/space0/guo-z/Evol-SAM3');sys.path.insert(0,str(sam))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model=build_sam3_image_model(bpe_path=str(sam/'assets/bpe_simple_vocab_16e6.txt.gz'),checkpoint_path=str(sam/'sam3/sam3.pt'),load_from_HF=False,device='cuda',eval_mode=True)
    processor=Sam3Processor(model,confidence_threshold=.3)
    for row in json.loads((a.root/'manifest.json').read_text())['cases']:
        if a.cases and row['id'] not in a.cases:continue
        folder=a.root/'context'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        policy_path=a.root/'plans'/row['id']/'policy.json'
        policy=json.loads((policy_path if policy_path.exists() else a.root/'policy.json').read_text())
        im=Image.open(a.root/row['input']).convert('RGB');state=processor.set_image(im);banks={}
        def observe(prompt):
            processor.reset_all_prompts(state)
            with torch.inference_mode():out=processor.set_text_prompt(state=state,prompt=prompt)
            masks=out['masks'].cpu().numpy().reshape(-1,im.height,im.width).astype(bool);scores=out['scores'].cpu().numpy().reshape(-1)
            return masks[scores>=.4],scores[scores>=.4]
        containers=[]
        for prompt in ['plate','bowl','serving board']:
            masks,scores=observe(prompt);containers.extend(list(masks))
        plate=max(containers,key=lambda m:m.sum()) if containers else np.zeros((im.height,im.width),bool)
        all_food,_=observe('food');food=all_food.any(0) if len(all_food) else np.zeros_like(plate)
        masks=[];scores=[]
        for prompt in policy['segmentation_prompts']:
            observed,confidence=observe(prompt)
            masks.extend(observed);scores.extend(confidence)
        bank=np.asarray(masks,dtype=bool).reshape(-1,im.height,im.width);scores=np.asarray(scores)
        target=bank.any(0) if len(bank) else np.zeros_like(plate);food|=target
        if containers and target.any():
            plate=max(containers,key=lambda m:float((m&target).sum()/target.sum())+.1*float(m.mean()))
        try:
            if policy['material']=='liquid':raise OutsideScope('Liquid material needs a fluid operator; not passed to a solid proxy')
            if policy['material'] in ['granular','strands'] or policy.get('preferred_action')=='scoop':selected,record=scoop(bank,scores,plate,food,policy)
            else:selected,record=select_instance(bank,scores,plate,food,policy)
        except OutsideScope as exc:selected=None;record=dict(status='outside_scope',reason=str(exc))
        for name,mask in [('plate',plate),('food',food),('target_food',target),('selected',selected)]:
            if mask is not None:Image.fromarray(np.uint8(mask)*255).save(folder/(name+'.png'))
        np.savez_compressed(folder/'target_food_instances.npz',masks=bank,scores=scores)
        record.update(case=row['id'],material=policy['material'],food_name=policy['food_name'],input_only=True)
        (folder/'selection.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)


if __name__=='__main__':main()
