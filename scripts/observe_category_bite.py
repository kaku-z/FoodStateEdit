"""Observe all frozen category inputs from RGB alone using SAM3."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from category_bite_policy import select_instance,OutsideScope,read_policy


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--select-only',action='store_true')
    a=p.parse_args();policy=read_policy(a.policy);manifest=json.loads((a.root/'manifest.json').read_text())
    if a.select_only:
        for row in manifest['cases']:
            folder=a.root/'context'/row['id'];bank=np.load(folder/(policy['category']+'_instances.npz'))
            read=lambda name:np.asarray(Image.open(folder/(name+'.png')).convert('L'))>127
            try:selected,record=select_instance(bank['masks'],bank['scores'],read('plate'),read('food'),policy)
            except OutsideScope as exc:selected=None;record=dict(status='outside_scope',reason=str(exc))
            if selected is not None:Image.fromarray(selected.astype('uint8')*255).save(folder/'selected.png')
            record.update(case=row['id'],split=row['split'],input_only=True,category=policy['category'])
            (folder/'selection.json').write_text(json.dumps(record,indent=2));print(row['id'],record['status'],flush=True)
        return
    import torch
    torch.set_num_threads(4)
    sam=Path('/host/space0/guo-z/Evol-SAM3');sys.path.insert(0,str(sam))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model=build_sam3_image_model(bpe_path=str(sam/'assets/bpe_simple_vocab_16e6.txt.gz'),checkpoint_path=str(sam/'sam3/sam3.pt'),
        load_from_HF=False,device='cuda',eval_mode=True)
    processor=Sam3Processor(model,confidence_threshold=.30)
    for row in manifest['cases']:
        folder=a.root/'context'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        im=Image.open(a.root/row['input']).convert('RGB');state=processor.set_image(im);observed={}
        for prompt in ['plate','food',policy['segmentation_prompt']]:
            processor.reset_all_prompts(state)
            with torch.inference_mode():r=processor.set_text_prompt(state=state,prompt=prompt)
            masks=r['masks'].cpu().numpy().astype(bool).reshape(-1,im.height,im.width)
            scores=r['scores'].cpu().numpy().reshape(-1);keep=scores>=.45;masks=masks[keep];scores=scores[keep]
            if prompt=='plate' and len(masks):i=np.argmax(masks.sum((1,2)));masks=masks[i:i+1];scores=scores[i:i+1]
            union=masks.any(0) if len(masks) else np.zeros((im.height,im.width),bool)
            key=policy['category'] if prompt==policy['segmentation_prompt'] else prompt
            observed[key]=(masks,scores,union)
            Image.fromarray(union.astype('uint8')*255).save(folder/(key+'.png'))
            np.savez_compressed(folder/(key+'_instances.npz'),masks=masks,scores=scores)
        masks,scores,category=observed[policy['category']];food=observed['food'][2]|category
        Image.fromarray(food.astype('uint8')*255).save(folder/'food.png')
        try:selected,record=select_instance(masks,scores,observed['plate'][2],food,policy)
        except OutsideScope as exc:selected=None;record=dict(status='outside_scope',reason=str(exc))
        if selected is not None:Image.fromarray(selected.astype('uint8')*255).save(folder/'selected.png')
        record.update(case=row['id'],split=row['split'],input_only=True,category=policy['category'])
        (folder/'selection.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)


if __name__=='__main__':main()
