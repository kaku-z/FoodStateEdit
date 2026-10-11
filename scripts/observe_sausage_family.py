"""Observe the same sausage family vocabulary on every photo, keeping provenance."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    import torch
    torch.set_num_threads(4)
    sam=Path('/host/space0/guo-z/Evol-SAM3');sys.path.insert(0,str(sam))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model=build_sam3_image_model(bpe_path=str(sam/'assets/bpe_simple_vocab_16e6.txt.gz'),checkpoint_path=str(sam/'sam3/sam3.pt'),load_from_HF=False,device='cuda',eval_mode=True)
    processor=Sam3Processor(model,confidence_threshold=.30)
    prompts=['sausage','sausage patty','breakfast sausage','cooked sausage link']
    records=[]
    for row in json.loads((a.root/'manifest.json').read_text())['cases']:
        im=Image.open(a.root/row['input']).convert('RGB');state=processor.set_image(im)
        masks=[];scores=[];origins=[]
        for prompt in prompts:
            processor.reset_all_prompts(state)
            with torch.inference_mode():r=processor.set_text_prompt(state=state,prompt=prompt)
            for mask,score in zip(r['masks'].cpu().numpy().reshape(-1,im.height,im.width),r['scores'].cpu().numpy().reshape(-1)):
                if score<.45:continue
                mask=mask.astype(bool)
                duplicate=[i for i,other in enumerate(masks) if (mask&other).sum()/max(1,(mask|other).sum())>.85]
                if duplicate:
                    i=duplicate[0]
                    if score>scores[i]:masks[i]=mask;scores[i]=float(score);origins[i]=prompt
                else:masks.append(mask);scores.append(float(score));origins.append(prompt)
        out=a.root/'family_observations'/row['id'];out.mkdir(parents=True,exist_ok=True)
        bank=np.asarray(masks,dtype=bool).reshape(-1,im.height,im.width)
        np.savez_compressed(out/'sausage_instances.npz',masks=bank,scores=np.asarray(scores))
        Image.fromarray(np.uint8(bank.any(0) if len(bank) else np.zeros((im.height,im.width),bool))*255).save(out/'sausage.png')
        record=dict(case=row['id'],prompts=prompts,origins=origins,scores=scores,pixels=[int(m.sum()) for m in masks])
        (out/'observation.json').write_text(json.dumps(record,indent=2));records.append(record);print(json.dumps(record),flush=True)
    (a.root/'family_observations/manifest.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':main()
