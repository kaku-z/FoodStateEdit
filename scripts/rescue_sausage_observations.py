"""A shared exposure-normalized observation fallback; original RGB is never edited."""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from category_bite_policy import select_instance,OutsideScope


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--zoom',action='store_true');p.add_argument('--output-tree',default='rescue_observations');a=p.parse_args()
    (a.root/a.output_tree).mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(4);sam=Path('/host/space0/guo-z/Evol-SAM3');sys.path.insert(0,str(sam))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model=build_sam3_image_model(bpe_path=str(sam/'assets/bpe_simple_vocab_16e6.txt.gz'),checkpoint_path=str(sam/'sam3/sam3.pt'),load_from_HF=False,device='cuda',eval_mode=True)
    processor=Sam3Processor(model,confidence_threshold=.25);policy=json.loads((a.root/'policy.json').read_text());records=[]
    for row in json.loads((a.root/'manifest.json').read_text())['cases']:
        context=a.root/'context'/row['id'];previous=json.loads((context/'selection.json').read_text())
        if previous['status']=='selected':continue
        source=np.asarray(Image.open(a.root/row['input']).convert('RGB'));lab=cv2.cvtColor(source,cv2.COLOR_RGB2LAB)
        lab[...,0]=cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8)).apply(lab[...,0])
        normalized=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
        masks=[];scores=[];origins=[];plates=[];plate_scores=[]
        views=[('original',source,(0,0,source.shape[1],source.shape[0])),('exposure_normalized',normalized,(0,0,source.shape[1],source.shape[0]))]
        if a.zoom:
            support=np.asarray(Image.open(context/'plate.png'))>127
            if not support.any():
                # No crop is defined without a detected plate; retain outside_scope.
                continue
            yy,xx=np.where(support);box=(max(0,int(xx.min())-8),max(0,int(yy.min())-8),min(source.shape[1],int(xx.max())+9),min(source.shape[0],int(yy.max())+9))
            x0,y0,x1,y1=box
            views=[('plate_crop',source[y0:y1,x0:x1],box),('normalized_plate_crop',normalized[y0:y1,x0:x1],box)]
        for view,rgb,box in views:
            state=processor.set_image(Image.fromarray(rgb))
            prompts=['sausage','brown sausage link','breakfast sausage','sausage patty','small sausage'] if a.zoom else ['sausage patty','brown meat patty','sausage','white dinner plate','plate']
            for prompt in prompts:
                processor.reset_all_prompts(state)
                with torch.inference_mode():out=processor.set_text_prompt(state=state,prompt=prompt)
                for local_mask,score in zip(out['masks'].cpu().numpy().reshape(-1,*rgb.shape[:2]),out['scores'].cpu().numpy().reshape(-1)):
                    mask=np.zeros(source.shape[:2],bool);x0,y0,x1,y1=box;mask[y0:y1,x0:x1]=local_mask.astype(bool)
                    if score<.30:continue
                    if 'plate' in prompt:
                        if .12<mask.mean()<.85:plates.append(mask);plate_scores.append(float(score)+.25*float(mask.mean()))
                    else:
                        duplicate=[i for i,m in enumerate(masks) if (m&mask).sum()/max(1,(m|mask).sum())>.85]
                        if duplicate:
                            i=duplicate[0]
                            if score>scores[i]:masks[i]=mask;scores[i]=float(score);origins[i]=dict(view=view,prompt=prompt)
                        else:masks.append(mask);scores.append(float(score));origins.append(dict(view=view,prompt=prompt))
        plate=np.asarray(Image.open(context/'plate.png'))>127
        if plates:plate=plates[int(np.argmax(plate_scores))]
        food=np.asarray(Image.open(context/'food.png'))>127
        bank=np.asarray(masks,dtype=bool).reshape(-1,*source.shape[:2]);union=bank.any(0) if len(bank) else np.zeros_like(plate)
        try:selected,record=select_instance(bank,np.asarray(scores),plate,food|union,policy)
        except OutsideScope as exc:selected=None;record=dict(status='outside_scope',reason=str(exc))
        record.update(case=row['id'],observation_scores=scores,observation_origins=origins,recognition_only=True,
            note=('Plate-crop recognition with sausage vocabulary; the crop is derived from the detected plate, not a manual region' if a.zoom else 'Fallback to a meat-patty description on sausage-labelled inputs is a semantic hypothesis, not a verified category annotation'))
        folder=a.root/a.output_tree/row['id'];folder.mkdir(parents=True,exist_ok=True)
        for name,mask in [('plate',plate),('food',food|union),('sausage',union),('selected',selected)]:
            if mask is not None:Image.fromarray(np.uint8(mask)*255).save(folder/(name+'.png'))
        np.savez_compressed(folder/'sausage_instances.npz',masks=bank,scores=np.asarray(scores))
        (folder/'selection.json').write_text(json.dumps(record,indent=2));records.append(record);print(json.dumps(record),flush=True)
    (a.root/a.output_tree/'manifest.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':main()
