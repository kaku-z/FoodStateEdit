"""Measure rendered mask displacement/contact; these are diagnostics, not visual acceptance."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation,label,distance_transform_edt


def main():
    p=argparse.ArgumentParser();p.add_argument('--roots',type=Path,nargs='+',required=True);a=p.parse_args()
    import torch
    torch.set_num_threads(4);sam=Path('/host/space0/guo-z/Evol-SAM3');sys.path.insert(0,str(sam))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model=build_sam3_image_model(bpe_path=str(sam/'assets/bpe_simple_vocab_16e6.txt.gz'),checkpoint_path=str(sam/'sam3/sam3.pt'),load_from_HF=False,device='cuda',eval_mode=True)
    processor=Sam3Processor(model,confidence_threshold=.3)
    for root in a.roots:
        policy=json.loads((root/'policy.json').read_text());records=[]
        for row in json.loads((root/'manifest.json').read_text())['cases']:
            case=row['id'];selection=json.loads((root/'context'/case/'selection.json').read_text())
            if selection['status']!='selected':continue
            expected=np.asarray(Image.open(root/'cases'/case/'food_mask.png'))>127
            expected_spoon=np.asarray(Image.open(root/'cases'/case/'spoon_mask.png'))>127
            selected=np.asarray(Image.open(root/'context'/case/'selected.png'))>127
            y,x=np.where(expected);scale=np.sqrt(expected.sum());roi=binary_dilation(expected,iterations=max(5,round(.3*scale)))
            for seed in policy['detail_seeds']:
                path=root/policy['final_tree']/case/policy['detail']['variant']/f'sigma{policy["detail"]["sigma"]:g}_seed{seed}'/'final.png'
                if not path.exists():continue
                im=Image.open(path).convert('RGB');state=processor.set_image(im)
                def observe(prompt):
                    processor.reset_all_prompts(state)
                    with torch.inference_mode():data=processor.set_text_prompt(state=state,prompt=prompt)
                    bank=data['masks'].cpu().numpy().reshape(-1,im.height,im.width).astype(bool)
                    score=data['scores'].cpu().numpy().reshape(-1)
                    return bank[score>=.4]
                masks=observe(policy.get('food_name',policy['segmentation_prompt']));spoons=observe('spoon')
                source_union=masks.any(0) if len(masks) else np.zeros_like(expected)
                # Re-observe small transported food at a useful image scale.
                side=min(im.width,im.height,max(128,round(4*max(np.ptp(x),np.ptp(y)))))
                x0=int(np.clip((x.min()+x.max()-side)/2,0,im.width-side));y0=int(np.clip((y.min()+y.max()-side)/2,0,im.height-side))
                patch=im.crop((x0,y0,x0+side,y0+side)).resize((640,640),Image.Resampling.LANCZOS)
                crop_state=processor.set_image(patch)
                with torch.inference_mode():zoom=processor.set_text_prompt(state=crop_state,prompt=policy.get('food_name',policy['segmentation_prompt']))
                extra=[]
                for mask,score in zip(zoom['masks'].cpu().numpy().reshape(-1,640,640),zoom['scores'].cpu().numpy().reshape(-1)):
                    if score<.4:continue
                    native=np.zeros_like(expected);native[y0:y0+side,x0:x0+side]=np.asarray(Image.fromarray(np.uint8(mask)*255).resize((side,side),Image.Resampling.NEAREST))>127
                    extra.append(native)
                identity_observed=bool(extra or any((mask&expected).sum()>16 for mask in masks))
                # Generic food can support a geometric measurement even when
                # a tiny cooked fragment cannot be assigned its source name.
                processor.reset_all_prompts(crop_state)
                with torch.inference_mode():generic=processor.set_text_prompt(state=crop_state,prompt='food on the spoon')
                for mask,score in zip(generic['masks'].cpu().numpy().reshape(-1,640,640),generic['scores'].cpu().numpy().reshape(-1)):
                    if score<.4:continue
                    native=np.zeros_like(expected);native[y0:y0+side,x0:x0+side]=np.asarray(Image.fromarray(np.uint8(mask)*255).resize((side,side),Image.Resampling.NEAREST))>127
                    extra.append(native)
                if extra:masks=np.concatenate([masks,np.asarray(extra)],axis=0)
                # Split masks before matching: a semantic union can contain the
                # original plate food as well as the transported portion.
                components=[]
                for mask in masks:
                    ids,n=label(mask)
                    for i in range(1,n+1):
                        comp=ids==i
                        if (comp&roi).sum()>16:components.append(comp)
                actual=max(components,key=lambda m:(m&expected).sum()/max(1,(m|expected).sum())) if components else np.zeros_like(expected)
                spoon=max(spoons,key=lambda m:(m&expected_spoon).sum()) if len(spoons) else np.zeros_like(expected)
                iou=float((actual&expected).sum()/max(1,(actual|expected).sum()))
                area=float(actual.sum()/max(1,expected.sum()))
                if actual.any() and spoon.any():
                    gap=float(distance_transform_edt(~spoon)[actual].min())
                    cy,cx=np.where(actual);shift=float(np.hypot(cx.mean()-x.mean(),cy.mean()-y.mean())/scale)
                else:gap=None;shift=None
                source_occupancy=float((source_union&selected).sum()/max(1,selected.sum()))
                flags=[]
                if not actual.any():flags.append('food_not_measured')
                if not identity_observed:flags.append('ingredient_identity_unconfirmed')
                if not spoon.any():flags.append('spoon_not_measured')
                if iou<.4:flags.append('food_contour_drift')
                if not .5<=area<=1.8:flags.append('food_scale_drift')
                if gap is not None and gap>max(3,.08*scale):flags.append('visible_support_gap')
                if selection['action']!='scoop' and source_occupancy>.65:flags.append('possible_source_refill')
                record=dict(case=case,seed=seed,food_iou=iou,food_area_ratio=area,centroid_shift_in_bite_widths=shift,
                            support_gap_pixels=gap,source_ingredient_occupancy=source_occupancy,ingredient_identity_observed=identity_observed,flags=flags,
                            observation='Full-frame and magnified target crop; source occupancy from full-frame only',
                            interpretation='SAM-derived image diagnostics; neither physical ground truth nor visual-quality pass')
                out=root/'measurements'/case/str(seed);out.mkdir(parents=True,exist_ok=True)
                Image.fromarray(np.uint8(actual)*255).save(out/'food.png');Image.fromarray(np.uint8(spoon)*255).save(out/'spoon.png')
                (out/'metrics.json').write_text(json.dumps(record,indent=2));records.append(record)
        (root/'measurements').mkdir(exist_ok=True)
        (root/'measurements/summary.json').write_text(json.dumps(records,indent=2));print(json.dumps(records),flush=True)


if __name__=='__main__':main()
