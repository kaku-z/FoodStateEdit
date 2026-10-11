"""One low-noise photographic fusion pass over the completed food/steel layers."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation,gaussian_filter


def prepare(root,cases):
    policy=json.loads((root/'policy.json').read_text());detail=policy['detail'];jobs=[]
    for case in cases:
        folder=root/'cases'/case
        read=lambda name:np.asarray(Image.open(folder/(name+'.png')))>127
        food=read('food_mask');spoon=read('spoon_mask');domain=binary_dilation(food|spoon,iterations=10)
        picked=np.asarray(Image.open(root/'context'/case/'selected.png'))>127
        original=np.asarray(Image.open(root/'inputs'/case/'before.png').convert('RGB'))
        a=gaussian_filter(picked.astype(float),.6)[...,None]
        isolated=np.uint8(original*a+127*(1-a));yy,xx=np.where(picked);pad=8
        box=(max(0,int(xx.min()-pad)),max(0,int(yy.min()-pad)),min(food.shape[1],int(xx.max()+pad)),min(food.shape[0],int(yy.max()+pad)))
        for seed in policy['detail_seeds']:
            name=f'{case}_seed{seed}';out=root/'joint_detail'/name;out.mkdir(parents=True,exist_ok=True)
            source=root/'source_final'/case/detail['variant']/f'sigma{detail["sigma"]:g}_seed{seed}/final.png'
            for target in ['source.png','proxy.png']:shutil.copy2(source,out/target)
            scene=np.asarray(Image.open(source).convert('RGB')).copy()
            clean=np.asarray(Image.open(folder/'background_clean.png').convert('RGB'))
            scene[domain]=clean[domain]
            Image.fromarray(scene).save(out/'scene_style_reference.png')
            Image.fromarray(isolated).crop(box).save(out/'appearance_reference.png')
            for target in ['food_mask.png','spoon_mask.png','observed_food_mask.png','depth.png']:shutil.copy2(folder/target,out/target)
            Image.fromarray(np.uint8(domain)*255).save(out/'domain.png')
            for target in ['old_region','shadow']:Image.new('L',(food.shape[1],food.shape[0])).save(out/(target+'.png'))
            metadata=json.loads((folder/'geometry.json').read_text());metadata.update(operation='joint_harmonize',appearance_seed=seed)
            (out/'geometry.json').write_text(json.dumps(metadata))
            (out/'prompt.txt').write_text('An ordinary camera photograph of this exact meal with the same single raised diagonal stainless steel spoon and the same solid cooked sausage bite resting in its bowl. Refine photographic integration only: make the metal, food and their contact share this room lighting, camera exposure, focus and fine sensor texture. Natural imperfect soft reflections from this actual room, rather than a smooth computer-rendered material. Preserve the exact food outline, thickness, cooked surface and bite size, the complete spoon silhouette and handle, and the already missing food on the plate. Keep the food fully solid, keep it seated in the bowl, and keep all remaining food and the background unchanged. No new hand or object.')
            (out/'negative_prompt.txt').write_text('hand, person, extra utensil, extra food, hollow food, steel inside food, raw meat, changed food shape, new cut, replaced food, refill, CGI, plastic, studio beauty lighting, outlines, cartoon')
            if policy.get('material'):
                prompt=(out/'prompt.txt').read_text().replace('solid cooked sausage bite',policy['food_name']+' spoonful').replace('cooked surface','observed material surface')
                if policy['material'] in ['granular','strands']:
                    prompt=prompt.replace('Keep the food fully solid','Preserve separate grains or strands; do not merge them into a smooth solid lump')
                (out/'prompt.txt').write_text(prompt)
            jobs.append(dict(case=case,seed=seed,input=name,source=str(source)))
    shard=hashlib.sha256('\n'.join(cases).encode()).hexdigest()[:12]
    (root/'joint_detail'/f'plan_{shard}.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs),flush=True)


def compose(root,cases,sigma,output,variant='qwen_joint'):
    policy=json.loads((root/'policy.json').read_text());detail=policy['detail']
    for case in cases:
        for seed in policy['detail_seeds']:
            src=root/'joint_detail'/f'{case}_seed{seed}'/variant/f'sigma{sigma:g}_seed{seed}'
            dst=root/output/case/detail['variant']/f'sigma{detail["sigma"]:g}_seed{seed}';dst.mkdir(parents=True,exist_ok=True)
            for name in ['final.png','result.json']:shutil.copy2(src/name,dst/name)
        print(case,'joint photo fusion composed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--cases',nargs='+',required=True)
    p.add_argument('--stage',choices=['prepare','compose'],required=True);p.add_argument('--sigma',type=float,default=.28);p.add_argument('--output',default='joint_final')
    p.add_argument('--variant',default='qwen_joint')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.root,a.cases)
    else:compose(a.root,a.cases,a.sigma,a.output,a.variant)
