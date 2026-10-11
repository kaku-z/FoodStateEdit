"""Source RGB -> food identity, material operator and per-scene policy."""
import argparse, copy, json
from pathlib import Path
from PIL import Image
from diagnose_mld4_semantics import SourceVLM

PROMPT='''Inspect this original photograph only. Plan a plausible first spoonful from the main food, not a garnish chosen just because it is easy. Describe only visible evidence. Choose a clear food region on a visible plate or shallow bowl. Return one JSON object with:
food_name: short English name suitable for segmentation;
segmentation_prompts: two short English names for exactly that visible ingredient;
material: one of compact_solid, soft_solid, granular, strands, liquid;
preferred_action: whole, cut, or scoop. Use scoop for creamy dips, hummus, mashed foods, loose curds, grains and noodles; use cut for continuous firm food; whole for an intact bite-size item. Material and action are separate decisions;
appearance: a precise English description of the observed colour, texture, cooking state and shape, without assuming all food is meat or has casing;
interior: likely interior appearance for this food, explicitly an inference if not visible;
support: plate or food;
support_description: observed material immediately next to and underneath the chosen region;
box_xyxy: approximate food region in normalized coordinates 0..1000;
confidence: 0..1;
evidence: brief visible evidence for material choice.
For rice/couscous/loose grains choose granular; noodles/spaghetti choose strands; intact pieces of vegetables, meat, fruit, nuts or dumplings choose compact_solid; tofu/egg/cake/fish choose soft_solid. A flat cut surface is not proof of a thin object. Do not invent a hand or a spoon already present.'''


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--template',type=Path,required=True)
    p.add_argument('--alternative',action='store_true')
    p.add_argument('--cases',nargs='+');p.add_argument('--model',type=Path,default=Path('/host/space0/guo-z/FluxSAM-Seg/models/GLM-4.6V-Flash'));a=p.parse_args()
    cached=Path('/mnt/tmp/guo-z_material_runtime/GLM-4.6V-Flash')
    if (cached/'copy.complete').exists() and a.model==Path('/host/space0/guo-z/FluxSAM-Seg/models/GLM-4.6V-Flash'):a.model=cached
    base=json.loads(a.template.read_text());vlm=SourceVLM(a.model)
    for row in json.loads((a.root/'manifest.json').read_text())['cases']:
        if a.cases and row['id'] not in a.cases:continue
        folder=a.root/'plans'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        prompt=PROMPT
        if a.alternative:
            prior=json.loads((folder/'policy.json').read_text())
            prompt+='\nA prior proposal ('+prior['food_name']+') could not be localized into a usable portion by image segmentation. Select a DIFFERENT clearly visible main food. Prefer a discrete intact piece with a clear boundary. This is a source-image-only alternative, not permission to invent food.'
            for name in ['source_plan.json','policy.json']:(folder/('first_'+name)).write_bytes((folder/name).read_bytes())
        response=vlm.query(Image.open(a.root/row['input']).convert('RGB'),prompt,max_new_tokens=900)
        (folder/'source_plan.json').write_text(json.dumps(response,indent=2))
        plan=response['parsed']
        if 'food_name' not in plan:raise ValueError('Source material planner did not return food_name: '+row['id'])
        material=plan['material'];policy=copy.deepcopy(base)
        policy.update(version='material-transfer-v5',category='target_food',segmentation_prompt=plan['food_name'],
                      segmentation_prompts=plan.get('segmentation_prompts',[plan['food_name']]),family_observation=False,
                      material=material,preferred_action=plan.get('preferred_action'),food_name=plan['food_name'],description=plan['appearance'],source_plan=plan,
                      surface_reconstruction='material',adaptive_thickness=True,source_exposure=True,
                      thickness_width_ratio={'compact_solid':.30,'soft_solid':.20,'granular':.28,'strands':.25,'liquid':.12}[material],
                      pitch_candidates=[14,24,34],adaptive_pose=True,allow_weak_observation=False,
                      food_colour=False,area_plate_range=[.004,.035],max_length_plate_width=.22,
                      adaptive_bowl=True,scope='RGB-only material-specific spoonful selection on visible dish support; hidden geometry is inferred')
        policy.update(experiment_role='Source-only cross-dataset material transfer; all inputs and both seeds retained',
                      decision='No universal visual acceptance claim; output geometry measurements are diagnostics')
        policy['detail']['fidelity_prompt']=True
        policy['detail']['cut_material_weight']=.18
        (folder/'policy.json').write_text(json.dumps(policy,indent=2))
        print(json.dumps(dict(case=row['id'],material=material,food_name=plan['food_name'])),flush=True)


if __name__=='__main__':main()
