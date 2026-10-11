"""Manifest-driven category experiment. Each image uses the same frozen policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

GEO='/host/space0/guo-z/tf-ufi/food3d_pilot_20260928/venv/bin/python'
QWEN='/mnt/tmp/guo-z_first_bite_structure_20260930_runtime/venv/bin/python'
SAM='/home/yanai-lab/guo-z/.conda/envs/sam3_env/bin/python'
MODEL='/host/space0/guo-z/tf-ufi/food3d_repair_20260928'


def main(executor=None):
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=['all','observe','geometry','finish','generate','detail','layers','exposure','harmonize'],default='all')
    p.add_argument('--phase',choices=['all','prepare','infer','compose'],default='all',help='Split independent appearance inference from its input preparation and composition.')
    p.add_argument('--split',choices=['development','evaluation','all'],default='all')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--cases',nargs='+',help='Resume specified manifest entries with the same category policy.')
    a=p.parse_args();root=a.root.resolve();scripts=Path(__file__).resolve().parent;policy=root/'policy.json'
    (root/'logs').mkdir(exist_ok=True)
    if a.stage=='all':
        stages=['observe','geometry','finish','generate']
        if 'detail' in json.loads(policy.read_text()):stages.append('detail')
        if json.loads(policy.read_text()).get('separate_surfaces'):stages.append('layers')
        if json.loads(policy.read_text()).get('source_exposure'):stages.append('exposure')
        if json.loads(policy.read_text()).get('harmonize'):stages.append('harmonize')
        for stage in stages:
            subprocess.run([sys.executable,__file__,'--root',str(root),'--stage',stage,'--split',a.split,*(['--cases',*a.cases] if a.cases else [])],check=True)
        subprocess.run([sys.executable,str(scripts/'show_category_bite_results.py'),'--root',str(root)],check=True)
        return
    settings=json.loads(policy.read_text());manifest=json.loads((root/'manifest.json').read_text())
    rows=[r for r in manifest['cases'] if a.split=='all' or r['split']==a.split]
    if a.cases:rows=[r for r in rows if r['id'] in a.cases]
    rows=rows[a.shard::a.shards]
    env=dict(os.environ,OMP_NUM_THREADS='4',PYOPENGL_PLATFORM='egl',PYTHONPATH=str(scripts.parent))
    def run(python,name,*args):
        if a.phase!='all':
            phase=('infer' if name=='refine_whole_bite_lift.py' else
                   'compose' if name=='finish_category_materials.py' or
                   ('--stage' in args and args[args.index('--stage')+1]=='compose') else 'prepare')
            if phase!=a.phase:return
        if name=='refine_whole_bite_lift.py':
            args=(*args,'--steps',settings.get('inference_steps',{}).get(a.stage,40))
        e=env.copy()
        if python==GEO:e['PYTHONPATH']+=':'+MODEL+'/compat_packages'
        if executor and executor(python,name,args,e):return
        subprocess.run([python,str(scripts/name),*map(str,args)],env=e,check=True)
    if a.stage=='observe':
        if settings.get('material'):
            run(SAM,'observe_material_bite.py','--root',root)
        else:run(SAM,'observe_category_bite.py','--root',root,'--policy',policy)
        if settings.get('family_observation'):
            run(SAM,'observe_sausage_family.py','--root',root)
            run(GEO,'merge_category_observations.py','--root',root,'--tree','family_observations')
            run(SAM,'rescue_sausage_observations.py','--root',root)
            run(GEO,'merge_category_observations.py','--root',root,'--tree','rescue_observations')
            run(SAM,'rescue_sausage_observations.py','--root',root,'--zoom','--output-tree','zoom_observations')
            run(GEO,'merge_category_observations.py','--root',root,'--tree','zoom_observations')
        return
    selected=[]
    for r in rows:
        selection=json.loads((root/'context'/r['id']/'selection.json').read_text())
        if selection['status']=='selected':selected.append(r['id'])
    if not selected:
        print('No applicable scenes in this shard',flush=True);return
    if a.stage=='geometry':
        missing=[c for c in selected if not (root/'geometry'/c/'maps.npz').exists()]
        if missing:run(GEO,'build_whole_bite_lift.py','--root',root/'geometry','--source-root',root,'--cases',*missing,'--stage','depth')
        run(GEO,'build_whole_bite_lift.py','--root',root/'geometry','--source-root',root,
            '--cases',*selected,'--category-policy',policy,'--photographic','--stage','geometry')
    elif a.stage=='finish':
        run(QWEN,'complete_whole_bite_plate.py','--root',root/'geometry','--context',root/'context','--cases',*selected,
            *(['--constructed-cuts'] if settings.get('constructed_cuts') else []))
        run(QWEN,'prepare_whole_bite_condition.py','--source',root/'geometry','--output',root/'cases','--cases',*selected)
        if settings.get('material'):
            run(GEO,'category_source_exposure.py','--root',root,'--cases',*selected,'--stage','prepare')
        run(GEO,'spoon_reflection_prior.py','--root',root/'cases','--geometry-root',root/'geometry','--cases',*selected)
    elif a.stage=='generate':
        receipt=dict(policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),cases=selected,
            split=a.split,shard=a.shard,settings=settings,per_image_overrides=False)
        (root/'logs'/f'generate_{a.split}_{a.shard}.json').write_text(json.dumps(receipt,indent=2))
        run(QWEN,'refine_whole_bite_lift.py','--root',root/'cases','--cases',*selected,'--seeds',*settings.get('base_seeds',settings['seeds']),
            '--region','foreground','--food-anchor',settings['food_anchor'],'--food-anchor-band',settings['food_anchor_band'],
            '--food-anchor-surface','observed','--observed-context','--sigmas',settings['fusion_sigma'],'--output-name','qwen_category')
        run(QWEN,'compose_whole_bite_layers.py','--root',root/'cases','--context',root/'context',
            '--match-camera','--metal-colour','--geometry-coverage','--variants','qwen_category','--cases',*selected,'--output-folder','final')
    elif a.stage=='detail':
        detail=settings['detail'];variant=detail['variant'];tree=detail.get('tree','detail')
        run(GEO,'category_bite_detail.py','--root',root,'--cases',*selected,'--stage','prepare','--size',detail['size'],
            '--tree',tree,
            *(['--depth-focus'] if detail.get('depth_focus') else []))
        extra=['--observed-context'] if detail['observed_context'] else [
            {'source':'--source-reference','scene':'--scene-reference'}.get(detail.get('reference'),'--food-reference')]
        if detail.get('fidelity_prompt'):extra+=['--fidelity-prompt']
        run(QWEN,'refine_whole_bite_lift.py','--root',root/tree,'--cases',*selected,'--seeds',*settings['detail_seeds'],
            '--region','foreground','--sigmas',detail['sigma'],'--projection',detail['projection'],
            '--control-scale',detail['control_scale'],'--food-anchor',detail['food_anchor'],
            '--food-anchor-band',0,'--output-name',variant,'--reference-resolution',detail.get('reference_resolution',512),
            '--contour-context',detail.get('contour_context',0),'--rgb-layout',detail.get('rgb_layout',0),
            '--cut-material-weight',detail.get('cut_material_weight',.35),*extra)
        run(GEO,'category_bite_detail.py','--root',root,'--cases',*selected,'--stage','compose','--variant',variant,'--tree',tree)
        if settings.get('material_finish'):
            run(GEO,'finish_category_materials.py','--root',root,'--cases',*selected,'--variant',variant,'--tree',tree+'_final',
                *(['--food-colour'] if settings.get('food_colour') else []),
                *(['--scene-exposure'] if settings.get('scene_exposure') else []),
                *(['--observed-transport'] if settings.get('observed_transport') else []))
    elif a.stage=='layers':
        detail=settings['detail']
        run(GEO,'category_empty_spoon.py','--root',root,'--cases',*selected,'--stage','prepare')
        run(QWEN,'refine_whole_bite_lift.py','--root',root/'empty_detail','--cases',*selected,
            '--seeds',*([settings['scene_seed']] if settings.get('share_scene_appearance') else settings['detail_seeds']),'--region','foreground','--sigmas',.95,
            '--projection',0,'--control-scale',.85,'--food-anchor',0,'--output-name','qwen_empty')
        run(GEO,'category_empty_spoon.py','--root',root,'--cases',*selected,'--stage','compose',
            '--food-variant',detail['variant'],'--food-sigma',detail['sigma'])
    elif a.stage=='exposure':
        run(GEO,'category_source_exposure.py','--root',root,'--cases',*selected,'--stage','prepare')
        exposed=[r['case'] for r in json.loads((root/'source_exposure/plan.json').read_text()) if r['ingredient_supported']]
        if exposed:
            run(QWEN,'refine_whole_bite_lift.py','--root',root/'source_exposure','--cases',*exposed,
                '--seeds',*([settings['scene_seed']] if settings.get('share_scene_appearance') else settings['detail_seeds']),'--region','all','--sigmas',.85,'--projection',.5,
                '--control-scale',0,'--food-anchor',0,'--output-name','qwen_source_exposure')
        run(GEO,'category_source_exposure.py','--root',root,'--cases',*selected,'--stage','compose')
    elif a.stage=='harmonize':
        joint=settings['harmonize']
        run(GEO,'category_joint_harmonize.py','--root',root,'--cases',*selected,'--stage','prepare')
        inputs=[f'{c}_seed{s}' for c in selected for s in settings['detail_seeds']]
        run(QWEN,'refine_whole_bite_lift.py','--root',root/'joint_detail','--cases',*inputs,'--seed-from-metadata',
            '--sigmas',joint['sigma'],'--region','all','--projection',joint['projection'],
            '--control-scale',joint['control_scale'],'--food-anchor',joint.get('food_anchor',0),
            '--food-anchor-surface','all','--food-anchor-band',joint.get('food_anchor_band',0),
            '--rgb-layout',joint.get('rgb_layout',0),'--scene-style-reference','--output-name','qwen_joint_guarded')
        run(GEO,'category_joint_harmonize.py','--root',root,'--cases',*selected,'--stage','compose',
            '--sigma',joint['sigma'],'--variant','qwen_joint_guarded','--output','joint_final')


if __name__=='__main__':main()
