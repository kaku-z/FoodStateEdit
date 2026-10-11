"""Detached gp40 job: run the frozen recipe and publish stage-level status."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

GEO = '/host/space0/guo-z/tf-ufi/food3d_pilot_20260928/venv/bin/python'
QWEN = '/mnt/tmp/guo-z_first_bite_structure_20260930_runtime/venv/bin/python'
SAM = '/home/yanai-lab/guo-z/.conda/envs/sam3_env/bin/python'
STAGES = ['observe', 'geometry', 'finish', 'generate', 'detail', 'layers', 'exposure', 'harmonize']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--mode',choices=['legacy','material'],default='legacy')
    parser.add_argument('--max-gpus',type=int,default=6)
    parser.add_argument('--profile',choices=['balanced','full'])
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    job_lock = (root / 'runner.lock').open('w')
    try:
        fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    if (root / 'status.json').exists():
        if json.loads((root / 'status.json').read_text())['status'] in ['complete', 'unsupported']:
            return
    started = time.time()
    state = dict(status='waiting_gpu', stage='waiting_gpu', completed_stages=[], started_at=started,
                 pid=os.getpid(), gpu=args.gpu)

    def update(**fields):
        state.update(fields, updated_at=time.time(), elapsed_seconds=round(time.time() - started))
        temp = root / 'status.tmp'
        temp.write_text(json.dumps(state, indent=2), encoding='utf-8')
        temp.replace(root / 'status.json')

    try:
        update()
        gpu_lock = open('/tmp/foodstateedit-demo-gpu%d.lock' % args.gpu, 'w')
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        while True:
            memory, utilization = subprocess.check_output([
                'nvidia-smi', '-i', str(args.gpu), '--query-gpu=memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'], text=True).strip().split(',')
            if int(memory) < 1500 and int(utilization) < 10:
                break
            update()
            time.sleep(15)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONUNBUFFERED='1',
                   OMP_NUM_THREADS='4', PYOPENGL_PLATFORM='egl',PYTHONPATH=str(args.code))
        scripts = args.code / 'scripts'
        def configure_plan():
            shutil.copy2(root/'plans'/case/'policy.json',root/'policy.json')
            if args.profile:
                sys.path.insert(0,str(scripts))
                from bite_inference_policy import configure
                policy=configure(json.loads((root/'policy.json').read_text()),args.profile)
                (root/'policy.json').write_text(json.dumps(policy,indent=2))
        with (root / 'pipeline.log').open('a', buffering=1) as log:
            update(status='running', stage='prepare')
            subprocess.run([GEO, str(scripts / 'prepare_category_bite_inputs.py'),
                            '--images', str(root / 'upload'), '--output', str(root),
                            '--policy', str(root / 'policy.json')], env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
            case = json.loads((root / 'manifest.json').read_text())['cases'][0]['id']
            update(case=case)
            if args.mode=='material':
                update(stage='plan',stage_started_at=time.time())
                subprocess.run([QWEN,str(scripts/'plan_material_bite.py'),'--root',str(root),'--template',str(root/'policy.json')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                configure_plan()
                plan=json.loads((root/'policy.json').read_text());state['completed_stages'].append('plan')
                update(food_name=plan['food_name'],material=plan['material'])
            for stage in (STAGES[:3] if args.mode=='material' else STAGES):
                update(stage=stage, stage_started_at=time.time())
                log.write('\n=== ' + stage + ' ===\n')
                subprocess.run([GEO, str(scripts / 'run_category_bite.py'), '--root', str(root),
                                '--stage', stage, '--split', 'all'], env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
                state['completed_stages'].append(stage)
                if stage == 'observe':
                    selection = json.loads((root / 'context' / case / 'selection.json').read_text())
                    if selection['status']!='selected' and args.mode=='material':
                        update(stage='plan',alternative_from=plan['food_name'])
                        subprocess.run([QWEN,str(scripts/'plan_material_bite.py'),'--root',str(root),'--template',str(root/'policy.json'),'--alternative'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                        configure_plan()
                        update(stage='observe')
                        subprocess.run([GEO,str(scripts/'run_category_bite.py'),'--root',str(root),'--stage','observe'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                        selection=json.loads((root/'context'/case/'selection.json').read_text())
                        plan=json.loads((root/'policy.json').read_text());update(food_name=plan['food_name'],material=plan['material'],alternative_attempted=True)
                    if selection['status'] != 'selected':
                        update(status='unsupported', reason=selection.get('reason', 'No suitable portion found'), finished_at=time.time())
                        return
                update()
            if args.mode=='material':
                # Borrow only idle GPUs and retain their cooperative locks until
                # appearance finishes. One GPU still runs the original recipe.
                gpus=[str(args.gpu)];extra_locks=[]
                policy=json.loads((root/'policy.json').read_text())
                exposed=any(row['ingredient_supported'] for row in json.loads((root/'source_exposure/plan.json').read_text()))
                scene_count=1 if policy.get('share_scene_appearance') else len(policy['detail_seeds'])
                slots=min(args.max_gpus,len(policy['detail_seeds'])+scene_count*(1+int(exposed)))
                rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                for row in rows.splitlines():
                    gpu,memory,utilization=map(int,row.split(','))
                    if len(gpus)>=slots:break
                    if gpu==args.gpu or memory>=1500 or utilization>=10:continue
                    lock=open('/tmp/foodstateedit-demo-gpu%d.lock'%gpu,'w')
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock.close();continue
                    extra_locks.append(lock);gpus.append(str(gpu))
                update(gpus=gpus,execution='parallel-v6' if len(gpus)>1 else 'resident-v5',inference_profile=policy.get('inference_profile','full'))
                command=([GEO,str(scripts/'run_parallel_bite.py'),'--root',str(root),'--gpus',*gpus] if len(gpus)>1 else
                         [QWEN,str(scripts/'run_resident_bite.py'),'--roots',str(root)])
                try:subprocess.run([*command,'--progress',str(root/'status.json')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                finally:
                    for lock in extra_locks:lock.close()
                state.update(json.loads((root/'status.json').read_text()))
                update(stage='measure',stage_started_at=time.time())
                subprocess.run([SAM,str(scripts/'measure_material_outputs.py'),'--roots',str(root)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                quality=json.loads((root/'measurements/summary.json').read_text());state['completed_stages'].append('measure')
                update(quality=quality,quality_status='needs_attention' if any(r['flags'] for r in quality) else 'geometry_measured')
        export = root / 'export'
        export.mkdir(exist_ok=True)
        policy = json.loads((root / 'policy.json').read_text())
        shutil.copy2(root / 'inputs' / case / 'before.png', export / 'before.png')
        shutil.copy2(root / 'context' / case / 'selected.png', export / 'selected.png')
        shutil.copy2(root / 'policy.json', export / 'policy.json')
        shutil.copy2(root / 'context' / case / 'selection.json', export / 'selection.json')
        if args.mode=='material':
            shutil.copy2(root/'measurements/summary.json',export/'quality.json')
            shutil.copy2(root/'plans'/case/'source_plan.json',export/'source_plan.json')
        for seed in policy['detail_seeds']:
            folder = (root / policy['final_tree'] / case / policy['detail']['variant'] /
                      ('sigma%g_seed%d' % (policy['detail']['sigma'], seed)))
            shutil.copy2(folder / 'final.png', export / ('result_%d.png' % seed))
            shutil.copy2(folder / 'result.json', export / ('result_%d.json' % seed))
        update(stage='export')
        completion=dict(state,status='complete',stage='complete',finished_at=time.time())
        (export/'run.json').write_text(json.dumps(completion,indent=2))
        with zipfile.ZipFile(root/'export.zip','w',zipfile.ZIP_DEFLATED) as bundle:
            for file in export.iterdir():bundle.write(file,'export/'+file.name)
            bundle.write(root/'pipeline.log','pipeline.log')
        # Publish completion only after the transfer bundle exists.
        update(**completion)
    except Exception as exc:
        with (root / 'pipeline.log').open('a') as log:
            traceback.print_exc(file=log)
        update(status='failed', error=str(exc), failed_stage=state.get('stage'), finished_at=time.time())
        raise


if __name__ == '__main__':
    main()
