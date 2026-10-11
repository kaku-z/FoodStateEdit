"""Run one worker's source-only material scenes; retain every attempted case."""
import argparse,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from run_category_bite import GEO,QWEN,SAM,MODEL


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--cases',nargs='+',required=True)
    p.add_argument('--prepare-only',action='store_true');a=p.parse_args();scripts=Path(__file__).resolve().parent
    env=dict(os.environ,PYTHONPATH=str(scripts.parent)+':'+MODEL+'/compat_packages',PYOPENGL_PLATFORM='egl',OMP_NUM_THREADS='4')
    ready=[]
    for case in a.cases:
        root=a.root/'runs'/case;root.mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True)
        row=next(r for r in json.loads((a.root/'manifest.json').read_text())['cases'] if r['id']==case)
        (root/'manifest.json').write_text(json.dumps(dict(cases=[row]),indent=2));shutil.copy2(a.root/'plans'/case/'policy.json',root/'policy.json')
        for name in ['inputs','context']:
            (root/name).mkdir(exist_ok=True);shutil.copytree(a.root/name/case,root/name/case,dirs_exist_ok=True)
        status=dict(case=case,status='preparing',started_at=time.time())
        try:
            selection=json.loads((root/'context'/case/'selection.json').read_text())
            if selection['status']!='selected':
                status.update(status='unsupported',reason=selection['reason']);continue
            for stage in ['geometry','finish']:
                with (root/'logs'/f'{stage}.log').open('w') as log:
                    subprocess.run([GEO,str(scripts/'run_category_bite.py'),'--root',str(root),'--stage',stage],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            status.update(status='prepared');ready.append(root)
        except Exception as exc:status.update(status='failed',error=str(exc),traceback=traceback.format_exc())
        finally:(root/'run_status.json').write_text(json.dumps(status,indent=2))
    if a.prepare_only or not ready:return
    # One model load across every appearance stage and scene in this worker.
    with (a.root/f'resident_{os.environ.get("CUDA_VISIBLE_DEVICES","0")}.log').open('w') as log:
        result=subprocess.run([QWEN,str(scripts/'run_resident_bite.py'),'--roots',*map(str,ready)],env=env,stdout=log,stderr=subprocess.STDOUT)
    for root in ready:
        status=json.loads((root/'run_status.json').read_text());complete=(root/'logs/resident.json').exists()
        status.update(status='complete' if complete else 'failed',appearance_exit=result.returncode,finished_at=time.time())
        (root/'run_status.json').write_text(json.dumps(status,indent=2))
    completed=[root for root in ready if (root/'logs/resident.json').exists()]
    if completed:
        with (a.root/f'measure_{os.environ.get("CUDA_VISIBLE_DEVICES","0")}.log').open('w') as log:
            subprocess.run([SAM,str(scripts/'measure_material_outputs.py'),'--roots',*map(str,completed)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
