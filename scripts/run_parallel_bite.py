"""Execute the unchanged appearance recipe as a multi-GPU dependency graph."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
import time

import run_category_bite


def split_requests(args):
    """One request per case and explicit seed; preserve all inference arguments."""
    args=list(map(str,args))
    def values(flag):
        start=args.index(flag)+1;end=start
        while end<len(args) and not args[end].startswith('--'):end+=1
        return start,end,args[start:end]
    cs,ce,cases=values('--cases')
    seeds=values('--seeds')[2] if '--seeds' in args else [None]
    for case in cases:
        for seed in seeds:
            one=args[:cs]+[case]+args[ce:]
            if seed is not None:
                start=one.index('--seeds')+1;end=start
                while end<len(one) and not one[end].startswith('--'):end+=1
                one=one[:start]+[seed]+one[end:]
            yield one


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--gpus',nargs='+',required=True);p.add_argument('--progress',type=Path)
    a=p.parse_args();root=a.root;scripts=Path(__file__).resolve().parent
    started=time.monotonic();workers=[];available=Queue();records=[];batches=[]
    pool=ThreadPoolExecutor(max_workers=len(a.gpus));pending=[];defer=False;stage='generate'
    def progress(active=(),completed=()):
        if not a.progress:return
        value=json.loads(a.progress.read_text())
        value.update(stage=active[0] if active else stage,active_stages=list(active),
                     execution='parallel-v6',gpus=a.gpus,updated_at=time.time())
        value['completed_stages']=list(dict.fromkeys(value['completed_stages']+list(completed)))
        temp=a.progress.with_suffix('.parallel.tmp');temp.write_text(json.dumps(value));temp.replace(a.progress)
    def inference(args,label):
        worker=available.get();stamp=time.monotonic()
        try:
            if not worker.get('ready'):
                ready=json.loads(worker['process'].stdout.readline())
                worker.update(ready=True,load_seconds=ready['load_seconds'])
            process=worker['process']
            process.stdin.write(json.dumps(dict(args=args))+'\n');process.stdin.flush()
            line=process.stdout.readline()
            if not line:raise RuntimeError('GPU worker stopped; see '+worker['log_path'])
            response=json.loads(line)
            if not response['ok']:raise RuntimeError(response['error'])
            records.append(dict(stage=label,gpu=worker['gpu'],args=args,
                                inference_seconds=response['seconds'],wall_seconds=time.monotonic()-stamp))
        finally:available.put(worker)
    def execute(python,name,args,env):
        if name!='refine_whole_bite_lift.py':return False
        futures=[pool.submit(inference,request,stage) for request in split_requests(args)]
        if defer:pending.extend(futures)
        else:
            for future in futures:future.result()
        return True
    def run(name,phase='all'):
        nonlocal stage
        stage=name;saved=sys.argv
        sys.argv=['run_category_bite.py','--root',str(root),'--stage',name,'--phase',phase]
        try:run_category_bite.main(executor=execute)
        finally:sys.argv=saved
    def wait():
        for future in pending:future.result()
        pending.clear()
    try:
        for gpu in a.gpus:
            path=root/'logs'/('qwen_gpu'+gpu+'.log');log=path.open('w')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1')
            process=subprocess.Popen([run_category_bite.QWEN,str(scripts/'qwen_bite_worker.py')],
                env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
            worker=dict(gpu=gpu,process=process,log=log,log_path=str(path));workers.append(worker);available.put(worker)
        stamp=time.monotonic();progress(['generate']);run('generate')
        batches.append(dict(stages=['generate'],seconds=time.monotonic()-stamp));progress(completed=['generate'])
        stamp=time.monotonic();branches=['detail','layers','exposure'];progress(branches)
        # Empty steel needs the detail crop, but neither needs generated food.
        # Source preparation is finished before any branch reads shared inputs.
        for branch in branches:run(branch,'prepare')
        defer=True
        for branch in branches:run(branch,'infer')
        wait();defer=False
        for branch in branches:run(branch,'compose')
        batches.append(dict(stages=branches,seconds=time.monotonic()-stamp));progress(completed=branches)
        stamp=time.monotonic();progress(['harmonize']);run('harmonize')
        batches.append(dict(stages=['harmonize'],seconds=time.monotonic()-stamp));progress(completed=['harmonize'])
    finally:
        pool.shutdown(wait=True)
        for worker in workers:
            worker['process'].stdin.close()
            worker['process'].wait()
            worker['log'].close()
        (root/'logs/parallel.json').write_text(json.dumps(dict(seconds=time.monotonic()-started,
            gpus=a.gpus,model_loads=[dict(gpu=w['gpu'],seconds=w.get('load_seconds')) for w in workers],
            batches=batches,tasks=records,recipe=json.loads((root/'policy.json').read_text()).get('inference_steps','40 steps per stage')),
            indent=2))


if __name__=='__main__':main()
