"""Run disjoint image shards on chosen GPUs; fusion parameters remain identical."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--split',default='evaluation');p.add_argument('--gpus',nargs='+',required=True)
    p.add_argument('--stages',nargs='+',choices=['geometry','finish','generate','detail','layers','exposure','harmonize'])
    a=p.parse_args();scripts=Path(__file__).resolve().parent;root=a.root.resolve()
    def stage(stage,i=0,shards=1):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpus[i])
        command=[sys.executable,str(scripts/'run_category_bite.py'),'--root',str(root),'--stage',stage,'--split',a.split,'--shard',str(i),'--shards',str(shards)]
        with (root/'logs'/f'{a.split}_{stage}_{i}.log').open('w') as f:subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    stages=['geometry','finish','generate']
    if 'detail' in json.loads((root/'policy.json').read_text()):stages.append('detail')
    if json.loads((root/'policy.json').read_text()).get('separate_surfaces'):stages.append('layers')
    if json.loads((root/'policy.json').read_text()).get('source_exposure'):stages.append('exposure')
    if json.loads((root/'policy.json').read_text()).get('harmonize'):stages.append('harmonize')
    if a.stages:stages=a.stages
    for name in stages:
        if name in ['finish','exposure']:stage(name)
        else:
            with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
                list(pool.map(lambda i:stage(name,i,len(a.gpus)),range(len(a.gpus))))
        print(a.split,name,'complete',flush=True)
    subprocess.run([sys.executable,str(scripts/'show_category_bite_results.py'),'--root',str(root)],check=True)


if __name__=='__main__':main()
