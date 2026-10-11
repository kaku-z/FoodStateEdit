"""Reuse one Qwen instance across appearance stages and independent scene roots."""
import argparse,os,sys,time,json,traceback
from pathlib import Path
import run_category_bite
import probe_mld3_metal_conditioning as backend


def main():
    p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',type=Path,required=True)
    p.add_argument('--stages',nargs='+',default=['generate','detail','layers','exposure','harmonize']);p.add_argument('--progress',type=Path);a=p.parse_args()
    cache={};original=backend.load_pipeline;loads=[]
    def cached(resident=False):
        key=(str(backend.VENDOR),str(backend.MODELS),resident)
        if key not in cache:
            start=time.monotonic();cache[key]=original(resident=resident);loads.append(dict(seconds=time.monotonic()-start,key=list(key)))
        return cache[key]
    backend.load_pipeline=cached
    def execute(python,name,args,env):
        if name!='refine_whole_bite_lift.py':return False
        import refine_whole_bite_lift
        saved=sys.argv;sys.argv=[name,*map(str,args)]
        try:refine_whole_bite_lift.main()
        finally:sys.argv=saved
        return True
    failures=[]
    for root in a.roots:
        start=time.monotonic();records=[]
        for stage in a.stages:
            if a.progress:
                progress=json.loads(a.progress.read_text());progress.update(stage=stage,stage_started_at=time.time(),updated_at=time.time())
                temp=a.progress.with_suffix('.resident.tmp');temp.write_text(json.dumps(progress));temp.replace(a.progress)
            saved=sys.argv;sys.argv=['run_category_bite.py','--root',str(root),'--stage',stage,'--split','all']
            stamp=time.monotonic()
            try:run_category_bite.main(executor=execute)
            except Exception as exc:
                failure=dict(root=str(root),stage=stage,error=str(exc),traceback=traceback.format_exc())
                (root/'logs/resident_failure.json').write_text(json.dumps(failure,indent=2))
                failures.append(failure);print(json.dumps(failure),flush=True)
                break
            finally:sys.argv=saved
            records.append(dict(stage=stage,seconds=time.monotonic()-stamp))
            if a.progress:
                progress['completed_stages'].append(stage);progress['updated_at']=time.time()
                temp=a.progress.with_suffix('.resident.tmp');temp.write_text(json.dumps(progress));temp.replace(a.progress)
        else:
            (root/'logs/resident.json').write_text(json.dumps(dict(stages=records,seconds=time.monotonic()-start,model_loads=loads,cache_entries=len(cache)),indent=2))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
