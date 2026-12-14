"""Paired, complete-case comparison; carry original grid refusals in the report."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,subprocess,time,hashlib

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'outputs/pickup_transfer_20261213'


def output(p,x):
    with p.open('x',encoding='utf-8') as f:
        json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)


def prior():
    grid=json.loads((T/'grid1/all_attempts.json').read_text('utf-8'))['rows']
    good=[q for q in grid if q['exit_code']==0 and q['tool']!='spoon']
    extra=[q for q in grid if q['tool']=='spoon' and (T/'cross/equilibrium4'/q['id']/'complete.json').is_file()]
    assert len(grid)==18 and len(good)==9 and len(extra)==2
    return [dict(key=q['id'],src=str(T/q['group']/'inputs'/q['name']),
                 base=str(T/('cross/equilibrium4' if q['tool']=='spoon' else 'grid1')/q['id'])) for q in good+extra]


def run(work,stage,items,code,threads=2):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sources={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in code}
    output(work/(stage+'.json'),dict(cases=items,sources=sources,stage=stage))
    def process(job):
        key=job['key']
        args=[sys.executable,'-Bu',str(code[0]),job['src'],job['base'],str(work/key)]
        log=work/(key+'.'+stage+'.log')
        t=time.time()
        with log.open('xb') as f:
            status=subprocess.run(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        report=dict(key=key,exit_code=status.returncode,seconds=round(time.time()-t,2))
        output(work/(key+'.'+stage+'.exit.json'),report)
        print(report,flush=True)
        return report
    with ThreadPoolExecutor(max_workers=threads) as pool:
        records=list(pool.map(process,items))
    assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==v for f,v in sources.items())
    output(work/(stage+'_results.json'),records)
    failures=[r['key'] for r in records if r['exit_code']]
    assert not failures,failures


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    root=T/sys.argv[1]
    stage=sys.argv[2]
    if stage=='plan':
        root.mkdir()
    else:
        assert stage=='render' and root.is_dir()
    scripts={'plan':['solve_ray_motion','ray_lift','com_margin'],
             'render':['render_ray_motion','solve_ray_motion','ray_lift']}[stage]
    run(root,stage,prior(),[ROOT/'scripts'/(t+'.py') for t in scripts])
