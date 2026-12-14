"""Recompute continuous time on the geometric compromise, before changing the support appearance."""
from pathlib import Path
from ray_batch import ROOT,T,output,json,sys,time,subprocess,hashlib,os,ThreadPoolExecutor


def roster_for(study):
    paths=[T/'beat3/plan.json',T/'clock_transfer2/plan.json']
    rows=[q for p in paths for q in json.loads(p.read_text(encoding='utf8'))['cases']]
    fork=study=='forks'
    entry='relief1' if fork else 'relief_contact1'
    roster=[r for r in rows if r['key'].endswith('_fork')==fork and not r['key'].startswith(('s07_','s08_'))]
    assert study in ('forks','support') and len(roster)==len(set(r['key'] for r in roster))==(6 if fork else 4)
    for r in roster:
        ref=T/entry/r['key']
        rec=json.loads((ref/'orientation.json').read_text(encoding='utf8'))
        digest=hashlib.sha256((Path(r['base'])/'motion.npz').read_bytes()).hexdigest()
        assert rec['old_sha256']==digest and (ref/'complete.json').is_file()
        r['reference']=str(ref)
        r['path_type']='arc'
    return roster


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    path=T/sys.argv[2]
    assert path.parent==T
    jobs=roster_for(sys.argv[1])
    path.mkdir()
    worker=ROOT/'scripts/transfer_density.py'
    formula=T/'continuous1/clock36.json'
    output(path/'plan.json',dict(cases=jobs,code=hashlib.sha256(worker.read_bytes()).hexdigest(),
           adaptation=hashlib.sha256((worker.parent/'phase_density.py').read_bytes()).hexdigest(),
           parameters=hashlib.sha256(formula.read_bytes()).hexdigest(),phase='balanced rotation and continuously limited lift'))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def execute(job):
        name=job['key']
        args=[sys.executable,'-Bu',worker,job['src'],job['base'],job['reference'],path/name,job['path_type']]
        t=time.time()
        with (path/(name+'.log')).open('xb') as f:
            r=subprocess.run(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        rec=dict(key=name,exit_code=r.returncode,seconds=round(time.time()-t,2))
        output(path/(name+'.exit.json'),rec)
        print(rec,flush=True)
        return rec
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(execute,jobs))
    output(path/'outcomes.json',rows)
    assert all(q['exit_code']==0 for q in rows),rows
