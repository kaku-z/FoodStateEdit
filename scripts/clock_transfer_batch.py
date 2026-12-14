"""Transfer the locked f28–64 clock to two seated spoons and two more fork plans."""
from pathlib import Path
from ray_batch import ROOT,T,output,json,sys,time,subprocess,hashlib,os,ThreadPoolExecutor

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    path=T/sys.argv[1]
    path.mkdir()
    jobs=[]
    for case in json.loads((T/'seat_ray1/plan.json').read_text())['cases']:
        jobs.append(dict(case,reference=str(T/'seat_ray1'/case['key'])))
    for group,base,sample in [('dev_extra','grid','s07'),('entry_repair','r1','s08')]:
        name=sample+'_fork'
        jobs.append(dict(key=name,src=str(T/'dev_extra/inputs'/sample),base=str(T/group/base/name),reference=str(T/group/'ray1'/name)))
    for row in jobs:
        rec=json.loads((Path(row['base'])/'withdraw.json').read_text())
        assert ('delay_fraction' in rec)==('camera_fraction' in rec)
        row['path_type']='delayed' if 'delay_fraction' in rec else 'arc'
    worker=ROOT/'scripts/transfer_density.py'
    formula=T/'continuous1/clock36.json'
    output(path/'plan.json',dict(cases=jobs,code=hashlib.sha256(worker.read_bytes()).hexdigest(),
           adaptation=hashlib.sha256((worker.parent/'phase_density.py').read_bytes()).hexdigest(),
           parameters=hashlib.sha256(formula.read_bytes()).hexdigest(),phase='constrained transfer from frozen clock'))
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
        rows=list(pool.map(execute,jobs[2:]+jobs[:2]))
    output(path/'outcomes.json',rows)
    assert all(q['exit_code']==0 for q in rows),rows
