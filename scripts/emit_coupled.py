"""Generate the fixed, common ten-motion development set; do not replace any rejected action."""
from coupled_pickup import inputs,Path,np,sys,sha,T,ROOT,save,read
from ray_batch import subprocess,ThreadPoolExecutor,os,time


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    runner=Path(__file__).with_name('coupled_pickup.py')
    ambient=runner.with_name('receiver_ambient.py')
    jobs=inputs()
    d=T/sys.argv[1]
    assert d.parent==T
    config=dict(cases=jobs,code=sha(runner),ambient=sha(ambient),time=sha(T/'beat3/clock.json'),
        criteria='6 valid fork plans, 2 force-resolved chopstick plans and 2 reseated spoon plans. No replacement.')
    d.mkdir()
    save(d/'inputs.json',config)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def execute(job):
        k=job['key']
        t=time.monotonic()
        with (d/(k+'.log')).open('xb') as f:
            r=subprocess.run([sys.executable,'-Bu',runner,d.name,k],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        q=dict(key=k,exit_code=r.returncode,seconds=round(time.monotonic()-t,2))
        save(d/(k+'.exit.json'),q)
        print(q,flush=True)
        return q
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(execute,jobs))
    save(d/'outcomes.json',results)
    assert sha(runner)==config['code'] and sha(ambient)==config['ambient']
    assert all(q['exit_code']==0 for q in results),results
