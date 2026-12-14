"""Apply the exact frozen planner to all reconstructed one-click scenes and all three utensils."""
from concurrent.futures import ThreadPoolExecutor
from benchmark_pickups import BASE,ROOT,TOOLS,save
from pathlib import Path
from hashlib import sha256
import subprocess
import time
import json
import os
import sys


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def run(d):
    exp=d/'grid'
    exp.mkdir()
    rows=read(d/'attempts.json')
    frozen=read(BASE/'grid1'/'protocol.json')['hashes']
    code={name:digest for name,digest in frozen.items() if name.endswith('.py')}
    assert len(code)>0
    assert all(sha256((ROOT/name).read_bytes()).hexdigest()==v for name,v in code.items())
    tasks=[]
    for r in rows:
        name=r['name']
        assert sha256((d/(name+'.log')).read_bytes()).hexdigest()==r['log_sha']
        for t in TOOLS:
            tasks.append(dict(sample=name,tool=t,id=name+'_'+t,observed=r['exit_code']==0))
    assert len(tasks)==len({x['id'] for x in tasks})==18
    save(exp/'protocol.json',dict(attempts=tasks,code=code,experiment='Same frozen planner; image and one supplied point'))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1',OMP_NUM_THREADS='1',
             PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    def request(q):
        key=q['id']
        if not q['observed']:
            assert not (d/'inputs'/q['sample']/'identity.json').exists()
            print('upstream rejection',key,flush=True)
            return dict(q,status='observation_failed')
        args=[sys.executable,'-Bu',str(ROOT/'scripts'/'run_joint_pickup.py'),
              str(d/'inputs'/q['sample']),q['tool'],str(exp/key)]
        start=time.time()
        print('start',key,flush=True)
        with (exp/(key+'.log')).open('xb') as f:
            result=subprocess.run(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        success=(exp/key/'complete.json').is_file()
        assert success==(result.returncode==0)
        rec=dict(q,exit_code=result.returncode,elapsed=time.time()-start,
                 status='control' if success else 'planning_failed')
        print(key,rec['status'],flush=True)
        save(exp/(key+'.exit.json'),rec)
        return rec
    with ThreadPoolExecutor(max_workers=3) as pool:
        finished=list(pool.map(request,tasks))
    assert all(sha256((ROOT/name).read_bytes()).hexdigest()==v for name,v in code.items())
    bad=[q['id'] for q in finished if q['status']!='control']
    save(exp/'attempts.json',dict(rows=finished,failed=bad,n=len(finished)-len(bad)))
    if bad:
        raise SystemExit('rejected requests '+str(bad))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    run(BASE/sys.argv[1])
