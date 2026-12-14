"""Request matrix on six already-used photographs. One independent process per cell, no retry."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from hashlib import sha256
import json
import os
import time
import sys
import subprocess


ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs'/'pickup_transfer_20261213'
SCENES=dict(cross=('potato','broccoli','pineapple'),new_geometry=('roast','chicken','sausage'))
TOOLS=('fork','chopsticks','spoon')


def save(path,obj):
    with path.open('x',encoding='utf8') as out:
        json.dump(obj,out,indent=2)


def hashes():
    paths=[p for folder in ('utensils','video','conservation') for p in (ROOT/'foodstateedit'/folder).glob('*.py')]
    paths+=list((ROOT/'scripts').glob('*pickup*.py'))
    paths+=[BASE/g/'inputs'/name/f for g,names in SCENES.items() for name in names
            for f in ('scene.npz','surface.npz','identity.json')]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main(dst):
    dst.mkdir()
    cases=[]
    for group,names in SCENES.items():
        for name,tool in product(names,TOOLS):
            cases.append(dict(group=group,name=name,tool=tool,id=name+'_'+tool))
    assert len(cases)==len({q['id'] for q in cases})==18
    source=hashes()
    save(dst/'protocol.json',dict(roles='development only, 3 initial and 3 prior photographs, no held-out data',
        success='Generated a control sequence only. No claim of perceptual success or physical ground truth.',
        resolution=[640,480],fps=24,frames=65,attempts=cases,hashes=source))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
             PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    def run(q):
        i=q['id']
        start=time.time()
        inp=BASE/q['group']/'inputs'/q['name']
        out=dst/i
        print('request',i,flush=True)
        with (dst/(i+'.log')).open('xb') as f:
            job=subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/'run_joint_pickup.py'),
                                str(inp),q['tool'],str(out)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        assert (out/'complete.json').is_file()==(job.returncode==0),i
        r=dict(q,exit_code=job.returncode,elapsed_seconds=time.time()-start)
        save(dst/(i+'.exit.json'),r)
        print('exit',i,job.returncode,round(r['elapsed_seconds'],1),flush=True)
        return r
    with ThreadPoolExecutor(max_workers=3) as pool:
        records=list(pool.map(run,cases))
    assert hashes()==source
    rejected=[q['id'] for q in records if q['exit_code']!=0]
    save(dst/'all_attempts.json',dict(controls=len(records)-len(rejected),failed=rejected,rows=records))
    print('failed requests',rejected,flush=True)
    if rejected:
        sys.exit(1)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    main(BASE/sys.argv[1])
