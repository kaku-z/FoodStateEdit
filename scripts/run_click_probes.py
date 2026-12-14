"""Run each RGB and click as an independent foreground process before measuring against the old targets."""
from pathlib import Path
import subprocess
import sys
import os
import json
from hashlib import sha256

src=Path(__file__).resolve().parent
base=src.parent/'outputs'
t=base/'pickup_transfer_20261213'
r=base/'pickup_contact_20261213'


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def main(tag,images,prediction):
    d=t/tag
    d.mkdir()
    queries=json.loads((images/'clicks.json').read_text())
    complete=json.loads((prediction/'completed.json').read_text())
    assert complete['requests']==queries
    assert len(queries)==len(complete['rows'])==6
    files=[src/f for f in ('decode_click_scene.py','build_pickup_rgbd.py','export_pickup_scenes.py')]
    hashes={p.name:sha(p) for p in files}
    with (d/'protocol.json').open('x') as f:
        json.dump(dict(hashes=hashes,raw_sha=sha(prediction/'completed.json'),
            inputs=queries,selection='maximum predicted mask quality among point-containing components of 151 to 27647 pixels',
            failure='one request per process, failures retained, no alternative masks supplied'),f,indent=2)
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    runs=[]
    for q in queries:
        name=Path(q['file']).stem
        log=d/(name+'.log')
        with log.open('xb') as f:
            res=subprocess.run([sys.executable,'-Bu',str(src/'decode_click_scene.py'),
                str(images),str(prediction),name,str(d)],env=env,stdout=f,stderr=subprocess.STDOUT)
        print(name,'exit',res.returncode,log.read_text(encoding='utf8').splitlines()[-1][:130],flush=True)
        runs.append(dict(name=name,exit_code=res.returncode,log_sha=sha(log)))
    assert hashes=={p.name:sha(p) for p in files}
    with (d/'attempts.json').open('x') as f:
        json.dump(runs,f,indent=2)
    rejected=[q['name'] for q in runs if q['exit_code']!=0]
    if rejected:
        raise SystemExit('scene construction stopped for '+str(rejected))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(sys.argv[1],r/sys.argv[2],r/sys.argv[3])
