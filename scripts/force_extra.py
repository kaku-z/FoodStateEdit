"""Apply the unchanged force-grip solver to the two historical development single-point scenes."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import traceback

assert __debug__
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'outputs/pickup_transfer_20261213'
DEST = T / 'force_extra'
sys.path.insert(0,str(ROOT))
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
cache = str((DEST/'numba').resolve())
os.environ['NUMBA_CACHE_DIR'] = '\\\\?\\'+cache if os.name=='nt' else cache

import force_grip
# Redirect this process's writes only. All planning and model settings stay in the original modules.
force_grip.T = DEST
from force_grip import read, save, sha, cv2, np, BUDGET, H, MU
from foodstateedit.utensils.equilibrium_pinch import OPENING, PRESS
from force_geometry import LOW, HIGH

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def utc():
    return datetime.now(timezone.utc).isoformat()


def prepare(src, tag):
    return force_grip.prepare_case(src,tag)


def stage(src, name, tag, previous):
    if name == 'search':
        assert previous is None
        force_grip.run(src,tag,None)
    elif name == 'motion':
        force_grip.run(src,tag,previous)
    elif name == 'expand':
        from force_expand import expand
        expand(src,tag,previous)
    elif name == 'boundary':
        from force_boundary import boundary
        boundary(src,tag,previous)
    elif name == 'corridor':
        from force_corridor import run
        run(src,tag,previous)
    elif name == 'explain':
        from force_explain import explain
        explain(src,previous,tag)
    else:
        raise ValueError(name)


def run(scene, name, tag, previous, action=stage):
    assert cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()
    assert (BUDGET,H,MU,OPENING,PRESS)==(5.,.0005,.4,.252,.08)
    assert scene in ('s07','s08') and tag.isidentifier() and name.isidentifier()
    assert previous is None or previous.isidentifier()
    src = T/'dev_extra/inputs'/scene
    identity = read(src/'identity.json')
    assert identity=={k:sha(src/k) for k in ('scene.npz','surface.npz')}
    key = scene+'_chopsticks'
    original = T/'dev_extra/grid'/key
    assert read(original/'request.json')==dict(kind='chopsticks',input_sha256=identity)
    assert not (original/'complete.json').exists()
    folder = DEST/tag/key
    assert not folder.exists()
    log = DEST/'records'/tag/key
    log.mkdir(parents=True)
    modules = sorted((ROOT/'scripts').glob('force_*.py'))+[ROOT/'scripts/com_margin.py']
    code = {p.name:sha(p) for p in modules}
    save(log/'start.json',dict(utc=utc(),scene=scene,stage=name,tag=tag,previous=previous,
         inputs=identity,initial_log=sha(original.with_suffix('.log')),source=code,
         budget_mg=BUDGET,h_W=H,mu=MU,opening_W=OPENING,press=PRESS,
         lower=LOW.tolist(),upper=HIGH.tolist(),out=folder.relative_to(DEST).as_posix()))
    print(name,scene,tag,utc(),flush=True)
    try:
        with (log/'run.log').open('x',encoding='utf-8',buffering=1) as file, redirect_stdout(file):
            action(src,name,tag,previous)
        assert folder.is_dir()
        assert all(sha(p)==code[p.name] for p in modules)
        save(log/'done.json',dict(utc=utc(),log_sha256=sha(log/'run.log')))
        print('finished',name,scene,tag,utc(),flush=True)
    except Exception:
        save(log/'failure.json',dict(utc=utc(),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=['s07','s08'])
    parser.add_argument('name',choices=['search','expand','boundary','corridor','motion','explain'])
    parser.add_argument('tag')
    parser.add_argument('--previous')
    a=parser.parse_args()
    assert (a.previous is None)==(a.name=='search')
    run(a.scene,a.name,a.tag,a.previous)

