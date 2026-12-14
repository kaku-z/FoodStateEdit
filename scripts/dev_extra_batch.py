"""Two previously tuned photos. Serial, one-shot decode and the default joint planner."""
from pathlib import Path
from hashlib import sha256
import json
import os
import subprocess
import sys
import time

if not __debug__:
    raise RuntimeError('Run with assertions enabled')
ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT/'scripts'
BASE = ROOT/'outputs'/'pickup_contact_20261213'
SRC, OBS = BASE/'extra_inputs', BASE/'extra_obs'
OUT = ROOT/'outputs'/'pickup_transfer_20261213'/'dev_extra'
GRID = OUT/'grid'
IDS = ('s07', 's08')
TOOLS = ('fork', 'chopsticks', 'spoon')
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[var] = '1'
cache = str(OUT/'numba')
os.environ.update(NUMBA_CACHE_DIR=('\\\\?\\'+cache if os.name == 'nt' else cache),
                  PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='-1')
import numpy as np
from PIL import Image


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def save(p, obj):
    with p.open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def sources():
    files = [CODE/k for k in ('dev_extra_batch.py','decode_click_scene.py','build_pickup_rgbd.py',
             'export_pickup_scenes.py','prepare_projected_pickup.py','run_joint_pickup.py',
             'run_pickup_scene.py','prepare_seated_pickup.py','prepare_yield_pickup.py')]
    files += [p for sub in ('utensils','video','conservation') for p in (ROOT/'foodstateedit'/sub).glob('*.py')]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}


def decode(sid):
    # Explicit OpenCV thread setting for the original decoder's Python entry.
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    from decode_click_scene import infer
    assert cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
    spec, = [q for q in read(SRC/'clicks.json') if q['file']==sid+'.png']
    row, = [q for q in read(OBS/'completed.json')['rows'] if q['file']==sid+'.png']
    f = OBS/(sid+'.npz')
    assert sha(f)==row['arrays_sha'] and sha(SRC/spec['file'])==spec['sha256']
    with np.load(f, allow_pickle=False) as z:
        for name,field,n in [('instances','scores',3),('plate','plate_scores',row['plate_instances']),
                             ('food','food_scores',row['food_instances'])]:
            masks, values = z[name], z[field]
            assert masks.dtype==bool and masks.shape==(n,480,640)
            assert values.dtype==np.float32 and values.shape==(n,) and np.isfinite(values).all()
        assert np.array_equal(z['scores'],row['scores'])
        depth, K, valid = z['depth'], z['K'], z['valid']
        assert depth.dtype==np.float32 and depth.shape==valid.shape==(480,640) and valid.dtype==bool
        assert K.shape==(3,3) and np.isfinite(K).all() and np.isfinite(depth).all() and depth.min()>0.
    infer(SRC, OBS, sid, OUT)
    scene = OUT/'inputs'/sid
    assert read(scene/'identity.json')=={k:sha(scene/k) for k in ('scene.npz','surface.npz')}
    x,y = spec['xy']
    with np.load(scene/'scene.npz',allow_pickle=False) as data:
        assert np.array_equal(data['photo'],np.asarray(Image.open(SRC/spec['file'])))
        assert data['target'].shape==(480,640) and data['target'].dtype==bool and data['target'][y,x]
        print('verified scene',sid,'target pixels',int(data['target'].sum()),flush=True)


def invoke(argv, log):
    print('start',log.stem,flush=True)
    tic = time.monotonic()
    with log.open('xb') as f:
        run = subprocess.run([sys.executable,'-Bu',*map(str,argv)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    text = log.read_text(encoding='utf8').splitlines()
    assert text
    print('exit',log.stem,run.returncode,text[-1][:180],flush=True)
    return dict(exit_code=run.returncode,elapsed=time.monotonic()-tic,log_sha=sha(log),
                last_line=text[-1],command=[str(v) for v in argv])


def verify(q):
    folder, src = GRID/q['id'], OUT/'inputs'/q['sample']
    stamp = read(folder/'complete.json')
    keys = read(src/'identity.json')
    assert keys=={k:sha(src/k) for k in ('scene.npz','surface.npz')}
    assert read(folder/'request.json')==dict(kind=q['tool'],input_sha256=keys)
    assert stamp['request']==keys and stamp['tool']==q['tool'] and stamp['lift']==read(folder/'withdraw.json')
    assert stamp['control_sha256']==sha(folder/'control.npz') and stamp['relative_volume_error']<1.e-8
    with np.load(folder/'motion.npz',allow_pickle=False) as m:
        assert np.array_equal(m['load_attached'],np.arange(65)>=30)
        for k in ('poses_camera','material_poses_camera'):
            a = m[k]
            assert a.shape==(65,4,4) and np.isfinite(a).all()
    with np.load(src/'scene.npz',allow_pickle=False) as scene, np.load(folder/'control.npz',allow_pickle=False) as c:
        labels, frames = c['labels'], c['xor']
        assert frames.shape==(65,480,640,3) and labels.shape==(65,480,640)
        assert frames.dtype==labels.dtype==np.uint8 and np.array_equal(labels[0],scene['target'])
        assert np.array_equal(frames[0],scene['photo']) and not labels[-1,scene['target']].any()
        np.bitwise_xor.accumulate(frames,axis=0,out=frames)
        delta = sum(int(np.abs(x.astype(np.int16)-frames[0]).sum()) for x in frames[1:])/frames[1:].size
        assert 0.<delta==stamp['mean_delta_l1']
    print('verified',q['id'],'RGB delta_l1',delta,flush=True)
    return dict(control_sha256=stamp['control_sha256'],motion_sha256=sha(folder/'motion.npz'),mean_delta_l1=delta)


def main():
    queries = read(SRC/'clicks.json')
    batch = read(OBS/'completed.json')
    assert batch['requests']==queries and [r['file'] for r in batch['rows']]==[s+'.png' for s in IDS]
    assert [r['file'] for r in queries]==[s+'.png' for s in IDS]
    assert [r['xy'] for r in queries]==[[559,239],[271,216]]
    code = sources()
    assert code['scripts/run_joint_pickup.py']=='ef76c6deab247370d269036a4edb4133614e746504acb40c783cc815dc368d2c'
    assert code['scripts/decode_click_scene.py']=='25a71e3b08d859733797b7ef50fd6d53b91b3c2595180f939a1ac51c4563a3b4'
    OUT.mkdir()
    GRID.mkdir()
    raw = sha(OBS/'completed.json')
    save(OUT/'protocol.json',dict(inputs=queries,raw_sha=raw,hashes=code,observer_sha=batch['script_sha'],
         role='Additional development only. RGB and one point, no previous target or trajectory.',
         execution='One subprocess at a time. One attempt per request. No alternate plans or masks.'))
    scenes = []
    for sid in IDS:
        q = invoke([Path(__file__).resolve(),'--decode',sid],OUT/(sid+'.log'))
        ok = q['exit_code']==0
        assert (OUT/'inputs'/sid/'reconstruction.json').is_file()==ok
        scenes.append(dict(q,name=sid))
        save(OUT/(sid+'.exit.json'),scenes[-1])
    save(OUT/'attempts.json',scenes)
    jobs = [dict(sample=s['name'],tool=t,id=s['name']+'_'+t,observed=s['exit_code']==0)
            for s in scenes for t in TOOLS]
    assert len(jobs)==len({j['id'] for j in jobs})==6 and code==sources()
    save(GRID/'protocol.json',dict(attempts=jobs,code=code,experiment='Identical default joint planner, two additional development images'))
    rows = []
    for q in jobs:
        key = q['id']
        if q['observed']:
            trial = invoke([CODE/'run_joint_pickup.py',OUT/'inputs'/q['sample'],q['tool'],GRID/key],GRID/(key+'.log'))
            ok = trial['exit_code']==0
            assert (GRID/key/'complete.json').is_file()==ok
            row = dict(q,**trial,status='control' if ok else 'planning_failed')
            if ok:
                row.update(verify(q))
        else:
            assert not (OUT/'inputs'/q['sample']/'identity.json').exists()
            print('upstream rejection',key,flush=True)
            row = dict(q,status='observation_failed',observation_log=q['sample']+'.log')
        save(GRID/(key+'.exit.json'),row)
        rows.append(row)
    assert len(rows)==6 and code==sources() and raw==sha(OBS/'completed.json')
    assert queries==read(SRC/'clicks.json')
    for q,r in zip(queries,batch['rows'],strict=True):
        assert q['sha256']==sha(SRC/q['file']) and r['arrays_sha']==sha(OBS/(Path(q['file']).stem+'.npz'))
    bad = [r['id'] for r in rows if r['status']!='control']
    save(GRID/'attempts.json',dict(rows=rows,failed=bad,n=len(rows)-len(bad)))
    print('completed controls',len(rows)-len(bad),'failed',bad,flush=True)
    if bad:
        raise SystemExit(1)


if __name__=='__main__':
    if len(sys.argv)==1:
        main()
    else:
        assert len(sys.argv)==3 and sys.argv[1]=='--decode' and sys.argv[2] in IDS
        decode(sys.argv[2])
