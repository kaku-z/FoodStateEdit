"""Freeze all ten coupled1 interventions first. Run on a single local CPU thread."""
from ablation_flat_geometry import (sys,np,cv2,numba,OUT,T,HERE,ROOT,BASE,frozen,save,read,sha,Path,perf_counter)
from ablation_flat_render import render,ACTIVE,SAMPLES,digest
from datetime import datetime,timezone
from importlib.metadata import version
import traceback


def code():
    paths = {HERE/n for n in ('ablation_flat_geometry.py','ablation_flat_depth.py',
                               'ablation_flat_render.py','ablation_flat_batch.py',
                               'coupled_pickup.py','receiver_ambient.py','transfer_density.py',
                               'phase_density.py','run_pickup_scene.py','solve_ray_motion.py')}
    modules = ('native_pickup','pickup_radiance','pickup_unseen','pickup_finish','photo_transport',
               'pickup_environment','pickup_illumination','contour_render')
    paths.update(ROOT/'foodstateedit/video'/(n+'.py') for n in modules)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}


def inputs():
    jobs = frozen()
    source = {}
    for j in jobs:
        k = j['key']
        rec = read(BASE/k/'complete.json')
        assert rec['parent']==j and rec['control_sha256']==sha(BASE/k/'control.npz')
        assert rec['pose_sha256']==sha(Path(j['carry'])/'motion.npz')
        assert rec['orientation']==sha(Path(j['carry'])/'orientation.json')
        assert rec['request']=={n:sha(Path(j['src'])/n) for n in ('scene.npz','surface.npz')}
        with np.load(Path(j['src'])/'scene.npz',allow_pickle=False) as scene:
            photo,mask = digest(scene['photo']),digest(scene['target'])
        source[k] = dict(source=rec['request'],photo=photo,mask=mask,tool=rec['tool'],baseline=rec['control_sha256'],
                         motion=rec['pose_sha256'],orientation=rec['orientation'],
                         metadata=sha(BASE/k/'complete.json'),pilot=sha(OUT/'probe2'/k/'geometry.json'))
    assert len({r['photo'] for r in source.values()})==6
    assert len({(r['photo'],r['mask']) for r in source.values()})==8
    assert sorted(a['tool'] for a in source.values())==['chopsticks']*2+['fork']*6+['spoon']*2
    assert cv2.getNumThreads()==1 and numba.config.NUMBA_NUM_THREADS==1
    return dict(cases=jobs,source=source,code=code(),clock=sha(T/'beat3/clock.json'),
        coupled=sha(BASE/'inputs.json'),probe1=sha(OUT/'probe1/summary.json'),probe2=sha(OUT/'probe2/summary.json'),
        environment=dict(python=sys.version,numpy=np.__version__,cv2=cv2.__version__,numba=numba.__version__,
                         scipy=version('scipy'),pillow=version('pillow'),cpu_threads=1),
        intervention='One original image plane. C dot q = 1. H = K(A + b q.T) K^-1. No sides or atlas.',
        z_order='One constant rho minimizing 2x binding order mismatch at f28, tie by static LS inverse depth.',
        illumination='Physical plane for shadows and reflections. Optical scale affects z-test only.',
        immutable_prefix=[0,28],activation=ACTIVE,layers=[SAMPLES[i] for i in ACTIVE],
        calibration_frames=[0,28],baseline_replay=[38,59],probe_frames=[28,29,38,59,64])


def run(root):
    plan = read(root/'inputs.json')
    assert plan['recipe']==inputs()
    freeze = sha(root/'inputs.json')
    print('verified recipe',freeze,flush=True)
    started = perf_counter()
    history = []
    for j in plan['recipe']['cases']:
        key = j['key']
        assert not (root/key).exists()
        t = perf_counter()
        try:
            rec = render(j,root/key,freeze)
        except Exception:
            save(root/'failure.json',dict(failed=key,previous=history,traceback=traceback.format_exc()))
            raise
        assert sha(root/key/'control.npz')==rec['control_sha256']
        history.append(dict(key=key,control=rec['control_sha256'],pose=rec['pose_sha256'],
            mean_delta_l1=rec['mean_delta_l1'],metadata=sha(root/key/'complete.json'),
            seconds=round(perf_counter()-t,2)))
        print('complete',len(history),key,history[-1]['seconds'],flush=True)
    assert len(history)==10 and code()==plan['recipe']['code'] and freeze==sha(root/'inputs.json')
    save(root/'outcomes.json',history)
    print('final checks passed',len(history),round(perf_counter()-started,2),flush=True)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2].isidentifier()
    root = OUT/sys.argv[2]
    if sys.argv[1]=='freeze':
        root.mkdir(parents=True)
        recipe = inputs()
        save(root/'inputs.json',dict(frozen_utc=datetime.now(timezone.utc).isoformat(),recipe=recipe))
        print('frozen',len(recipe['cases']),sha(root/'inputs.json'))
    else:
        assert sys.argv[1]=='run' and {f.name for f in root.iterdir()}=={'inputs.json'}
        run(root)

