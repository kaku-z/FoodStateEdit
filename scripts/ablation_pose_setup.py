"""Frozen development roster, artifact provenance, and resource policy for the pose factorial."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError('Run with Python assertions enabled')
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
T = ROOT/'outputs/pickup_transfer_20261213'
DEST = ROOT/'outputs/pickup_paper_20261214/pose'
PARENT = T/'coupled1'
ROSTER = '42601a7e977993dbaaddd6ca87e89043ca7c921b47180a353264c72dad8a8e09'
CLOCK = '003e2814d9955ff6b3ddb62a1a62eb37e3b8869220b70ab94400bf2dae1ff913'
ARMS = ('a0t0','a1t0','a0t1','a1t1')
KEYS = ('potato_fork','broccoli_fork','pineapple_fork','roast_fork','chicken_fork',
        'sausage_fork','broccoli_chopsticks','pineapple_chopsticks','potato_spoon','pineapple_spoon')
CODE = ('ablation_pose_setup','ablation_pose_motion','ablation_pose_render','ablation_pose_run',
        'coupled_pickup','transfer_density','receiver_ambient','run_pickup_scene','solve_ray_motion',
        'ray_lift','phase_density','clock_limit','closure_lift','retime_lift','com_margin')
MODULES = ('video/native_pickup','video/contour_render','video/pickup_environment','video/pickup_unseen',
           'video/pickup_illumination','video/pickup_radiance','utensils/support_wrench',
           'utensils/camera_carry','utensils/shaft_obstacles','utensils/formed_steel')
sys.path.insert(0,str(ROOT))


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def encode(x):
    return x.tolist()


def save(path,value):
    body = json.dumps(value,allow_nan=False,ensure_ascii=False,indent=2,default=encode)
    with Path(path).open('x',encoding='utf8',newline='\n') as stream:
        stream.write(body+'\n')


def short(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def hashes(paths):
    return {short(p):sha(p) for p in paths}


def check_files(items):
    for rel,want in items.items():
        p = ROOT/rel
        assert short(p)==rel and sha(p)==want, rel


def settings(slot):
    assert slot in (0,1)
    cache=DEST/('c'+str(slot))
    assert cache.is_dir() and len(str(cache))<140
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key]='1'
    os.environ['NUMBA_CACHE_DIR']=str(cache)
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    return cache


def source(job):
    key=job['key']
    assert key in KEYS and job['path_type']=='arc'
    kind=key.split('_')[1]
    src,base,ref,carry=map(Path,[job[k] for k in ('src','base','reference','carry')])
    full=PARENT/key
    assert all(p.resolve().is_relative_to(T) for p in (src,base,ref,carry,full))
    assert ref.name==carry.name==key
    assert base.parent==T/{'fork':'grid1','chopsticks':'force_grip/motion_b','spoon':'seating_force/r3'}[kind]
    assert ref.parent==T/('relief1' if kind=='fork' else 'relief_contact1')
    assert carry.parent==T/('carry_forks1' if kind=='fork' else 'carry_support1')
    src_files=[src/f for f in ('identity.json','scene.npz','surface.npz')]
    keys=read(src/'identity.json')
    assert keys=={p.name:sha(p) for p in src_files[1:]}
    data=src_files+[base/'withdraw.json',ref/'frontier.json',carry/'continuous.json']
    for p,bind in ((base,30),(ref,30),(carry,28),(full,28)):
        x=read(p/'complete.json')
        assert x['tool']==kind and x['binding']['bind_frame']==bind and x['request']==keys
        assert 0<=x['relative_volume_error']<1.e-8 and sha(p/'control.npz')==x['control_sha256']
        assert read(p/'request.json')==dict(kind=kind,input_sha256=keys)
        data.extend(p/f for f in ('request.json','complete.json','control.npz'))
    data.extend([base/'motion.npz',ref/'motion.npz',ref/'orientation.json',
                 carry/'motion.npz',carry/'orientation.json'])
    r=read(ref/'orientation.json')
    c=read(carry/'orientation.json')
    f=read(full/'complete.json')
    assert f['parent']==job and f['orientation']==sha(carry/'orientation.json')
    assert sha(carry/'motion.npz')==c['new_sha256']==f['pose_sha256']
    assert c['old_sha256']==sha(ref/'motion.npz')==r['new_sha256']
    assert r['old_sha256']==sha(base/'motion.npz') and r['theta']==c['theta']
    assert c['clock']==CLOCK and f['prior_sha256']==sha(carry/'control.npz')
    assert f['rotation_eta']==read(ref/'frontier.json')['eta']
    assert f['time_eta']==read(carry/'continuous.json')['eta']
    if kind!='fork':
        for name in ('prior_force.json','after_force.json'):
            data.append(carry/name)
            assert read(carry/name)['peak_required_normal_mg']<=5.
    return dict(key=key,kind=kind,job=job,request=keys,files=hashes(data),
                theta_rad=r['theta'],rotation_eta=f['rotation_eta'],time_eta=f['time_eta'])


def freeze():
    assert sha(PARENT/'inputs.json')==ROSTER and sha(T/'beat3/clock.json')==CLOCK
    source_plan=read(PARENT/'inputs.json')
    assert source_plan['time']==CLOCK
    assert source_plan['code']==sha(ROOT/'scripts/coupled_pickup.py')
    assert source_plan['ambient']==sha(ROOT/'scripts/receiver_ambient.py')
    assert tuple(x['key'] for x in source_plan['cases'])==KEYS
    rows=[source(job) for job in source_plan['cases']]
    files=[ROOT/'scripts'/(k+'.py') for k in CODE]+[ROOT/'foodstateedit'/(k+'.py') for k in MODULES]
    files.extend([PARENT/'inputs.json',T/'beat3/clock.json'])
    for tag in ('carry_forks1','carry_support1'):
        plan=T/tag/'plan.json'
        assert read(plan)['code']==sha(ROOT/'scripts/transfer_density.py')
        files.append(plan)
    return dict(schema='pose-factorial-v1',utc=utc(),roster_sha256=ROSTER,clock_sha256=CLOCK,
        files=hashes(files),cases=rows,arms=list(ARMS),n=40,
        controls='One fixed camera and material. Same depth-tested ambient receiver and exposure for all cells.',
        angle=dict(a0='theta = (0,0,0), retain base twist and arc',
                   a1='exact angle stored in the balanced reference for this grasp'),
        time=dict(t0='clip((f-30)/30,0,1)',t1='project_rate(a1)(clip((f-28)/36,0,1))',
                  policy='The same locked a1 map is used for both angles, including shutter nodes. Never re-fit a0.'),
        bind_frame=28,shared_prefix=[0,28],render=[29,64],fps=24,shape=[65,480,640,3],
        shutter=dict(half_width_12hz=.12,supersampling=2,rule='native_pickup.frame'),
        geometry='Check carry geometry, clearance, support and dynamics in every cell. Fork uses the original rigid insertion assumption.',
        reproduction='All arrays of a1t1 and all 65 frames and labels must match coupled1 exactly.',
        failures='No replacement, parameter adjustment or silent retries. Unsuccessful jobs retain logs and diagnostics.',
        capacity=dict(workers=2,threads_per_worker=1,device='cpu'))


def protocol(expected):
    path=DEST/'protocol.json'
    assert sha(path)==expected
    p=read(path)
    assert p['roster_sha256']==ROSTER and p['clock_sha256']==CLOCK
    assert tuple(p['arms'])==ARMS and tuple(row['key'] for row in p['cases'])==KEYS
    check_files(p['files'])
    return p
