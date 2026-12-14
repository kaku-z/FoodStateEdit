"""Single-thread local replay of the exact coupled mechanical path including sub-exposures."""
import os, sys, time, traceback
from pathlib import Path
if not __debug__:
    raise RuntimeError('Python assertions required')
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
T = ROOT/'outputs/pickup_transfer_20261213'
CACHE = T/'glint_c1'
CACHE.mkdir(exist_ok=True)
NUMBA_DIR = ('\\\\?\\' if os.name == 'nt' else '')+str(CACHE)
os.environ['NUMBA_CACHE_DIR'] = NUMBA_DIR
for k in ('OMP', 'MKL', 'NUMBA', 'NUMEXPR', 'OPENBLAS', 'BLIS'):
    os.environ[k+'_NUM_THREADS']='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numba
from threadpoolctl import threadpool_info
from run_joint_pickup import camera_model, transfer, spring
from resolve_spoon import seats, neighbour_points, avoid, glide, balance
from seating_search import Tilt
from coupled_pickup import (prepare, read, sha, load, save, calibrated_scene, motion_state, forged_fork,
        spoon_shell, select_path, project_rate, np, cv2, Image)
# Historical entry modules set cache paths when imported. Restore this job's private directory before compilation.
os.environ['NUMBA_CACHE_DIR'] = NUMBA_DIR
numba.config.reload_config()
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
assert numba.config.CACHE_DIR==NUMBA_DIR and numba.get_num_threads()==cv2.getNumThreads()==1
assert all(x['num_threads']==1 for x in threadpool_info()) and not cv2.ocl.useOpenCL()
SOURCE=T/'coupled1'
DELTA=.12*np.sqrt(.6)


def case(key):
    plan=read(SOURCE/'inputs.json')
    for k,file in [('code',ROOT/'scripts/coupled_pickup.py'), ('ambient',ROOT/'scripts/receiver_ambient.py'),
                   ('time',T/'beat3/clock.json')]:
        assert plan[k]==sha(file)
    job,=[r for r in plan['cases'] if r['key']==key]
    rec=read(SOURCE/key/'complete.json')
    assert rec['parent']==job and rec['tool'] in ('spoon','fork') and rec['relative_volume_error']<1.e-8
    assert rec['binding']['bind_frame']==28 and job['path_type']=='arc'
    assert rec['control_sha256']==sha(SOURCE/key/'control.npz')
    assert rec['pose_sha256']==sha(Path(job['carry'])/'motion.npz')
    return job,rec


def stage(tag,scripts,params):
    assert tag.startswith('glint_') and tag.replace('_','').isalnum()
    folder=T/tag
    folder.mkdir()
    code=[ROOT/'scripts'/name for name in scripts]
    for path in code:
        with (folder/(path.name+'.txt')).open('xb') as f:
            f.write(path.read_bytes())
    stamp={p.name:sha(p) for p in code}
    save(folder/'inputs.json',dict(params=params,code=stamp,source=sha(SOURCE/'inputs.json'),threads=threadpool_info()))
    return folder,stamp


def run_cases(folder,stamp,keys,operation):
    results={}
    for key in keys:
        start=time.monotonic()
        with (folder/(key+'.log')).open('x',encoding='utf8') as log:
            from contextlib import redirect_stdout
            with redirect_stdout(log):
                print(key,flush=True)
                try:
                    results[key]=operation(key,folder/key)
                    assert all(sha(ROOT/'scripts'/name)==v for name,v in stamp.items())
                except Exception:
                    traceback.print_exc(file=log)
                    save(folder/(key+'.failed.json'),dict(seconds=time.monotonic()-start,traceback=traceback.format_exc()))
                    raise
        print(key,round(time.monotonic()-start,1),'s', results[key],flush=True)
    assert len(results)==len(set(keys))==len(keys)
    save(folder/'summary.json',dict(cases=results,code=stamp))


def approach(x,s,target,base,out):
    spoon=s['kind']=='spoon'
    if spoon:
        initial=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
        places=seats(initial,s)
    else:
        places=None
    tr,fit=transfer(**s,check_stroke=True,placements=places)
    assert fit.keys()==read(base/'initial.json').keys()
    cam=camera_model(s,dict(target=target),tr,x['photo'],x['support'])
    if not spoon:
        path,stats=spring(cam,s,out)
        assert stats['onset12']==read(base/'engage.json')['onset12']
        return path
    tool,_=spoon_shell(cam['W'])
    pts=neighbour_points(cam,s)
    def route(camera,mesh):
        path,info=avoid(camera,mesh,pts)
        assert np.max(abs(np.array(info['rise_W'])-read(base/'neighbours.json')['rise_W']))<1.e-8
        return path
    old,info=glide(cam,tool,path=route)
    t0=info['start_contact']
    assert abs(t0-read(base/'nominal_glide.json')['start_contact'])<1.e-8
    tilt=Tilt(cam,tool,old(7.)[1])
    correction=np.array(read(base/'seat.json')['delta_slope'])
    assert np.linalg.norm(correction)>0.
    start=tilt.blend(old,t0,correction)
    path,report=balance(cam,tool,start,t0)
    assert abs(report['max_slope_change']-read(base/'projection.json')['max_slope_change'])<1.e-8
    return path


def replay(key,dest):
    job,rec=case(key)
    src,base,parent=map(Path,(job['src'],job['base'],job['carry']))
    request,x,s,target=prepare(src,rec['tool'],dest)
    assert request==rec['request']
    cam=calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    entry=approach(x,s,target,base,dest)
    print('replaying preserved lift',flush=True)
    m=load(parent/'motion.npz')
    body=motion_state(m,28)[0]
    path,knots=select_path(cam,base,job['path_type'])
    theta=np.array(read(parent/'orientation.json')['theta'])
    phase,report=project_rate(cam,path,knots,theta,np.array(read(T/'beat3/clock.json')['d']))
    assert abs(report['eta']-rec['time_eta'])<1.e-8
    def at(i,t):
        if i<=28:
            tool,P,M=entry(t)
            assert np.array_equal(tool['faces'],body['faces']) and np.array_equal(tool['vertices'],body['vertices'])
            return P,M
        q,v,_=path(phase(min(1.,(t-14.)/18.)),theta)
        return q[0],v[0]
    sample=np.empty((65,3,2,4,4))
    for i in range(65):
        sample[i,0]=at(i,i/2.)
        for j,sign in enumerate((-1,1),1):
            sample[i,j]=at(i,i/2.+sign*DELTA) if 0<i<63 else sample[i,0]
    assert np.isfinite(sample).all()
    error=[float(abs(sample[:,0,k]-m[field]).max()) for k,field in enumerate(['poses_camera','material_poses_camera'])]
    print('65 frame pose errors',error,flush=True)
    assert max(error)<1.e-8 and np.allclose(np.linalg.det(sample[...,:3,:3]),1.,rtol=0.,atol=1.e-8)
    arr=dest/'samples.npz'
    with arr.open('xb') as f:
        np.savez_compressed(f,poses=sample)
    out=dict(sha256=sha(arr),motion_sha256=rec['pose_sha256'],delta12=DELTA,max_pose_errors=error)
    save(dest/'complete.json',out)
    return out


if __name__=='__main__':
    assert len(sys.argv)>=3
    tag,*keys=sys.argv[1:]
    folder,stamp=stage(tag,[Path(__file__).name],dict(keys=keys,delta12=DELTA))
    run_cases(folder,stamp,keys,replay)
