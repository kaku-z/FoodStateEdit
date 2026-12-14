"""Lock the ten development trajectories and preserve each local CPU attempt separately."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, subprocess, sys, time

if not __debug__:
    raise RuntimeError('Use Python assertions')
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'outputs/pickup_transfer_20261213'
REF=T/'coupled1'
DEST=ROOT/'outputs/pickup_paper_20261214/source'
ARMS=('no_ambient','keep_photo')
WORKER=ROOT/'scripts/ablation_source_render.py'


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def save(file,obj):
    with file.open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def lock():
    roles=dict(no_ambient='The clean field after complete_surfaces, before complete_ambient.',
               keep_photo='The original photograph as clean, before the common receiver shadow and optical composite.')
    plan=read(REF/'inputs.json')
    assert plan['code']==sha(ROOT/'scripts/coupled_pickup.py')
    assert plan['ambient']==sha(ROOT/'scripts/receiver_ambient.py')
    assert plan['time']==sha(T/'beat3/clock.json')
    files=[REF/'inputs.json',T/'beat3/clock.json']
    files.extend(ROOT/'scripts'/p for p in ('coupled_pickup.py','transfer_density.py','phase_density.py',
                 'ray_lift.py','clock_limit.py','receiver_ambient.py','bed_receiver.py','run_pickup_scene.py'))
    files.extend(ROOT/'foodstateedit/video'/p for p in ('native_pickup.py','pickup_finish.py','pickup_unseen.py',
                 'pickup_illumination.py','pickup_radiance.py','pickup_environment.py','photo_transport.py','contour_render.py'))
    rows=[]
    for job in plan['cases']:
        key=job['key']
        folder=REF/key
        full=read(folder/'complete.json')
        parent=Path(job['carry'])
        src=Path(job['src'])
        base=Path(job['base'])
        ref=Path(job['reference'])
        assert all(p.is_relative_to(T) for p in (parent,src,base,ref))
        assert full['parent']==job and full['request']==read(src/'identity.json')
        assert full['tool']==key.split('_')[1] and full['binding']['bind_frame']==28
        assert full['pose_sha256']==sha(parent/'motion.npz')
        assert full['orientation']==sha(parent/'orientation.json')
        assert full['control_sha256']==sha(folder/'control.npz')
        assert full['prior_sha256']==sha(parent/'control.npz')==read(parent/'complete.json')['control_sha256']
        assert len(full['changed'])==65 and not any(full['changed'][:29])
        for p in (folder/'complete.json',parent/'complete.json',parent/'continuous.json',base/'motion.npz',
                  base/'withdraw.json',ref/'motion.npz',ref/'frontier.json',src/'identity.json'):
            files.append(p)
        if full['tool']!='fork':
            files.append(parent/'after_force.json')
        rows.append(dict(key=key,job=job,control=full['control_sha256'],carry=full['prior_sha256'],
                    motion=full['pose_sha256'],orientation=full['orientation'],request=full['request'],
                    gain=full['receiver']['reliability']['information_gain']))
    assert len(rows)==len(set(r['key'] for r in rows))==10
    assert len({r['key'].split('_')[0] for r in rows})==6
    assert sorted(r['key'].split('_')[1] for r in rows)==['chopsticks']*2+['fork']*6+['spoon']*2
    return dict(roles=roles,baseline='coupled1',cases=rows,frames=[0,64],fps=24,shape=[65,480,640,3],
                support='f29..64 only, source target intersected with label zero in coupled1.',
                prefix='f0..28 inherit the corresponding carry bytes exactly, just as in coupled1.',
                checked={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def verify(folder):
    config=read(folder/'inputs.json')
    assert config['lock']==sha(DEST/'lock.json')
    assert all(sha(ROOT/'scripts'/name)==digest for name,digest in config['code'].items())
    protocol=read(DEST/'lock.json')
    assert all(sha(ROOT/name)==digest for name,digest in protocol['checked'].items())
    return protocol


def main(tag,selected):
    assert tag.isalnum()
    if tag=='run1':
        protocol=lock()
        DEST.mkdir(parents=True)
        save(DEST/'lock.json',protocol)
        (DEST/'attempts').mkdir()
        (DEST/'cache').mkdir()
    folder=DEST/'attempts'/tag
    folder.mkdir()
    paths=[Path(__file__).resolve(),WORKER]
    for p in paths:
        with (folder/(p.name+'.txt')).open('xb') as f:
            f.write(p.read_bytes())
    roster=read(DEST/'lock.json')['cases']
    wanted=[r['key'] for r in roster]
    keys=selected or wanted
    assert keys and len(set(keys))==len(keys) and set(keys)<=set(wanted)
    save(folder/'inputs.json',dict(utc=stamp(),workers=2,threads_per_worker=1,keys=keys,
         code={p.name:sha(p) for p in paths},lock=sha(DEST/'lock.json')))
    assert verify(folder)==read(DEST/'lock.json')
    def run(key):
        begin=time.monotonic()
        with (folder/(key+'.log')).open('xb') as output:
            result=subprocess.run([sys.executable,'-Bu',str(WORKER),tag,key],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
        item=dict(key=key,exit_code=result.returncode,seconds=round(time.monotonic()-begin,3),
                  log=sha(folder/(key+'.log')))
        if result.returncode==0:
            item['summary']=sha(folder/key/'summary.json')
        save(folder/(key+'.exit.json'),item)
        print(item,flush=True)
        return item
    with ThreadPoolExecutor(max_workers=2) as pool:
        reports=list(pool.map(run,keys))
    save(folder/'outcomes.json',reports)
    verify(folder)
    failures=[r['key'] for r in reports if r['exit_code']!=0]
    assert not failures,failures


if __name__=='__main__':
    assert len(sys.argv)>=2
    main(sys.argv[1],sys.argv[2:])
