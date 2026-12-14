"""Finite, detached execution of the preflighted paper roster. Never submit a stage twice."""
from pathlib import Path
from hashlib import sha256
import csv,datetime,fcntl,json,os,shlex,socket,subprocess,sys,time

assert __debug__ and socket.gethostname().split('.')[0]=='gp36'
root=Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
assert root==Path.cwd().resolve() and Path(os.environ['TMPDIR'])==root/'runtime_cache/tmp'
plan=json.loads(Path('paper_batch14.json').read_text())
out=Path('paper_batch14')
def sha(file):
    return sha256(Path(file).read_bytes()).hexdigest()
def immutable():
    for p,h in plan['sha256'].items():
        assert sha(p)==h,p
def results(k):
    return Path(k if k.startswith('ct') else k+'_out')
def log(k):
    return Path(k+'.log')
def receipt(k):
    return out/(k+'.json')
def save(p,x):
    with p.open('x') as f:
        json.dump(x,f,indent=2)
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def record(k,stage,**fields):
    print(now(),k,stage,fields,flush=True)
    with (out/'events.jsonl').open('a') as f:
        f.write(json.dumps(dict(at=now(),tag=k,status=stage,**fields))+'\n')
def check_done(k):
    assert log(k).is_file(),k
    tail=log(k).read_bytes()[-2048:].splitlines()
    exits=[t for t in tail if t.startswith(b'exit=')]
    if not exits:
        assert time.time()-log(k).stat().st_mtime<5400,('check stale job',k,tail[-1:])
        return False
    assert len(exits)==1 and exits[0].startswith(b'exit=0 '),(k,exits)
    d=results(k)
    manifest=d/'finished.json'
    rows=json.loads(manifest.read_text())
    assert len(rows)==plan['count'][k],(k,len(rows))
    files={}
    for r in rows:
        if k.startswith('ct'):
            p,h=d/r['file'],r['sha']
        else:
            p=d/r['arm']/r['case']/str(r['seed'])/'raw.mp4'
            h=r['raw_sha256']
        assert p.is_file() and p not in files and sha(p)==h,(k,p)
        files[p]=h
    save(receipt(k),dict(tag=k,end=now(),count=len(rows),manifest=sha(manifest),log=sha(log(k)),verified={str(p):h for p,h in files.items()}))
    record(k,'verified',count=len(rows))
    return True

def prepare(k):
    immutable()
    assert not log(k).exists() and not results(k).exists(),k
    args=plan['calls'][k]
    if k.startswith('p'):
        line=Path(k+'.preflight.log').read_text().splitlines()
        assert any(s.startswith('CPU input') for s in line),k
    elif k in ('ct14l','ct14v'):
        assert 'CPU validated' in Path('ct14.preflight.log').read_text(),k
    else:
        file=Path(k+'.preflight.log')
        with file.open('xb') as f:
            subprocess.run(['nice','-n','10','ionice','-c','3','/host/space0/guo-z/envs/vace-wan21/bin/python',
                            '-Bu',args[1],'ct14preflight',*args[3:]],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',HF_HUB_OFFLINE='1'),stdout=f,stderr=subprocess.STDOUT,check=True)
        assert 'CPU validated' in file.read_text(),k
    record(k,'preflight_ok')

def free(k):
    cards=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True)
    allowed=[i for i,name,mem,util,c in csv.reader(cards.splitlines(),skipinitialspace=True)
             if name=='NVIDIA A100 80GB PCIe' and int(mem)<10 and int(util)==0 and int(c)<55]
    mem=int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))/1024**2
    need=105 if k in ('p14a','p14r','p14n','p14h','p14i') else 24
    return (allowed if mem>need else []),round(mem,1)
def start(k):
    immutable()
    assert not log(k).exists(),k
    if k=='p14n':
        assert results(k).is_dir() and not (results(k)/'finished.json').exists()
    else:
        assert not results(k).exists(),k
    cards,mem=free(k)
    assert cards,('GPU availability changed',k)
    cmd='cd '+str(root)+' && source ./pickup_space0.sh && set -C && bash '+shlex.join(plan['calls'][k])+' >'+k+'.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',k,cmd],check=True)
    record(k,'started',idle=cards,ram_GiB=mem)
    time.sleep(4)
    assert log(k).exists(),k

frozen=json.loads((out/'frozen.json').read_text())
assert frozen['driver']==sha('paper_batch14.py')=='43ecab45120b093e767028dc497f8e5e15afa20c13f43f981133bd177ed6f11f'
assert frozen['plan']==sha('paper_batch14.json')=='d372320f12c93660ae68c7d2157ae1103c8f76e0a83625af96545f2009e39289'
assert sha(out/'interrupted01.log')=='b744519a9fd92039ecc869c1cd097cc69e80bf40b62655c702c494f30b8fcf46'
assert sha(out/'events.jsonl')=='3cc752aac3a838e338d7ba15f5d9c1d8eee6b902aa2ea7510d22cc7d62f0046f'
native='paper_native_continue14.py'
plan['sha256'][native]='e74011ea71f3bc673970e953e712f1db03cec56930100330c21e3eb14d53ab47'
assert plan['calls']['p14n'][1]=='paper_native_ltx14.py'
plan['calls']['p14n'][1]=native
immutable()
assert len(sys.argv)==2 and sys.argv[1] in ('validate','run')
assert set(plan['main']+plan['second'])==set(plan['count'])
assert set(plan['calls'])==set(plan['count'])-{'p14z','p14f'}
done={'p14f','p14a','p14r','ct14l'}
active={'p14z'}
ready={'p14n','p14v'}
intr=results('p14n')/'interruptions'
assert sha(intr/'attempt01.log')=='e6623d6af88a2f87e36e8f7c819807ed5e591564a2913fcfecb9968c1e552db5'
assert 'CPU input and SDK preflight 39' in (intr/'preflight01.log').read_text()
assert (intr/'preflight01.log').read_text().splitlines()[-1].startswith('exit=0 ')
assert not log('p14n').exists() and not (results('p14n')/'finished.json').exists()
assert log('p14z').is_file() and results('p14z').is_dir()
for k in sorted(done):
    a=json.loads(receipt(k).read_text())
    assert a['manifest']==sha(results(k)/'finished.json') and a['log']==sha(log(k))
    assert a['count']==plan['count'][k]==len(a['verified']) and a['tag']==k
    assert all(sha(p)==h for p,h in a['verified'].items())
for k in sorted(set(plan['count'])-done-active-ready):
    assert not log(k).exists() and not results(k).exists() and not receipt(k).exists(),k
    if k.startswith('p'):
        assert 'CPU input' in Path(k+'.preflight.log').read_text(),k
import shutil
# A closed Gluster flock after the previous process exit is still blocking.
# Verify the only eligible host has no worker/controller, then claim this epoch exactly once.
assert sha("paper_capacity14c.py")=="ceda0c4337747e7f3c0d26609605f1b563815cc5bccb9179dbc76586dd7be25c"
cmds=subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,comm=,args='],text=True)
concurrent=[r[:160] for r in cmds.splitlines() if r.split()[1].startswith('python') and 'paper_' in r and int(r.split()[0])!=os.getpid()]
assert not concurrent,concurrent
assert not (out/'epoch02.lock').exists()
# gp41 holds pipeline_extra.lock through the end of p14z, which the second lane awaits.
assert 'exec 9>pipeline_extra.lock' in Path('paper_wan22_14.sh').read_text()
assert not receipt('p14z').exists()
for file in ('pipeline.lock',):
    with Path(file).open('r+') as check:
        fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (out/'finished.json').exists() and not (out/'capacity02.json').exists()
assert sha('paper_capacity14b.py')=='56a04b43ecde90e0c685e0671c1fc2babb97d5a1be78b6c6883e5aed56e79fc0'
assert sha(out/'capacity01.json')=='a66f505b6759609d2faed2d8d2e722c3ecebb213eb3e4721a50d06d2d5e5ae39'
assert sha('paper_batch14.log')=='ee1311381dca797364bece66ce6091affc33f2bae3901fdc176087aa8768d6c6'
assert sha('p14v.log')=='ccee3e1f6dc390fb97fc035ca8fd82e31e001705bda5ac3004c7de5da87b9112'
assert not results('p14v').exists() and not receipt('p14v').exists()
assert 'CPU input preflight OK' in Path('p14v.preflight.log').read_text()
assert not (out/'idle01.log').exists() and not (out/'contention').exists()
requires={k:set(v) for k,v in json.loads((out/'capacity01.json').read_text())['dependencies'].items()}
assert set(requires)==set(plan['count']) and all(v<=set(plan['count']) for v in requires.values())
def gpu_race(k):
    # A worker that failed its own idle assertion is never treated as a result.
    assert k in ('p14v','p14w','p14x') and not results(k).exists() and not receipt(k).exists()
    rows=log(k).read_text().splitlines()
    assert rows[-1].startswith('exit=1 ') and rows[-2]=='AssertionError'
    assert rows[-3].strip()=="assert model=='NVIDIA A100 80GB PCIe' and int(mem)<10 and int(use)==0"
    one,=[r for r in rows if r.startswith('preflight GPU-')]
    _,gpu,data=one.split(' ',2)
    model,mem,util=data.split(', ')
    assert model=='NVIDIA A100 80GB PCIe' and (int(mem)>=10 or int(util)>0)
    assert any(row.startswith('using idle GPU ') and gpu in row for row in rows)
    assert not any(row.startswith(('start ','complete ')) for row in rows)
    return one
def contention(k):
    reason=gpu_race(k)
    p=out/'contention'
    n=1+len(list(p.glob(k+'_*.log')))
    target=p/(k+'_%02d.log'%n)
    assert not target.exists() and n<=8,(k,n)
    log(k).rename(target)
    record(k,'preflight_GPU_taken',reason=reason,archived=str(target),sha256=sha(target))
assert gpu_race('p14v').endswith(', 30969, 0')
if sys.argv[1]=='validate':
    print('verified prior jobs, no VACE inference in interrupted launch, continuing from signed stages',done,free('p14v'))
    sys.exit(0)
guard=(out/'epoch02.lock').open('x')
guard.write(str(os.getpid())+' '+now()+'\n')
guard.flush()
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
shutil.copyfile('paper_batch14.log',out/'idle01.log')
assert sha(out/'idle01.log')=='ee1311381dca797364bece66ce6091affc33f2bae3901fdc176087aa8768d6c6'
(out/'contention').mkdir()
contention('p14v')
save(out/'capacity02.json',dict(start=now(),driver=sha(__file__),previous=sha(out/'capacity01.json'),prior_log=sha(out/'idle01.log'),
   reason='No VACE jobs started before both A100s were claimed. Require a stable free GPU for a minute and two minutes between launches.'))
record('batch','resumed_resource_wait',previous='paper_capacity14b.py',workers=['p14z'],idle=free('p14v'))
idle_since={}
last_launch=0.
while len(done)<len(plan['count']):
    for k in sorted(active):
        if k=='p14n' and any(line.startswith(b'exit=75 ') for line in log(k).read_bytes()[-2048:].splitlines()):
            lines=log(k).read_text().splitlines()
            evidence=[s for s in lines if s.startswith('GPU_PREEMPTED_AT_BOUNDARY ')]
            assert len(evidence)==1 and lines[-1].startswith('exit=75 ')
            used=int(evidence[0].split()[1])
            assert 5<=used<39 and used==len(list(results(k).rglob('complete.json')))==len(list(results(k).rglob('raw.mp4')))
            name=intr/('attempt%02d.log'%(1+len(list(intr.glob('attempt*.log')))))
            assert not name.exists() and not (results(k)/'finished.json').exists()
            log(k).rename(name)
            record(k,'GPU_preempted',reused=used,archived=str(name),sha256=sha(name))
            active.remove(k)
            last_launch=time.monotonic()
            continue
        if k in ('p14v','p14w','p14x') and any(line.startswith(b'exit=1 ') for line in log(k).read_bytes()[-2048:].splitlines()):
            contention(k)
            active.remove(k)
            last_launch=time.monotonic()
            continue
        if check_done(k):
            active.remove(k)
            done.add(k)
    available,ram=free('p14v')
    tick=time.monotonic()
    idle_since={g:(idle_since[g] if g in idle_since else tick) for g in available}
    steady={g for g,t in idle_since.items() if tick-t>=60}
    for lane in ('main','second'):
        if active.intersection(plan[lane]) or time.monotonic()-last_launch<135:
            continue
        todo=[k for k in plan[lane] if k not in done and requires[k]<=done]
        eligible=[k for k in todo if free(k)[0] and set(free(k)[0])<=steady]
        if not eligible:
            continue
        k=eligible[0]
        if k not in ready:
            prepare(k)
            ready.add(k)
            record(k,'waiting_for_idle')
        if time.monotonic()-last_launch<135 or not free(k)[0]:
            continue
        assert len(active)<2,k
        start(k)
        active.add(k)
        idle_since={}
        last_launch=time.monotonic()
    if active or len(done)<len(plan['count']):
        time.sleep(15)
assert not active and done==set(plan['count'])
save(out/'finished.json',dict(end=now(),complete={k:sha(receipt(k)) for k in sorted(done)}))
record('batch','complete',stages=len(done))
