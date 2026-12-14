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
assert sha(out/'events.jsonl')=='43cfff45d05fcf892ab83c2713d2fb948b41a485028953c9777cec717e6a5f37'
native='paper_native_continue14.py'
plan['sha256'][native]='e74011ea71f3bc673970e953e712f1db03cec56930100330c21e3eb14d53ab47'
assert plan['calls']['p14n'][1]=='paper_native_ltx14.py'
plan['calls']['p14n'][1]=native
immutable()
assert len(sys.argv)==2 and sys.argv[1] in ('validate','run')
assert set(plan['main']+plan['second'])==set(plan['count'])
assert set(plan['calls'])==set(plan['count'])-{'p14z','p14f'}
assert not (out/'finished.json').exists() and not (out/'capacity01.json').exists()
done={'p14f','p14a','p14r','ct14l'}
active={'p14z'}
ready={'p14n'}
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
# This change only schedules independent, already checked stages earlier. No inference code changes.
import signal,shutil
assert sha('paper_continue14.py')=='5831fd6fc020522a3ee050ec251823dea405d6174a6132a0f243a79cd7efad45'
assert sha(out/'continuation01.json')=='74358a646db909c348306cde263f2b52db39b8e88884171a5e8f878670aa1e07'
assert sha('paper_batch14.log')=='08bc7ff589d86bb4d5330edf0ce2e95725b3b37cb09173a6b89334f092908e9b'
prior=Path('/proc/573348')
def waiting_only():
    assert prior.stat().st_uid==os.getuid() and (prior/'cwd').resolve()==root
    assert (prior/'cmdline').read_bytes()==b'python3\0-Bu\0paper_continue14.py\0run\0'
    assert (prior/'fd/1').resolve()==root/'paper_batch14.log'
    assert not (prior/'task/573348/children').read_text().strip()
    assert not log('p14n').exists() and not log('p14v').exists()
    assert not free('p14n')[0] and free('p14v')[0]
    assert sha(out/'events.jsonl')=='43cfff45d05fcf892ab83c2713d2fb948b41a485028953c9777cec717e6a5f37'
requires={'p14w':{'p14v'},'p14x':{'p14v','p14w'},'p14h':{'p14z'},'p14i':{'p14h'}}
for task,args in plan['calls'].items():
    if task.startswith('ct'):
        requires[task]=set(args[3:])
assert requires['ct14l']=={'p14m','p14f','p14a','p14r'} and 'ct14l' in done
assert sha('p14m_out/finished.json')=='17e6a2475a208f6f8f6a46a19b7c38539647518d88bbfc67a9796d6d7f508e38'
requires['ct14l'].remove('p14m') # completed before the finite 16-stage queue
for k in plan['count']:
    if k not in requires:
        requires[k]=set()
    assert requires[k]<=set(plan['count']),k
waiting_only()
if sys.argv[1]=='validate':
    print('Verified prior checkpoints, queue waiting for host RAM, independent VACE fits',free('p14v'))
    sys.exit(0)
# The earlier scheduler has no local worker. Preserve its log before handing off its lock.
assert not (out/'ramwait01.log').exists()
shutil.copyfile('paper_batch14.log',out/'ramwait01.log')
assert sha(out/'ramwait01.log')=='08bc7ff589d86bb4d5330edf0ce2e95725b3b37cb09173a6b89334f092908e9b'
waiting_only()
os.kill(573348,signal.SIGTERM)
guard=(out/'batch.lock').open('r+')
fcntl.flock(guard,fcntl.LOCK_EX)
assert not log('p14n').exists() and not log('p14v').exists()
save(out/'capacity01.json',dict(start=now(),driver=sha(__file__),initial=frozen,resume=sha(out/'continuation01.json'),
   prior_log=sha(out/'ramwait01.log'),reason='Do independent jobs first while native LTX waits for available host RAM.',
   dependencies={k:sorted(v) for k,v in requires.items()}))
record('batch','resource_order',previous='paper_continue14.py',workers=['p14z'],idle=free('p14v'))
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
        if check_done(k):
            active.remove(k)
            done.add(k)
    for lane in ('main','second'):
        if active.intersection(plan[lane]) or time.monotonic()-last_launch<90:
            continue
        todo=[k for k in plan[lane] if k not in done and requires[k]<=done]
        eligible=[k for k in todo if free(k)[0]]
        if not eligible:
            continue
        k=eligible[0]
        if k not in ready:
            prepare(k)
            ready.add(k)
            record(k,'waiting_for_idle')
        if time.monotonic()-last_launch<90 or not free(k)[0]:
            continue
        assert len(active)<2,k
        start(k)
        active.add(k)
        last_launch=time.monotonic()
    if active or len(done)<len(plan['count']):
        time.sleep(15)
assert not active and done==set(plan['count'])
save(out/'finished.json',dict(end=now(),complete={k:sha(receipt(k)) for k in sorted(done)}))
record('batch','complete',stages=len(done))
