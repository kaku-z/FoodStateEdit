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
    assert not log(k).exists() and not results(k).exists(),k
    cards,mem=free(k)
    assert cards,('GPU availability changed',k)
    cmd='cd '+str(root)+' && source ./pickup_space0.sh && set -C && bash '+shlex.join(plan['calls'][k])+' >'+k+'.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',k,cmd],check=True)
    record(k,'started',idle=cards,ram_GiB=mem)
    time.sleep(4)
    assert log(k).exists(),k

immutable()
assert len(sys.argv)==2 and sys.argv[1] in ('validate','run')
assert set(plan['main']+plan['second'])==set(plan['count'])
assert set(plan['calls'])==set(plan['count'])-{'p14z','p14f'}
assert not out.exists(),out
for k in plan['calls']:
    assert not log(k).exists() and not results(k).exists(),k
    if k.startswith('p'):
        assert 'CPU input' in Path(k+'.preflight.log').read_text(),k
for k in ('p14f','p14z'):
    assert log(k).is_file() and results(k).is_dir(),k
print('frozen calls',len(plan['calls']),'inputs sha256 checked',len(plan['sha256']),flush=True)
if sys.argv[1]=='validate':
    sys.exit(0)
out.mkdir()
guard=(out/'batch.lock').open('x')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
save(out/'frozen.json',dict(start=now(),driver=sha(__file__),plan=sha('paper_batch14.json')))
active={'p14f','p14z'}
ready=set()
done=set()
for k in sorted(active):
    record(k,'adopt_existing')
last_launch=0.
while len(done)<len(plan['count']):
    for k in sorted(active):
        if check_done(k):
            active.remove(k)
            done.add(k)
    for lane in ('main','second'):
        todo=[k for k in plan[lane] if k not in done]
        if not todo or todo[0] in active:
            continue
        k=todo[0]
        if k in ('ct14h','ct14z') and not set(plan['calls'][k][3:])<=done:
            continue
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
