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
assert sha(out/'events.jsonl')=='9240babd92d78b58553f0d118aacbf794841a250e25fdf2a04587b8512f1066c'
native='paper_native_continue14.py'
plan['sha256'][native]='e74011ea71f3bc673970e953e712f1db03cec56930100330c21e3eb14d53ab47'
assert plan['calls']['p14n'][1]=='paper_native_ltx14.py'
plan['calls']['p14n'][1]=native
immutable()
assert len(sys.argv)==2 and sys.argv[1] in ('validate','run')
assert set(plan['main']+plan['second'])==set(plan['count'])
assert set(plan['calls'])==set(plan['count'])-{'p14z','p14f'}
done={'p14f','p14a','p14r','ct14l','p14z'}
active={'p14v'}
ready={'p14n','p14v','p14h','p14i'}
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
p=out/'h3_precision'
assert sha(out/'capacity02.json')=='978ad7690e55644b3dd6819f4594f198cf5140857dbc651ae730696af7f17d8d'
assert sha('paper_capacity14e.py')=='a279790705bdcc8d4c18280d30a159d16da8de8985e02226bb68280c87822fa5'
assert sha('paper_batch14.log')=='17b15f715a65761dc91aa9b611c641452a907bb93d20bc2d23360e537c7623c4'
assert sha(log('p14h'))=='ffb28365991605640dd45356bc66819ce559b61d07086d1a17080c78dfc9bb87'
assert sha(results('p14h')/'settings.json')=='70874ba6f3e6f186f100445e4372754e07186495b9eeeda4f8dc575837e221fa'
assert [u.name for u in results('p14h').rglob('*') if u.is_file()]==['settings.json']
assert 'assert next(model.parameters()).dtype==torch.bfloat16' in log('p14h').read_text()
assert not receipt('p14h').exists() and not log('p14i').exists() and not results('p14i').exists()
assert not (p/'attempt01').exists() and not (p/'run.json').exists() and not (out/'finished.json').exists()
assert not Path('/proc/629240').exists() and not (out/'epoch03.lock').exists()
assert log('p14v').is_file() and results('p14v').is_dir() and not receipt('p14v').exists()
subprocess.run(['tmux','has-session','-t','=p14v'],check=True)
assert len(list(results('p14v').rglob('complete.json')))>=14
with Path('pipeline_extra.lock').open('r+') as check:
    fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
h3work={'paper_h3_dtype14.py':'e164bb775ccb6f18955aa676d29f64b5a6523d03d3c2c18d1fd97b9980f36ba6','paper_h3_dtype14.sh':'a1ef85c28ee5762e8fe233a55c240a76770adb0288a560af3113ee691c6e4bcf'}
plan['sha256'].update(h3work)
checkpoints={}
for tag in ('p14h','p14i'):
    assert plan['calls'][tag]==['paper_h3_14.sh',tag,tag+'_out']
    plan['calls'][tag][0]='paper_h3_dtype14.sh'
    f=p/(tag+'.preflight2.log')
    assert f.read_text().splitlines()[-1]=='CPU input preflight OK cfd8b2c248e5bb5810c050daa730ed0575e7245d0f707944f453103fc5329aab 3073651fe3c38490c0d99f953e8463afa886d6997717ec5edfa30df8a0471e1f'
    checkpoints[f.name]=sha(f)
immutable()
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
if sys.argv[1]=='validate':
    print('verified original and corrected CPU check, no output in H3 attempt01, active VACE on existing session',free('p14h'))
    sys.exit(0)
guard=(out/'epoch03.lock').open('x')
guard.write(str(os.getpid())+' '+now()+'\n')
guard.flush()
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=p/'attempt01'
old.mkdir()
shutil.copyfile('paper_batch14.log',old/'paper_batch14.log')
assert sha(old/'paper_batch14.log')=='17b15f715a65761dc91aa9b611c641452a907bb93d20bc2d23360e537c7623c4'
log('p14h').rename(old/'p14h.log')
results('p14h').rename(old/'p14h_out')
save(p/'run.json',dict(start=now(),driver=sha(__file__),previous=sha(out/'capacity02.json'),prior_log=sha(old/'paper_batch14.log'),
    error_log=sha(old/'p14h.log'),prior_settings=sha(old/'p14h_out/settings.json'),worker=h3work,preflight=checkpoints,
    reason='Check the native H3 mixed precision, no casting. No videos generated in the failed run.'))
record('batch','precisions_by_module',previous='paper_capacity14e.py',workers=['p14v'],idle=free('p14h'))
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
