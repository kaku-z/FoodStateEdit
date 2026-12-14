"""Receive each signed stage of this single experiment and run the frozen readouts in dependency order."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import sys,json,os,tarfile,subprocess,shlex,time

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/pickup_paper_20261214'
D='paper_batch14'
REMOTE='/host/space0/guo-z/tf-ufi/pickup_contact_20261213'
assert __debug__ and ROOT==Path.cwd()
def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
plan=read(ROOT/'scripts/paper_batch14.json')
STAGES='p14f p14a p14r ct14l p14n ct14n p14v p14w ct14v p14x ct14x p14z p14h p14i ct14z ct14h'.split()
assert set(STAGES)==set(plan['count']) and len(STAGES)==16
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_CACHE_DIR=str(ROOT/'outputs/pickup_transfer_20261213/jit'),PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
def snapshot():
    # Read only complete receipts. A lost status link never resubmits an experiment.
    probe=f"""from pathlib import Path
import subprocess,json
d=Path('{D}')
end=(d/'finished.json').is_file()
assert end or subprocess.run(['tmux','has-session','-t','=paper_batch14'],capture_output=True).returncode==0,Path('paper_batch14.log').read_text()[-600:]
print(json.dumps([k for k in {STAGES!r} if (d/(k+'.json')).is_file() and (k!='ct14h' or end)]))
"""
    for attempt in range(1,7):
        r=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=16','-o','ServerAliveInterval=25',
            '-o','ServerAliveCountMax=2','gp36',f'cd {REMOTE} && source ./pickup_space0.sh >/dev/null && python3 -B -'],
            input=probe.encode(),capture_output=True)
        if r.returncode==255 and attempt<6:
            print(stamp(),'status connection interrupted',attempt,repr(r.stderr[-176:]),'no transfers attempted',flush=True)
            time.sleep(75)
            continue
        assert r.returncode==0,(r.returncode,r.stderr[-1000:])
        ans=json.loads(r.stdout)
        assert len(ans)==len(set(ans)) and set(ans)<=set(STAGES)
        return set(ans)
def verify(k):
    out=k if k.startswith('ct') else k+'_out'
    ticket=f'{D}/{k}.json'
    q=read(P/ticket)
    assert q['tag']==k and q['count']==plan['count'][k]==len(q['verified'])
    assert digest(P/out/'finished.json')==q['manifest'] and digest(P/(k+'.log'))==q['log']
    for name,h in q['verified'].items():
        assert name.startswith(out+'/') and digest(P/name)==h,name
def receive(k):
    out=k if k.startswith('ct') else k+'_out'
    ticket=f'{D}/{k}.json'
    paths=[ticket,out,k+'.log']
    if k not in ('ct14l','ct14v'):
        paths.append(k+'.preflight.log')
    if k=='ct14h':
        paths.extend([D+'/finished.json',D+'/events.jsonl',D+'/frozen.json',D+'/interrupted01.log',D+'/continuation01.json',D+'/ramwait01.log',D+'/capacity01.json',D+'/idle01.log',D+'/contention',D+'/capacity02.json',D+'/h3_precision',D+'.log'])
    assert all(not (P/p).exists() for p in paths),paths
    sentinel=ticket if k!='ct14h' else D+'/finished.json'
    # The server controls GPU work regardless of whether this read-only connection is open.
    cmd=f"""cd {REMOTE} && source ./pickup_space0.sh >/dev/null && test -s {sentinel} && test -s {out}/finished.json && grep -q '^exit=0 ' {k}.log && nice -n 12 ionice -c 3 tar -cf - {shlex.join(paths)}"""
    print(stamp(),'receiving',k,flush=True)
    tar=P/(k+'_results.tar')
    with tar.open('xb') as f:
        subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=45',
                        '-o','ServerAliveCountMax=4','gp36',cmd],check=True,stdout=f)
    with tarfile.open(tar) as packed:
        assert all(any(a.name==p or a.name.startswith(p+'/') for p in paths) and (a.isfile() or a.isdir()) for a in packed)
        packed.extractall(P,filter='data')
    verify(k)
    print(stamp(),k,'verified',plan['count'][k],digest(tar),flush=True)
def execute(spec):
    name,*args=spec.split()
    print(stamp(),spec,flush=True)
    subprocess.run([sys.executable,'-Bu','scripts/paper_'+name+'14.py',*args],check=True)
steps={
'p14f':['supplement ltx flat lplane archive p14m p14f'],
'p14a':['supplement ltx pose lpose2 archive p14a'],
'p14r':['supplement ltx source lsource archive p14r'],
'ct14l':['moving read ltx p14m p14f p14a p14r ct14l'],
'ct14n':['stock stock1'],
'p14w':['supplement vace flat vplane archive p14v p14w','supplement vace pose vpose archive p14w'],
'ct14v':['moving read vace p14v p14w ct14v','moving merge joined first ltx vace','effects statistics'],
'ct14x':['formats_analysis'],
'ct14h':['crossmodel all1 ltx vace wan22 h3ref h3fl','switch all all1 all1 stock1',
          'switch_pack embed all1 SwitchTargets.html','travel all all1 all1 stock1',
          'plate all1 f1 ltx vace wan22 h3ref','action_strip all1 inspect 384','reel all1 v1 ltx vace wan22 h3ref']}
if __name__=='__main__':
    first=STAGES.index(sys.argv[1])
    done=set(STAGES[:first])
    if len(sys.argv)>2:
        done.update(sys.argv[2:])
    assert done<set(STAGES) and 'ct14h' not in done
    for k in sorted(done):
        verify(k)
    print(stamp(),'verified previous stages',sorted(done),flush=True)
    deps={'ct14n':{'p14n'},'p14w':{'p14v'},'ct14v':{'p14w','p14v'},
          'p14x':{'p14v','p14w'},'ct14x':{'ct14v','p14x'},'ct14z':{'p14z'},
          'p14h':{'p14z'},'p14i':{'p14h'},'ct14h':set(STAGES)-{'ct14h'}}
    while len(done)<len(STAGES):
        signed=snapshot()
        assert done<=signed,(done,signed)
        for k in STAGES:
            if k in done or k not in signed or (k in deps and not deps[k]<=done):
                continue
            receive(k)
            if k in 'p14f p14a p14r ct14l p14v p14w ct14v'.split():
                execute('observations '+k)
            if k in steps:
                for spec in steps[k]:
                    execute(spec)
            print(stamp(),'done',k,flush=True)
            done.add(k)
        assert signed<=done,(signed-done,done)
        if len(done)<len(STAGES):
            time.sleep(240)
    signed=read(P/D/'finished.json')['complete']
    init=read(P/D/'frozen.json')
    assert init['driver']==digest(ROOT/'scripts/paper_batch14.py') and init['plan']==digest(ROOT/'scripts/paper_batch14.json')
    resume=read(P/D/'continuation01.json')
    assert resume['initial']==init and resume['driver']==digest(ROOT/'scripts/paper_continue14.py')
    assert resume['interrupted_log']==digest(P/D/'interrupted01.log')
    assert resume['previous_native']==digest(P/'p14n_out/interruptions/attempt01.log')
    assert resume['continuation_worker']==digest(ROOT/'scripts/paper_native_continue14.py')
    assert resume['prefix_preflight']==digest(P/'p14n_out/interruptions/preflight01.log')
    cap1=read(P/D/'capacity01.json')
    cap2=read(P/D/'capacity02.json')
    assert cap1['driver']==digest(ROOT/'scripts/paper_capacity14b.py') and cap1['resume']==digest(P/D/'continuation01.json')
    assert cap2['driver']==digest(ROOT/'scripts/paper_capacity14e.py') and cap2['previous']==digest(P/D/'capacity01.json')
    assert cap1['prior_log']==digest(P/D/'ramwait01.log') and cap2['prior_log']==digest(P/D/'idle01.log')
    h3=P/D/'h3_precision'
    patch=read(h3/'run.json')
    assert patch['previous']==digest(P/D/'capacity02.json') and patch['driver']==digest(ROOT/'scripts/paper_capacity14f.py')
    assert patch['prior_log']==digest(h3/'attempt01/paper_batch14.log') and patch['error_log']==digest(h3/'attempt01/p14h.log')
    assert patch['prior_settings']==digest(h3/'attempt01/p14h_out/settings.json')
    assert not list((h3/'attempt01').rglob('*.mp4'))
    assert all(digest(h3/n)==v for n,v in patch['preflight'].items())
    assert all(digest(ROOT/'scripts'/n)==v for n,v in patch['worker'].items())
    events=[json.loads(line) for line in (P/D/'events.jsonl').read_bytes().splitlines()]
    for event in events:
        if 'archived' in event:
            assert digest(P/event['archived'])==event['sha256']
    assert signed=={k:digest(P/D/(k+'.json')) for k in STAGES}
    assert sum(plan['count'][k] for k in STAGES if k.startswith('p'))+33+27+49==406
    assert sum(plan['count'][k] for k in STAGES if k.startswith('ct'))+60==406
    print(stamp(),'collected 406 clips and 406 tracks',flush=True)
