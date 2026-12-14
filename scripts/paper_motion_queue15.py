"""One finite, dependent GPU lane. Never launch or alter paper_batch14."""
from pathlib import Path
import csv,time,subprocess,json,datetime,sys,os,fcntl
from hashlib import sha256
ROOT=Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
assert __debug__ and ROOT==Path.cwd() and Path(os.environ['TMPDIR'])==ROOT/'runtime_cache/tmp'
assert subprocess.check_output(['hostname','-s'],text=True).strip()=='gp36'
D=Path('motion15_queue')
UP=Path('paper_batch14')
PY='/host/space0/guo-z/envs/vace-wan21/bin/python'
frozen={
 "PICKUP_ENDPOINT_20261214.md": "f1a0b19faa47bd3c49987de9a09d1f2c08fd1480b1b9a8897f453802c503ec49",
 "paper_motion_prepare15b.py": "cc2d1f0908168541ecf3e2b65f5fe26912d80217bf2126769da01e8e23cf33b3",
 "paper_endpoint_tracker14.py": "cd9924c5534d2ceb4b8368ba3451410e1d8be2ec14d9c07d48daf1f6636e92b4",
 "paper_motion_ltx15.py": "8a2f5fbd8b2839a80252e9e4d65e4081fd6b77881d945b142672741245ff3e87",
 "paper_dual_clock15b.py": "9e8233077a827d176f80dd45bcd7dfaf331176defb0bb11f47e1753ed0930448",
 "paper_motion15.html": "c3966c73ef50c878a90570ba04432aaf8238c18f7f2303d3ee2c0fd1acd05d66",
 "PICKUP_MOTION_COMPARATORS_20261214.md": "8658056f42cbba442e14f935260760d81cbc1f566d254fe0ff9172fe39efe9ec",
 "paper_motion_tracker15.py": "30d91bec8dcf4a61b10f57ea77f18c184d9e432753248cd3771f45dad128a320",
 "paper_motion_vace15b.py": "9b5e24ec1baabb66a8db42f3bbb2f877f0616e214f0748b488b6b9e7197100d7",
 "paper_motion_export15.py": "154f9d9d9a40fcb090c2f4565579e1cf4884af4d0ac7013b74d9e7471a3129a3",
 "paper_endpoint14.py": "95b87cfe5a85751e4967e1c5f895615f69205d715a08430a02f3addc3335dfc8",
 "paper_batch14.json": "d372320f12c93660ae68c7d2157ae1103c8f76e0a83625af96545f2009e39289",
 "paper_tracker14.py": "0d3c42f52e10f4c5826397461a852961bf7ba36265f8c0a7e807b834a3cf11fa",
 "p14e/protocol.json": "806519ca0cfcb2ca312d34bec9a0498902cb3456dbfad9b8966fea30ddfb70b2",
 "p15v2/protocol.json": "8d66192108b14a6917ac1414727cff3a0f7ada5b53c7dfb3944a39cde521d2be",
 "p15l2/protocol.json": "7553f2f8fc8156e24f38ca87b062862f85709f42d4cef909a70f470d3f54072c",
 "ltx_space0.sh": "9af7e450daedcf8b1f393423030f22c78f92719342816bf5f748cf1b254de629",
 "click_space0.sh": "f1307e49ff4129d171072d387892b6fa3a8865c4eda5044d45373f2dc0ee0a8c",
 "gp36_cool.sh": "1d2650d5d570ca9954921180fb909af52abe2e066b6c480856490c87649cf431"
}
calls={
    'p14e':['ltx_space0.sh','paper_endpoint14.py','p14e','p14e_out',frozen['PICKUP_ENDPOINT_20261214.md']],
    'p15l2':['ltx_space0.sh','paper_motion_ltx15.py','p15l2','p15l2_out',frozen['p15l2/protocol.json']],
    'p15v2':['gp36_cool.sh','paper_motion_vace15b.py','p15v2','p15v2_out',frozen['p15v2/protocol.json']],
    'ct14e':['click_space0.sh','paper_endpoint_tracker14.py','ct14e','p14e'],
    'ct15motion':['click_space0.sh','paper_motion_tracker15.py','ct15motion','p15v2','p15l2']}
counts=dict(p14e=26,p15l2=13,p15v2=52,ct14e=26,ct15motion=65)
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,record):
    with p.open('x') as f:json.dump(record,f,indent=2,allow_nan=False)
def event(stage,action,**kw):
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),stage,action,kw,flush=True)
def result(k):return Path(k if k.startswith('ct') else k+'_out')
def check_code():
    for p,h in frozen.items():assert digest(p)==h,p
def preflight():
    check_code()
    for k in calls:
        assert not result(k).exists() and not Path(k+'.log').exists(),k
    for k in ('p14e','p15l2'):
        log=Path(k+'.preflight.log').read_text()
        assert ('CPU input and SDK preflight '+str(counts[k])+' '+frozen[k+'/protocol.json']) in log and 'exit=0 ' in log
    v=Path('p15v2.preflight02.log').read_text()
    assert v.count('motion mask ')==26 and v.endswith('CPU input preflight OK\n')
    assert 'real baseline readout' in Path('motion15_input.log').read_text()
    assert not Path('motion15_export').exists() and not Path('motion15_export.zip').exists()
    assert sum(counts.values())==182 and len(read('paper_batch14.json')['count'])==16
    assert not D.exists()
def verify_upstream():
    record=read(UP/'finished.json')['complete']
    old=read('paper_batch14.json')['count']
    assert set(record)==set(old)
    for k,h in record.items():
        p=UP/(k+'.json')
        assert digest(p)==h
        z=read(p)
        assert z['tag']==k and z['count']==old[k]==len(z['verified']) and digest(result(k)/'finished.json')==z['manifest']
    assert sum(v for k,v in old.items() if k.startswith('p'))+109==406
    assert sum(v for k,v in old.items() if k.startswith('ct'))+60==406
def idle(k):
    ram=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/1024**2
    required={'p14e':110,'p15l2':110,'p15v2':45,'ct14e':16,'ct15motion':16}[k]
    data=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True)
    return {i for i,name,mem,util,t in csv.reader(data.splitlines(),skipinitialspace=True)
        if name=='NVIDIA A100 80GB PCIe' and int(mem)<10 and int(util)==0 and int(t)<55 and ram>required}
def wait_card(k):
    event(k,'waiting_idle')
    when={}
    while True:
        now=time.monotonic()
        when={i:when.get(i,now) for i in idle(k)}
        if when and all(now-t>=60 for t in when.values()):
            check_code()
            current=idle(k)
            if current and current<=set(when):
                event(k,'idle_60s',eligible=sorted(current))
                return
        time.sleep(20)
def verify(k):
    log=Path(k+'.log')
    assert [x for x in log.read_text().splitlines() if x.startswith('exit=')][0].startswith('exit=0 ')
    folder=result(k)
    rows=read(folder/'finished.json')
    assert len(rows)==counts[k]
    verified={}
    if not k.startswith('ct'):
        tasks=read(Path(k)/'protocol.json')['tasks']
        assert len(tasks)==len(rows)
    for i,r in enumerate(rows):
        if k.startswith('ct'):
            p=folder/r['file']
            h=r['sha']
            assert digest(r['raw'])==r['raw_sha256']
        else:
            q=tasks[i]
            assert (r['case'],r['arm'],r['seed'],r['prompt'])==(q['key'],q['arm'],11,q['prompt'])
            assert (r['frames'],r['fps'])==(65,24)
            p=folder/r['arm']/r['case']/'11/raw.mp4'
            assert read(p.parent/'complete.json')==r
            h=r['raw_sha256']
            if r['arm'].startswith('ttm_'):
                z=read(p.parent/'telemetry.json')
                assert z['steps']==19 and [x['index'] for x in z['changes']]==[1,2,3]
                assert all(x['delta_l1']>0 and x['tokens']>0 for x in z['changes'])
        assert str(p) not in verified and digest(p)==h,p
        verified[str(p)]=h
    save(D/(k+'.json'),dict(count=len(rows),manifest=digest(folder/'finished.json'),log=digest(log),verified=verified))
    event(k,'verified',n=len(rows))
def cpu(script,args,log):
    with log.open('xb') as f:
        subprocess.run(['nice','-n','15','ionice','-c','3',PY,'-Bu',script,*args],check=True,stdout=f,stderr=subprocess.STDOUT,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1'))
def dispatch():
    D.mkdir()
    with (D/'active.lock').open('x') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(D/'plan.json',dict(calls=calls,counts=counts,script=digest(__file__),hashes=frozen))
        event('main','waiting_for_406_receipts')
        while not (UP/'finished.json').is_file():
            s=subprocess.run(['tmux','has-session','-t','=paper_batch14'])
            assert s.returncode==0 or (UP/'finished.json').is_file(),'main queue stopped before signed completion'
            time.sleep(90)
        time.sleep(15)
        verify_upstream()
        event('main','received_406')
        for k,args in calls.items():
            if k.startswith('ct'):
                pre=D/(k+'.preflight.log')
                cpu(args[1],[('ct14preflight' if k=='ct14e' else 'ct15preflight'),*args[3:]],pre)
                assert 'CPU validated' in pre.read_text()
            wait_card(k)
            assert not result(k).exists()
            event(k,'starting')
            with Path(k+'.log').open('xb') as f:
                subprocess.run(['bash',*args],stdout=f,stderr=subprocess.STDOUT,check=True)
            verify(k)
        cpu('paper_motion_export15.py',['export'],D/'export.log')
        assert 'export verified' in (D/'export.log').read_text()
        save(D/'finished.json',dict(new=91,paired_previous=52,archive=digest('motion15_export.zip'),
                                    stages={k:digest(D/(k+'.json')) for k in calls}))
        event('supplement','complete',new=91)
preflight()
assert sys.argv[1:] in (['inputs'],['run'])
if sys.argv[1]=='run':dispatch()
else:event('supplement','inputs_valid',new=91)
