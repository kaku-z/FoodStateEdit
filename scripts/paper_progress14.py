"""Read one snapshot of the FoodStateEdit paper roster. Does not submit or modify jobs."""
import json,sys,subprocess
from pathlib import Path

assert __debug__ and len(sys.argv)==1
remote='/host/space0/guo-z/tf-ufi/pickup_contact_20261213'
query=r"""
import json,subprocess,hashlib
from datetime import datetime,timezone
from pathlib import Path
d=Path('paper_batch14')
lock=json.loads((d/'frozen.json').read_bytes())
spec=Path('paper_batch14.json').read_bytes()
assert hashlib.sha256(spec).hexdigest()==lock['plan']
p=json.loads(spec)
events=[json.loads(x) for x in (d/'events.jsonl').read_bytes().splitlines()]
last={e['tag']:e['status'] for e in events}
report={}
for k,n in p['count'].items():
    rec=d/(k+'.json')
    log=Path(k+'.log')
    if rec.exists():
        a=json.loads(rec.read_bytes())
        assert n==len(a['verified'])==a['count'] and k==a['tag']
        status='verified'
        m=n
    elif log.exists():
        rows=log.read_bytes().replace(b'\r',b'\n').splitlines()
        m=sum(s.startswith(b'complete ') for s in rows)
        exits=[s for s in rows if s.startswith(b'exit=')]
        assert len(exits)<=1 and m<=n
        status='running'
        if exits:
            status='pending_check' if exits[0].startswith(b'exit=0 ') else ('waiting' if k=='p14n' and exits[0].startswith(b'exit=75 ') else 'failed')
    else:
        status='waiting' if k in last else 'queued'
        m=0
        if k=='p14n' and (d/'continuation01.json').is_file():
            m=sum(1 for _ in Path('p14n_out').glob('*/*/*/complete.json'))
            assert 5<=m<39
    report[k]=[status,m,n]
final=(d/'finished.json').is_file()
if final:
    assert all(v[0]=='verified' for v in report.values())
live=subprocess.run(['tmux','has-session','-t','=paper_batch14'],capture_output=True).returncode==0
print(json.dumps([datetime.now(timezone.utc).isoformat(timespec='seconds'),final,live,report]))
"""
labels={'p14f':'LTX 平面','p14a':'LTX 转角与时间','p14r':'LTX 源区','p14n':'LTX 原生',
        'p14v':'Wan2.1 主组','p14w':'Wan2.1 平面与姿态','p14x':'Wan2.1 线稿与灰度',
        'p14z':'Wan2.2 两组','p14h':'H3 Ref2VA 两组','p14i':'H3 FL2VA 首帧',
        'ct14l':'跟踪 LTX','ct14n':'跟踪原生 LTX','ct14v':'跟踪 Wan2.1','ct14x':'跟踪线稿与灰度',
        'ct14z':'跟踪 Wan2.2','ct14h':'跟踪 H3'}
names={'verified':'验收','pending_check':'待核','running':'运行','waiting':'待卡','queued':'排队','failed':'中止'}
cmd=['ssh','-T','-o','ConnectTimeout=14','-o','BatchMode=yes','gp36',
     'cd '+remote+' && source ./pickup_space0.sh >/dev/null && python3 -B -']
stamp,done,live,rows=json.loads(subprocess.run(cmd,input=query.encode('ascii'),stdout=subprocess.PIPE,check=True).stdout)
print('FoodStateEdit    '+stamp)
assert set(labels)==set(rows)
for prefix,count,title in [('p',109,'视频'),('ct',60,'跟踪')]:
    sub=[k for k in labels if k.startswith(prefix)]
    total=count+sum(rows[k][2] for k in sub)
    verified=count+sum(rows[k][1] for k in sub if rows[k][0]=='verified')
    logged=count+sum(rows[k][1] for k in sub)
    assert total==406 and verified<=logged<=total
    print(f'\n{title}   已核验 {verified}/{total}，另有 {logged-verified} 条完成日志待整批核验')
    for k in sub:
        st,m,n=rows[k]
        print(f'  {k:<5s}  {names[st]}   {m:3d} / {n:<3d}  {labels[k]}')
print('\n远程批次已收齐。' if done else '\n远程控制器运行中。' if live else '\n远程控制器已停止，查看 paper_batch14.log。')
print('验收仅说明清单、条数和哈希核对完成。')
assert (done or live) and all(v[0]!='failed' for v in rows.values()),'Check remote stage logs before any action.'
