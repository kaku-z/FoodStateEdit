"""Freeze 40 pose cells and run them with at most two isolated CPU workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty
import subprocess
from time import perf_counter
import sys
from ablation_pose_setup import (ROOT, DEST, ARMS, KEYS, freeze, protocol, save, read, sha, utc, short)

PILOT=(('a1t1',KEYS[0]),('a0t0',KEYS[0]))
ALL=tuple((a,k) for a in ARMS for k in KEYS)
REST=tuple(job for job in ALL if job not in PILOT)
assert len(PILOT)==2 and len(REST)==38


def register():
    DEST.mkdir(parents=True,exist_ok=True)
    assert not (DEST/'protocol.json').exists()
    for d in ('c0','c1'):
        (DEST/d).mkdir(exist_ok=True)
    for d in (*ARMS,'logs'):
        (DEST/d).mkdir()
    for a in ARMS:
        (DEST/'logs'/a).mkdir()
    spec=freeze()
    spec['order']=[list(q) for q in PILOT+REST]
    save(DEST/'protocol.json',spec)
    print('protocol',sha(DEST/'protocol.json'),flush=True)


def receipt(arm,key):
    return DEST/'logs'/arm/(key+'.json')


def execute(slot,digest,arm,key):
    out=DEST/arm/key
    report=receipt(arm,key)
    log=report.with_suffix('.txt')
    assert not out.exists() and not report.exists() and not log.exists()
    command=[sys.executable,'-B','-u',str(ROOT/'scripts/ablation_pose_render.py'),digest,arm,key,str(slot)]
    print(utc(),'start',arm,key,'worker',slot,flush=True)
    start=perf_counter()
    with log.open('xb') as stream:
        task=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=False,cwd=ROOT)
    elapsed=perf_counter()-start
    status={0:'complete',3:'rejected'}.get(task.returncode,'error')
    entry=dict(arm=arm,key=key,exit_code=task.returncode,status=status,seconds=elapsed,slot=slot,
        log=short(log),log_sha256=sha(log),protocol_sha256=digest,finished_utc=utc())
    if status=='complete':
        rec=read(out/'complete.json')
        assert rec['protocol_sha256']==digest and rec['key']==key and rec['arm']==arm
        assert rec['control_sha256']==sha(out/'control.npz') and rec['pose_sha256']==sha(out/'motion.npz')
        entry.update(complete_sha256=sha(out/'complete.json'),control_sha256=rec['control_sha256'],
                     pose_sha256=rec['pose_sha256'])
    elif status=='rejected':
        assert not (out/'complete.json').exists()
        entry.update(reasons=read(out/'rejected.json')['failures'],rejected_sha256=sha(out/'rejected.json'))
    else:
        print(log.read_text(encoding='utf8')[-2500:],flush=True)
    save(report,entry)
    print(utc(),arm,key,status,round(elapsed,1),'s',flush=True)
    return entry


def batch(group,digest):
    protocol(digest)
    assert group in ('pilot','rest')
    if group=='rest':
        for a,k in PILOT:
            assert read(receipt(a,k))['protocol_sha256']==digest
    jobs=PILOT if group=='pilot' else REST
    assert all(not receipt(a,k).exists() for a,k in jobs)
    queue=Queue()
    for j in jobs:
        queue.put(j)
    def work(slot):
        rows=[]
        while True:
            try:
                arm,key=queue.get_nowait()
            except Empty:
                return rows
            rows.append(execute(slot,digest,arm,key))
    with ThreadPoolExecutor(max_workers=2) as pool:
        workers=[pool.submit(work,j) for j in (0,1)]
        rows=sum((w.result() for w in workers),[])
    assert len(rows)==len(jobs)
    protocol(digest)
    summary=dict(group=group,protocol_sha256=digest,finished_utc=utc(),
        completed=sum(q['status']=='complete' for q in rows),rejected=sum(q['status']=='rejected' for q in rows),
        errors=sum(q['status']=='error' for q in rows),receipts=[sha(receipt(a,k)) for a,k in jobs])
    save(DEST/(group+'.json'),summary)
    print(group,'complete/rejected/errors',summary['completed'],summary['rejected'],summary['errors'],flush=True)
    if summary['errors'] or summary['rejected']:
        raise SystemExit(1)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['freeze','pilot','rest'])
    ap.add_argument('sha256',nargs='?')
    args=ap.parse_args()
    if args.action=='freeze':
        assert args.sha256 is None
        register()
    else:
        assert args.sha256
        batch(args.action,args.sha256)
