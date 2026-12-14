"""Cool only this launch's worker. Keep all weights, inputs and sampling steps intact."""
import os,sys,time,signal,subprocess
from pathlib import Path

pid=int(sys.argv[1])
job=sys.argv[2]
gpu=sys.argv[3]
proc=Path('/proc')/str(pid)
root=Path.cwd()
assert root==Path('/host/space0/guo-z/tf-ufi/pickup_contact_20261213')
assert job in ['run_ray_vace.py','paired_v15.py']
def owner():
    assert proc.stat().st_uid==os.getuid()
    assert (proc/'cwd').resolve()==root
    args=(proc/'cmdline').read_bytes().split(b'\0')
    assert args[:3]==[b'/host/space0/guo-z/envs/vace-wan21/bin/python',b'-u',job.encode()]
    assert b'CUDA_VISIBLE_DEVICES='+gpu.encode() in (proc/'environ').read_bytes().split(b'\0')
owner()
count=0
while proc.exists():
    t=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=temperature.gpu','--format=csv,noheader,nounits']))
    if t>=78:
        owner()
        count+=1
        print(time.strftime('%FT%T'),'cool',count,t,flush=True)
        try:
            os.kill(pid,signal.SIGSTOP)
            time.sleep(20.)
        finally:
            owner()
            os.kill(pid,signal.SIGCONT)
            print(time.strftime('%FT%T'),'resume',count,flush=True)
    time.sleep(2.)
print('done',count,flush=True)
