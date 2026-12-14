"""Read the detached supplement and, only after the completion receipt, fetch its verified zip."""
import subprocess,sys,json,zipfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'outputs/pickup_paper_20261214/motion15'
REMOTE='/host/space0/guo-z/tf-ufi/pickup_contact_20261213'
args=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','gp36']
assert __debug__ and HERE.is_dir()
command="""import json,subprocess
from pathlib import Path
d=Path('motion15_queue')
plan=json.loads((d/'plan.json').read_bytes())
assert plan['script']=='3a6af8ea62c3006eb92cf78390b29bca0de824e75144922ff6d310a4457bc141'
def alive(name):
 return subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0
done=(d/'finished.json').exists()
print(json.dumps(dict(alive=alive('motion15_queue'),primary=alive('paper_batch14'),primary_done=Path('paper_batch14/finished.json').exists(),
 last=Path('motion15_queue.log').read_text().splitlines()[-1],
 stages={k:[len(list(Path(k if k.startswith('ct') else k+'_out').rglob('*.npz' if k.startswith('ct') else 'complete.json'))),n,(d/(k+'.json')).exists()] for k,n in plan['counts'].items()},
 receipt=json.loads((d/'finished.json').read_bytes()) if done else None)))"""
s=json.loads(subprocess.check_output([*args,'cd '+REMOTE+" && python3 -B - <<'PY'\n"+command+'\nPY']))
print(s['last'])
for k,(n,total,ok) in s['stages'].items():
    print(k,n,'/',total,'verified' if ok else 'not signed')
if s['receipt'] is None:
    assert s['alive'] and (s['primary_done'] or s['primary']),'Stage stopped. See motion15_queue.log on gp36'
    print('在服务器运行中。' if s['primary_done'] else '等待主实验完成，未占用补充实验 GPU。')
else:
    receipt=s['receipt']
    assert receipt['new']==91 and receipt['paired_previous']==52 and all(ok and n==total for n,total,ok in s['stages'].values())
    dest=HERE/'motion15_export.zip'
    if not dest.exists():
        tmp=dest.with_suffix('.part')
        with tmp.open('xb') as f:
            subprocess.run([*args,'cat '+REMOTE+'/motion15_export.zip'],stdout=f,check=True)
        with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==receipt['archive']
        tmp.rename(dest)
    with dest.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==receipt['archive']
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and sum(n.endswith('.mp4') for n in z.namelist())==143
        assert all((HERE/n).resolve().is_relative_to((HERE/'motion15_export').resolve()) for n in z.namelist())
        if not (HERE/'motion15_export').exists():z.extractall(HERE)
    page=HERE/'motion15_export/index.html'
    assert page.is_file()
    print(page)
