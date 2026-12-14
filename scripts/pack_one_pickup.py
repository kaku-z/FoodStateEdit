"""Package the optimizer and three feasible development inputs, without GPU weights."""
from zipfile import ZipFile,ZIP_DEFLATED
from importlib.metadata import version
from pathlib import Path
import hashlib,json,re,sys
assert __debug__
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'outputs/pickup_transfer_20261213'
import ast
root=ROOT/'scripts'
s=set()
names=set()
def visit(p):
 if p in s:return
 s.add(p)
 for n in ast.walk(ast.parse(p.read_text('utf-8-sig'))):
  if isinstance(n,ast.ImportFrom) and n.level==0 and n.module is not None:
   names.add(n.module.split('.')[0]);q=root/(n.module.split('.')[0]+'.py')
   if q.is_file():visit(q)
  if isinstance(n,ast.Import):
   for v in n.names:
    names.add(v.name.split('.')[0])
    q=root/(v.name.split('.')[0]+'.py')
    if q.is_file():visit(q)
for f in ['one_pickup.py','run_joint_pickup.py','build_pickup_rgbd.py']:visit(root/f)

assert names-set(p.stem for p in s)-sys.stdlib_module_names=={'triangle','numpy','threadpoolctl','PIL','scipy','numba','foodstateedit','cv2'}
required=['numpy','pillow','opencv-python','numba','scipy','scikit-image','triangle','threadpoolctl','PyYAML']
members={'requirements.txt':''.join(n+'=='+version(n)+'\n' for n in required).encode(),
         'clock.json':(T/'beat3/clock.json').read_bytes(),'README.md':(ROOT/'docs/ONE_PICKUP_20261214.md').read_bytes()}
files=sorted(s)+sorted((ROOT/'foodstateedit').rglob('*.py'))
for p in files:
    assert p.resolve().is_relative_to(ROOT) and p.is_file()
    members[p.relative_to(ROOT).as_posix()]=p.read_bytes()
for row,tool in [('a2','fork'),('b2','chopsticks'),('c2','spoon')]:
    base=T/'portable'/row
    q=json.loads((base/'check.json').read_text(encoding='utf8'))
    assert q['script']==hashlib.sha256(members['scripts/one_pickup.py']).hexdigest()
    assert q['total_changed']==q['labels']==0 and q['expected']==q['result']
    assert json.loads((base/'motion/request.json').read_text(encoding='utf8'))['kind']==tool
    members['samples/'+tool+'/reference.json']=(base/'check.json').read_bytes()
    for folder in ['scene','motion']:
        for p in (base/folder).iterdir():
            assert p.suffix in ('.npz','.json')
            members['samples/'+tool+'/'+p.relative_to(base).as_posix()]=p.read_bytes()
for key,data in members.items():
    if not key.endswith('.npz'):
        assert re.search(rb'(?i)(?:-----BEGIN [^\n]*PRIVATE KEY-----|hf_[a-z0-9]{30,}|ghp_[a-z0-9]{25,}|Authorization:\s*Bearer\s+\S{16,})',data) is None,key
table={k:hashlib.sha256(v).hexdigest() for k,v in members.items()}
dst=T/sys.argv[1]
assert dst.parent==T and dst.suffix=='.zip'
with ZipFile(dst,'x',ZIP_DEFLATED,compresslevel=4) as z:
    for key,data in members.items():
        z.writestr(key,data)
    z.writestr('files.sha256',''.join(h+'  '+k+'\n' for k,h in table.items()))
with ZipFile(dst) as z:
    assert z.testzip() is None and len(z.filelist)==len(members)+1
print(dst,len(members),dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())
