"""Bundle CPU geometry and the six model responses. No prior pose or target file is supplied to reconstruction."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import sys,json

assert __debug__ and len(sys.argv)==2
root=Path(__file__).resolve().parents[1]
T=root/'outputs/pickup_transfer_20261213'
obs=root/'outputs/pickup_contact_20261213'
index=json.loads((obs/'click_observations/completed.json').read_text(encoding='utf8'))
members={}
with ZipFile(T/'pickup_cpu.zip') as z:
    for line in z.read('files.sha256').decode().splitlines():
        digest,name=line.split('  ',1)
        if name.startswith(('scripts/','foodstateedit/')) or name in ('requirements.txt','clock.json'):
            data=z.read(name)
            assert sha256(data).hexdigest()==digest
            members[name]=data
for name in ['observe_click_scene','decode_click_scene','sam_pair','sam_scene','sam_point']:
    rel='scripts/'+name+'.py'
    assert rel not in members
    members[rel]=(root/rel).read_bytes()
assert sha256(members['scripts/observe_click_scene.py']).hexdigest()==index['script_sha']
members['README.md']=(root/'docs/SAM_SCENE_RUN_20261214.md').read_bytes()
for f in ('click_inputs/clicks.json','click_observations/completed.json'):
    members[f]=(obs/f).read_bytes()
for q,r in zip(index['requests'],index['rows'],strict=True):
    key=Path(q['file']).stem
    assert q['file']==r['file']
    for f,digest in [('click_inputs/'+key+'.png',q['sha256']),('click_observations/'+key+'.npz',r['arrays_sha'])]:
        members[f]=(obs/f).read_bytes()
        assert sha256(members[f]).hexdigest()==digest
    members['expected/'+key+'.json']=(T/'sam_fresh1'/key/'complete.json').read_bytes()
out=T/sys.argv[1]
assert out.parent==T and out.suffix=='.zip'
with ZipFile(out,'x',compression=ZIP_DEFLATED,compresslevel=4) as z:
    for f,b in members.items():
        z.writestr(f,b)
    z.writestr('files.sha256',''.join(sha256(b).hexdigest()+'  '+f+'\n' for f,b in members.items()))
with ZipFile(out) as z:
    assert z.testzip() is None and len(z.infolist())==len(members)+1
print(out,len(members),out.stat().st_size,sha256(out.read_bytes()).hexdigest())
