"""Fetch a category run's photographs and records; geometry arrays stay on server."""
import argparse
import io
from pathlib import Path
import subprocess
import tarfile


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',default='gp40');p.add_argument('--remote',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--split',default='all');a=p.parse_args()
    code='''from pathlib import Path
import json,sys,tarfile
r=Path(REMOTE);manifest=json.loads((r/'manifest.json').read_text())
cases={x['id'] for x in manifest['cases'] if SPLIT=='all' or x['split']==SPLIT}
files=list(r.glob('*.json'))+list(r.glob('*.html'))+list(r.glob('*.jpg'))+list((r/'logs').glob('*.log'))+list((r/'logs').glob('*.json'))
for name in cases:
 for parent in ['inputs','context','geometry','cases','detail','detail_final','material_final']:
  folder=r/parent/name
  if folder.exists():files += [f for f in folder.rglob('*') if f.is_file() and (f.suffix in ['.json','.png','.txt'] or (parent=='context' and f.suffix=='.npz'))]
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for f in files:t.add(f,arcname=f.relative_to(r).as_posix())
'''.replace('REMOTE',repr(a.remote)).replace('SPLIT',repr(a.split))
    result=subprocess.run(['ssh',a.host,'python3 -'],input=code.encode(),capture_output=True,check=True)
    a.output.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:gz') as archive:archive.extractall(a.output,filter='data')
    print('Synced',len(result.stdout),'bytes')


if __name__=='__main__':main()
