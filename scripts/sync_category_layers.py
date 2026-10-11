"""Fetch the category experiment's images and receipts without model tensors."""
import argparse
import io
import subprocess
import tarfile
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--outputs-only',action='store_true')
    p.add_argument('--trees',nargs='+',help='Fetch only these result trees, for an additional appearance experiment.')
    a=p.parse_args()
    root=a.root.resolve();root.mkdir(parents=True,exist_ok=True)
    remote='/host/space0/guo-z/tf-ufi/'+root.name
    trees=a.trees or (['material_final','layered_final','source_final'] if a.outputs_only else ['inputs','context','cases','material_final','layered_final','source_final'])
    code=f'''from pathlib import Path
import tarfile,sys
r=Path({remote!r})
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for name in ['policy.json','manifest.json','experiment_notes.json','selection_changes.json','visual_acceptance.json']:
  if (r/name).exists():t.add(r/name,arcname=name)
 for tree in {trees!r}:
  for case in (r/tree).iterdir() if (r/tree).exists() else []:
   for f in case.rglob('*'):
    if f.is_file() and (f.suffix in ['.png','.jpg','.json','.txt'] or (tree=='context' and f.suffix=='.npz')):
     t.add(f,arcname=f.relative_to(r))
 for tree in ['detail','empty_detail','source_exposure']:
  for f in (r/tree).glob('*/crop.json'):t.add(f,arcname=f.relative_to(r))
 if (r/'source_exposure/plan.json').exists():t.add(r/'source_exposure/plan.json',arcname='source_exposure/plan.json')
'''
    proc=subprocess.run(['ssh','-o','BatchMode=yes','gp40','python3 -'],input=code.encode(),capture_output=True,check=True)
    with tarfile.open(fileobj=io.BytesIO(proc.stdout),mode='r:gz') as archive:
        names=archive.getnames();archive.extractall(root,filter='data')
    print('Fetched',len(names),'files; layered outputs:',len(list((root/'layered_final').rglob('final.png'))))


if __name__=='__main__':main()
