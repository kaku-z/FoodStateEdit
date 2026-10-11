"""Download experiment evidence without moving model weights or input labels."""
import argparse
from pathlib import Path
import subprocess
import tarfile


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--host',default='gp40')
    p.add_argument('--remote',default='/host/space0/guo-z/tf-ufi/material_transfer_20261011')
    a=p.parse_args()
    code='''from pathlib import Path
import tarfile
r=Path(REMOTE)
patterns=['manifest.json','freeze_v2.json','freeze_release.json','protocol.json','plans/*/*.json',
 'runs/*/run_status.json','runs/*/policy.json','runs/*/context/*/selection.json',
 'runs/*/context/*/selected.png','runs/*/cases/*/proxy.png','runs/*/cases/*/geometry.json',
 'runs/*/joint_final/**/final.png','runs/*/joint_final/**/result.json',
 'runs/*/measurements/*.json','runs/*/logs/resident.json','runs/*/logs/resident_failure.json']
files=set()
for branch in ['', 'repairs_v2_1/', 'action_v3/', 'shape_v4/', 'pose_v5/']:
 for pattern in patterns:files.update(f for f in r.glob(branch+pattern) if f.is_file())
with tarfile.open(r/'results_current.tar.gz','w:gz') as archive:
 for f in sorted(files):archive.add(f,arcname=f.relative_to(r))
print(len(files),'evidence files')
'''.replace('REMOTE',repr(a.remote))
    subprocess.run(['ssh','-o','BatchMode=yes',a.host,'python3 -'],input=code.encode(),check=True)
    subprocess.run(['scp',a.host+':'+a.remote+'/results_current.tar.gz',str(a.root)],check=True)
    with tarfile.open(a.root/'results_current.tar.gz') as archive:archive.extractall(a.root,filter='data')


if __name__=='__main__':main()
