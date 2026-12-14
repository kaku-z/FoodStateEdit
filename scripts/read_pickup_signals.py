"""Read a frozen pickup pair from the portable controls directory. No video model required."""
import sys,json,hashlib
from pathlib import Path
import numpy as np


def check(path,expected):
    assert path.is_file(),path
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected,path


def signals(root,key,arm):
    assert __debug__ and arm in ('old','ray')
    spec=json.loads((root/'plans.json').read_text(encoding='utf8'))['cases'][key]
    entry=spec[arm]
    folder=root/key
    conditions=folder/(arm+'_control.npz')
    poses=folder/(arm+'_motion.npz')
    mesh=folder/'geometry.npz'
    check(conditions,entry['control'])
    check(poses,entry['motion'])
    check(mesh,spec['geometry'])
    with np.load(conditions,allow_pickle=False) as c:
        rgb=np.bitwise_xor.accumulate(c['xor'],axis=0)
        labels=c['labels']
    assert rgb.dtype==labels.dtype==np.uint8 and rgb.shape==(65,480,640,3)
    assert labels.shape==rgb.shape[:3] and np.array_equal(np.unique(labels),[0,1,2])
    assert hashlib.sha256(rgb[0]).hexdigest()==spec['first_rgb_sha256']
    with np.load(mesh,allow_pickle=False) as x, np.load(poses,allow_pickle=False) as m:
        K=x['K']
        food=x['vertices']@m['material_poses_camera'][:,:3,:3].transpose(0,2,1)+m['material_poses_camera'][:,None,:3,3]
        tool=m['tool_vertices']@m['poses_camera'][:,:3,:3].transpose(0,2,1)+m['poses_camera'][:,None,:3,3]
        attached=m['load_attached']
        ftri,ttri=x['faces'],m['tool_faces']
    assert K.shape==(3,3) and food.shape[0]==tool.shape[0]==65
    assert np.isfinite(food).all() and np.isfinite(tool).all()
    assert np.array_equal(attached,np.arange(65)>=30)
    source=labels[0]==1
    assert source.any() and np.all((labels[30:]==2).any((1,2))) and np.all((labels[30:]==1).any((1,2)))
    reveal=source[None]&(labels==0)
    assert not reveal[0].any() and np.array_equal(reveal[-1],source)
    return dict(rgb=rgb,labels=labels,uncovered=reveal,attached=attached,K=K,
        food_camera=food,food_faces=ftri,utensil_camera=tool,utensil_faces=ttri,
        time_seconds=np.arange(65,dtype=np.float64)/24.,prompt=spec['prompt'],seed=11)


def ltx_rgb(rgb):
    import cv2
    return np.stack([cv2.resize(f,(768,576),interpolation=cv2.INTER_LANCZOS4) for f in rgb])


if __name__=='__main__':
    assert len(sys.argv)==4, 'python read_pickup_signals.py potato_fork ray path/to/new.npz'
    root=Path(__file__).resolve().parent
    key,arm,out=sys.argv[1:]
    z=signals(root,key,arm)
    spec=json.loads((root/'plans.json').read_text(encoding='utf8'))['cases'][key][arm]
    assert hashlib.sha256(ltx_rgb(z['rgb'])).hexdigest()==spec['ltx_rgb_sha256']
    assert Path(out).suffix=='.npz'
    with Path(out).open('xb') as f:
        np.savez_compressed(f,**z)
    print(key,arm,z['rgb'].shape,z['rgb'].dtype,'uncovered_f64_px',int(z['uncovered'][-1].sum()),'exact_LTX_RGB',True)
