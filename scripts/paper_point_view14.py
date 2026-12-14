"""Clickable calibrated material coordinates for the geometry page. No edited video files."""
from base64 import b64encode
from paper_parallax14 import verify,PROTOCOL,flat
from paper_effects14 import P,ROOT,Path,ACTIONS,np,read,sha,dumpcsv,SETS
import json,csv

def point_assets(k):
    z=flat.load_tracks(k)
    verify(k,z)
    m=np.load(P/'flat/controls2'/k/'motion.npz',allow_pickle=False)['material_poses_camera'][z['frames']]
    proj=z['K']@m[:,:3,:]
    packed=np.c_[z['source_uv'],z['flat_xyz'],z['full_xyz']].astype('<f8',order='C')
    active=z['active'].astype(np.uint8)+z['guarded'].astype(np.uint8)
    n=len(packed)
    assert packed.shape==(n,8) and active.shape==(2,35,n)
    assert np.isfinite(packed).all() and np.unique(packed[:,:2],axis=0).shape[0]==n
    stable=np.flatnonzero(z['guarded'].all(axis=(0,1)))
    drift=np.linalg.norm(z['uv'][0,-1]-z['uv'][1,-1],axis=1)
    assert len(stable)>0 and np.isfinite(drift).all()
    pick=stable[np.argsort(drift[stable],kind='stable')[len(stable)//2]]
    for j in (0,1):
        xyz=packed[:,2+3*j:5+3*j]
        h=np.c_[xyz,np.ones(n)]
        uvw=proj@h.T
        assert (uvw[:,2]>0).all()
        assert np.max(abs((uvw[:,:2]/uvw[:,2:3]).transpose(0,2,1)-z['uv'][j]))<1.e-7
    return dict(n=n,default=int(pick),points=b64encode(packed).decode('ascii'),
                visible=b64encode(np.packbits(np.stack([z['active'],z['guarded']]),bitorder='little')).decode('ascii'),
                camera=proj.reshape((35,12)).tolist(),f64_check=z['uv'][:,-1,pick].tolist())

def point_records(folder,models):
    dest=folder/'surface'
    setup={k:point_assets(k) for k in ACTIONS}
    for name in models:
        src=P/'parallax'/(name+'1')
        stamp=read(src/'complete.json')
        assert stamp['protocol']==PROTOCOL and stamp['script']==sha(ROOT/'scripts/paper_parallax14.py')
        for path,h in stamp['files'].items():
            assert sha(src/path)==h
        with (src/'clips.csv').open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        assert len(rows)==len(SETS[name])*10
        for r in rows:
            clip=models[name]['video'][r['key']][r['seed']]
            assert [q['sha'] for q in clip['items'][1:]]==[r['raw_plane'],r['raw_solid']]
            clip['material']={s:float(r[s]) for s in ('C','W','W_static','W_control','J_PP','J_SS','J_PS','J_SP','own_gap')}
        dumpcsv(dest/(name+'_interior.csv'),rows)
    with (dest/'points.js').open('x',encoding='utf-8') as f:
        f.write('const SURFACE='+json.dumps(setup,separators=(',',':'),allow_nan=False)+';\n')
