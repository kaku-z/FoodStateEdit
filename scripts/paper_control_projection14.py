"""An observer positive control using exact source rays on already frozen test inputs."""
from paper_supplement14 import *
import visible_flux as vf
from datetime import datetime,timezone

POLICY=ROOT/'docs/PICKUP_OBSERVER_CALIBRATION_20261214.md'

def roster():
    ledger=read(P/'analysis_versions.json')
    cases=[]
    for tag in ('p14v','p14w'):
        p=P/tag/'protocol.json'
        assert sha(p)==ledger['sha256'][str(p.relative_to(ROOT))] and read(p)['lock']==LOCK
        for name,asset in read(p)['assets'].items():
            photo,arm=name.split('|')
            if not arm:
                assert name.endswith('|') and asset['file']
                continue
            k=photo.split('/')[1]
            assert sha(ROOT/asset['control_path'])==asset['control_sha256']
            cases.append(dict(id=arm+'_'+k,key=k,arm=arm,src=asset['control_path'],file=asset['file'],sha=asset['control_sha256'],
                 disk=read(P/'disk_audit.json')['cases'][k]['slot'],dish=('broccoli' if k in CHOICE else k.split('_')[0])))
    assert len(cases)==36 and len({a['id'] for a in cases})==36
    assert Counter(z['arm'] for z in cases)=={'motion':3,'balanced':3,'a0t0':10,'flat':10,'full':10}
    return cases

def queries(q):
    center=SITES[q['dish']][q['disk']]
    return np.array(center)+np.stack(np.meshgrid([-5,0,5],[-5,0,5]),-1).reshape(9,2)

def idx(pos,coords):
    d=np.linalg.norm(coords[None]-pos[:,None]-.5,axis=-1)
    assert np.max(d.min(1))<1e-7
    i=d.argmin(1)
    assert len(set(i))==9
    return i

def motion(key,path,xy):
    root=T/'three_clicks'/key
    identity,v=vf.scene(root/'scene')
    folder=path.parent
    K,W,V,F,obs,_,bg,_,material,_=v
    pick=idx(xy,vf.project(material,K))
    xyz=material[pick]
    assert sha(path)==read(folder/'complete.json')['control_sha256']
    m=vf.load(folder/'motion.npz')
    poses=m['poses_camera']
    trans=m['material_poses_camera']
    assert poses.shape==trans.shape==(65,4,4)
    geom=[];out=[]
    for t in range(65):
        moved=vf.apply(trans[t],xyz)
        uv=vf.project(moved,K)
        assert np.isfinite(uv).all() and (uv>=0).all() and (uv<[640,480]).all()
        x,y=uv.astype(int).T
        z,_=vf.hits(vf.apply(trans[t],V),F,K,uv)
        tool,_=vf.hits(vf.apply(poses[t],m['tool_vertices'][t]),m['tool_faces'],K,uv)
        gap=moved[:,2]-z
        assert np.isfinite(gap).all() and gap.min()>-1.e-8*W
        active=(gap<=1.e-8*W)&(z<=bg[y,x]+.001*W)&(z<=tool)
        geom.append(active)
        out.append(uv-.5)
    assert geom[0].all() and np.max(abs(out[0]-xy))<1.e-7
    return np.arange(65),np.array(out),np.array(geom)

def solid(q,xy):
    key=q['key']
    if q['arm']=='flat':
        a=plane.load_tracks(key)
        assert a['arms'][0]=='flat'
        pick=idx(xy,a['source_uv'])
        return np.arange(30,65),a['uv'][0][:,pick]-.5,a['active'][0][:,pick]
    b=pose.load_cache(key)
    i=b.arms.index({'full':'a1t1','a0t0':'a0t0'}[q['arm']])
    pick=idx(xy,b.source_xy)
    return b.frames,b.uv[i][:,pick]-.5,b.active[i][:,pick]

def run(dest):
    assert sha(P/'lock.json')==LOCK and not dest.exists()
    tasks=roster()
    dest.mkdir(parents=True)
    data=dict(before_tracker=datetime.now(timezone.utc).isoformat(),protocol=sha(POLICY),source=sha(Path(__file__)),lock=LOCK)
    save(dest/'conditions.json',dict(**data,tasks=tasks))
    hashes={}
    for q in tasks:
        xy=queries(q)
        if q['key'] in CHOICE:
            ts,uv,act=motion(q['key'],ROOT/q['src'],xy)
            print(q['id'],int(act[23].sum()),int(act[55:].sum()),flush=True)
        else:
            ts,uv,act=solid(q,xy)
        assert act.dtype==bool and uv.shape==(len(ts),9,2) and act.shape==uv.shape[:-1]
        out=dest/(q['id']+'.npz')
        with out.open('xb') as f:
            np.savez_compressed(f,xy=xy,frames=ts,uv=uv,active=act)
        hashes[q['id']]=sha(out)
    save(dest/'complete.json',dict(positions=hashes,conditions=sha(dest/'conditions.json')))
    print('verified conditions',len(hashes),flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum()
    run(P/'observer'/sys.argv[1])
