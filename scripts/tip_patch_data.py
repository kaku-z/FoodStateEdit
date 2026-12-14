"""Read the single development wedge and its rejected transfer. Zero control/video output."""
import os
import sys
from pathlib import Path
from hashlib import file_digest
from datetime import datetime,timezone
from types import SimpleNamespace
import traceback
import json

assert __debug__
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
BASE=ROOT/'outputs/pickup_transfer_20261213'
CASE=BASE/'cross/inputs/potato'
PLAN=BASE/'force_grip/motion_b/potato_chopsticks'
OUT=BASE/'tip_patch'
for name in ('MKL_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS',
             'OPENCV_FOR_THREADS_NUM','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['NUMBA_CACHE_DIR']=str(OUT/'numba')

import numpy as np
from foodstateedit.utensils.support_wrench import (contact_demand,shafts,force_cone,axes,
                                                  solid_center,clearance,apply,shell)
from com_margin import _ray,box_margin,SCALE

MU=.4
H=.0005
BUDGET=5.
RAYS=12
W_MM=250.


def read(path):
    return json.loads(path.read_text('utf8'))


def save(path,obj):
    with path.open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def normalized(v):
    norm=np.linalg.norm(v,axis=-1,keepdims=True)
    assert np.isfinite(v).all() and norm.min()>1.e-12
    return v/norm


def load():
    identity=read(CASE/'identity.json')
    assert identity=={k:sha(CASE/k) for k in ('scene.npz','surface.npz')}
    assert read(PLAN/'request.json')==dict(kind='chopsticks',input_sha256=identity)
    meta=read(PLAN/'result.json')
    assert meta['status']=='rejected' and meta['reason']=='wrench_budget' and meta['first_frame']==30
    assert meta['best_geometry']['id']=='b3_292' and meta['infeasible']==list(range(30,65))
    proof=read(PLAN/'flights/b3_292.json')['certificate']
    assert (proof['h_W'],proof['mu'],proof['rays_per_contact'],proof['budget_mg'])==(H,MU,RAYS,BUDGET)
    assert proof['assumed_plate_m']==.25 and proof['thin']==13 and proof['fps']==24
    with np.load(CASE/'scene.npz',allow_pickle=False) as s,np.load(CASE/'surface.npz',allow_pickle=False) as x:
        W=float(s['W'])
        cam=dict(kind='chopsticks',W=W,axes=s['plate'][:3,:3],origin=s['plate'][:3,3],
                 food=dict(vertices_source=x['vertices_source'],faces=x['faces']))
        F=x['faces']
        observed=x['observed_faces']
        bottom=x['bottom_faces']
        assert observed.shape==bottom.shape==(len(F),) and observed.dtype==bottom.dtype==bool
    with np.load(PLAN/'rejected_transfer.npz',allow_pickle=False) as t:
        P=t['poses_camera']
        M=t['material_poses_camera']
        tool=dict(vertices=t['tool_vertices'],faces=t['tool_faces'])
    assert P.shape==M.shape==(35,4,4) and P.dtype==M.dtype==np.float64
    assert np.isfinite(P).all() and np.isfinite(M).all() and W>0.
    assert np.allclose(np.linalg.det(M[:,:3,:3]),1.) and np.allclose(np.linalg.det(P[:,:3,:3]),1.)
    assert np.max(abs(M[0,:3,:3]-M[0,:3,:3].T))<1.e-8
    stretch=np.linalg.eigvalsh(M[0,:3,:3])
    assert np.max(abs(stretch-[.92,.92**(-.5),.92**(-.5)]))<1.e-8
    L=np.linalg.solve(P,M)
    V=cam['food']['vertices_source']
    assert V.ndim==F.ndim==2 and F.shape[1]==V.shape[1]==3
    assert V.dtype==np.float64 and F.dtype.kind in 'iu' and F.min()>=0 and F.max()<len(V)
    assert np.isfinite(V).all() and np.max(abs(L-L[0]))<1.e-8
    Y=apply(L[0],V)/W
    C,D,cloud=contact_demand(cam,tool,P,M,.25,thin=13)
    assert C.shape==(3,) and D.shape==(35,6) and D.dtype==np.float64
    assert np.max(abs(np.array([r['demand'] for r in proof['frames']])-D))<1.e-10
    rods=axes(tool,W)
    original=shafts(cloud,tool,W,H)
    assert [len(p) for p,n in original]==proof['contact_samples']==[85,85]
    G=force_cone(original,C,MU,count=RAYS)
    frames=np.array([f['beta'] for f in proof['frames']])
    worst=int(frames.argmin())
    assert worst+30==proof['worst_frame'] and abs(1./frames[worst]-meta['peak_required_normal_mg'])<1.e-9
    cert=box_margin(G,D[worst],BUDGET)
    assert cert['status']=='over_budget' and abs(cert['beta']-frames[worst])<1.e-9
    tri=Y[F]
    edges=np.vstack([F[:,[i,(i+1)%3]] for i in range(3)])
    _,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    assert np.all(counts==2) and len(np.unique(edges,axis=0))==len(edges)
    area_norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    vol=np.sum((tri[:,0]-C)*area_norm)/6.
    assert np.isfinite(vol) and abs(vol)>1.e-8
    normals=np.sign(vol)*normalized(area_norm)
    e=normalized(rods[:,1]-rods[:,0])
    return SimpleNamespace(C=C,D=D,Y=Y,F=F,V=V,cam=cam,W=W,P=P,M=M,L=L,tool=tool,axis=e,rods=rods,
                original=original,G=G,worst=worst,cloud=cloud,proof=proof,meta=meta,stretch=stretch,
                faces=tri,normals=normals,vol=abs(vol),observed=observed,bottom=bottom)


def beta(G,b):
    assert G.shape[0]==6 and b.shape==(6,) and np.isfinite(G).all() and np.isfinite(b).all()
    return _ray(G,np.c_[G.T*SCALE,-np.ones(G.shape[1])],np.zeros(6),b,1.)[0]


def run(tag,fn):
    assert tag.isidentifier()
    out=OUT/tag
    out.mkdir(parents=True)
    inputs=[CASE/k for k in ('scene.npz','surface.npz','identity.json')]+[PLAN/k for k in
            ('request.json','rejected_transfer.npz','result.json','flights/b3_292.json')]
    code=sorted((ROOT/'scripts').glob('tip_patch*.py'))+[ROOT/'scripts/com_margin.py']+[
        ROOT/('foodstateedit/utensils/'+k+'.py') for k in
        ('balanced_pinch','support_wrench','pressure_contact','swept_pinch')]
    files={p.relative_to(ROOT).as_posix():sha(p) for p in inputs+code}
    now=lambda:datetime.now(timezone.utc).isoformat()
    save(out/'start.json',dict(utc=now(),stage=fn.__name__,sha256=files,mu=MU,budget_mg=BUDGET,
                                cone_rays=RAYS,contact_band_W=H,plate_mm=W_MM))
    try:
        d=load()
        fn(d,out)
        assert all(sha(ROOT/k)==v for k,v in files.items())
        save(out/'done.json',dict(utc=now(),outputs={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
    except Exception:
        save(out/'failure.json',dict(utc=now(),traceback=traceback.format_exc()))
        raise

