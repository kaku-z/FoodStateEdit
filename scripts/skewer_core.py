"""Development fork contact experiment. CPU geometry and immutable material clock."""
import os
from pathlib import Path
import sys
from hashlib import sha256
from types import SimpleNamespace
import json

ROOT = Path(__file__).resolve().parents[1]
T = ROOT/'outputs/pickup_transfer_20261213'
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['NUMBA_CACHE_DIR'] = str(T/'skewer_c')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
if not __debug__:
    raise RuntimeError('Assertions required')

import numpy as np
import cv2
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from numba import njit
from transfer_density import (prepare, calibrated_scene, select_path, project_rate, forged_fork,
                              solid_center, metrics, read, sha, load, triangle_volume)
from foodstateedit.utensils.natural_motion import project, apply
from foodstateedit.utensils.projected_pickup import pose, tool_axes, unit
from foodstateedit.utensils.transfer_path import entering
from foodstateedit.utensils.continuous_carry import pierce
from foodstateedit.utensils.pressure_contact import isochoric, neighbour_points
from foodstateedit.utensils.camera_carry import reach_points, minimum_margin
from foodstateedit.utensils.prong_sections import prong_profile
from visible_flux import hits

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
assert cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
GRIP = np.array([-.45, 0., .03])
HANDLE = np.array([[-.18, 0., .01], [-.62, 0., .04], [-.75, 0., .044]])
LATE = np.arange(55,65)
HELD = np.arange(28,65)


def save(path, obj):
    def numeric(x):
        assert isinstance(x, (np.ndarray, np.generic)), type(x)
        return x.tolist()
    payload = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=numeric)
    with path.open('x', encoding='utf8', newline='\n') as f:
        f.write(payload+'\n')


def jobs():
    cases = read(T/'coupled1/inputs.json')['cases']
    chosen = [r for r in cases if r['key'].endswith('_fork')]
    assert len(chosen) == len({r['key'] for r in chosen}) == 6
    return chosen


def entry(g, C):
    tr = np.repeat(C[None], 33, axis=0)
    tr[9,:3,3] -= .075*g.W*C[:3,0]
    entering(tr, 9, 'fork', g.scene['K'], g.n, g.W, 384, 288)
    return pierce(dict(kind='fork', W=g.W, mesh=g.tool, tr=dict(poses_camera=tr)))


def travel(Q, V):
    return V@Q[:,:3,:3].transpose(0,2,1)+Q[:,None,:3,3]


def scene(job, output):
    src, base, ref, parent = [Path(job[k]) for k in ('src','base','reference','carry')]
    key = job['key']
    folder = T/'coupled1'/key
    src_m = parent/'motion.npz'
    meta = read(folder/'complete.json')
    assert meta['parent'] == job and meta['tool'] == 'fork' and meta['binding']['bind_frame'] == 28
    assert meta['control_sha256'] == sha(folder/'control.npz')
    assert meta['prior_sha256'] == sha(parent/'control.npz') and job['path_type'] == 'arc'
    assert meta['orientation'] == sha(parent/'orientation.json')
    orientation = read(parent/'orientation.json')
    assert sha(src_m) == orientation['new_sha256'] == meta['pose_sha256']
    assert orientation['old_sha256'] == sha(ref/'motion.npz')
    assert orientation['clock'] == sha(T/'beat3/clock.json')
    keys, x, s, target = prepare(src, 'fork', output)
    assert keys == meta['request'] == read(base/'complete.json')['request']
    cam = calibrated_scene(s, dict(target=target), x['photo'], x['support'])
    assert np.array_equal(cam['target'], x['target'])
    W, K, food, n = cam['W'], cam['K'], cam['food'], cam['axes'][:,2]
    tool, normals = forged_fork(W, s['fork_tips'])
    cam.update(mesh=tool, tool_normals=normals)
    m = load(src_m)
    M, P = m['material_poses_camera'], m['poses_camera']
    assert M.shape == P.shape == (65,4,4) and M.dtype == P.dtype == np.float64
    assert m['load_attached'].dtype == bool and np.array_equal(m['load_attached'], np.arange(65)>=28)
    assert np.array_equal(tool['faces'], m['tool_faces']) and tool['faces'].dtype == np.int64
    assert m['tool_vertices'].shape == (65,len(tool['vertices']),3)
    assert abs(m['tool_vertices']-tool['vertices']).max() < 1.e-12
    assert np.array_equal(M[28], np.eye(4)) and abs(M[28:]@P[28]-P[28:]).max() < 1.e-8
    V, F = food['vertices_source'], food['faces']
    center = solid_center(food)
    top = food['top_source']
    mid = np.median(food['underside_source'],axis=0)
    mid -= n*((mid-x['plate'][:3,3])@n)
    path, knots = select_path(cam,base,'arc')
    theta = np.array(orientation['theta'])
    coeff = np.array(read(T/'beat3/clock.json')['d'])
    phase, stats = project_rate(cam, path, knots, theta, coeff)
    assert abs(stats['eta']-meta['time_eta']) < 1.e-8
    def post(u):
        return path(phase(u), theta)[1]
    assert abs(post(np.arange(37)/36.)-M[28:]).max() < 1.e-8
    g = SimpleNamespace(key=key, scene=x, state=s, cam=cam, W=W, K=K, n=n, o=cam['origin'],
                        U=cam['axes'], tip=s['fork_tips'], center=center, mid=mid, tool=tool,
                        V=V, F=F, head=reach_points('fork', tool, W),
                        hull=tool['vertices'][ConvexHull(tool['vertices']).vertices],
                        food_hull=V[ConvexHull(V).vertices], food=food, m=m, M=M, P=P, C=P[28],
                        meta=meta, job=job, keys=keys, folder=folder, post=post, phase=phase,
                        path=path, knots=knots, theta=theta, d=coeff)
    e = read(base/'engage.json')
    assert e['peak_compression'] == .05 and np.max(abs(g.tip-e['tips'])) < 1.e-10
    g.onset, g.depth = e['onset12'], np.array(e['prong_depth_W'])
    g.old_entry = entry(g,g.C)
    assert np.max(abs([g.old_entry(i/2)[1] for i in range(29)]-P[:29])) < 1.e-8
    contact = g.old_entry(g.onset)[1]
    axis = contact[:3,0]
    distance = (g.C[:3,3]-contact[:3,3])@axis
    assert 0 < distance < .075*W
    foot = center-n*((center-g.o)@n)
    def compression(t):
        q = np.clip((g.old_entry(t)[1][:3,3]-contact[:3,3])@axis/distance, 0., 1.)
        return isochoric(n, foot, 1.-.05*16*(q*(1.-q))**2)
    g.press = compression
    assert abs(np.stack([compression(i/2.) for i in range(29)])-M[:29]).max() < 1.e-10
    g.bound = post(np.linspace(0,1,289))
    g.neighbours = obstacles(g)
    return g


def obstacles(g):
    # Same upward columns as pressure_contact.neighbour_points. Include distant
    # neighbouring food on the right-entry path as well as the local 0.34 W disk.
    local = neighbour_points(g.cam, g.state)
    x = g.scene
    y, u = np.nonzero(x['distance'] < .1)
    rays = np.c_[u+.5,y+.5,np.ones(len(y))]@np.linalg.inv(x['K']).T
    cloud = (rays*x['depth'][y,u,None]-g.o)@g.U/g.W
    points = cloud[(cloud[:,2]>.004)&(cloud[:,2]<.22)]
    c = (g.center-g.o)@g.U/g.W
    assert np.allclose(points[np.linalg.norm(points[:,:2]-c[:2],axis=1)<.34], local)
    size = .005
    lower = points[:,:2].min(0)-size
    cell = np.floor((points[:,:2]-lower)/size).astype(np.int64)
    heads = np.full(tuple(cell.max(0)+1), -1, dtype=np.int64)
    links = np.full(len(points), -1, dtype=np.int64)
    for k,(i,j) in enumerate(cell):
        links[k], heads[i,j] = heads[i,j], k
    return points, lower, size, heads, links


@njit(cache=True)
def column_gap(V, F, points, lower, size, heads, links):
    """Smallest vertical separation of a measured column and a full fork triangle."""
    best = np.inf
    for i,j,k in F:
        a,b,c = V[i],V[j],V[k]
        dx,dy = b[0]-a[0],b[1]-a[1]
        ex,ey = c[0]-a[0],c[1]-a[1]
        det = dx*ey-dy*ex
        if abs(det) < 1.e-16:
            continue
        x0 = max(0,int(np.floor((min(a[0],b[0],c[0])-lower[0])/size)))
        y0 = max(0,int(np.floor((min(a[1],b[1],c[1])-lower[1])/size)))
        x1 = min(heads.shape[0],1+int(np.floor((max(a[0],b[0],c[0])-lower[0])/size)))
        y1 = min(heads.shape[1],1+int(np.floor((max(a[1],b[1],c[1])-lower[1])/size)))
        for u in range(x0,x1):
            for v in range(y0,y1):
                p = heads[u,v]
                while p >= 0:
                    x,y = points[p,0]-a[0], points[p,1]-a[1]
                    r,s = (x*ey-y*ex)/det,(dx*y-dy*x)/det
                    if min(r,s,1.-r-s) >= -1.e-9:
                        best = min(best, a[2]+r*(b[2]-a[2])+s*(c[2]-a[2])-points[p,2])
                    p = links[p]
    return best


def neighbour_trace(g, poses):
    return np.array([column_gap((apply(p,g.tool['vertices'])-g.o)@g.U/g.W,
                                g.tool['faces'], *g.neighbours) for p in poses])
