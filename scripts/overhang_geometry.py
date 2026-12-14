"""Independent diagnostics for the two extra development inputs, measured in plate widths."""
import os
from pathlib import Path
from hashlib import sha256
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
T = ROOT/'outputs/pickup_transfer_20261213'
OUT = T/'overhang'
if not __debug__:
    raise RuntimeError('Enable assertions')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
for key in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['NUMBA_CACHE_DIR'] = ('\\\\?\\' if os.name == 'nt' else '') + str(OUT/'cache')

import cv2
import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from foodstateedit.utensils.geometry import SpoonSpec
from foodstateedit.utensils.rolling_contact import solid_center
from foodstateedit.utensils.natural_motion import project
from foodstateedit.utensils.projected_pickup import pose, cross_edge, tool_axes
from foodstateedit.utensils.transfer_path import bowl_height
from foodstateedit.utensils.swept_spoon import spoon_shell
from foodstateedit.utensils.pressure_contact import neighbour_points
from foodstateedit.utensils.vertical_clearance import vertex_face
from foodstateedit.utensils.support_hull import boundary

cv2.setNumThreads(1)
RADII = np.array([SpoonSpec().bowl_a, SpoonSpec().bowl_b])
NAMES = ('s07', 's08')


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def save(file, obj):
    assert file.resolve().is_relative_to(OUT.resolve())
    text = json.dumps(obj, indent=2, allow_nan=False)
    with file.open('x', encoding='utf8') as stream:
        stream.write(text+'\n')


class Scene:
    def __init__(self, name):
        assert name in NAMES
        self.name = name
        src = T/'dev_extra/inputs'/name
        self.keys = json.loads((src/'identity.json').read_text(encoding='utf8'))
        assert set(self.keys) == {'surface.npz', 'scene.npz'}
        for k,h in self.keys.items():
            assert digest(src/k) == h
        with np.load(src/'scene.npz', allow_pickle=False) as data:
            x = self.x = dict(data)
        with np.load(src/'surface.npz', allow_pickle=False) as data:
            f = self.food = dict(data)
        assert x['target'].shape == (480,640) and x['target'].dtype == bool
        assert x['depth'].shape == x['distance'].shape == (288,384)
        assert x['K'].shape == (3,3) and x['plate'].shape == (4,4)
        assert x['depth'].min()>0 and np.isfinite(x['depth']).all()
        assert 0 < float(x['W']) and np.isfinite(x['W'])
        W = self.W = float(x['W'])
        n = self.n = x['plate'][:3,2]
        ex = np.eye(3)[0]-n[0]*n
        ex /= np.linalg.norm(ex)
        U = self.U = np.column_stack([ex,np.cross(ex,n),n])
        assert np.allclose(U.T@U,np.eye(3))
        center = x['plate'][:3,3]
        ray = np.linalg.solve(x['K'],[192.5,144.5,1.])
        o = self.o = ray*(center@n)/(ray@n)
        self.K = np.diag([5/3,5/3,1.])@x['K']
        V, F = f['vertices_source'], f['faces']
        assert V.dtype == np.float64 and F.dtype == np.int64 and F.shape[1:] == V.shape[1:] == (3,)
        assert F.min() == 0 and F.max() == len(V)-1 and np.isfinite(V).all()
        assert np.array_equal(V, np.vstack([f['top_source'],f['underside_source']]))
        self.outline = boundary(f)
        self.c = (solid_center(f)-o)@U/W
        self.B = solid_center(f)-n*(self.c[2]*W)
        self.V = (V-o)@U/W
        self.base = self.V[len(V)//2:]
        assert np.max(np.abs(self.base[:,2])) < 1e-9 and self.V[:len(self.base),2].min()>0.
        self.steel = spoon_shell(1.)[0]
        cam = dict(axes=U, origin=o, W=W, food=f)
        self.Q = neighbour_points(cam, dict(state=dict(intrinsics=x['K'], original_depth=x['depth']),
                                            distance_to_other=x['distance']))
        y, u = np.where(x['distance'] < .1)
        raw = np.c_[u+.5,y+.5,np.ones(len(u))]@np.linalg.inv(x['K']).T
        allpoints = (raw*x['depth'][y,u,None]-o)@U/W
        valid = ((allpoints[:,2] > .004) & (allpoints[:,2] < .22)
                 & (np.linalg.norm(allpoints[:,:2]-self.c[:2],axis=1) < .34))
        self.pixels = np.c_[u,y][valid]
        assert np.max(abs(self.Q-allpoints[valid])) < 1e-12
        self.silhouette = ConvexHull(self.base[:,:2])
        self.hull = self.base[self.silhouette.vertices,:2]


def ellipse_excess(xy):
    """Euclidean distance outside the filled ellipse by the unique nonnegative multiplier."""
    radii2 = RADII**2
    lo,hi = np.zeros(xy.shape[:-1]),np.ones(xy.shape[:-1])
    assert np.max(abs(xy)) < 1.
    for _ in range(52):
        mid = .5*(lo+hi)
        more = np.sum((xy*RADII/(radii2+mid[...,None]))**2,axis=-1) > 1.
        lo = np.where(more,mid,lo)
        hi = np.where(more,hi,mid)
    return np.linalg.norm(xy*lo[...,None]/(radii2+lo[...,None]),axis=-1)


def enclosure(hull):
    """Uniform yaw lower bound from LP dual normals and a Lipschitz bound. Exact upper by projection."""
    theta = np.arange(720)*np.pi/360
    dirs = np.c_[np.cos(theta),np.sin(theta)]
    support = (dirs@hull.T).max(1)
    ellipse = np.linalg.norm(dirs*RADII,axis=1)
    best = np.inf
    lower = np.inf
    err = 0.
    for j in range(360):
        diff = support-np.roll(ellipse,j)
        sol = linprog([0.,0.,1.], A_ub=-np.c_[dirs,np.ones(len(dirs))], b_ub=-diff,
                      bounds=[(None,None)]*3, method='highs-ds', options=dict(threads=1))
        assert sol.success,sol.message
        dual = -sol.ineqlin.marginals
        assert dual.min() >= -1e-10 and abs(dual.sum()-1.) < 1e-8
        # Exact optimum has centre within the unit square (cardinal direction constraints).
        assert np.max(abs(sol.x[:2]))<1.
        lower = min(lower, float((dual@diff-np.sum(abs(dual@dirs)))/dual.sum()))
        err = max(err, abs(float(dual@diff-sol.fun)))
        if sol.fun < best:
            best, angle, center = sol.fun, j, sol.x[:2]
    assert err < 1e-7
    rot = dirs[[angle,angle+180]].T
    upper = ellipse_excess((hull-center)@rot).max()
    diameter = pdist(hull).max()
    width = np.ptp(hull@ConvexHull(hull).equations[:,:2].T,axis=0).min()
    certified = max(0.,diameter/2-RADII[0],lower-(RADII[0]-RADII[1])*np.pi/720.-1e-8)
    assert certified < upper+1e-10 and upper-certified < .0003
    return dict(min_width_W=width, diameter_W=diameter, diameter_bound_W=max(0.,diameter/2-RADII[0]),
                euclidean_overhang_W=[float(certified),float(upper)], yaw_grid_deg=.5, best_yaw_deg=.5*angle,
                center_plate_W=center.tolist(), max_lp_duality_error=err)


def old_grid(a):
    """Replay the old entry screen without changing or invoking its success assertion."""
    foot = a.food['underside_source']
    mid = np.median(foot,axis=0)
    mid -= a.n*((mid-a.o)@a.n)
    hull = foot[a.silhouette.vertices]
    shifts = np.stack(np.meshgrid(np.arange(-5,6)*.010,np.arange(-4,5)*.008),-1).reshape(-1,2)
    cases, u = [], []
    for yaw in (-30,-18,-6,6,18,30,42,54):
        basis = tool_axes(a.n,yaw,0)[:,:2]
        for pitch in (7,11,15,19):
            R = tool_axes(a.n,yaw,pitch)
            z = .0002-np.min(a.steel['vertices']@(R.T@a.n))
            for shift in shifts:
                pos = mid+a.W*(basis@shift+a.n*z)
                if 50 < cross_edge(pose(R,pos),a.K,640) < 440:
                    height = bowl_height(R,pos,foot,a.n,a.W).max()
                    local = (hull+height*a.W*a.n-pos)@R/a.W
                    u.append(local[:,:2])
                    cases.append([yaw,pitch,*shift])
    assert cases
    u = np.array(u)
    rho = np.linalg.norm(u/RADII,axis=-1).max(1)
    excess = ellipse_excess(u).max(1)
    assert np.array_equal(rho<1.,excess==0.)
    return dict(tested=32*len(shifts), right_edge=len(cases), inside=int((rho<1.).sum()),
                best_radius=float(rho.min()), best_radius_yaw_pitch_shift=cases[int(rho.argmin())],
                least_overhang_W=float(excess.min()), best_distance_yaw_pitch_shift=cases[int(excess.argmin())])


@njit
def vertical_lines(Q,V,F):
    """Exact intersection range and parity at each measured surface endpoint."""
    below = np.full(len(Q), np.inf)
    above = np.full(len(Q),-np.inf)
    crossings = np.zeros(len(Q),np.int64)
    grazing = np.zeros(len(Q),np.bool_)
    for ids in F:
        a,b,c = V[ids]
        x0,x1 = min(a[0],b[0],c[0]),max(a[0],b[0],c[0])
        y0,y1 = min(a[1],b[1],c[1]),max(a[1],b[1],c[1])
        u,v = b[0]-a[0], b[1]-a[1]
        p,q = c[0]-a[0], c[1]-a[1]
        det = u*q-v*p
        if abs(det) < 1e-16:
            continue
        for i in range(len(Q)):
            x,y,z = Q[i]
            if not (x0<=x<=x1 and y0<=y<=y1):
                continue
            s = ((x-a[0])*q-(y-a[1])*p)/det
            t = (u*(y-a[1])-v*(x-a[0]))/det
            m = min(s,t,1.-s-t)
            if m < -1e-9:
                continue
            level = a[2]+s*(b[2]-a[2])+t*(c[2]-a[2])
            below[i] = min(below[i],level)
            above[i] = max(above[i],level)
            if m < 1e-9 or abs(level-z) < 1e-9:
                grazing[i] = True
            if level < z:
                crossings[i] += 1
    return below,above,crossings,grazing


def neighbours(a):
    Q,F = a.Q,a.food['faces']
    bot,top,cross,grazing = vertical_lines(Q,a.V,F)
    gap = bot-Q[:,2]
    i = gap.argmin()
    need = vertex_face(Q,a.V,F,1.)
    assert abs(need[0]+gap[i]) < 1e-10 and np.linalg.norm(Q[i,:2]-need[1:]) < 1e-10
    assert np.isfinite(gap[i])
    conflict = gap <= .0005
    uv = np.floor((a.pixels+.5)*5/3).astype(int)
    dist = cv2.distanceTransform((~a.x['target']).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    px = dist[uv[:,1],uv[:,0]]
    bottom = vertex_face(Q,a.V,F[a.food['bottom_faces']],1.)
    def witness(j):
        return dict(index=int(j), pixel_384=a.pixels[j].tolist(), neighbour_W=Q[j].tolist(),
                    height_range_W=[bot[j],top[j]], gap_W=gap[j], target_distance_px=float(px[j]))
    tests = []
    for k in (0,2,5,10,20):
        subset = conflict & (px>k)
        tests.append(dict(outside_target_px=k, conflicts=int(subset.sum()),
                          worst_gap_W=float(gap[subset].min()) if subset.any() else None))
    return dict(count=len(Q), min_distance_com_xy_W=float(np.linalg.norm(Q[:,:2]-a.c[:2],axis=1).min()),
                conflicting=int(conflict.sum()), penetrating=int((gap<0).sum()),
                confirmed_inside_surface_endpoints=int(((cross%2==1)&~grazing).sum()),
                ambiguous_endpoints=int(grazing.sum()), above_highest_surface=int((conflict&(Q[:,2]>top)).sum()),
                required_normal_translation_strictly_above_W=float(.0005-gap[i]), worst=witness(i),
                bottom_min_gap_W=-bottom[0], margin_exclusions=tests,
                conflicts=[witness(j) for j in np.flatnonzero(conflict)])


def report(a):
    H = a.hull
    full = a.V[ConvexHull(a.V[:,:2]).vertices,:2]
    height = a.V[:len(a.base),2]
    v = a.V[a.food['faces']]
    volume = abs(np.einsum('ij,ij->i', np.cross(v[:,0],v[:,1]),v[:,2]).sum())/6
    return dict(name=a.name, source_sha256=a.keys, axes=a.U.tolist(), origin=a.o.tolist(),
                length_unit='plate width W', rim_axes_W=(2*RADII).tolist(),
                com_W=a.c.tolist(), solid_volume_W3=volume,
                top_quantile_0_10_50_90_100_W=np.quantile(height,[0.,.1,.5,.9,1.]).tolist(),
                underside=enclosure(H), full_projection=enclosure(full), old_screen=old_grid(a),
                initial_neighbours=neighbours(a))


if __name__ == '__main__':
    assert len(sys.argv)==2 and sys.argv[1].isalnum()
    dest = OUT/sys.argv[1]
    dest.mkdir(parents=True)
    for name in NAMES:
        result = report(Scene(name))
        result['code_sha256'] = digest(Path(__file__))
        save(dest/(name+'.json'),result)
        print(name,result['old_screen'],result['underside'],result['full_projection'],flush=True)
        print({k:v for k,v in result['initial_neighbours'].items() if k!='conflicts'},flush=True)
