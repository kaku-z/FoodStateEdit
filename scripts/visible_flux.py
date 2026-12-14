"""Measure source-side exposure and occlusion of fixed photo samples on 11 development lifts."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
import cv2
import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodstateedit.utensils.natural_motion import apply, project

T = ROOT / 'outputs/pickup_transfer_20261213'
SCENES = {'cross': ('potato', 'broccoli', 'pineapple'), 'new_geometry': ('roast', 'chicken', 'sausage')}
WEIGHTS = ('source', 'edge', 'spot')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


@njit
def hits(vertices, faces, K, xy):
    """Perspective z-buffer at arbitrary subpixel locations, binned by pixel for speed."""
    assert vertices[:, 2].min() > 1.e-6
    p = vertices @ K.T
    q = p[:, :2] / p[:, 2:]
    cell = xy.astype(np.int64)
    x0, y0 = cell[:, 0].min(), cell[:, 1].min()
    heads = np.full((cell[:, 1].max()-y0+1, cell[:, 0].max()-x0+1), -1)
    links = np.empty(len(xy), np.int64)
    for i in range(len(xy)):
        x, y = cell[i, 0]-x0, cell[i, 1]-y0
        links[i] = heads[y, x]
        heads[y, x] = i
    z = np.full(len(xy), np.inf)
    ids = np.full(len(xy), -1)
    for fi in range(len(faces)):
        j, k, l = faces[fi]
        a, b, c = q[j], q[k], q[l]
        det = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
        if abs(det) < 1.e-12:
            continue
        left = max(0, int(np.floor(min(a[0], b[0], c[0])))-x0)
        right = min(heads.shape[1]-1, int(np.floor(max(a[0], b[0], c[0])))-x0)
        top = max(0, int(np.floor(min(a[1], b[1], c[1])))-y0)
        bottom = min(heads.shape[0]-1, int(np.floor(max(a[1], b[1], c[1])))-y0)
        for y in range(top, bottom+1):
            for x in range(left, right+1):
                i = heads[y, x]
                while i >= 0:
                    u, v = xy[i, 0]-c[0], xy[i, 1]-c[1]
                    s = ((b[1]-c[1])*u+(c[0]-b[0])*v)/det
                    t = ((c[1]-a[1])*u+(a[0]-c[0])*v)/det
                    if s >= -1.e-8 and t >= -1.e-8 and s+t <= 1.+1.e-8:
                        d = 1./(s/p[j, 2]+t/p[k, 2]+(1.-s-t)/p[l, 2])
                        if d < z[i]:
                            z[i], ids[i] = d, fi
                    i = links[i]
    return z, ids


def grid(w, h):
    return np.indices((h, w))[::-1].reshape(2, -1).T + .5


def scene(folder):
    keys = json.loads((folder/'identity.json').read_text(encoding='utf8'))
    assert keys == {key: sha(folder/key) for key in ('scene.npz', 'surface.npz')}
    x, s = load(folder/'scene.npz'), load(folder/'surface.npz')
    V, F, obs, bottom = (s[k] for k in ('vertices_source', 'faces', 'observed_faces', 'bottom_faces'))
    assert V.dtype == np.float64 and V.shape[1:] == F.shape[1:] == (3,) and F.dtype == np.int64
    assert F.min() >= 0 and F.max() < len(V) and np.isfinite(V).all()
    assert obs.dtype == bottom.dtype == bool and obs.shape == bottom.shape == (len(F),) and not (obs & bottom).any()
    photo, target, W = x['photo'], x['target'], float(x['W'])
    assert photo.shape == (480, 640, 3) and photo.dtype == np.uint8 and W > 0
    assert target.shape == (480, 640) and target.dtype == bool and x['depth'].shape == (288, 384)
    K = np.diag([5/3, 5/3, 1.]) @ x['K']
    assert K.shape == (3, 3) and s['source_uv'].shape == (len(V), 2)
    assert np.max(np.abs(project(V, K)-s['source_uv'])) < 1.e-8
    # Match the receiver in run_pickup_scene.prepare and native_pickup.calibrated_scene.
    small = grid(384, 288)
    inside = np.isfinite(hits(V, F[bottom], x['K'], small)[0])
    o, n = x['plate'][:3, 3], x['plate'][:3, 2]
    rays = np.c_[small, np.ones(len(small))] @ np.linalg.inv(x['K']).T
    depth = x['depth'].copy().ravel()
    depth[inside] = (o@n)/(rays[inside]@n)
    bg = cv2.resize(depth.reshape(288, 384), (640, 480), interpolation=cv2.INTER_NEAREST_EXACT)
    pixel = grid(640, 480)
    z = hits(V, F[obs], K, pixel)[0].reshape(target.shape)
    base = hits(V, F[bottom], K, pixel)[0].reshape(target.shape)
    assert np.array_equal(np.isfinite(z), target) and np.array_equal(np.isfinite(base), target)
    bg[target] = base[target].astype(np.float32)
    assert np.isfinite(bg).all() and bg.min() > 0 and (base[target] > z[target]).all()
    # Exclude the mixed rim using photo_transport.foreground's optical core.
    core = distance_transform_edt(target) >= 2.2
    y, x = np.nonzero(core)
    assert len(x) > 150 and min(x.min(), y.min(), 639-x.max(), 479-y.max()) >= 1
    source = np.c_[x+.5, y+.5, np.ones(len(x))] @ np.linalg.inv(K).T * z[core, None]
    c = photo.astype(float)
    left, right, up, down = c[y, x-1], c[y, x+1], c[y-1, x], c[y+1, x]
    edge = np.linalg.norm(np.c_[right-left, down-up], axis=1)/2
    spot = np.linalg.norm(c[core]-(left+right+up+down)/4, axis=1)
    weights = np.array([np.ones(len(x)), edge, spot])
    assert weights.shape == (3, len(source)) and (weights.sum(1) > 0).all()
    weights /= weights.sum(1, keepdims=True)
    return keys, (K, W, V, F, obs, bottom, bg, core.astype(float), source, weights)


def frame(data, M, P, tool, faces, labels):
    K, W, V, F, obs, bottom, bg, core, source, weights = data
    food = apply(M, V)
    q = project(food, K)
    assert (q >= 0).all() and (q < [640, 480]).all()
    x0, y0 = np.floor(q.min(0)).astype(int)
    w, h = np.ceil(q.max(0)).astype(int)-[x0, y0]
    samples = grid(2*w, 2*h)/2+[x0, y0]
    moved = apply(M, source)
    uv = project(moved, K)
    xy = np.vstack([samples, uv])
    z, ids = hits(food, F, K, xy)
    tz, _ = hits(apply(P, tool), faces, K, xy)
    x, y = xy.astype(int).T
    receiver = bg[y, x]+.001*W
    # A. Destination area. Match the renderer's float32 z tests and 2x lattice.
    n = len(samples)
    before = z[:n].astype('float32') <= receiver[:n]
    seen = before & (z[:n].astype('float32') <= tz[:n].astype('float32'))
    if labels is not None:
        patch = seen.reshape(2*h, 2*w)[1::2, 1::2]
        assert np.array_equal(patch, labels[y0:y0+h, x0:x0+w] == 1) and patch.sum() == (labels == 1).sum()
    visible = ids[:n][seen]
    assert len(visible) > 50 and visible.min() >= 0
    top, base = obs[visible], bottom[visible]
    rays = np.c_[samples[seen][top], np.ones(top.sum())] @ np.linalg.inv(K).T
    orig = (rays*z[:n][seen][top, None]-M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T
    uv0 = project(orig, K)-.5
    assert (uv0 >= 0).all() and (uv0 < [639, 479]).all()
    mass = map_coordinates(core, uv0[:, ::-1].T, order=1).sum()
    row = dict(visible_px=len(visible)/4, photo=float(top.mean()), core=float(mass/len(visible)),
               side=float((~top & ~base).mean()), bottom=float(base.mean()), tool_area=float(1-seen.sum()/before.sum()))
    assert 0 <= row['core'] <= row['photo']+1.e-12 and abs(row['photo']+row['side']+row['bottom']-1) < 1.e-12
    # B. Fixed input evidence. Test the exact ray of each material point at its own subpixel UV.
    gap = moved[:, 2]-z[n:]
    assert np.isfinite(gap).all() and gap.min() > -1.e-8*W, gap.min()
    eligible = (gap <= 1.e-8*W) & (z[n:] <= receiver[n:])
    active = eligible & (z[n:] <= tz[n:])
    blocked = eligible & ~active
    assert active.any() and not (active & blocked).any()
    for key, a, b in zip(WEIGHTS, weights@active, weights@blocked, strict=True):
        assert 0 <= a+b <= 1.+1.e-12
        row[key+'_visible'] = float(a)
        row[key+'_tool'] = float(b)
    return row, active


def average(rows):
    return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}


def case(path, data, verify):
    m = load(path/'motion.npz')
    M, P, tools, faces = (m[k] for k in ('material_poses_camera', 'poses_camera', 'tool_vertices', 'tool_faces'))
    assert M.shape == P.shape == (65, 4, 4) and M.dtype == P.dtype == tools.dtype == np.float64
    assert tools.shape == (65, tools.shape[1], 3) and faces.shape[1:] == (3,) and faces.dtype == np.int64
    assert 0 <= faces.min() and faces.max() < tools.shape[1] and np.isfinite(tools).all()
    assert m['load_attached'].dtype == bool and np.array_equal(m['load_attached'], np.arange(65) >= 30)
    for mat in (M, P):
        assert np.isfinite(mat).all() and np.allclose(mat[:, 3], [0, 0, 0, 1])
        assert np.max(np.abs(np.linalg.det(mat[:, :3, :3])-1.)) < 1.e-8
    link = np.linalg.solve(P[30:], M[30:])
    assert np.max(np.abs(link-link[0])) < 1.e-8 and np.max(np.abs(tools[30:]-tools[30])) < 1.e-8*data[1]
    if verify:
        with np.load(path/'control.npz', allow_pickle=False) as f:
            labels = f['labels']
        assert labels.shape == (65, 480, 640) and labels.dtype == np.uint8
    rows, tracks = [], []
    for i in range(30, 65):
        row, active = frame(data, M[i], P[i], tools[i], faces, labels[i] if verify else None)
        rows.append(row)
        tracks.append(active)
    assert len(rows) == len(tracks) == 35
    mean = average(rows)
    stable = dict(zip(WEIGHTS, (data[-1]@np.all(tracks, axis=0)).tolist(), strict=True))
    print(path.name, 'photo, edge visible, edge tool', *(round(mean[k], 5) for k in ('photo', 'edge_visible', 'edge_tool')), flush=True)
    return dict(motion_sha256=sha(path/'motion.npz'), mean=mean, stable=stable,
                frames=[dict(frame=i, **r) for i, r in enumerate(rows, 30)])


def main():
    assert __debug__
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motions', type=Path, help='Batch of 11 case subdirectories. Omit to audit grid1 + equilibrium4.')
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    assert a.out.resolve().parent == (T/'flux').resolve() and a.out.suffix == '.json' and not a.out.exists()
    cases, inputs = {}, {}
    for group, names in SCENES.items():
        for name in names:
            keys, data = scene(T/group/'inputs'/name)
            inputs[name] = dict(sha256=keys, source_points=len(data[-2]))
            kinds = ['fork'] + (['chopsticks'] if group == 'cross' else []) + (['spoon'] if name in ('potato', 'pineapple') else [])
            for kind in kinds:
                key = name+'_'+kind
                if a.motions is None:
                    path = T/('cross/equilibrium4' if kind == 'spoon' else 'grid1')/key
                    request = json.loads((path/'request.json').read_text(encoding='utf8'))
                    assert request == dict(kind=kind, input_sha256=keys)
                else:
                    path = a.motions/key
                cases[key] = case(path, data, a.motions is None)
    assert len(cases) == 11 and len(inputs) == 6
    result = dict(script_sha256=sha(Path(__file__)), inputs=inputs, labels_verified=a.motions is None,
                  batch='grid1 + cross/equilibrium4' if a.motions is None else a.motions.as_posix(),
                  mean=average([r['mean'] for r in cases.values()]), stable=average([r['stable'] for r in cases.values()]),
                  cases=cases)
    payload = json.dumps(result, indent=2, allow_nan=False)
    a.out.parent.mkdir(exist_ok=True)
    with a.out.open('x', encoding='utf8') as f:
        f.write(payload+'\n')
    print(result['mean'])


if __name__ == '__main__':
    main()
