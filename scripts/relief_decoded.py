"""Test planned top-surface vs fixed planar correspondences on identical photo pairs."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
             'NUMBA_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True

import surface_trace as st
import visible_contrast as vc
from visible_flux import hits
from surface_trace import ROOT, T, OUT, cv2, np, project, apply, load, read, sha
from ray_batch import prior
from ray_lift import source_rays

DEST = T/'relief_decoded'
FROZEN = 'ebc0d669c6f3baa56f5636c9df45423fa21533f554323d49f6d63d7a7a9260d1'
FRAMES = list(range(31, 61))


def utc():
    return datetime.now(timezone.utc).isoformat()


def protocol():
    path = DEST/'protocol.json'
    assert sha(path) == FROZEN
    spec = read(path)
    assert spec['frames'] == FRAMES and np.array_equal(st.OFFSETS, spec['offsets_px'])
    assert np.array_equal(st.SHIFTS, spec['shifts_px'])
    for rel, expected in spec['files'].items():
        assert sha(ROOT/rel) == expected, rel
    return spec


def plane(surface, data):
    K, _, vertices, _, _, _, _, _, source, _ = data
    a, b, w = source_rays(surface, K)
    assert a.dtype == b.dtype == w.dtype == source.dtype == np.float64
    assert np.array_equal(a, vertices[:len(a)]) and a[:, 2].min() > 0
    assert (w >= 0).all() and abs(w.sum()-1) < 1.e-12
    r = a/a[:, 2, None]
    lhs, rhs = r.T@(w[:, None]*r), r.T@(w/a[:, 2])
    assert np.linalg.eigvalsh(lhs)[0] > 0
    c = np.linalg.solve(lhs, rhs)
    assert np.isfinite(c).all() and np.max(abs(lhs@c-rhs)) < 1.e-10

    def flatten(points):
        u = points/points[:, 2, None]
        assert (u@c > 0).all()
        flat = u/(u@c)[:, None]
        assert np.max(abs(flat@c-1)) < 1.e-10
        assert np.max(abs(project(flat, K)-project(points, K))) < 1.e-8
        return flat

    return flatten(a), flatten(source), c.tolist()


def track(folder, tool, keys, photo, data, old, expected):
    path = folder/'motion.npz'
    digest = sha(path)
    if old is not None:
        orient = read(folder/'orientation.json')
        assert (orient['old_sha256'], orient['new_sha256']) == (old['hash']['motion'], digest)
        assert read(folder/'complete.json')['prior_sha256'] == old['hash']['control']
    clip, uv, active, _, h = st.tracks(folder, keys, data, photo, tool, digest)
    if expected is not None:
        assert all(h[k] == expected[k] for k in h)
    if old is not None:
        assert np.array_equal(clip[:31], old['clip'][:31])
    with np.load(folder/'control.npz', allow_pickle=False) as ctrl:
        labels = ctrl['labels']
    motion = load(path)
    M, P = motion['material_poses_camera'], motion['poses_camera']
    for Q in (M, P):
        assert np.isfinite(Q).all() and np.max(abs(Q[:, 3]-[0., 0., 0., 1.])) < 1.e-10
        assert np.max(abs(Q[60:]-Q[60])) < 1.e-8
    assert uv.shape == (35, len(data[-2]), 2) and active.dtype == bool
    assert st.FRAMES.tolist() == list(range(30, 65))
    return dict(clip=clip, uv=uv, active=active, hash=h, labels=labels, motion=motion)


def overlap(data, flat, tr, t):
    """Check actual and flat support at continuous queries and at guarded raster samples."""
    K, W, V, F, obs, _, bg, _, source, _ = data
    m = tr['motion']
    M, P = m['material_poses_camera'][t], m['poses_camera'][t]
    tool = apply(P, m['tool_vertices'][t])
    true_pts, sheet_pts = apply(M, source), apply(M, flat[1])
    assert min(true_pts[:, 2].min(), sheet_pts[:, 2].min()) > 0
    q = np.stack([project(true_pts, K), project(sheet_pts, K)])
    assert np.array_equal(q[0], tr['uv'][t-30]) and np.isfinite(q).all()
    labels = tr['labels'][t]
    v, u = np.nonzero(labels == 1)
    in_frame = ((q >= 0) & (q < [640, 480])).all(2)
    n = int(in_frame.sum())
    xy = np.vstack([q[in_frame], np.c_[u+.5, v+.5]])
    z, face = hits(apply(M, V), F, K, xy)
    zp, _ = hits(apply(M, flat[0]), F[obs], K, xy)
    zt, _ = hits(tool, m['tool_faces'], K, xy)
    x, y = xy.astype(np.int64).T
    limit = np.minimum(zt, bg[y, x]+.001*W)
    common = (face >= 0) & obs[face] & (z <= limit) & np.isfinite(zp) & (zp <= limit)
    # A visible sheet has no other layers. Verify the projected points hit its own depth.
    m0 = int(in_frame[0].sum())
    assert np.allclose(zp[m0:n], sheet_pts[in_frame[1], 2], atol=1.e-8*W, rtol=0)
    exact = np.zeros(in_frame.shape, bool)
    exact[in_frame] = common[:n]
    exact[0] &= tr['active'][t-30]  # explicit self-occlusion check for the true point
    mask = np.zeros(labels.shape, np.uint8)
    mask[v, u] = common[n:]
    interior = cv2.erode(mask, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT,
                         borderValue=0).astype(bool)
    xy0 = np.floor(q-.5).astype(np.int64)
    safe = exact & ((xy0 >= 0) & (xy0 < [639, 479])).all(2)
    x, y = xy0[safe].T
    safe[safe] = interior[y, x] & interior[y+1, x] & interior[y, x+1] & interior[y+1, x+1]
    assert not (safe & ~exact).any()
    return q, exact, safe


def shared(data, flat, tracks, pairs, t):
    xyz = [overlap(data, flat, tr, t) for tr in tracks.values()]
    q, exact, safe = [np.stack(x) for x in zip(*xyz, strict=True)]
    n = len(data[-2])
    assert q.shape == (len(tracks), 2, n, 2) and safe.shape == exact.shape == q.shape[:-1]
    # The two hypothesis rows of each arm participate in the same support intersection.
    stats, sample = st.support(pairs, q.reshape(-1, 1, n, 2), exact.reshape(-1, 1, n),
                               safe.reshape(-1, 1, n))
    stats['projection_sha256'] = sha256(q.tobytes()).hexdigest()
    stats['guard_sha256'] = sha256(np.packbits(safe)).hexdigest()
    if sample is not None:
        stats['weight_sha256'] = sha256(sample[3].tobytes()).hexdigest()
    coverage = dict(pairs=stats['pairs'], pair_fraction=stats['pairs']/len(pairs),
                    endpoints=stats['points'], endpoint_fraction=stats['points']/n, mass=stats['mass'])
    return q, sample, stats, coverage


def score(rgb, uv, sample):
    """Both hypotheses query the same frame, with a common shift per sensitivity check."""
    ids, i, j, w = sample
    assert len(i) == len(j) == len(w) and uv.shape[0] == 2
    p = uv[:, ids]
    d2 = np.sum((p[0]-p[1])**2, axis=1)
    q = (p[:, None]+st.SHIFTS[None, :, None])*(rgb.shape[1]/640.)-.5
    assert q.shape == (2, 9, len(ids), 2) and (q >= 0).all()
    assert (q < [rgb.shape[1]-1, rgb.shape[0]-1]).all()
    grey = st.map_coordinates(st.grey(rgb), q[..., ::-1].transpose(3, 0, 1, 2), order=1)
    delta = grey[..., j]-grey[..., i]
    assert delta.shape == (2, 9, len(w)) and np.isfinite(delta).all()
    response = (np.sign(delta)*(abs(delta) >= 3)).astype(np.int8)*np.sign(w).astype(np.int8)
    mass = abs(w)
    values = response@mass
    gap = values[0]-values[1]
    diff = response[0, 0]-response[1, 0]
    win, tie, loss = [float(mask@mass) for mask in (diff > 0, diff == 0, diff < 0)]
    assert abs(win+tie+loss-1) < 1.e-10 and abs(diff@mass-gap[0]) < 1.e-10
    return dict(actual=float(values[0, 0]), plane=float(values[1, 0]), gap=float(gap[0]),
                win=win, tie=tie, loss=loss, rms_px=float(np.sqrt(d2.mean())),
                fraction_ge_1px=float((d2 >= 1).mean()), shifted_gap=gap.tolist())

def media(mode, key, tracks, frozen, photo, jobs):
    if mode == 'control':
        return [tr['clip'] for tr in tracks.values()], {}
    if mode == 'vace':
        assert list(tracks) == ['baseline', 'ray1']
        clips, receipts = vc.videos(mode, key, frozen, photo)
        for r in receipts.values():
            assert read((ROOT/r['file']).with_name('complete.json')) in jobs
        return clips, receipts
    assert mode == 'ltx'
    clips, receipts = [], {}
    tags = dict(baseline='ltx_extra' if key.endswith('_spoon') else 'ltx_transfer',
                ray1='ltx_ray', relief1='ltx_relief')
    for arm, tr in tracks.items():
        tag = tags[arm]
        h = dict(tr['hash'])
        layers = st.media(tag, key, tr['clip'], h, SimpleNamespace(videos=True, receipts=True))
        assert h['first'] == frozen['baseline']['first'] and h['prompt'] == frozen['baseline']['prompt']
        if arm != 'relief1':
            assert all(h[k] == v for k, v in frozen[arm].items())
        meta = (ROOT/h['file']).with_name('complete.json')
        rec = read(meta)
        assert (rec['width'], rec['height'], rec['frames'], rec['fps'], rec['reference_videos']) == (768, 576, 65, 24, 1)
        receipts[arm] = dict(h, receipt_sha256=sha(meta), protocol_sha256=sha(OUT/(tag+'_input')/'protocol.json'))
        clips.append(layers['ltx'])
    return clips, receipts


def signs(values):
    a = np.array(values)
    return [int((a > 1.e-10).sum()), int((abs(a) <= 1.e-10).sum()), int((a < -1.e-10).sum())]


def means(rows, arms, group=False):
    """Average frames within case, then average cases. Keep all coverage denominators."""
    present = [r['score'] for r in rows if r['score'] is not None]
    requested = sum(r['requested_frames'] for r in rows) if group else len(rows)
    measured = sum(r['measured_frames'] for r in rows) if group else len(present)
    out = dict(requested_frames=requested, measured_frames=measured,
               status='complete' if measured == requested else 'partial' if measured else 'unmeasurable',
               coverage={k: float(np.mean([r['coverage'][k] for r in rows])) for k in rows[0]['coverage']},
               score=None)
    if not present:
        return out
    out['score'] = {}
    out['ranges'] = {}
    out['gap_differences'] = {}
    if group:
        out['measured_cases'] = len(present)
        out['positive_tied_negative'] = {}
    for arm in arms:
        s = {k: np.mean([r[arm][k] for r in present], axis=0).tolist() for k in present[0][arm]}
        assert abs(s['actual']-s['plane']-s['gap']) < 1.e-10
        assert abs(s['gap']-s['shifted_gap'][0]) < 1.e-10
        out['score'][arm] = s
        out['ranges'][arm] = [[min(s['shifted_gap'][:n]), max(s['shifted_gap'][:n])] for n in (5, 9)]
        if group:
            out['positive_tied_negative'][arm] = signs([r[arm]['gap'] for r in present])
    for a, b in combinations(arms, 2):
        name = b+'_minus_'+a
        diff = [r[b]['gap']-r[a]['gap'] for r in present]
        out['gap_differences'][name] = float(np.mean(diff))
        if group:
            out['positive_tied_negative'][name] = signs(diff)
    return out


def case(job, mode, arms, stock, reference, jobs):
    key, src = job['key'], Path(job['src'])
    name, tool = key.split('_')
    keys, data = st.scene(src)
    assert stock['inputs'][name]['sha256'] == keys
    scene = load(src/'scene.npz')
    assert np.array_equal(data[0], np.diag([5/3, 5/3, 1.])@scene['K'])
    photo = scene['photo']
    flat = plane(load(src/'surface.npz'), data)
    pairs = st.source_pairs(photo, data)
    frozen = stock['cases'][key]['hashes']
    assert len(pairs) == stock['cases'][key]['terminal']['support']['source_pairs']
    tracks = {}
    for arm in arms:
        old = None if arm == 'baseline' else tracks['baseline']
        folder = Path(job['base']) if old is None else T/arm/key
        tracks[arm] = track(folder, tool, keys, photo, data, old,
                            None if arm == 'relief1' else frozen[arm])
    hashes = {a: tr['hash'] for a, tr in tracks.items()}
    if reference is not None:
        assert reference['hashes'] == hashes and reference['plane_c'] == flat[2]
        assert reference['source'] == keys
    clips, receipts = media(mode, key, tracks, frozen, photo, jobs)
    rows = []
    for idx, t in enumerate(FRAMES):
        q, sample, support, coverage = shared(data, flat, tracks, pairs, t)
        if reference is not None:
            r = reference['frames'][idx]
            assert r['frame'] == t and r['support'] == support and r['coverage'] == coverage, (key, t)
        scores = None
        if sample is not None:
            scores = {arm: score(clip[t], uv, sample)
                      for arm, clip, uv in zip(arms, clips, q, strict=True)}
        else:
            assert 'unmeasurable' in support
        rows.append(dict(frame=t, support=support, coverage=coverage, score=scores))
    assert [r['frame'] for r in rows] == FRAMES
    missing = [r['frame'] for r in rows if r['score'] is None]
    summary = means(rows, arms)
    end = means(rows[-1:], arms)
    print(key, 'missing', missing, 'mean pair coverage', round(summary['coverage']['pair_fraction'], 5),
          'mean and f60 G', [None if s['score'] is None else
                             [round(s['score'][a]['gap'], 6) for a in arms] for s in (summary, end)], flush=True)
    return dict(source=keys, plane_c=flat[2], hashes=hashes, receipts=receipts,
                missing_frames=missing, mean=summary, f60=end, frames=rows)


def main():
    if not __debug__:
        raise RuntimeError('Assertions are required')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assert cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['control', 'ltx', 'vace'])
    p.add_argument('--fork-triple', action='store_true', help='Six forks, baseline/ray1/relief1 joint support.')
    p.add_argument('--out', type=Path, help='An unused JSON path in the relief_decoded directory.')
    p.add_argument('--reference', type=Path, help='Matching control JSON for video mode.')
    args = p.parse_args()
    mode = args.mode
    design = 'fork_triple' if args.fork_triple else 'pairs'
    prefix = 'fork_triple_' if args.fork_triple else ''
    output = args.out if args.out is not None else DEST/(prefix+mode+'.json')
    assert output.resolve().parent == DEST.resolve() and output.suffix == '.json' and not output.exists(), output
    spec = protocol()[design]
    arms = spec['arms']
    jobs = [q for q in prior() if not args.fork_triple or q['key'].endswith('_fork')]
    names = [q['key'] for q in jobs]
    assert mode in spec['modes'] and names == spec['cases']
    code = sha(Path(__file__))
    stock = read(T/'surface_trace/controls.json')
    assert stock['script_sha256'] == sha(ROOT/'scripts/surface_trace.py')
    obj = dict(started_utc=utc(), script_sha256=code, protocol_sha256=FROZEN, design=design, mode=mode,
               arms=arms, frames=FRAMES, shifts_px=st.SHIFTS.tolist(), cases={},
               runtime=dict(python=sys.version, numpy=np.__version__, opencv=cv2.__version__,
                            cv_threads=cv2.getNumThreads(), opencl=cv2.ocl.useOpenCL()))
    reference, records = None, None
    if mode == 'control':
        assert args.reference is None
    else:
        path = args.reference if args.reference is not None else DEST/(prefix+'control.json')
        assert path.resolve().parent == DEST.resolve() and path.suffix == '.json'
        reference = read(path)
        assert reference['mode'] == 'control' and reference['design'] == design
        assert reference['script_sha256'] == code and reference['protocol_sha256'] == FROZEN
        assert reference['arms'] == arms and list(reference['cases']) == names
        obj['control_sha256'] = sha(path)
        required = [raw for key in names for raw in vc.paths(mode, key)]
        if args.fork_triple:
            required.extend(st.raw('ltx_relief', key) for key in names)
        missing = [str(f) for raw in required for f in (raw, raw.with_name('complete.json')) if not f.is_file()]
        assert not missing, missing
        if mode == 'vace':
            cfg = read(OUT/'vace_ray/settings.json')
            records = read(OUT/'vace_ray/finished.json')
            assert sha(OUT/'vace_ray_input/protocol.json') == cfg['protocol'] and len(records) == 22
            assert sha(ROOT/'scripts/run_ray_vace.py') == cfg['script']
            assert cfg['settings']['size'] == [640, 480] and cfg['settings']['seed'] == 11
            obj['vace'] = dict(settings=cfg, finished_sha256=sha(OUT/'vace_ray/finished.json'))
    print(mode, design, obj['started_utc'], 'arms', arms, 'frames', FRAMES[0], FRAMES[-1], flush=True)
    for job in jobs:
        key = job['key']
        ref = None if reference is None else reference['cases'][key]
        obj['cases'][key] = case(job, mode, arms, stock, ref, records)
    for scope in ('mean', 'f60'):
        total = means([c[scope] for c in obj['cases'].values()], arms, group=True)
        obj[scope] = total
        print(scope, total['status'], total['coverage'], total['positive_tied_negative']
              if total['score'] is not None else None, flush=True)
    obj['finished_utc'] = utc()
    assert sha(Path(__file__)) == code and protocol()[design] == spec
    if reference is not None:
        assert sha(path) == obj['control_sha256']
    payload = json.dumps(obj, indent=2, allow_nan=False)
    with output.open('x', encoding='utf8') as f:
        f.write(payload+'\n')
    print(output, sha(output), obj['finished_utc'], flush=True)


if __name__ == '__main__':
    main()
