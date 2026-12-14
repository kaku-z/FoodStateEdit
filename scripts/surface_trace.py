"""Paired fixed-material Census contrasts on development pickups, with no image registration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from visible_flux import (T, ROOT, SCENES, cv2, np, scene, frame, apply, project, map_coordinates,
                          sha, load)

OUT = ROOT/'outputs/pickup_contact_20261213'
OFFSETS = [(4, 0), (0, 4), (3, 3), (3, -3), (8, 0), (0, 8), (6, 6), (6, -6)]
SHIFTS = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)])
FRAMES = np.arange(30, 65)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def grey(rgb):
    assert rgb.dtype == np.uint8 and rgb.shape in ((480, 640, 3), (576, 768, 3))
    return cv2.cvtColor(rgb.astype('float32'), cv2.COLOR_RGB2GRAY)


def decode(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1,
                           cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_N_THREADS) == 1, path
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 65 and cap.get(cv2.CAP_PROP_FPS) == 24.
    movie = np.empty((65, 576, 768, 3), np.uint8)
    for i in range(65):
        ok, image = cap.read()
        assert ok and image.shape == (576, 768, 3) and image.dtype == np.uint8, (path, i)
        assert abs(cap.get(cv2.CAP_PROP_POS_MSEC)-i*1000/24) < 1., (path, i)
        movie[i] = image[..., ::-1]
    assert not cap.read()[0]
    cap.release()
    return movie


def source_pairs(photo, data):
    core, src = data[-3:-1]
    y, x = np.nonzero(core)
    assert np.max(np.abs(project(src, data[0])-np.c_[x+.5, y+.5])) < 1.e-8
    lut = np.full(core.shape, -1, np.int64)
    lut[y, x] = np.arange(len(src))
    Y = grey(photo)
    rows = []
    for d, (dx, dy) in enumerate(OFFSETS):
        assert min((x+dx).min(), (y+dy).min(), 639-(x+dx).max(), 479-(y+dy).max()) >= 0
        j = lut[y+dy, x+dx]
        contrast = Y[y+dy, x+dx]-Y[y, x]
        i = np.flatnonzero((j >= 0) & (np.abs(contrast) >= 12))
        rows.append(np.c_[i, j[i], np.full(len(i), d), np.sign(contrast[i]).astype(int)])
    pairs = np.vstack(rows)
    assert pairs.shape[1] == 4 and pairs.dtype == np.int64
    return pairs


def tracks(folder, keys, data, photo, kind, expected_sha):
    rec = read(folder/'complete.json')
    assert rec['tool'] == kind and rec['request'] == keys
    assert sha(folder/'motion.npz') == expected_sha and sha(folder/'control.npz') == rec['control_sha256']
    control = load(folder/'control.npz')
    clip, label = control['xor'], control['labels']
    assert clip.shape == (65, 480, 640, 3) and label.shape == clip.shape[:3]
    assert clip.dtype == label.dtype == np.uint8 and np.array_equal(clip[0], photo)
    np.bitwise_xor.accumulate(clip, axis=0, out=clip)
    m = load(folder/'motion.npz')
    M, P, U, F = (m[k] for k in ('material_poses_camera', 'poses_camera', 'tool_vertices', 'tool_faces'))
    assert M.shape == P.shape == (65, 4, 4) and M.dtype == P.dtype == U.dtype == np.float64
    assert m['load_attached'].dtype == bool and np.array_equal(m['load_attached'], np.arange(65) >= 30)
    assert U.shape == (65, U.shape[1], 3) and np.isfinite(U).all() and F.dtype == np.int64
    assert F.shape[1:] == (3,) and F.min() >= 0 and F.max() < U.shape[1]
    link = np.linalg.solve(P[30:], M[30:])
    assert np.max(abs(link-link[0])) < 1.e-8 and np.max(abs(np.linalg.det(M[:, :3, :3])-1)) < 1.e-8
    uv, active, guarded = [], [], []
    for t in FRAMES:
        _, ok = frame(data, M[t], P[t], U[t], F, label[t])
        q = project(apply(M[t], data[-2]), data[0])
        x, y = np.floor(q-.5).astype(int).T
        assert min(x.min(), y.min(), 638-x.max(), 478-y.max()) >= 3
        # All four bilinear neighbours plus a three-pixel buffer must be labelled food.
        inside = cv2.erode((label[t] == 1).astype('uint8'), np.ones((7, 7), np.uint8)) > 0
        safe = inside[y, x] & inside[y+1, x] & inside[y, x+1] & inside[y+1, x+1]
        uv.append(q)
        active.append(ok)
        guarded.append(ok & safe)
    meta = dict(motion=expected_sha, control=rec['control_sha256'])
    return clip, np.stack(uv), np.stack(active), np.stack(guarded), meta


def support(pairs, uv, active, guarded):
    # Same endpoint IDs in both conditions, and at every requested instant.
    both = active.all((0, 1))
    safe = guarded.all((0, 1))
    i, j, d, s = pairs.T
    keep = safe[i] & safe[j]
    max_dist2 = 6.25*np.sum(np.square(OFFSETS), axis=1)[d]
    for q in uv.reshape(-1, uv.shape[2], 2):
        dist2 = np.sum((q[i]-q[j])**2, axis=1)
        keep &= (dist2 >= 4) & (dist2 <= max_dist2)
    candidates = pairs[keep]
    i, j, d, s = candidates.T
    # Centre the source signs within each displacement. A global brightness
    # change, or a uniform ramp with one sign per displacement, earns zero.
    n = np.bincount(d, minlength=len(OFFSETS))
    totals = np.bincount(d, s, minlength=len(OFFSETS))
    w = s-totals[d]/n[d]
    measured = w != 0
    i, j, d, s = candidates[measured].T
    w = w[measured]
    mass = float(abs(w).sum())
    ids, index = np.unique(np.r_[i, j], return_inverse=True)
    stats = dict(source_points=len(safe), visible_points_per_arm=active.all(1).sum(1).tolist(),
                 common_visible_points=int(both.sum()), guarded_points=int(safe.sum()),
                 source_pairs=len(pairs), resolved_pairs=len(candidates), pairs=len(w), points=len(ids),
                 mass=mass, plus_per_offset=((n+totals)/2).astype(int).tolist(),
                 minus_per_offset=((n-totals)/2).astype(int).tolist(),
                 pairs_sha256=sha256(candidates[measured].tobytes()).hexdigest())
    if len(ids) < 32 or mass < 32 or len(np.unique(d)) < 2:
        stats['unmeasurable'] = 'need >=32 points, >=32 balanced weight and >=2 bidirectional offsets'
        return stats, None
    w /= mass
    assert abs(w@s-1.) < 1.e-10 and np.max(np.abs(np.bincount(d, w))) < 1.e-10
    a, b = np.split(index, 2)
    assert np.array_equal(ids[a], i) and np.array_equal(ids[b], j)
    return stats, (ids, a, b, w)


def score(rgb, xy, sample):
    ids, a, b, w = sample
    q = (xy[ids][None]+SHIFTS[:, None])*(rgb.shape[1]/640.)-.5
    assert (q >= 0).all() and (q < [rgb.shape[1]-1, rgb.shape[0]-1]).all()
    y = map_coordinates(grey(rgb), q[..., ::-1].transpose(2, 0, 1), order=1)
    diff = y[:, b]-y[:, a]
    signed = np.sign(diff)*(np.abs(diff) >= 3)
    flat = (signed == 0)@abs(w)
    flipped = (signed*w < 0)@abs(w)
    scores = 1.-flat-2*flipped
    assert np.isfinite(scores).all() and np.max(abs(scores-signed@w)) < 1.e-10
    return np.r_[scores, flat[0], flipped[0]]


def raw(tag, key):
    return OUT/tag/'planned'/key/'11'/'raw.mp4'


def media(tag, key, clip, hashes, args):
    source = OUT/(tag+'_input')
    row, = [q for q in read(source/'protocol.json')['cases'] if q['key'] == key]
    assert row['archive' if tag == 'ltx_transfer' else 'condition_sha'] == hashes['control']
    assert sha(source/key/'first.png') == row['first_sha256']
    layout = source/key/'planned.mp4'
    assert sha(layout) == row['control']['sha256']
    reference = decode(layout)
    assert sha256(reference).hexdigest() == row['control']['rgb_sha256']
    for src, target in zip(clip, reference, strict=True):
        assert np.array_equal(cv2.resize(src, (768, 576), interpolation=cv2.INTER_LANCZOS4), target)
    hashes.update(layout=sha(layout), first=row['first_sha256'], prompt=sha256(row['prompt'].encode()).hexdigest())
    layers = dict(control=clip, layout=reference)
    if args.videos:
        path = raw(tag, key)
        hashes.update(raw=sha(path), file=path.relative_to(ROOT).as_posix())
        if args.receipts:
            rec = read(path.with_name('complete.json'))
            assert rec['arm'] == 'planned' and rec['case'] == key and rec['seed'] == 11
            assert rec['raw_sha256'] == hashes['raw'] and rec['first_sha256'] == hashes['first']
            assert rec['prompt'] == row['prompt'] and rec['layout_sha256'] == [hashes['layout']]
        layers['ltx'] = decode(path)
    return layers


def summarize(values, anchor):
    # Primary scores are unshifted. All offsets are diagnostics, never selected for scoring.
    result = {}
    for name, row, first in zip(('baseline', 'ray1'), values, anchor, strict=True):
        assert abs(row[0]+row[-2]+2*row[-1]-1.) < 1.e-10
        result[name] = dict(score=float(row[0]), loss_vs_photo=float(1-row[0]), faded=float(row[-2]),
                            reversed=float(row[-1]), first=float(first), shift_scores=row[1:9].tolist(),
                            shift1_mean=float(row[1:5].mean()), shift2_mean=float(row[5:9].mean()))
    result['delta'] = float(values[1, 0]-values[0, 0])
    for k in (1, 2):
        old, new = values[:, :4*k+1]
        result[f'delta_range{k}'] = [float(new.min()-old.max()), float(new.max()-old.min())]
    return result


def compare(arms, selected, uv, source_uv, sample):
    result = {}
    for layer in arms[0]:
        rows = np.array([[score(arm[layer][t], q[t-30], sample) for t in selected]
                         for arm, q in zip(arms, uv, strict=True)])
        assert rows.shape == (2, len(selected), 11)
        anchor = [score(arm[layer][0], source_uv, sample)[0] for arm in arms]
        if layer == 'control':
            assert np.allclose(anchor, 1., atol=1.e-10, rtol=0.)
        if layer != 'ltx' and selected[0] == 30:
            assert np.array_equal(rows[0, 0], rows[1, 0])
        values = summarize(rows.mean(1), anchor)
        values['frames'] = [dict(frame=int(i), baseline=float(a), ray1=float(b), delta=float(b-a))
                            for i, (a, b) in zip(selected, rows[:, :, 0].T, strict=True)]
        result[layer] = values
    return result


def case(key, keys, data, photo, pairs, baseline, args):
    kind = key.split('_')[1]
    old = T/('cross/equilibrium4' if kind == 'spoon' else 'grid1')/key
    new = T/'ray1'/key
    trace = read(new/'orientation.json')
    assert trace['old_sha256'] == baseline['motion_sha256']
    a = tracks(old, keys, data, photo, kind, trace['old_sha256'])
    b = tracks(new, keys, data, photo, kind, trace['new_sha256'])
    assert read(new/'complete.json')['prior_sha256'] == a[-1]['control']
    assert np.array_equal(a[0][:31], b[0][:31]) and np.array_equal(a[1][0], b[1][0])
    uv, active, guarded = [np.stack([a[i], b[i]]) for i in (1, 2, 3)]
    assert uv.shape == (2, 35, len(data[-2]), 2) and active.shape == guarded.shape == uv.shape[:3]
    assert active.dtype == guarded.dtype == bool
    arms = [media('ltx_extra' if kind == 'spoon' else 'ltx_transfer', key, a[0], a[-1], args),
            media('ltx_ray', key, b[0], b[-1], args)]
    assert a[-1]['first'] == b[-1]['first'] and a[-1]['prompt'] == b[-1]['prompt']
    result = dict(hashes=dict(baseline=a[-1], ray1=b[-1]))
    for scope, selected in [('terminal', FRAMES[-1:]), ('persistent', FRAMES)]:
        idx = selected-30
        stats, sample = support(pairs, uv[:, idx], active[:, idx], guarded[:, idx])
        scores = None
        if sample is not None:
            scores = compare(arms, selected, uv, project(data[-2], data[0]), sample)
            dist = np.linalg.norm((uv[0, idx]-uv[1, idx])[:, sample[0]], axis=2)
            stats['between_plans_px_p50_p95'] = np.percentile(dist, [50, 95]).tolist()
        result[scope] = dict(support=stats, scores=scores)
        print(key, scope, stats['points'], stats['pairs'],
              stats['unmeasurable'] if scores is None else {k: round(r['delta'], 4) for k, r in scores.items()}, flush=True)
    return result


def summary(cases, scope):
    missing = [k for k, c in cases.items() if c[scope]['scores'] is None]
    result = dict(requested=len(cases), measured=len(cases)-len(missing), unmeasurable=missing, scores=None)
    if not missing:
        rows = [c[scope]['scores'] for c in cases.values()]
        scores = {}
        for layer in rows[0]:
            a = np.array([[[r[layer][k]['score'], *r[layer][k]['shift_scores'], r[layer][k]['faded'], r[layer][k]['reversed']]
                           for k in ('baseline', 'ray1')] for r in rows])
            anchor = np.array([[r[layer][k]['first'] for k in ('baseline', 'ray1')] for r in rows])
            assert a.shape == (len(cases), 2, 11)
            scores[layer] = summarize(a.mean(0), anchor.mean(0))
            delta = a[:, 1, 0]-a[:, 0, 0]
            scores[layer]['positive_tied_negative'] = [int((delta > 1.e-10).sum()),
                 int((np.abs(delta) <= 1.e-10).sum()), int((delta < -1.e-10).sum())]
        result['scores'] = scores
    return result


def main():
    assert __debug__
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--videos', action='store_true', help='Require all 22 raw LTX planned clips and measure them too.')
    p.add_argument('--receipts', action='store_true', help='Additionally verify each LTX complete.json against the paired layout.')
    args = p.parse_args()
    assert not args.receipts or args.videos
    assert args.out.resolve().parent == (T/'surface_trace').resolve() and args.out.suffix == '.json' and not args.out.exists()
    previous = read(T/'flux/baseline.json')
    assert previous['labels_verified'] and sha(ROOT/'scripts/visible_flux.py') == previous['script_sha256']
    assert len(previous['cases']) == 11
    if args.videos:
        paths = [raw(tag, key) for key in previous['cases']
                 for tag in ('ltx_extra' if key.endswith('_spoon') else 'ltx_transfer', 'ltx_ray')]
        if args.receipts:
            paths += [p.with_name('complete.json') for p in paths]
        missing = [p.relative_to(ROOT).as_posix() for p in paths if not p.is_file()]
        assert not missing, missing
    cases = {}
    for group, names in SCENES.items():
        for name in names:
            src = T/group/'inputs'/name
            keys, data = scene(src)
            assert keys == previous['inputs'][name]['sha256']
            photo = load(src/'scene.npz')['photo']
            pairs = source_pairs(photo, data)
            for key, old in previous['cases'].items():
                if key.startswith(name+'_'):
                    cases[key] = case(key, keys, data, photo, pairs, old, args)
    assert cases.keys() == previous['cases'].keys()
    means = {scope: summary(cases, scope) for scope in ('terminal', 'persistent')}
    obj = dict(script_sha256=sha(Path(__file__)), geometry_sha256=previous['script_sha256'],
               videos=args.videos, receipts=args.receipts, frame_range=[30, 64], offsets_px=OFFSETS,
               shifts_px=SHIFTS[1:].tolist(), inputs=previous['inputs'], means=means, cases=cases)
    payload = json.dumps(obj, indent=2, allow_nan=False)
    args.out.parent.mkdir(exist_ok=True)
    with args.out.open('x', encoding='utf8') as f:
        f.write(payload+'\n')
    print(args.out)


if __name__ == '__main__':
    main()
