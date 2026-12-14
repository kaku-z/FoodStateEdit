"""Two post-hoc localization probes on the actual LTX files; no re-ranking of the main readout."""
import argparse
from pathlib import Path
import json
import sys

sys.dont_write_bytecode = True
from track_residual import (ROOT, T, DEST, ARMS, np, cv2, NORM, as_gray, sha, load, read, boundary,
                            projected_step, texture, lk, corners, videos)


def triple(control, generated, labels, geometry):
    # Re-use the same verified material points over two consecutive steps.
    start = 47
    p = corners(control[start], labels[start])
    q, valid = lk(control[start], generated[start], p, False)
    original = p.copy()
    residual = []
    counts = [len(p), int(valid.sum())]
    for t in (start, start+1):
        end, seen = projected_step(p, geometry, t)
        x, y = np.rint(end).astype(int).T
        interior = cv2.erode((labels[t+1] == 1).astype('uint8'), np.ones((9, 9), np.uint8))
        predicted, vc = lk(control[t], control[t+1], p, True)
        tracked, vv = lk(generated[t], generated[t+1], q, True)
        check, cross = lk(control[t+1], generated[t+1], end, False)
        valid &= seen & vc & vv & cross & (interior[y, x] == 1)
        valid &= (NORM(predicted-end, axis=1) <= 1.) & (NORM(check-tracked, axis=1) <= 1.)
        counts.append(int(valid.sum()))
        residual.append((tracked-q)-(end-p))
        p, q = end, tracked
    info = dict(frames=[47, 48, 49], retained_counts=counts, change=None)
    if valid.sum() < 3 or NORM(np.ptp(original[valid], axis=0)) < 8.:
        return dict(info, reason='insufficient common points')
    steps = np.array(residual)[:, valid]
    mid = np.median(steps, axis=1)
    if ((NORM(steps-mid[:, None], axis=2) <= 1.5).mean(1) < .6).any():
        return dict(info, reason='inconsistent common tracks')
    return dict(info, residual=mid.tolist(), change=float(NORM(mid[1]-mid[0])))


def fork(control, generated, labels, geometry):
    K, W, food, ff, M, P, U, F = geometry
    assert abs(U[30:]-U[30]).max() < 1.e-8
    geom = K, W, U[30], F, P, M, np.broadcast_to(food, (65, *food.shape)), ff
    matches = []
    for t in range(50, 57):
        mask = np.stack([((l == 2) & (cv2.distanceTransform((l != 1).astype('uint8'), cv2.DIST_L2, 5) <= 65))
                         for l in labels[t:t+2]]).astype('uint8')
        row = texture(control[t:t+2], generated[t:t+2], mask, t, geom)
        matches.append(dict(frame=t, **row))
    # Shift both images and the labels together, changing the sublattice inside 4x4 sampling cells.
    checks = []
    for y in range(4):
        for x in range(4):
            d = []
            for t in (53, 54):
                label = np.roll(labels[t], (y, x), axis=(0, 1))
                a, b = [np.roll(cv2.GaussianBlur(img[t].astype('float32'), (0, 0), .65),
                                (y, x), axis=(0, 1)) for img in (control, generated)]
                fits = [boundary(label, a, b, kind) for kind in (1, 2)]
                both = all(row['offset'] is not None and row['rank'] == 2 for row in fits)
                d.append(np.subtract(fits[0]['offset'], fits[1]['offset']) if both else None)
            value = None if any(q is None for q in d) else float(NORM(d[1]-d[0]))
            checks.append(dict(phase=[x, y], relative_step=value))
    return dict(tool_corners=matches, grid_phase=checks)


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    assert args.out.resolve().parent == DEST.resolve() and args.out.suffix == '.json' and not args.out.exists()
    main_result = read(DEST/'ltx.json')
    assert main_result['files']['track_residual.py'] == sha(ROOT/'scripts/track_residual.py')
    inputs = read(T/'surface_trace/controls.json')
    result = dict(script_sha256=sha(Path(__file__)), source_sha256=sha(DEST/'ltx.json'), selection='post-hoc')
    for key, group, probe in [('broccoli_chopsticks', 'cross', triple), ('chicken_fork', 'new_geometry', fork)]:
        food = key.split('_')[0]
        src = T/group/'inputs'/food
        assert all(sha(src/k) == h for k, h in inputs['inputs'][food]['sha256'].items())
        x, s = load(src/'scene.npz'), load(src/'surface.npz')
        h = inputs['cases'][key]['hashes']
        movies, records = videos('ltx', key, h, x['photo'])
        result[key] = {}
        for arm, folder, clip in zip(ARMS, [T/'grid1'/key, T/'ray1'/key], movies, strict=True):
            assert sha(folder/'motion.npz') == h[arm]['motion'] and sha(folder/'control.npz') == h[arm]['control']
            assert main_result['cases'][key][arm]['video'] == records[arm]
            m, ctrl = load(folder/'motion.npz'), load(folder/'control.npz')
            k = np.diag([5/3, 5/3, 1.])@x['K']
            geom = (k, float(x['W']), s['vertices_source'], s['faces'], m['material_poses_camera'],
                    m['poses_camera'], m['tool_vertices'], m['tool_faces'])
            rgb = np.bitwise_xor.accumulate(ctrl['xor'], axis=0)
            assert np.array_equal(rgb[0], x['photo'])
            info = probe([as_gray(im) for im in rgb], [as_gray(im) for im in clip], ctrl['labels'], geom)
            if key == 'chicken_fork':
                direct = main_result['cases'][key][arm]['frames'][53-30]['signals']['relative_step_2d']
                assert abs(info['grid_phase'][0]['relative_step']-direct) < 1.e-8
            result[key][arm] = info
            print(key, arm, info, flush=True)
    with args.out.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
