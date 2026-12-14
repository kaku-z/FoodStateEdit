"""Read local motion from fixed development pairs. No Census response enters any fit."""
import argparse
import datetime
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from visible_contrast import videos, ARMS
from visible_flux import (T, ROOT, np, cv2, hits, sha, load, project, apply, SCENES)
from surface_trace import read, FRAMES

DEST = T/'track_residual'
NORM = np.linalg.norm


def as_gray(im):
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    assert gray.dtype == np.uint8 and gray.shape in ((480, 640), (576, 768))
    if gray.shape == (576, 768):
        gray = cv2.resize(gray, (640, 480), interpolation=cv2.INTER_AREA)
    return gray


def probe(gray, xy):
    assert xy.shape[-1] == 2 and np.isfinite(xy).all()
    return cv2.remap(gray, xy.astype('float32'), None, cv2.INTER_LINEAR)


def profiles(labels, a, b, kind):
    """Match the isolated, signed gradient peak along the planned outer contour normal."""
    mask = (labels == kind).astype('uint8')
    other = cv2.dilate((labels == 3-kind).astype('uint8'), np.ones((9, 9), np.uint8))
    use = (mask > cv2.erode(mask, np.ones((3, 3), np.uint8))) & (other == 0)
    if kind == 2:
        use &= cv2.distanceTransform((labels != 1).astype('uint8'), cv2.DIST_L2, 5) <= 65.
    y, x = np.nonzero(use)
    boxes = (y//4)*160 + x//4
    _, sel = np.unique(boxes, return_index=True)
    p = np.c_[x[sel], y[sel]].astype(float)
    blur = cv2.GaussianBlur(mask.astype('float32'), (0, 0), 1.2)
    dy, dx = np.gradient(blur)
    n = np.c_[dx[y[sel], x[sel]], dy[y[sel], x[sel]]]
    strength = NORM(n, axis=1)
    keep = (strength > .15) & (p > 7).all(1) & (p < [632, 472]).all(1)
    p, n = p[keep], n[keep]/strength[keep, None]
    if len(p) < 8:
        return p, n, np.empty(0), len(p)
    offsets = np.arange(-6., 6.1, .5)
    points = p[:, None] + n[:, None]*offsets[None, :, None]
    assert (points >= 0).all() and (points < [639, 479]).all()
    index = np.arange(len(p))
    def gradient(gray):
        f = probe(gray, points)
        return f[:, 2:]-f[:, :-2]
    g, h = gradient(a), gradient(b)
    # Control defines the edge polarity. Reject a second competing peak or a search-boundary hit.
    mid = offsets[1:-1]
    source = np.abs(g).argmax(1)
    sign = np.sign(g[index, source])
    def peak(v):
        signed = v*sign[:, None]
        j = signed.argmax(1)
        v0 = signed[index, j]
        runner = np.max(np.where(abs(mid-mid[j, None]) >= 2., signed, -np.inf), axis=1)
        valid = (abs(mid[j]) <= 4.5) & (v0 >= 6.) & (runner < .82*v0)
        loc = mid[j].copy()
        ii = index[valid]
        jj = j[valid]
        l, r = signed[ii, jj-1], signed[ii, jj+1]
        divisor = 2*v0[ii]-l-r
        assert (divisor > 0).all()
        loc[ii] += .25*(r-l)/divisor
        return loc, v0, valid
    u, c, ok = peak(g)
    v, d, verified = peak(h)
    use = ok & verified & (abs(u) <= 1.6) & (abs(v-u) <= 4.) & (d >= .25*c) & (d <= 4*c)
    return p[use], n[use], (v-u)[use], len(p)


def boundary(labels, control, generated, kind):
    p, n, delta, candidates = profiles(labels, control, generated, kind)
    stats = dict(candidates=candidates, peaks=len(delta), offset=None, direction=None)
    if len(delta) < 8 or len(delta) < .12*candidates:
        return dict(stats, reason='few isolated edges')
    assert len(p) == len(n) == len(delta)
    val, vec = np.linalg.eigh(n.T@n/len(n))
    # A thin shaft supplies its transverse component only. Do not fill the missing component.
    axis = vec[:, -1]
    full = val[0] >= .085
    stats.update(rank=2 if full else 1, normal_min_eigenvalue=float(val[0]))
    X = n if full else (n@axis)[:, None]
    def fit(x, y):
        weights = np.ones(len(y))
        for _ in range(5):
            z = np.linalg.solve(x.T@(x*weights[:, None]), x.T@(y*weights))
            weights = .6/np.sqrt(.6**2+(x@z-y)**2)
        return z
    z = fit(X, delta)
    error = np.abs(X@z-delta)
    inliers = error <= 1.
    stats.update(median_abs_error=float(np.median(error)), inliers=int(inliers.sum()))
    if inliers.sum() < max(7, .65*len(n)) or NORM(z) > 4.:
        return dict(stats, reason='incoherent contour')
    if NORM(np.ptp(p[inliers], axis=0)) < 12.:
        return dict(stats, reason='short contour')
    if np.linalg.eigvalsh(X[inliers].T@X[inliers]/inliers.sum())[0] < .045:
        return dict(stats, reason='ambiguous inlier normals')
    split = []
    for parity in (0, 1):
        x, y = X[parity::2], delta[parity::2]
        if np.linalg.eigvalsh(x.T@x/len(x))[0] < .03:
            return dict(stats, reason='ambiguous split normals')
        split.append(fit(x, y))
    stats['split_disagreement'] = float(NORM(split[1]-split[0]))
    if stats['split_disagreement'] > 1.25:
        return dict(stats, reason='inconsistent split')
    stats['offset'] = z.tolist()
    if not full:
        stats['direction'] = axis.tolist()
    return stats


def lk(a, b, points, temporal):
    """Zero-initialized forward/backward Lucas-Kanade. Never seed a track with a plan step."""
    assert len(points) > 0 and points.shape[1] == 2
    p = points.astype('float32').reshape(-1, 1, 2)
    opt = dict(winSize=(13, 13) if temporal else (9, 9), maxLevel=3 if temporal else 1,
               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .02))
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opt)
    back, good, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opt)
    p, q, back = [x[:, 0] for x in (p, q, back)]
    valid = (ok[:, 0] == 1) & (good[:, 0] == 1) & (NORM(back-p, axis=1) <= .65)
    valid &= (q >= 5).all(1) & (q < [635, 475]).all(1)
    if not temporal:
        valid &= NORM(q-p, axis=1) <= 5.
    # Contrast and patch agreement are vetoes at the measured location, not search scores.
    patch = np.indices((7, 7))[::-1].reshape(2, -1).T-3
    x, y = [probe(im.astype('float32'), pts[:, None]+patch) for im, pts in ((a, p), (b, q))]
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    nx, ny = NORM(x, axis=1), NORM(y, axis=1)
    valid &= (nx >= 28.) & (ny >= 28.) & ((x*y).sum(1) >= .70*nx*ny)
    return q.astype(float), valid


def corners(gray, labels):
    mask = cv2.erode((labels == 1).astype('uint8'), np.ones((9, 9), np.uint8))
    strength = cv2.cornerMinEigenVal(gray, 5)
    use = (mask == 1) & (strength >= .00005) & (strength == cv2.dilate(strength, np.ones((7, 7), np.uint8)))
    y, x = np.nonzero(use)
    order = np.argsort(-strength[y, x], kind='stable')[:80]
    return np.c_[x[order], y[order]].astype(float)


def projected_step(p, geometry, t):
    K, W, V, F, M, P, U, tool = geometry
    xy = p+.5
    z = hits(apply(M[t], V), F, K, xy)[0]
    assert np.isfinite(z).all()
    clear = z <= hits(apply(P[t], U[t]), tool, K, xy)[0]
    pts = np.c_[xy, np.ones(len(p))] @ np.linalg.inv(K).T*z[:, None]
    original = (pts-M[t, :3, 3])@np.linalg.inv(M[t, :3, :3]).T
    next_pts = apply(M[t+1], original)
    screen = project(next_pts, K)
    assert (screen >= 0).all() and (screen < [640, 480]).all()
    front = hits(apply(M[t+1], V), F, K, screen)[0]
    utensil = hits(apply(P[t+1], U[t+1]), tool, K, screen)[0]
    visible = clear & (abs(front-next_pts[:, 2]) <= 1.e-8*W) & (front <= utensil)
    return screen-.5, visible


def moving_gain(ideal, actual):
    speed = NORM(ideal, axis=1)
    moving = speed >= 2.
    if moving.sum() < 3:
        return None
    return float(np.median((ideal[moving]*actual[moving]).sum(1)/speed[moving]**2))


def texture(a, b, labels, t, geometry):
    p = corners(a[0], labels[0])
    stats = dict(candidates=len(p), matched=0, offset=None, step=None, before_cycle=None)
    if len(p) < 3:
        return dict(stats, reason='few textured food corners')
    q, ok = lk(a[0], b[0], p, False)
    p, q = p[ok], q[ok]
    stats['matched'] = len(p)
    if len(p) < 3:
        return dict(stats, reason='few reversible cross matches')
    d = np.median(q-p, axis=0)
    err = NORM(q-p-d, axis=1)
    stats['median_offset_scatter'] = float(np.median(err))
    if (err <= 1.5).mean() >= .6 and NORM(np.ptp(p[err <= 1.5], axis=0)) >= 8:
        stats['offset'] = d.tolist()
    if t == 64:
        return dict(stats, reason='last frame')
    end, seen = projected_step(p, geometry, t)
    x, y = np.rint(end).astype(int).T
    inside = cv2.erode((labels[1] == 1).astype('uint8'), np.ones((9, 9), np.uint8))
    seen &= inside[y, x] == 1
    cp, vc = lk(a[0], a[1], p, True)
    vq, vv = lk(b[0], b[1], q, True)
    check, cross = lk(a[1], b[1], end, False)
    geometry_error = NORM(cp-end, axis=1)
    loop_error = NORM(vq-check, axis=1)
    # Independent diagnostic before enforcing endpoint agreement with the next control.
    raw = seen & vc & vv & (geometry_error <= 1.)
    if raw.sum() >= 3 and NORM(np.ptp(p[raw], axis=0)) >= 8.:
        plan, measured = (end-p)[raw], (vq-q)[raw]
        stats['before_cycle'] = dict(error=float(NORM(np.median(measured-plan, axis=0))),
                                     gain=moving_gain(plan, measured))
    valid = raw & cross & (loop_error <= 1.)
    stats.update(next_visible=int(seen.sum()), before_cycle_tracks=int(raw.sum()), verified=int(valid.sum()))
    if valid.sum() < 3 or NORM(np.ptp(p[valid], axis=0)) < 8.:
        return dict(stats, reason='few verified temporal tracks')
    # Actual temporal step is measured only on raw video, the projected endpoint validates it.
    ideal = (end-p)[valid]
    actual = (vq-q)[valid]
    residual = actual-ideal
    center = np.median(residual, axis=0)
    scatter = NORM(residual-center, axis=1)
    if (scatter <= 1.5).mean() < .6:
        return dict(stats, reason='inconsistent temporal tracks')
    speed = NORM(ideal, axis=1)
    stats['step'] = dict(tracks=int(valid.sum()), moving=int((speed >= 2.).sum()),
                         plan_speed=float(np.median(speed)), video_speed=float(np.median(NORM(actual, axis=1))),
                         error=float(NORM(center)), residual=center.tolist(), gain=moving_gain(ideal, actual),
                         control_error=float(np.median(geometry_error[valid])),
                         cycle_error=float(np.median(loop_error[valid])), scatter=float(np.median(scatter)))
    return stats


def relative(food, tool):
    if food is None or tool['offset'] is None:
        return None
    shift = np.array(food)
    if tool['rank'] == 1:
        shift = np.array([shift@tool['direction']])
    return dict(value=(shift-tool['offset']).tolist(), direction=tool['direction'])


def delta(a, b):
    if a is None or b is None or len(a['value']) != len(b['value']):
        return None
    sign = 1.
    if len(a['value']) == 1:
        dot = np.dot(a['direction'], b['direction'])
        if abs(dot) < .98:
            return None
        sign = np.sign(dot)
    return sign*np.array(b['value'])-a['value']


def tool_delta(a, b):
    def measured(edge):
        if edge['offset'] is None:
            return None
        return dict(value=edge['offset'], direction=edge['direction'])
    return delta(measured(a), measured(b))


def signals(rows, i):
    row = rows[i]
    food, tool, tex = row['food'], row['tool'], row['texture']
    rel = row['relative']
    z = {}
    if food['offset'] is not None and food['rank'] == 2:
        z['food_edge'] = float(NORM(food['offset']))
        if tex['offset'] is not None:
            z['edge_texture_gap'] = float(NORM(np.subtract(food['offset'], tex['offset'])))
    if tool['offset'] is not None:
        z['tool_edge_'+str(tool['rank'])+'d'] = float(NORM(tool['offset']))
    if rel is not None:
        z['relative_'+str(tool['rank'])+'d'] = float(NORM(rel['value']))
    if tex['before_cycle'] is not None:
        z['before_cycle_error'] = tex['before_cycle']['error']
        if tex['before_cycle']['gain'] is not None:
            z['before_cycle_gain'] = tex['before_cycle']['gain']
    if tex['step'] is not None:
        step = tex['step']
        for key in ('error', 'control_error', 'cycle_error', 'gain', 'plan_speed', 'video_speed'):
            if step[key] is not None:
                z['flow_'+key] = step[key]
    if i < len(rows)-1:
        nex = rows[i+1]
        dr = delta(rel, nex['relative'])
        if dr is not None:
            z['relative_step_'+str(len(dr))+'d'] = float(NORM(dr))
        if tex['step'] is not None:
            r = np.array(tex['step']['residual'])
            dt = tool_delta(tool, nex['tool'])
            if dt is not None:
                visible = r if len(dt) == 2 else np.array([r@tool['direction']])
                z['flow_relative_step_'+str(len(dt))+'d'] = float(NORM(visible-dt))
            if nex['texture']['step'] is not None:
                z['flow_step_change'] = float(NORM(nex['texture']['step']['residual']-r))
        points = [q['food']['offset'] for q in rows[i:i+3]]
        if all(x is not None and len(x) == 2 for x in points[:2]):
            diff = np.subtract(points[1], points[0])
            z['food_edge_step'] = float(NORM(diff))
            if tex['step'] is not None:
                z['step_estimator_gap'] = float(NORM(diff-tex['step']['residual']))
            if len(points) == 3 and points[2] is not None and len(points[2]) == 2:
                z['food_edge_second_difference'] = float(NORM(np.subtract(points[2], points[1])-diff))
    return z


def analyze(folder, hashes, motion, video, photo, geometry):
    assert sha(folder/'control.npz') == hashes['control'] and sha(folder/'motion.npz') == hashes['motion']
    m = load(folder/'motion.npz')
    M, P, U, F = (m[k] for k in ('material_poses_camera', 'poses_camera', 'tool_vertices', 'tool_faces'))
    assert M.shape == P.shape == (65, 4, 4) and M.dtype == P.dtype == U.dtype == np.float64
    assert U.shape == (65, U.shape[1], 3) and F.dtype == np.int64 and F.shape[1:] == (3,)
    assert F.min() >= 0 and F.max() < U.shape[1] and np.isfinite(U).all()
    link = np.linalg.solve(P[30:], M[30:])
    assert np.max(abs(link-link[0])) < 1.e-8 and np.array_equal(m['load_attached'], np.arange(65) >= 30)
    raw = load(folder/'control.npz')
    clip, labels = raw['xor'], raw['labels']
    assert clip.shape == (65, 480, 640, 3) and labels.shape == clip.shape[:3]
    assert clip.dtype == labels.dtype == video.dtype == np.uint8 and np.array_equal(clip[0], photo)
    assert np.all((labels[30:] == 1).any((1, 2))) and np.all((labels[30:] == 2).any((1, 2)))
    np.bitwise_xor.accumulate(clip, axis=0, out=clip)
    control = [as_gray(clip[t]) for t in FRAMES]
    generated = [as_gray(video[t]) for t in FRAMES]
    rows = []
    for i, t in enumerate(FRAMES):
        a, b = [cv2.GaussianBlur(x[i].astype('float32'), (0, 0), .65) for x in (control, generated)]
        food, tool = [boundary(labels[t], a, b, k) for k in (1, 2)]
        tex = texture(control[i:i+2], generated[i:i+2], labels[t:t+2], t, (*geometry, M, P, U, F))
        rel = relative(food['offset'], tool) if food['offset'] is not None and food['rank'] == 2 else None
        rows.append(dict(frame=int(t), food=food, tool=tool, texture=tex, relative=rel))
    assert len(rows) == 35
    for i, row in enumerate(rows):
        row['signals'] = signals(rows, i)
    return dict(video=motion, frames=rows)


FRAME_FIELDS = ('food_edge', 'edge_texture_gap', 'tool_edge_1d', 'tool_edge_2d', 'relative_1d', 'relative_2d')
TRIPLES = ('food_edge_second_difference', 'flow_step_change')
FIELDS = FRAME_FIELDS + TRIPLES + ('relative_step_1d', 'relative_step_2d', 'food_edge_step',
          'flow_error', 'flow_control_error', 'flow_cycle_error', 'flow_gain', 'flow_plan_speed',
          'flow_video_speed', 'step_estimator_gap', 'flow_relative_step_1d', 'flow_relative_step_2d',
          'before_cycle_gain', 'before_cycle_error')


def distribution(values):
    if len(values) == 0:
        return dict(n=0, median=None, p90=None, maximum=None)
    assert np.isfinite(values).all()
    return dict(n=len(values), median=float(np.median(values)), p90=float(np.percentile(values, 90)),
                maximum=float(np.max(values)))


def summarize(cases):
    table = {}
    for field in FIELDS:
        both = []
        separated = {a: [] for a in ARMS}
        for case in cases:
            for x, y in zip(case['baseline']['frames'], case['ray1']['frames'], strict=True):
                assert x['frame'] == y['frame']
                for arm, z in zip(ARMS, (x, y), strict=True):
                    if field in z['signals']:
                        separated[arm].append(z['signals'][field])
                if field in x['signals'] and field in y['signals']:
                    both.append([x['signals'][field], y['signals'][field]])
        per = 35 if field in FRAME_FIELDS else (33 if field in TRIPLES else 34)
        result = dict(possible=len(cases)*per, **{a: distribution(v) for a, v in separated.items()})
        result['paired'] = dict(baseline=distribution([x for x, _ in both]), ray1=distribution([y for _, y in both]),
                                difference=distribution([y-x for x, y in both]))
        table[field] = result
    return table


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('ltx', 'vace'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    assert args.out.resolve().parent == DEST.resolve() and args.out.suffix == '.json' and not args.out.exists()
    path = T/'surface_trace/controls.json'
    frozen = read(path)
    assert len(frozen['cases']) == 11 and not frozen['videos']
    files = [Path(__file__), ROOT/'scripts/surface_trace.py', ROOT/'scripts/visible_flux.py',
             ROOT/'scripts/visible_contrast.py', path]
    hashes = {f.name: sha(f) for f in files}
    assert hashes['surface_trace.py'] == frozen['script_sha256'] and hashes['visible_flux.py'] == frozen['geometry_sha256']
    result = dict(mode=args.mode, files=hashes, units='640x480 pixels at 24 fps', cases={})
    for group, foods in SCENES.items():
        for name in foods:
            src = T/group/'inputs'/name
            assert all(sha(src/k) == h for k, h in frozen['inputs'][name]['sha256'].items())
            scene, model = load(src/'scene.npz'), load(src/'surface.npz')
            K = np.diag([5/3, 5/3, 1.])@scene['K']
            V, F = model['vertices_source'], model['faces']
            assert K.shape == (3, 3) and V.shape[1:] == F.shape[1:] == (3,) and F.dtype == np.int64
            assert F.min() >= 0 and F.max() < len(V) and V.dtype == np.float64 and np.isfinite(V).all()
            geom = K, float(scene['W']), V, F
            for key, reference in frozen['cases'].items():
                if key.startswith(name+'_'):
                    info = reference['hashes']
                    clips, rec = videos(args.mode, key, info, scene['photo'])
                    old = T/('cross/equilibrium4' if key.endswith('_spoon') else 'grid1')/key
                    dirs = (old, T/'ray1'/key)
                    item = {arm: analyze(folder, info[arm], rec[arm], clip, scene['photo'], geom)
                            for arm, folder, clip in zip(ARMS, dirs, clips, strict=True)}
                    item['summary'] = summarize([item])
                    result['cases'][key] = item
                    print(key, *(f"{k}={item['summary'][k]['paired']['baseline']['n']}" for k in
                          ('flow_error', 'relative_step_2d', 'relative_step_1d')), flush=True)
    assert result['cases'].keys() == frozen['cases'].keys() and hashes == {f.name: sha(f) for f in files}
    result['summary'] = summarize(list(result['cases'].values()))
    result['completed_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    payload = json.dumps(result, indent=2, allow_nan=False)
    DEST.mkdir(exist_ok=True)
    with args.out.open('x', encoding='utf8') as f:
        f.write(payload+'\n')


if __name__ == '__main__':
    main()
