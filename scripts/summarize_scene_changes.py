"""Compare the two recorded 6 x 3 planning matrices without invoking either planner."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/pickup_transfer_20261213'
OLD, NEW = BASE / 'grid1', BASE / 'click/grid'
NAMES = dict(potato='土豆角', broccoli='西兰花', pineapple='菠萝',
             roast='烤土豆', chicken='酱汁鸡肉', sausage='香肠')
TOOLS = dict(fork='叉取', chopsticks='筷夹', spoon='勺托')
KINDS = {(True, True): 'both', (True, False): 'original_only',
         (False, True): 'click_only', (False, False): 'neither'}
LABELS = dict(both='均通过', original_only='仅原场景通过', click_only='仅单点通过', neither='均拒绝')
REFUSALS = {
    'whole item exceeds the aperture': '整件超过勺口',
    'no full bowl position clears neighbours': '勺碗碰邻食',
    'no balanced grip': '夹持不平衡',
    'neighbour_during_press': '合拢碰邻食',
    'no collision-free coarse jaw pose': '初筛筷身碰邻食',
}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def matrix(folder, protocol, result, count):
    records = read(folder / result)
    rows = {r['id']: r for r in records['rows']}
    assert len(rows) == len(records['rows']) == len(protocol['attempts']) == 18
    assert set(rows) == {r['id'] for r in protocol['attempts']}
    failed = [k for k, r in rows.items() if r['exit_code']]
    assert failed == records['failed'] and records[count] == 18 - len(failed)
    for task in protocol['attempts']:
        key = task['id']
        r = rows[key]
        assert r == read(folder / (key + '.exit.json'))
        assert all(r[k] == v for k, v in task.items())
        assert r['exit_code'] in (0, 1)
        ok = r['exit_code'] == 0
        for f in ('complete.json', 'motion.npz', 'control.npz'):
            assert (folder / key / f).is_file() == ok, (key, f)
        if folder == NEW:
            assert r['observed'] is True
            assert r['status'] == ('control' if ok else 'planning_failed')
    return rows


def solid_center(folder):
    # Same signed-tetrahedron moment as utensils/rolling_contact.solid_center.
    with np.load(folder / 'surface.npz', allow_pickle=False) as mesh:
        v, f = mesh['vertices_source'], mesh['faces']
    assert v.ndim == f.ndim == 2 and v.shape[1] == f.shape[1] == 3
    assert v.dtype == np.float64 and f.dtype == np.int64 and np.isfinite(v).all()
    assert f.min() == 0 and f.max() == len(v) - 1 and v[:, 2].min() > 0
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    edges = a * len(v) + b
    assert len(np.unique(edges)) == len(edges)
    assert np.array_equal(np.sort(edges), np.sort(b * len(v) + a))
    p = v.mean(0)
    tri = (v - p)[f]
    weights = np.einsum('ij,ij->i', np.cross(tri[:, 0], tri[:, 1]), tri[:, 2]) / 6
    assert abs(weights.sum()) > 1e-12
    center = p + weights @ tri.sum(1) / (4 * weights.sum())
    assert np.all((center > v.min(0)) & (center < v.max(0)))
    return center


def scene(folder):
    ids = read(folder / 'identity.json')
    assert ids == {f: digest(folder / f) for f in ('scene.npz', 'surface.npz')}
    with np.load(folder / 'scene.npz', allow_pickle=False) as s:
        rgb, mask, K, plate, w = (s[k] for k in ('photo', 'target', 'K', 'plate', 'W'))
    assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
    assert mask.shape == rgb.shape[:2] and mask.dtype == bool and mask.sum() > 100
    assert K.shape == (3, 3) and plate.shape == (4, 4) and w.shape == ()
    assert K.dtype == plate.dtype == w.dtype == np.float64 and 0 < w < np.inf
    assert np.isfinite(K).all() and np.all(K.diagonal() > 0)
    assert np.array_equal(K[:, 2], [192, 144, 1]) and np.array_equal(K[2], [0, 0, 1])
    n = plate[:3, 2]
    assert abs(np.linalg.norm(n) - 1) < 1e-8
    return dict(ids=ids, rgb=rgb, mask=mask, normal=n, width=float(w), center=solid_center(folder),
                K=np.diag([5/3, 5/3, 1.]) @ K)


def project(X, K):
    q = X @ K.T
    assert q.shape == (65, 3) and np.isfinite(q).all() and q[:, 2].min() > 0
    return q[:, :2] / q[:, 2:]


def inspect_request(folder, row, scene_data):
    key, tool = row['id'], row['tool']
    request = folder / key
    assert read(request / 'request.json') == dict(kind=tool, input_sha256=scene_data['ids'])
    log = folder / (key + '.log')
    lines = log.read_text(encoding='utf8').splitlines()
    last = lines[-1]
    ok = row['exit_code'] == 0
    result = dict(id=key, exit_code=row['exit_code'], log=log.relative_to(BASE).as_posix(),
                  log_sha256=digest(log), last_line=last, reason=None)
    support = request / 'solid_support.json'
    if support.is_file():
        assert tool == 'spoon'
        data = read(support)
        stats = data['stats']
        margins = np.array([q['gravity_margin_W'] for q in data['rows']])
        assert margins.shape == (337,) and np.isfinite(margins).all()
        assert (margins < 0).sum() == stats['unsupported'] and stats['samples'] == len(margins)
        assert margins.min() == stats['min_margin_W'] and stats['min_gap_W'] > -1e-8
        assert (stats['unsupported'] == 0) == ok
        result.update(azimuth_deg=read(request / 'initial.json')['fit']['azimuth'],
                      support_samples=len(margins), unsupported=stats['unsupported'],
                      min_margin_W=stats['min_margin_W'])
    if not ok:
        assert last.startswith('AssertionError') and 'Traceback (most recent call last):' in lines
        if support.is_file():
            assert "stats['unsupported']==0" in lines[-3] and last == 'AssertionError'
            result['reason'] = f"失撑 {result['unsupported']}/{result['support_samples']}"
        else:
            reasons = [reason for msg, reason in REFUSALS.items() if msg in last]
            assert len(reasons) == 1, last
            result['reason'] = reasons[0]
        return result, None
    assert last.startswith('control ready ' + tool + ' ')
    receipt = read(request / 'complete.json')
    assert receipt['request'] == scene_data['ids'] and receipt['tool'] == tool
    assert digest(request / 'control.npz') == receipt['control_sha256']
    with np.load(request / 'control.npz', allow_pickle=False) as control:
        labels = control['labels']
    assert labels.shape == (65, 480, 640) and labels.dtype == np.uint8 and labels.max() == 2
    assert np.array_equal(labels[0], scene_data['mask'])
    assert all((labels[30:] == i).any((1, 2)).all() for i in (1, 2))
    assert not labels[-1, scene_data['mask']].any()
    lift = receipt['lift']
    assert read(request / 'withdraw.json') == lift
    assert receipt['binding']['bind_frame'] == lift['source_frame'] == 30 and lift['last_moving_frame'] == 60
    with np.load(request / 'motion.npz', allow_pickle=False) as motion:
        M, bound = motion['material_poses_camera'], motion['load_attached']
    assert M.shape == (65, 4, 4) and M.dtype == np.float64 and np.isfinite(M).all()
    assert bound.dtype == bool and np.array_equal(bound, np.arange(65) >= 30)
    assert np.all(M[:, 3] == [0, 0, 0, 1]) and np.all(M[:14] == np.eye(4))
    # The chopstick model includes volume-preserving compression. M need not be orthogonal.
    assert np.max(abs(np.linalg.det(M[:, :3, :3]) - 1)) < 1e-8 and np.all(M[60:] == M[60])
    X = M[:, :3, :3] @ scene_data['center'] + M[:, :3, 3]
    native = project(X, scene_data['K'])
    residual = float(np.linalg.norm(native[-1] - lift['goal']))
    assert residual < 1e-7, (key, residual)
    result.update(control_sha256=receipt['control_sha256'], motion_sha256=digest(request / 'motion.npz'),
                  goal_px=lift['goal'], goal_residual_px=residual)
    return result, X


def distances(old, new, radius):
    delta = new - old
    d = np.linalg.norm(delta, axis=1)
    assert d.shape == (65,) and np.isfinite(d).all()
    lift = slice(30, 61)
    rms = np.sqrt(np.mean(d[lift] ** 2))
    aligned = delta[lift] - delta[30]
    return dict(start_px=float(d[0]), bind_px=float(d[30]), end_px=float(d[-1]),
                lift_rms_px=float(rms), end_R=float(d[-1] / radius), lift_rms_R=float(rms / radius),
                lift_peak_R=float(d[lift].max() / radius), lift_peak_frame=int(30 + d[lift].argmax()),
                start_R=float(d[0] / radius), bind_R=float(d[30] / radius),
                lift_rms_aligned_R=float(np.sqrt(np.mean(np.sum(aligned**2, axis=1))) / radius),
                distance_R=(d / radius).tolist())


def collect():
    p, q = read(OLD / 'protocol.json'), read(NEW / 'protocol.json')
    assert p['resolution'] == [640, 480] and p['fps'] == 24 and p['frames'] == 65
    code = {k: h for k, h in p['hashes'].items() if k.endswith('.py')}
    assert code == q['code'] and 'scripts/run_joint_pickup.py' in code
    old = matrix(OLD, p, 'all_attempts.json', 'controls')
    new = matrix(NEW, q, 'attempts.json', 'n')
    keys = read(BASE / 'click_key.json')
    observation = read(BASE / 'click/attempts.json')
    overlap = read(BASE / 'click/overlap.json')['rows']
    assert len(keys) == len(observation) == len(overlap) == 6
    assert set(keys) == {f's{i:02d}' for i in range(1, 7)}
    assert {r['name'] for r in keys.values()} == set(NAMES)
    scenes, pairs = [], []
    for r, ref in zip(observation, overlap, strict=True):
        sid = r['name']
        info = keys[sid]
        name = info['name']
        assert sid == ref['id'] and name == ref['name'] and ref['exit_code'] == r['exit_code'] == 0
        assert digest(BASE / 'click' / (sid + '.log')) == r['log_sha']
        group = old[name + '_fork']['group']
        assert info['src'] == f'{group}/inputs/{name}/scene.npz'
        folder = (BASE / info['src']).parent
        for f in ('identity.json', 'scene.npz', 'surface.npz'):
            assert p['hashes'][(folder / f).relative_to(ROOT).as_posix()] == digest(folder / f)
        a, b = scene(folder), scene(BASE / 'click/inputs' / sid)
        assert a['ids']['scene.npz'] == info['src_sha'] and np.array_equal(a['rgb'], b['rgb'])
        mask, other = a['mask'], b['mask']
        x, y = ref['click']
        assert mask[y, x] and other[y, x] and mask.sum() == ref['reference_px']
        radius = float(np.sqrt(mask.sum() / np.pi))
        iou = float((mask & other).sum() / (mask | other).sum())
        angle = float(np.degrees(np.arccos(np.clip(a['normal'] @ b['normal'], -1., 1.))))
        assert iou == ref['mesh_IoU'] and abs(angle - ref['fitted_plate_normal_deg']) < 1e-8
        ratio = b['width'] / a['width']
        assert abs(ratio - ref['apparent_width_ratio']) < 1e-10
        scenes.append(dict(id=sid, name=name, label=NAMES[name], click=ref['click'],
                           old_px=int(mask.sum()), new_px=int(other.sum()), R_px=radius, mask_IoU=iou,
                           normal_deg=angle, width_ratio=ratio, old_K=a['K'].tolist(), new_K=b['K'].tolist(),
                           old_input=a['ids'], new_input=b['ids'], rgb_sha256=sha256(a['rgb'].tobytes()).hexdigest()))
        for tool in TOOLS:
            u, v = old[name + '_' + tool], new[sid + '_' + tool]
            assert u['tool'] == v['tool'] == tool and u['name'] == name and u['group'] == group and v['sample'] == sid
            original, X = inspect_request(OLD, u, a)
            click, Y = inspect_request(NEW, v, b)
            kind = KINDS[X is not None, Y is not None]
            row = dict(id=sid, name=name, tool=tool, kind=kind, original=original, click=click,
                       fixed_K=None, native_K=None)
            if kind == 'both':
                U, V = project(X, a['K']), project(Y, a['K'])
                fixed = distances(U, V, radius)
                fixed.update(old_xy_px=U.tolist(), new_xy_px=V.tolist())
                row.update(fixed_K=fixed, native_K=distances(U, project(Y, b['K']), radius))
            pairs.append(row)
            print(name, tool, kind, original['reason'], click['reason'], flush=True)
    assert len(pairs) == len({(r['id'], r['tool']) for r in pairs}) == 18
    counts = Counter(r['kind'] for r in pairs)
    manifest = [OLD / 'protocol.json', NEW / 'protocol.json', OLD / 'all_attempts.json', NEW / 'attempts.json',
                BASE / 'click_key.json', BASE / 'click/attempts.json', BASE / 'click/overlap.json']
    return dict(scope='Six reused development photos. A simulated click from each old mask. Planning only.',
                sources={f.relative_to(BASE).as_posix(): digest(f) for f in manifest},
                matched_code_hashes=len(code), frames=65, fps=24, resolution=[640, 480],
                definition=dict(R='sqrt(old target area / pi) in pixels',
                                center='Projected uniform-density closed mesh centroid after the stored affine motion.',
                                fixed_K='Both motions projected with old photo intrinsics. Top-left origin, x right and y down.',
                                native_K='Each motion projected with its own render intrinsics.',
                                end='Frame 64. Frames 60 through 64 coincide.',
                                lift_rms='RMS Euclidean distance at frames 30 through 60 inclusive.',
                                lift_rms_aligned='Subtract frame 30 from each path first. Same RMS window.'),
                counts={k: counts[k] for k in LABELS}, scenes=scenes, pairs=pairs)


def figure(report, out):
    # Keep numbers in matching positions across cells. A refusal never gets a distance.
    ink, muted, green, blue, rust = '#143735', '#496561', '#05654D', '#1558A3', '#8B4227'
    styles = dict(both=('#E2F2EA', green), original_only=('#F9EBDD', rust),
                  click_only=('#DFECFA', blue), neither=('#EFEEEA', '#58564F'))
    W, H = 1500, 1100
    im = Image.new('RGB', (2 * W, 2 * H), '#FAFAF7')
    draw = ImageDraw.Draw(im)

    def text(x, y, string, size=22, color=ink, bold=False, align='l', width=None):
        font = ImageFont.truetype('C:/Windows/Fonts/msyh' + ('bd' if bold else '') + '.ttc', 2 * size)
        xy = 2 * x, 2 * y
        anchor = align + 'm'
        l, t, r, b = draw.textbbox(xy, string, font=font, anchor=anchor)
        assert 0 <= l < r <= 2 * W and 0 <= t < b <= 2 * H, string
        assert width is None or r - l < 2 * width, string
        draw.text(xy, string, fill=color, font=font, anchor=anchor)

    def rule(y):
        draw.line((84, 2*y, 2*(W-42), 2*y), '#CDDBD7', 3)

    text(44, 46, 'FOODSTATEEDIT     /     6 张开发照片    ×    3 种餐具', 20, green, True)
    text(44, 105, '重新估计同一张照片的场景，哪些取食计划会变？', 41, ink, True)
    text(44, 166, '原场景使用给定选区和几何。单点场景从照片和模拟点击重建。两组都使用同一版规划器和相同参数。', 24, muted)
    for j, (kind, count) in enumerate(report['counts'].items()):
        text(44 + 352*j, 233, str(count), 38, styles[kind][1], True)
        text(110 + 352*j, 233, LABELS[kind], 25, styles[kind][1], True)
    rule(278)
    xs = [642, 969, 1296]
    text(47, 316, '目标', 23, ink, True)
    text(240, 316, '选区交并比', 21, ink, True, 'm')
    text(399, 316, '盘面法线夹角', 21, ink, True, 'm')
    for x, tool in zip(xs, TOOLS.values(), strict=True):
        text(x, 316, tool, 24, ink, True, 'm')
    for i, s in enumerate(report['scenes']):
        y = 398 + 98*i
        text(47, y, s['label'], 25, ink, True, width=125)
        text(240, y, f"{s['mask_IoU']:.3f}", 24, muted, align='m')
        text(399, y, f"{s['normal_deg']:.2f}°", 24, muted, align='m')
        for j, x in enumerate(xs):
            cell = report['pairs'][3*i+j]
            kind = cell['kind']
            bg, fg = styles[kind]
            draw.rounded_rectangle((2*x-316, 2*y-88, 2*x+316, 2*y+88), radius=15, fill=bg)
            text(x, y-17, LABELS[kind], 21, fg, True, 'm')
            a, b = cell['original']['reason'], cell['click']['reason']
            if kind == 'both':
                m = cell['fixed_K']
                detail = f"终点 {m['end_R']:.2f}    途中 {m['lift_rms_R']:.2f}"
            elif kind == 'neither':
                detail = a if a == b else f'{a} → {b}'
            else:
                detail = '原场景' + a if a else '单点场景' + b
            text(x, y+17, detail, 21, fg, False, 'm', 306)
    rule(957)
    text(44, 994, '距离以原选区等效半径为单位，按原相机内参投影食物质心。终点取第 64 帧，途中取第 30–60 帧同帧距离的均方根。', 21, ink)
    text(44, 1050, '箭头表示拒绝原因从原场景到单点场景的变化。通过只表示能生成控制序列。这里没有测量成片质量或真实取食效果。', 21, muted)
    im.resize((W, H), Image.Resampling.LANCZOS).save(out / 'scene_changes.png')


def trajectories(report, out):
    # One physical plot scale in units of each photo's old equivalent radius.
    rows = [r for r in report['pairs'] if r['kind'] == 'both']
    assert len(rows) == 10
    radii = {s['id']: s['R_px'] for s in report['scenes']}
    ink, mute, old, new = '#143735', '#496561', '#006B68', '#C65116'
    W, H = 1700, 1050
    im = Image.new('RGB', (2*W, 2*H), '#FAFAF7')
    draw = ImageDraw.Draw(im)

    def text(x, y, string, size=22, color=ink, bold=False, align='l'):
        font = ImageFont.truetype('C:/Windows/Fonts/msyh' + ('bd' if bold else '') + '.ttc', 2*size)
        xy = 2*x, 2*y
        anchor = align + 'm'
        l, t, r, b = draw.textbbox(xy, string, font=font, anchor=anchor)
        assert 0 <= l < r <= 2*W and 0 <= t < b <= 2*H, string
        draw.text(xy, string, fill=color, font=font, anchor=anchor)

    def path(points, click):
        color = new if click else old
        # Resample only for the dashed line style, never for the distance measurements.
        if click:
            s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            assert (np.diff(s) > 0).all()
            for t in np.arange(0., s[-1], 29.):
                a = np.r_[t, s[(s > t) & (s < t+17)], min(t+17, s[-1])]
                line = [tuple(p) for p in np.stack([np.interp(a, s, q) for q in points.T], axis=1)]
                draw.line(line, fill='#FFFFFF', width=11)
                draw.line(line, fill=color, width=7)
        else:
            draw.line([tuple(p) for p in points], fill=color, width=9, joint='curve')
        x, y = points[-1]
        if click:
            draw.polygon([(x-13,y), (x,y-13), (x+13,y), (x,y+13)], fill=color, outline='white', width=2)
        else:
            draw.ellipse((x-15, y-15, x+15, y+15), fill='white', outline=color, width=6)

    text(43, 43, 'FOODSTATEEDIT     /     两组都能规划的 10 项请求', 20, old, True)
    text(43, 102, '换一套场景估计，食物会被带到哪里？', 42, ink, True)
    for x, label, is_click in [(1080, '原场景', False), (1345, '单点重建', True)]:
        path(np.array([[2*x, 204], [2*x+132, 204]]), is_click)
        text(x+87, 102, label, 25, new if is_click else old, True)
    text(43, 164, '按原相机内参投影食物质心，保留照片中的方向。浅色圆以原场景的抬升起点为圆心，半径 R 对应原目标的等效半径。', 23, mute)
    for i, row in enumerate(rows):
        cx, cy = 194 + 328*(i%5), 391 + 364*(i//5)
        m = row['fixed_K']
        xy = np.array([m['old_xy_px'], m['new_xy_px']])[:, 30:61, :]
        z = (xy - xy[0, 0]) / radii[row['id']]
        lo, hi = np.minimum(-1., z.min((0, 1))), np.maximum(1., z.max((0, 1)))
        scale = 36
        z = 2 * ((z - (lo + hi)/2) * scale + (cx, cy))
        assert np.max(abs(z - (2*cx, 2*cy)), axis=(0, 1))[0] < 286
        assert np.max(abs(z - (2*cx, 2*cy)), axis=(0, 1))[1] < 226
        x, y = z[0, 0]
        radius = 2*scale
        draw.rounded_rectangle((2*cx-314, 2*cy-346, 2*cx+314, 2*cy+346),
                               radius=20, fill='#FFFFFF', outline='#D4E1DC', width=2)
        text(cx, cy-139, f"{NAMES[row['name']]} · {TOOLS[row['tool']]}", 24, ink, True, 'm')
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill='#E9F1EF', outline='#B3CAC2', width=3)
        draw.line([tuple(p) for p in z[:, -1]], fill='#9EACA7', width=3)
        path(z[0], False)
        path(z[1], True)
        draw.ellipse((x-7, y-7, x+7, y+7), fill=ink, outline='white', width=2)
        text(cx, cy+138, f"终点相距 {m['end_R']:.2f} R", 23, ink, False, 'm')
    text(43, 976, '各格按同一比例绘制第 30–60 帧，保留两组起点之间的偏移。第 60 帧到第 64 帧保持静止。', 22, ink)
    text(43, 1019, '线条表示两组规划的质心轨迹，终点间的细线表示它们在画面上的距离。这里只比较开发照片上的控制序列。', 21, mute)
    im.resize((W, H), Image.Resampling.LANCZOS).save(out / 'trajectories.png')


def main():
    if not __debug__:
        raise RuntimeError('Requires Python assertions')
    assert len(sys.argv) == 2 and sys.argv[1].isascii() and sys.argv[1].isalnum()
    assert os.environ['OPENBLAS_NUM_THREADS'] == os.environ['OMP_NUM_THREADS'] == '1'
    out = BASE / 'scene_changes' / sys.argv[1]
    out.mkdir(parents=True)
    report = collect()
    report['script_sha256'] = digest(Path(__file__))
    with (out / 'scene_changes.json').open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    figure(report, out)
    trajectories(report, out)
    print(report['counts'], flush=True)
    print('photo tool | fixed R distances at start, bind, end, RMS, peak, aligned RMS | native end, RMS')
    for r in report['pairs']:
        if r['kind'] == 'both':
            m, n = r['fixed_K'], r['native_K']
            print(r['name'], r['tool'], *(f'{x:.4f}' for x in (m['start_R'], m['bind_R'], m['end_R'],
                  m['lift_rms_R'], m['lift_peak_R'], m['lift_rms_aligned_R'], n['end_R'], n['lift_rms_R'])))


if __name__ == '__main__':
    main()
