"""Fixed-photo contrast in ten matched lifts. Probe and coupled runs are distinct."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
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
from surface_trace import ROOT, T, OUT, FRAMES, SHIFTS, cv2, np, load, read, sha

DEST = T/'carry_contrast'
FROZEN = '4a67600a1bcf9acb840b593537febdc339cfa47f5515abf903443fe9ca782546'
ARMS = ('baseline', 'carry')


def utc():
    return datetime.now(timezone.utc).isoformat()


def protocol():
    path = DEST/'protocol.json'
    assert sha(path) == FROZEN
    p = read(path)
    assert p['frames'] == FRAMES.tolist() == list(range(30, 65))
    assert p['shifts_px'] == SHIFTS.tolist() and np.array_equal(st.OFFSETS, p['offsets_px'])
    for rel, expected in p['files'].items():
        assert sha(ROOT/rel) == expected, rel
    names = [q['key'] for q in p['cases']]
    assert len(names) == len(set(names)) == 10 and 'potato_chopsticks' not in names
    assert [sum(k.endswith(s) for k in names) for s in ('_fork', '_chopsticks', '_spoon')] == [6, 2, 2]
    return p['cases']


def control(folder, keys, tool, photo, bind):
    rec = read(folder/'complete.json')
    assert rec['tool'] == tool and rec['request'] == keys and rec['binding']['bind_frame'] == bind
    assert 0 <= rec['relative_volume_error'] < 1.e-8
    path = folder/'control.npz'
    assert sha(path) == rec['control_sha256']
    x = load(path)
    rgb, lab = x['xor'], x['labels']
    assert rgb.shape == (65, 480, 640, 3) and lab.shape == rgb.shape[:3]
    assert rgb.dtype == lab.dtype == np.uint8 and np.array_equal(rgb[0], photo)
    np.bitwise_xor.accumulate(rgb, axis=0, out=rgb)
    return rec, rgb, lab


def controls(q, scene, probe):
    tool = q['key'].split('_')[1]
    photo, target = scene['photo'], scene['target']
    old, new = T/q['baseline'], T/q['carry']
    r0, x, a = control(old, q['source_sha256'], tool, photo, 30)
    parent, y, b = control(new, q['source_sha256'], tool, photo, 28)
    assert r0['control_sha256'] == q['baseline_control_sha256']
    assert parent['control_sha256'] == q['carry_control_sha256']
    assert np.array_equal(a[0], b[0]) and not np.array_equal(a, b)
    assert sha(new/'orientation.json') == q['orientation_sha256']
    tr = read(new/'orientation.json')
    assert tr['new_sha256'] == q['carry_motion_sha256'] and tr['binding'] == parent['binding']
    assert tr['clock'] == sha(T/'beat3/clock.json')
    plan, = [r for r in read(new.parent/'plan.json')['cases'] if r['key'] == q['key']]
    assert Path(plan['src']) == T/q['scene'] and sha(Path(plan['reference'])/'motion.npz') == tr['old_sha256']
    if tool == 'spoon':
        assert Path(plan['base']) == old and old.parent == T/'seating_force/r3'
    info = dict(baseline=r0['control_sha256'], carry=parent['control_sha256'],
                baseline_labels=sha256(a).hexdigest(), carry_labels=sha256(b).hexdigest())
    if not probe:
        p = T/q['coupled']
        rec, z, lab = control(p, q['source_sha256'], tool, photo, 28)
        assert rec['prior_sha256'] == parent['control_sha256'] and rec['binding'] == parent['binding']
        assert rec['orientation'] == q['orientation_sha256'] and rec['pose_sha256'] == tr['new_sha256']
        assert rec['parent'] == dict(plan, carry=str(new)) and np.array_equal(lab, b)
        change = (y != z).any(-1)
        opened = target & (b == 0)
        assert not change[~opened].any() and not change[:29].any() and change[64].any()
        assert change.sum((1, 2)).tolist() == rec['changed'] and opened.sum((1, 2)).tolist() == rec['exposed']
        diff = np.abs(y[change].astype(np.int16)-z[change])
        delta, active = float(diff.sum()/z.size), float(diff.mean())
        assert np.isfinite([delta, active]).all() and min(delta, active) > 0
        assert abs(delta-rec['mean_delta_l1']) < 1.e-10 and abs(active-rec['active_delta_l1']) < 1.e-10
        info.update(carry=rec['control_sha256'], parent=parent['control_sha256'],
                    receiver_changed_pixels=int(change.sum()), delta_l1=delta, active_delta_l1=active)
        y, b = z, lab
    return [x, y], [a, b], info


def track(data, folder, expected, labels, bind):
    """Use the archived motion, including its actual attachment flag and affine compression."""
    path = folder/'motion.npz'
    assert sha(path) == expected
    m = load(path)
    M, P, U, F = [m[k] for k in ('material_poses_camera', 'poses_camera', 'tool_vertices', 'tool_faces')]
    attached = m['load_attached']
    assert attached.dtype == bool and np.array_equal(attached, np.arange(65) >= bind)
    assert M.shape == P.shape == (65, 4, 4) and M.dtype == P.dtype == U.dtype == np.float64
    assert U.shape == (65, U.shape[1], 3) and np.isfinite(U).all()
    assert F.dtype == np.int64 and F.shape[1:] == (3,) and 0 <= F.min() and F.max() < U.shape[1]
    for mat in (M, P):
        assert np.isfinite(mat).all() and np.max(abs(mat[:, 3]-[0., 0., 0., 1.])) < 1.e-8
        assert np.max(abs(np.linalg.det(mat[:, :3, :3])-1)) < 1.e-8
    link = np.linalg.solve(P[bind:], M[bind:])
    assert np.max(abs(link-link[0])) < 1.e-8 and np.max(abs(U[bind:]-U[bind])) < 1.e-8*data[1]
    uv, active, guarded = [], [], []
    for t in FRAMES:
        _, ok = st.frame(data, M[t], P[t], U[t], F, labels[t])
        q = st.project(st.apply(M[t], data[-2]), data[0])
        x, y = np.floor(q-.5).astype(np.int64).T
        assert min(x.min(), y.min(), 638-x.max(), 478-y.max()) >= 3
        inside = cv2.erode((labels[t] == 1).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        keep = inside[y, x] & inside[y+1, x] & inside[y, x+1] & inside[y+1, x+1]
        uv.append(q)
        active.append(ok)
        guarded.append(keep & ok)
    return np.stack(uv), np.stack(active), np.stack(guarded)


def runs(mode, case):
    if mode == 'ltx':
        old = 'ltx_force' if case.endswith('_spoon') else 'ltx_transfer'
        return [(old, 'planned'), ('ltx_carry', 'planned')]
    assert mode == 'vace'
    old = ('vace_seat', 'seat') if case.endswith('_spoon') else ('vace_ray', 'old')
    return [old, ('vace_carry', 'carry')]


def videos(mode, q, clips, hashes):
    key = q['key']
    images, receipts = [], {}
    first = sha256(clips[0][0]).hexdigest()
    expected, = [r for r in read(OUT/'ltx_transfer_input/protocol.json')['cases'] if r['key'] == key]
    for name, (tag, arm), clip in zip(ARMS, runs(mode, key), clips, strict=True):
        path = OUT/tag/arm/key/'11/raw.mp4'
        meta = path.with_name('complete.json')
        rec = read(meta)
        assert rec['arm'] == arm and rec['case'] == key and rec['prompt'] == expected['prompt']
        assert (rec['frames'], rec['fps'], rec['seed']) == (65, 24, 11) and sha(path) == rec['raw_sha256']
        settings = OUT/tag/'settings.json'
        cfg = read(settings)
        source = OUT/(tag+'_input')
        proto = source/'protocol.json'
        h = dict(file=path.relative_to(ROOT).as_posix(), sha256=rec['raw_sha256'], receipt_sha256=sha(meta),
                 protocol_sha256=sha(proto), settings_sha256=sha(settings), control=hashes[name])
        if mode == 'ltx':
            ref = read(OUT/'ltx_transfer/settings.json')
            assert cfg['input'] == tag+'_input' and cfg['protocol_sha256'] == h['protocol_sha256']
            assert all(cfg[k] == v for k, v in ref.items()
                       if k not in ('input', 'protocol_sha256', 'uuid', 'script_sha256'))
            assert (rec['width'], rec['height'], rec['reference_videos']) == (768, 576, 1)
            assert rec['first_sha256'] == expected['first_sha256']
            layers = st.media(tag, key, clip, h, SimpleNamespace(videos=True, receipts=True))
            assert h['raw'] == h['sha256'] and h['first'] == expected['first_sha256']
            images.append(layers['ltx'])
        else:
            assert mode == 'vace'
            ref = read(OUT/'vace_ray/settings.json')
            assert cfg['backend'] == ref['backend'] and cfg['settings'] == ref['settings']
            assert cfg['protocol'] == h['protocol_sha256']
            spec = read(proto)
            row, = [r for r in spec['pairs'] if r['key'] == key]
            assert row['source'] == rec['source_sha256'] == first and row['prompt'] == rec['prompt']
            assert row[arm] == rec['control_sha256'] == h['control']
            npz = source/'old'/(key+'.npz') if arm == 'old' else source/(key+'.npz')
            assert sha(npz) == h['control']
            if arm == 'carry':
                assert row['old'] == hashes['baseline'] and spec['ltx_protocol'] == sha(OUT/'ltx_carry_input/protocol.json')
                assert spec['seat_protocol'] == sha(OUT/'vace_seat_input/protocol.json')
            images.append(vc.decode_vace(path))
        receipts[name] = h
    return images, receipts

def report(row, summary=False):
    """Keep visible_contrast's algebra. Its second arm is the integrated carry plan here."""
    r = vc.report(row)
    shifts = r['shifts']
    for rec in (r, shifts):
        rec['carry'] = rec.pop('ray1')
        rec['carry_only'] = rec.pop('ray_only')
    shifts['net_single'] = (np.array(shifts['carry_only'])+shifts['minus_baseline_only']).tolist()
    assert abs(r['delta_J']-r['common_delta']-r['net_single']) < 1.e-10
    if summary:
        r['sensitivity'] = {}
        for radius in (1, 2):
            k = 1+4*radius
            a, b = [np.array(shifts[arm][:k]) for arm in ARMS]
            d = b-a
            r['sensitivity'][str(radius)] = dict(common_shift=[float(d.min()), float(d.max())],
                independent_shifts=[float(b.min()-a.max()), float(b.max()-a.min())])
    return r


def evaluate(mode, q, reference):
    key, source = q['key'], T/q['scene']
    keys, data = st.scene(source)
    assert keys == q['source_sha256']
    scene = load(source/'scene.npz')
    photo = scene['photo']
    ref, den = vc.denominator(photo, data)
    assert (vc.response(photo, st.project(data[-2], data[0]), ref)[0] == 1).all()
    den.update(core_points=len(data[-2]), source_points_sha256=sha256(data[-2].tobytes()).hexdigest(),
               photo_sha256=sha256(photo.tobytes()).hexdigest())
    clips, labels, hashes = controls(q, scene, mode == 'probe')
    tracks = [track(data, T/q[name], q[name+'_motion_sha256'], lab, bind)
              for name, lab, bind in zip(ARMS, labels, (30, 28), strict=True)]
    uv, active, guarded = [np.stack(a) for a in zip(*tracks, strict=True)]
    assert uv.shape == (2, 35, len(data[-2]), 2) and active.shape == guarded.shape == uv.shape[:-1]
    assert active.dtype == guarded.dtype == bool and np.isfinite(uv).all()
    hashes['projection'] = sha256(uv.tobytes()).hexdigest()
    hashes['baseline_motion'], hashes['carry_motion'] = q['baseline_motion_sha256'], q['carry_motion_sha256']
    if mode in ('ltx', 'vace'):
        assert den == reference['denominator'] and hashes == reference['hashes'], key
        images, receipts = videos(mode, q, clips, hashes)
    else:
        assert mode in ('probe', 'control') and reference is None
        images, receipts = clips, {}
    digest = sha256()
    terms = [vc.measure(ref, uv[:, k], active[:, k], guarded[:, k], [im[t] for im in images], digest)
             for k, t in enumerate(FRAMES)]
    if reference is not None:
        assert digest.hexdigest() == reference['support_sha256'], key
    frames = [dict(frame=int(t), **report(r)) for t, r in zip(FRAMES, terms, strict=True)]
    result = dict(denominator=den, hashes=hashes, support_sha256=digest.hexdigest(),
                  receipts=receipts, frames=frames)
    agg = dict(mean=vc.mean(terms), terminal=terms[-1])
    for scope, values in agg.items():
        row = report(values, summary=True)
        result[scope] = row
        print(key, scope, 'J0, J1, delta, common, net single',
              *(round(x, 6) for x in (row['baseline']['J'], row['carry']['J'], row['delta_J'],
                                      row['common_delta'], row['net_single'])), flush=True)
    return agg, result


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assert cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('probe', 'control', 'ltx', 'vace'))
    p.add_argument('--out', type=Path, help='New JSON file in carry_contrast, or carry_contrast/probe for probe.')
    p.add_argument('--reference', type=Path, help='Formal control JSON for LTX / VACE, default control.json.')
    args = p.parse_args()
    mode = args.mode
    dest = DEST/'probe' if mode == 'probe' else DEST
    output = args.out if args.out is not None else dest/('control.json' if mode == 'probe' else mode+'.json')
    assert output.resolve().parent == dest.resolve() and output.suffix == '.json' and not output.exists(), output
    jobs = protocol()
    names = [q['key'] for q in jobs]
    script = sha(Path(__file__))
    result = dict(started_utc=utc(), mode=mode, protocol_sha256=FROZEN, script_sha256=script,
                  frames=FRAMES.tolist(), shifts_px=SHIFTS.tolist(), arms=ARMS, bind_frames=[30, 28],
                  coupled=mode != 'probe', cases={}, runtime=dict(python=sys.version, numpy=np.__version__,
                  opencv=cv2.__version__, cv_threads=cv2.getNumThreads(), opencl=cv2.ocl.useOpenCL()))
    reference = None
    if mode in ('ltx', 'vace'):
        path = args.reference if args.reference is not None else DEST/'control.json'
        assert path.resolve().parent == DEST.resolve() and path.suffix == '.json'
        reference = read(path)
        assert reference['mode'] == 'control' and reference['coupled'] and list(reference['cases']) == names
        assert reference['protocol_sha256'] == FROZEN and reference['script_sha256'] == script
        result['control_sha256'] = sha(path)
        required = [OUT/tag/arm/key/'11'/f for key in names for tag, arm in runs(mode, key)
                    for f in ('raw.mp4', 'complete.json')]
        missing = [str(f) for f in required if not f.is_file()]
        assert not missing, missing
    else:
        assert args.reference is None
    print(mode, result['started_utc'], len(jobs), 'pairs f30-64', flush=True)
    agg = {}
    for q in jobs:
        key = q['key']
        ref = None if reference is None else reference['cases'][key]
        agg[key], result['cases'][key] = evaluate(mode, q, ref)
    assert len({r['denominator']['photo_sha256'] for r in result['cases'].values()}) == 6
    for scope in ('mean', 'terminal'):
        total = report(vc.mean([v[scope] for v in agg.values()]), summary=True)
        d = np.array([v[scope]['delta_J'] for v in result['cases'].values()])
        assert abs(d.mean()-total['delta_J']) < 1.e-10
        total['positive_tied_negative'] = [int((d > 1.e-10).sum()), int((abs(d) <= 1.e-10).sum()),
                                           int((d < -1.e-10).sum())]
        result[scope] = total
        print(scope, {k: total[k] for k in ('delta_J', 'common_delta', 'net_single',
              'positive_tied_negative', 'sensitivity')}, flush=True)
    result['finished_utc'] = utc()
    assert sha(Path(__file__)) == script and protocol() == jobs
    if reference is not None:
        assert sha(path) == result['control_sha256']
    payload = json.dumps(result, indent=2, allow_nan=False)
    with output.open('x', encoding='utf8', newline='\n') as f:
        f.write(payload+'\n')
    print(output, sha(output), result['finished_utc'], flush=True)


if __name__ == '__main__':
    main()
