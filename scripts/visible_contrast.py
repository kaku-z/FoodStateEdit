"""Fixed-source visible Census mass for the frozen baseline vs. ray1 development pairs."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import surface_trace as st
from surface_trace import T, OUT, ROOT, np, cv2, read, sha, load, OFFSETS, SHIFTS, FRAMES

DEST = T/'visible_contrast'
FROZEN = '9e62b6bf9832ec2ee64ec662d5a9cd0f30794d58d6fd66fb3d2c4ed91ea2f423'
ARMS = ('baseline', 'ray1')


def denominator(photo, data):
    pairs = st.source_pairs(photo, data)
    i, j, d, s = pairs.T
    n = np.bincount(d, minlength=len(OFFSETS))
    totals = np.bincount(d, s, minlength=len(OFFSETS))
    weight = s-totals[d]/n[d]
    mass = float(abs(weight).sum())
    use = weight != 0
    assert mass >= 32 and len(np.unique(d[use])) >= 2
    w = weight[use]/mass
    fixed = pairs[use]
    i, j, d, s = fixed.T
    assert abs(w@s-1.) < 1.e-10 and np.max(abs(np.bincount(d, w))) < 1.e-10
    metadata = dict(pairs=len(pairs), weighted_pairs=len(w), points=len(np.unique(np.r_[i, j])),
                    source_mass=mass, pair_sha256=sha256(fixed).hexdigest(),
                    weight_sha256=sha256(w).hexdigest(), per_offset=n.tolist(), sign_sum=totals.tolist())
    assert metadata['points'] >= 32
    max_dist2 = 6.25*np.square(OFFSETS).sum(1)[d]
    return (i, j, s, abs(w), max_dist2), metadata


def response(rgb, uv, ref):
    i, j, s, w, _ = ref
    q = (uv[None]+SHIFTS[:, None])*(rgb.shape[1]/640.)-.5
    assert (q >= 0).all() and (q < [rgb.shape[1]-1, rgb.shape[0]-1]).all()
    y = st.map_coordinates(st.grey(rgb), q[..., ::-1].transpose(2, 0, 1), order=1)
    diff = y[:, j]-y[:, i]
    assert diff.shape == (9, len(w)) and np.isfinite(diff).all()
    return (np.sign(diff)*(abs(diff) >= 3)).astype('int8')*s.astype('int8')


def measure(ref, uv, active, guarded, images, digest):
    i, j, _, w, max_dist2 = ref
    exact = active[:, i] & active[:, j]
    buffered = guarded[:, i] & guarded[:, j]
    d2 = ((uv[:, i]-uv[:, j])**2).sum(2)
    use = buffered & (d2 >= 4.) & (d2 <= max_dist2)
    assert not np.any(buffered & ~exact)
    common = use[0] & use[1]
    exclusive = use & ~common
    assert np.array_equal(exclusive | common, use) and not (exclusive[0] & exclusive[1]).any()
    for mask in (exact, buffered, use):
        digest.update(np.packbits(mask))
    y = np.stack([response(im, q, ref) for im, q in zip(images, uv, strict=True)])
    assert y.shape == (2, 9, len(w)) and y.dtype == np.int8
    # The signed response is always integrated against the same source measure.
    J = (y*use[:, None])@w
    shared = y@(w*common)
    single = (y*exclusive[:, None])@w
    C = use@w
    weak = ((y[:, 0] == 0) & use)@w
    flipped = ((y[:, 0] == -1) & use)@w
    assert np.max(abs(J-shared-single)) < 1.e-10
    assert np.max(abs(C-weak-2*flipped-J[:, 0])) < 1.e-10
    return dict(exact=exact@w, guarded=buffered@w, C=C, common_C=common@w, single_C=exclusive@w,
                count=use.sum(1), shared_count=common.sum(), single_count=exclusive.sum(1),
                J=J, shared=shared, single=single, weak=weak, flipped=flipped)


def mean(rows):
    return {k: np.mean([x[k] for x in rows], axis=0) for k in rows[0]}


def conditional(total, mass):
    assert 0. <= mass <= 1.+1.e-10 and abs(total) <= mass+1.e-10
    return float(total/mass) if mass > 0 else None


def report(row):
    out = dict(common_C=float(row['common_C']), common_count=float(row['shared_count']))
    for a, arm in enumerate(ARMS):
        cov = row['C'][a]
        value = row['J'][a, 0]
        assert abs(cov-row['common_C']-row['single_C'][a]) < 1.e-10
        assert abs(1.-value-(1.-cov+row['weak'][a]+2*row['flipped'][a])) < 1.e-10
        out[arm] = dict(exact=float(row['exact'][a]), guarded=float(row['guarded'][a]),
                        count=float(row['count'][a]), C=float(cov), J=float(value), Q=conditional(value, cov),
                        weak=float(row['weak'][a]), reversed=float(row['flipped'][a]),
                        common_J=float(row['shared'][a, 0]), common_Q=conditional(row['shared'][a, 0], row['common_C']),
                        single_C=float(row['single_C'][a]), single_count=float(row['single_count'][a]),
                        single_J=float(row['single'][a, 0]), single_Q=conditional(row['single'][a, 0], row['single_C'][a]))
    both = row['shared'][1]-row['shared'][0]
    gain, loss = row['single'][1], row['single'][0]
    delta = row['J'][1]-row['J'][0]
    assert np.max(abs(delta-(both+gain-loss))) < 1.e-10
    out.update(delta_C=float(row['C'][1]-row['C'][0]), delta_J=float(delta[0]), common_delta=float(both[0]),
               ray_only=float(gain[0]), minus_baseline_only=float(-loss[0]), net_single=float(gain[0]-loss[0]),
               shifts=dict(baseline=row['J'][0].tolist(), ray1=row['J'][1].tolist(), delta_J=delta.tolist(),
                           common_delta=both.tolist(), ray_only=gain.tolist(), minus_baseline_only=(-loss).tolist()))
    return out


def paths(mode, key):
    if mode == 'ltx':
        return [st.raw('ltx_extra' if key.endswith('_spoon') else 'ltx_transfer', key), st.raw('ltx_ray', key)]
    assert mode == 'vace'
    return [OUT/'vace_ray'/a/key/'11/raw.mp4' for a in ('old', 'ray')]


def decode_vace(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1,
                           cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_N_THREADS) == 1
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 65 and cap.get(cv2.CAP_PROP_FPS) == 24.
    movie = np.empty((65, 480, 640, 3), np.uint8)
    for i in range(65):
        ok, image = cap.read()
        assert ok and image.shape == (480, 640, 3) and image.dtype == np.uint8
        assert abs(cap.get(cv2.CAP_PROP_POS_MSEC)-1000*i/24.) < 1.
        movie[i] = image[..., ::-1]
    assert not cap.read()[0]
    cap.release()
    return movie


def videos(mode, key, hashes, photo):
    clips, receipts = [], {}
    for a, arm, path in zip(('old', 'ray'), ARMS, paths(mode, key), strict=True):
        meta = path.with_name('complete.json')
        rec = read(meta)
        h = hashes[arm]
        assert rec['case'] == key and (rec['frames'], rec['fps'], rec['seed']) == (65, 24, 11)
        assert rec['raw_sha256'] == sha(path) and sha256(rec['prompt'].encode()).hexdigest() == h['prompt']
        if mode == 'ltx':
            assert (rec['arm'], rec['width'], rec['height'], rec['reference_videos']) == ('planned', 768, 576, 1)
            assert rec['first_sha256'] == h['first'] and rec['layout_sha256'] == [h['layout']]
            clips.append(st.decode(path))
        else:
            assert mode == 'vace'
            pair, = [p for p in read(OUT/'vace_ray_input/protocol.json')['pairs'] if p['key'] == key]
            assert rec['arm'] == a and rec['control_sha256'] == h['control'] == pair[a]
            assert rec['source_sha256'] == sha256(photo).hexdigest() == pair['source']
            assert rec['prompt'] == pair['prompt']
            clips.append(decode_vace(path))
        receipts[arm] = dict(file=path.relative_to(ROOT).as_posix(), sha256=rec['raw_sha256'], receipt_sha256=sha(meta))
    return clips, receipts


def case(mode, key, keys, data, photo, ref, denominator_meta, hashes, control):
    kind = key.split('_')[1]
    folders = [T/('cross/equilibrium4' if kind == 'spoon' else 'grid1')/key, T/'ray1'/key]
    tracks = [st.tracks(p, keys, data, photo, kind, hashes[a]['motion'])
              for p, a in zip(folders, ARMS, strict=True)]
    for tr, arm in zip(tracks, ARMS, strict=True):
        assert tr[-1]['control'] == hashes[arm]['control']
    assert np.array_equal(tracks[0][0][:31], tracks[1][0][:31])
    uv, active, guarded = [np.stack([a[k] for a in tracks]) for k in (1, 2, 3)]
    assert uv.shape == (2, 35, len(data[-2]), 2) and active.shape == guarded.shape == uv.shape[:-1]
    assert active.dtype == guarded.dtype == bool and np.array_equal(uv[0, 0], uv[1, 0])
    if mode == 'control':
        clips, receipts = [tr[0] for tr in tracks], hashes
    else:
        clips, receipts = videos(mode, key, hashes, photo)
    digest = sha256()
    terms = [measure(ref, uv[:, k], active[:, k], guarded[:, k], [clip[t] for clip in clips], digest)
             for k, t in enumerate(FRAMES)]
    if mode == 'control':
        assert np.array_equal(terms[0]['J'][0], terms[0]['J'][1]) and (terms[0]['single_C'] == 0).all()
    else:
        assert denominator_meta == control['denominator'] and digest.hexdigest() == control['support_sha256']
    rows = [dict(frame=int(t), **report(r)) for t, r in zip(FRAMES, terms, strict=True)]
    assert len(rows) == 35 and [q['frame'] for q in rows] == FRAMES.tolist()
    agg = dict(mean=mean(terms), terminal=terms[-1])
    result = dict(denominator=denominator_meta, support_sha256=digest.hexdigest(), receipts=receipts, frames=rows)
    for name, value in agg.items():
        result[name] = report(value)
        info = result[name]
        print(key, name, 'delta, common, net single', *(round(info[j], 6) for j in
              ('delta_J', 'common_delta', 'net_single')), flush=True)
    return agg, result


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('control', 'ltx', 'vace'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', type=Path, default=DEST/'control.json', help='Frozen control result for video modes.')
    args = p.parse_args()
    assert args.out.resolve().parent == DEST.resolve() and args.out.suffix == '.json' and not args.out.exists()
    assert sha(DEST/'protocol.json') == FROZEN
    protocol = read(DEST/'protocol.json')
    assert protocol['frames'] == FRAMES.tolist() and protocol['shifts_px'] == SHIFTS.tolist()
    assert np.array_equal(protocol['offsets_px'], OFFSETS)
    assert all(sha(ROOT/k) == h for k, h in protocol['files'].items())
    inputs = read(T/'surface_trace/controls.json')
    names = protocol['cases']
    assert list(inputs['cases']) == names and len(names) == 11
    script = sha(Path(__file__))
    result = dict(mode=args.mode, protocol_sha256=FROZEN, script_sha256=script, shifts_px=protocol['shifts_px'],
                  started_utc=datetime.now(timezone.utc).isoformat(), cases={})
    if args.mode != 'control':
        assert args.reference.resolve().parent == DEST.resolve()
        prior = read(args.reference)
        assert prior['mode'] == 'control' and prior['script_sha256'] == script and prior['protocol_sha256'] == FROZEN
        assert list(prior['cases']) == names
        result['control_sha256'] = sha(args.reference)
        required = [file for k in names for path in paths(args.mode, k) for file in (path, path.with_name('complete.json'))]
        missing = [str(path) for path in required if not path.is_file()]
        assert not missing, missing
    cases = {}
    for group, foods in st.SCENES.items():
        for food in foods:
            folder = T/group/'inputs'/food
            keys, data = st.scene(folder)
            assert keys == inputs['inputs'][food]['sha256']
            photo = load(folder/'scene.npz')['photo']
            ref, stats = denominator(photo, data)
            assert (response(photo, st.project(data[-2], data[0]), ref)[0] == 1).all()
            for k in names:
                if k.startswith(food+'_'):
                    baseline = None if args.mode == 'control' else prior['cases'][k]
                    stock = inputs['cases'][k]
                    assert stats['pairs'] == stock['terminal']['support']['source_pairs']
                    cases[k], result['cases'][k] = case(args.mode, k, keys, data, photo, ref, stats, stock['hashes'], baseline)
    assert list(cases) == names
    for name in ('mean', 'terminal'):
        total = report(mean([entry[name] for entry in cases.values()]))
        delta = np.array([r[name]['delta_J'] for r in result['cases'].values()])
        assert abs(delta.mean()-total['delta_J']) < 1.e-10
        total['positive_tied_negative'] = [int((delta > 1.e-10).sum()), int((abs(delta) <= 1.e-10).sum()),
                                          int((delta < -1.e-10).sum())]
        result[name] = total
        print(name, {k: total[k] for k in ('delta_J', 'common_delta', 'ray_only', 'minus_baseline_only')})
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(result, indent=2, allow_nan=False)
    assert sha(Path(__file__)) == script and sha(DEST/'protocol.json') == FROZEN
    with args.out.open('x', encoding='utf8') as f:
        f.write(payload+'\n')


if __name__ == '__main__':
    main()
