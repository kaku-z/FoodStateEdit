"""Frozen source_return colour metric on ten development pairs. Run control before ltx or vace."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import sys
import traceback
import source_return as metric
from source_return import T, HW, WINDOWS, cv2, np, read, save, sha, utc

DEST = T / 'carry_return'
HUB = T / 'carry_gallery'
PLAN = T / 'coupled1/inputs.json'
ARMS = dict(original='original', ray1='coupled1')  # old function slots, never read ray1 controls


def index(rows):
    result = {row['key']: row for row in rows}
    assert len(rows) == len(result) == 10
    return result


def manifest():
    lock = read(metric.LOCK)
    assert sha(metric.SCRIPT) == lock['script_sha256'] and lock['rules'] == metric.RULES
    assert lock['opencv'] == cv2.__version__ and lock['numpy'] == np.__version__
    assert tuple(ARMS) == metric.ARMS
    return dict(protocol=sha(metric.LOCK), metric=lock['metric_sha256'], source_return=sha(metric.SCRIPT),
                plan=sha(PLAN), controls=sha(HUB/'control/data.json'), script=sha(Path(__file__)))


def controls(r, gallery, pixels):
    key = r['key']
    src = Path(r['src'])
    # For chopsticks the internal starting pose in "base" differs from the gallery's original.
    tool = key.split('_')[1]
    original = Path(r['base']) if tool == 'spoon' else T/'grid1'/key
    if tool == 'spoon':
        assert original.parent == T/'seating_force/r3'
    else:
        assert tool in ('fork', 'chopsticks')
    request = {f: sha(src/f) for f in ('scene.npz', 'surface.npz')}
    assert request == read(src/'identity.json') == gallery['request']
    with np.load(src/'scene.npz', allow_pickle=False) as data:
        photo, target, plate = (data[name] for name in ('photo', 'target', 'support'))
    assert photo.shape == (*HW, 3) and photo.dtype == np.uint8
    assert target.shape == HW and plate.shape == (288, 384) and target.dtype == plate.dtype == bool
    assert target.sum() == gallery['mass'] > 100 and plate.sum() > 100
    assert sha256(photo.tobytes()).hexdigest() == gallery['identity']
    support = cv2.resize(plate.astype(np.uint8), HW[::-1], interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    labels, clips = [], []
    paths = [original, T/'coupled1'/key]
    for folder, digest in zip(paths, gallery['hashes'], strict=True):
        meta = read(folder/'complete.json')
        assert meta['request'] == request and meta['tool'] == tool
        assert digest == meta['control_sha256'] == sha(folder/'control.npz')
        with np.load(folder/'control.npz', allow_pickle=False) as data:
            m = data['labels']
            assert m.shape == (65, *HW) and m.dtype == np.uint8 and m.max() == 2
            assert np.array_equal(m[0], target) and not m[64, target].any()
            assert all((m[30:] == v).any(axis=(1, 2)).all() for v in (1, 2))
            labels.append(m)
            if pixels:
                x = data['xor']
                assert x.shape == (65, *HW, 3) and x.dtype == np.uint8 and np.array_equal(x[0], photo)
                np.bitwise_xor.accumulate(x, axis=0, out=x)
                clips.append(x)
    if pixels:
        assert not np.array_equal(*clips)
    evidence = dict(src=src.relative_to(T).as_posix(), identity=gallery['identity'], request=request,
                    folders=[p.relative_to(T).as_posix() for p in paths], controls=gallery['hashes'])
    return photo, target, support, labels, clips, evidence


def movies(kind, row, gallery):
    key = row['key']
    ltx = kind == 'ltx'
    roles = ('planned', 'planned') if ltx else ('seat' if key.endswith('_spoon') else 'old', 'carry')
    files = row['files']
    assert files[0]['raw_sha256'] != files[1]['raw_sha256']
    clips = []
    for i, (record, role) in enumerate(zip(files, roles, strict=True)):
        path = HUB/kind/key/(str(i)+'.mp4')
        assert sha(path) == record['raw_sha256'] and record['case'] == key and record['arm'] == role
        assert record['prompt'] == gallery['prompt'] and record['seed'] == 11
        assert record['frames'] == 65 and record['fps'] == 24
        if ltx:
            assert record['first_sha256'] == gallery['initial'] and len(record['layout_sha256']) == 1
            assert files[0]['layout_sha256'] != files[1]['layout_sha256']
        else:
            assert record['source_sha256'] == gallery['identity'] and record['control_sha256'] == gallery['hashes'][i]
        clips.append(metric.decode(path, (576, 768) if ltx else HW))
    return clips


def aggregate(records, window):
    """Same complete-pair and equal-photo means as metric.summary, which asserts exactly 11 pairs."""
    scores = {k: r['windows'][window] for k, r in records.items()}
    valid = {k: v for k, v in scores.items() if v['delta'] is not None}
    missing = {k: v['reasons'] for k, v in scores.items() if k not in valid}
    assert len(scores) == 10 and all(missing.values())
    out = dict(pairs=len(valid), missing=missing, mean=None, photo_mean=None)
    if not valid:
        return out

    def average(rows):
        means = {a: float(np.mean([r['arms'][a]['beta'] for r in rows])) for a in ARMS.values()}
        means['delta'] = float(np.mean([r['delta'] for r in rows]))
        assert abs(means['coupled1'] - means['original'] - means['delta']) < 1.e-10
        return means

    photos = sorted({k.split('_')[0] for k in valid})
    groups = {p: average([r for k, r in valid.items() if k.split('_')[0] == p]) for p in photos}
    balance = {k: float(np.mean([r[k] for r in groups.values()])) for k in (*ARMS.values(), 'delta')}
    return dict(out, mean=average(list(valid.values())), by_photo=groups, photo_mean=balance,
                positive=sum(r['delta'] > 0 for r in valid.values()), negative=sum(r['delta'] < 0 for r in valid.values()))


def run(kind, folder):
    stamp = manifest()
    plans = index(read(PLAN)['cases'])
    gallery = index(read(HUB/'control/data.json'))
    assert plans.keys() == gallery.keys()
    # Different click scenes can reference the same source photograph.
    photos = {(k.split('_')[0], r['identity']) for k, r in gallery.items()}
    assert len(photos) == len({p for p, _ in photos}) == len({h for _, h in photos}) == 6
    pixels = kind == 'control'
    data = HUB/kind/'data.json'
    data_sha = sha(data)
    if not pixels:
        receipt = read(DEST/'control/complete.json')
        path = DEST/receipt['summary']
        assert sha(path) == receipt['sha256']
        baseline = read(path)
        videos = index(read(data))
        assert baseline['manifest'] == stamp and baseline['cases'].keys() == videos.keys() == gallery.keys()
    save(folder/'inputs.json', dict(manifest=stamp, gallery_sha256=data_sha, slots=ARMS, windows=WINDOWS))
    cases = {}
    for key, row in gallery.items():
        photo, target, support, labels, clips, evidence = controls(plans[key], row, pixels)
        masks = {w: metric.regions(photo, target, support, labels, *ab) for w, ab in WINDOWS.items()}
        if pixels:
            arrays = {w+'_'+name: m for w, (_, _, group) in masks.items() for name, m in group.items()}
            with (folder/(key+'.npz')).open('xb') as f:
                np.savez_compressed(f, **arrays)
        else:
            ref = baseline['cases'][key]
            assert ref['inputs'] == evidence
            for w, (facts, _, _) in masks.items():
                assert facts == ref['windows'][w]['mask'], (key, w)
            clips = movies(kind, videos[key], row)
            evidence['raw_sha256'] = [x['raw_sha256'] for x in videos[key]['files']]
        windows = {}
        for w, ab in WINDOWS.items():
            rec = metric.paired(photo, clips, ab, *masks[w], pixels)
            for field in ('arms', 'observations'):
                if rec[field] is not None:
                    rec[field] = {ARMS[a]: v for a, v in rec[field].items()}
            assert (rec['delta'] is None) == bool(rec['reasons'])
            windows[w] = rec
        cases[key] = dict(inputs=evidence, windows=windows)
        save(folder/(key+'.json'), cases[key])
        print(key, [(w, v['mask']['source_pixels'], v['delta'], v['reasons']) for w, v in windows.items()], flush=True)
        del clips, labels
    overview = {w: aggregate(cases, w) for w in WINDOWS}
    assert stamp == manifest() and data_sha == sha(data)
    result = folder/'summary.json'
    save(result, dict(kind=kind, completed=utc(), manifest=stamp, gallery_sha256=data_sha, slots=ARMS,
                      windows=WINDOWS, cases=cases, summary=overview))
    save(folder.parent/'complete.json', dict(summary=result.relative_to(DEST).as_posix(), sha256=sha(result)))
    print(result, overview['late'], flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 2 and sys.argv[1] in ('control', 'ltx', 'vace')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assert cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
    stage = DEST/sys.argv[1]
    stage.mkdir(parents=True, exist_ok=True)
    assert not (stage/'complete.json').exists(), 'Completed stage is immutable'
    attempt = stage/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    attempt.mkdir()
    save(attempt/'start.json', dict(utc=utc(), kind=sys.argv[1], script=sha(Path(__file__))))
    try:
        run(sys.argv[1], attempt)
    except Exception:
        save(attempt/'failure.json', dict(utc=utc(), traceback=traceback.format_exc()))
        raise
