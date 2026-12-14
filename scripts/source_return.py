"""Paired source-position colour contrast on the frozen development pickups.

    py -3.13 -B scripts/source_return.py freeze
    py -3.13 -B scripts/source_return.py control
    py -3.13 -B scripts/source_return.py ltx
    py -3.13 -B scripts/source_return.py vace

No image registration, model calls, inferred segmentation, movie edits or missing-score imputation.
"""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from math import ceil
import os
from pathlib import Path
import sys
import traceback

sys.dont_write_bytecode = True
for _env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_env] = '1'

import cv2
import numpy as np
from ray_batch import ROOT, T, prior

OUT = ROOT / 'outputs/pickup_contact_20261213'
DEST = T / 'source_return'
LOCK = DEST / 'protocol.json'
SCRIPT = Path(__file__).resolve()
ARMS = ('original', 'ray1')
HW = (480, 640)
WINDOWS = dict(late=[48, 64], final=[64, 64], transition=[40, 40], grasp=[30, 30])
RULES = dict(
    purpose='Development-only chromatic retention on fixed source positions. No identity or success claim.',
    grid_hw=list(HW), arms=list(ARMS), seed=11, frames=65, fps=24,
    windows_zero_based_inclusive=WINDOWS,
    primary='Arithmetic mean of beta over f48..64 on a fixed mask per pair. Report paired ray1 minus original.',
    secondary='f64, f40 and f30 use their own paired masks. Within late, also record beta64 minus beta48.',
    aggregate='Complete pairs only, unweighted pair mean, plus mean of means grouped by source photo. No imputation.',
    exposure='Original target eroded by 3 px. Exclude any nonzero label in either control across the whole '
             'window plus one frame each side, dilated by 5 px. Square kernels in native coordinates.',
    plate='Provided support, nearest-exact to 640x480, eroded by 2 px. Exclude same moving occluders and '
          'target dilated by 5 px. Use 4096 nearest lit donors by Euclidean distance to target, ties row-major.',
    contrast='s=sum(RGB) in 8-bit codes. c=85+255*(RGB-s/3)/max(s,90). P=channel medians of donor c per arm/frame. '
             'd_i=c(photo_i)-P_photo. Include lit exposed sources with ||d_i||>=max(12,2*Q90(||c(photo_D)-P_photo||)).',
    invalid='Lit iff s>=90. Need >=128 donors and >=max(64,ceil(0.20*eroded area)) source pixels. '
            'If either arm has >10% dark pixels in selected source or donors in any scored frame, omit both.',
    metric='r_it=c(frame_it)-P_t. beta_t=sum_i dot(d_i,r_it) / sum_i ||d_i||^2. Signed, unclipped. '
           'Perpendicular residual ||r_t-beta_t*d||_F / ||d||_F and median source/donor luma ratio for context.',
    anchor='Same positions in f0 as reference only. Expect beta=1 on controls. Never normalize by generated f0.',
    raw='Original raw.mp4, no postprocessing. LTX 768x576 area-resampled to 640x480. VACE native. '
        'Visibility comes exclusively from paired control labels. Generated occluders and camera drift unknown.',
)


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def save(p, value):
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def sha(p):
    with p.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def lock_fields():
    rows = prior()
    assert len(rows) == len(set(r['key'] for r in rows)) == 11
    assert len(set(r['src'] for r in rows)) == 6
    roster = []
    for r in rows:
        key = r['key']
        old, new = Path(r['base']), T / 'ray1' / key
        src = Path(r['src'])
        assert src.name == key.split('_')[0] and old.name == key
        roster.append(dict(key=key, src=src.relative_to(T).as_posix(),
                           original=old.relative_to(T).as_posix(), ray1=new.relative_to(T).as_posix(),
                           input=read(src / 'identity.json'),
                           controls=[read(p / 'complete.json')['control_sha256'] for p in [old, new]]))
    # Lock the exact numerical code as well as readable rules before touching any colour or label arrays.
    code = SCRIPT.read_text(encoding='utf-8')
    core = code[code.index('\ndef spread('):code.index('\ndef load_controls(')]
    assert 'def regions(' in core and 'def paired(' in core and 'def summary(' in core
    return dict(rules=RULES, roster=roster, metric_sha256=sha256(core.encode()).hexdigest(),
                numpy=np.__version__, opencv=cv2.__version__)


def spread(mask, radius):
    assert mask.dtype == bool and mask.shape == HW and radius > 0
    return cv2.dilate(mask.astype(np.uint8), np.ones((2*radius+1,)*2, np.uint8)) != 0


def chroma(rgb):
    assert rgb.ndim == 2 and rgb.shape[1] == 3 and rgb.dtype == np.uint8
    a = rgb.astype(np.float64)
    s = a.sum(axis=1, keepdims=True)
    return 85. + 255.*(a - s/3.)/np.maximum(90., s)


def regions(photo, target, support, labels, a, b):
    assert 0 <= a <= b <= 64
    lit = photo.sum(axis=-1) >= 90
    core = ~spread(~target, 3)
    assert core.any()
    nmin = max(64, ceil(.2 * int(core.sum())))
    guards = [spread(m[max(0, a-1):min(65, b+2)].any(axis=0), 5) for m in labels]
    clear = ~(guards[0] | guards[1])
    exposed = core & clear
    eligible = ~spread(~support, 2) & ~spread(target, 5) & clear & lit
    distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ids = np.flatnonzero(eligible)
    ids = ids[np.argsort(distance.ravel()[ids], kind='stable')[:4096]]
    donors = np.zeros(HW, bool)
    donors.ravel()[ids] = True
    assert not np.any(donors & target) and not np.any((donors | exposed) & ~clear)
    facts = dict(target=int(target.sum()), core=int(core.sum()), require_source=nmin,
                 visible_per_arm=[int((core & ~g).sum()) for g in guards], exposed=int(exposed.sum()),
                 exposed_lit=int((exposed & lit).sum()), donor_candidates=int(eligible.sum()), donors=len(ids),
                 donor_distance_px_min_median_max=np.quantile(distance[donors], [0., .5, 1.]).tolist() if len(ids) else None)
    reasons = []
    if facts['exposed'] < nmin:
        reasons.append('too_little_shared_exposure')
    elif facts['exposed_lit'] < nmin:
        reasons.append('source_photo_too_dark')
    selected = np.zeros(HW, bool)
    if len(ids) < 128:
        reasons.append('insufficient_plate_donors')
        facts.update(donor_spread90=None, contrast_threshold=None, source_pixels=None, low_contrast=None)
    else:
        c = chroma(photo[donors])
        p = np.median(c, axis=0)
        q = float(np.quantile(np.linalg.norm(c - p, axis=1), .9))
        cutoff = max(12., 2*q)
        valid = exposed & lit
        keep = np.linalg.norm(chroma(photo[valid]) - p, axis=1) >= cutoff
        selected[valid] = keep
        facts.update(donor_spread90=q, contrast_threshold=cutoff,
                     source_pixels=int(keep.sum()), low_contrast=int((~keep).sum()))
        if facts['exposed_lit'] >= nmin and facts['source_pixels'] < nmin:
            reasons.append('source_plate_low_contrast')
    masks = dict(core=core, exposed=exposed, selected=selected, donors=donors)
    assert all(m.dtype == bool and m.shape == HW for m in masks.values())
    facts['mask_sha256'] = {k: sha256(m.tobytes()).hexdigest() for k, m in masks.items()}
    return facts, reasons, masks


def projection(image, coords, refs, d, energy, frame):
    source, donors = image[coords], image[refs]
    s0, s1 = (float(np.mean(x.sum(axis=1) < 90)) for x in [source, donors])
    rec = dict(frame=frame, source_dark=s0, donor_dark=s1)
    if max(s0, s1) > .10:
        return dict(rec, beta=None, residual=None, luma_ratio=None)
    r = chroma(source) - np.median(chroma(donors), axis=0)
    beta = float((r*d).sum() / energy)
    err = float(np.linalg.norm(r - beta*d) / np.sqrt(energy))
    y = np.array([.2126, .7152, .0722])
    lum = float(np.median(source @ y) / np.median(donors @ y))
    assert np.isfinite([beta, err, lum]).all()
    return dict(rec, beta=beta, residual=err, luma_ratio=lum)


def paired(photo, clips, window, facts, reasons, masks, controls):
    first, last = window
    rec = dict(mask=facts, reasons=list(reasons), arms=None, delta=None, observations=None)
    if reasons:
        return rec
    coords, refs = map(np.nonzero, (masks['selected'], masks['donors']))
    assert len(coords[0]) == facts['source_pixels'] >= facts['require_source']
    assert len(refs[0]) == facts['donors'] >= 128
    d = chroma(photo[coords]) - np.median(chroma(photo[refs]), axis=0)
    energy = float((d*d).sum())
    assert energy >= len(d)*12.**2 - 1e-7
    obs = {}
    for name, clip in zip(ARMS, clips, strict=True):
        anchor = projection(clip[0], coords, refs, d, energy, 0)
        if controls:
            assert abs(anchor['beta'] - 1.) < 1.e-12 and anchor['residual'] < 1.e-12
        seq = [projection(clip[t], coords, refs, d, energy, t) for t in range(first, last+1)]
        obs[name] = dict(anchor=anchor, series=seq)
        if any(x['beta'] is None for x in seq):
            rec['reasons'].append(name + '_dark_frame')
    rec['observations'] = obs
    if rec['reasons']:
        return rec
    rec['arms'] = {}
    for name in ARMS:
        seq = obs[name]['series']
        avg = {k: float(np.mean([x[k] for x in seq])) for k in ('beta', 'residual', 'luma_ratio')}
        rec['arms'][name] = dict(avg, end_minus_start=seq[-1]['beta'] - seq[0]['beta'])
    rec['delta'] = rec['arms']['ray1']['beta'] - rec['arms']['original']['beta']
    return rec


def summary(records, window):
    measured = {k: r['windows'][window] for k, r in records.items() if r['windows'][window]['delta'] is not None}
    missing = {k: r['windows'][window]['reasons'] for k, r in records.items() if k not in measured}
    assert len(records) == 11 and all(missing.values())
    out = dict(pairs=len(measured), missing=missing, mean=None, photo_mean=None)
    if not measured:
        return out
    names = sorted(set(k.split('_')[0] for k in measured))
    def reduce_scores(items):
        means = {arm: float(np.mean([r['arms'][arm]['beta'] for r in items])) for arm in ARMS}
        means['delta'] = float(np.mean([r['delta'] for r in items]))
        assert abs(means['ray1'] - means['original'] - means['delta']) < 1.e-10
        return means
    groups = {n: reduce_scores([r for k, r in measured.items() if k.split('_')[0] == n]) for n in names}
    balance = {key: float(np.mean([r[key] for r in groups.values()])) for key in (*ARMS, 'delta')}
    return dict(out, mean=reduce_scores(list(measured.values())), by_photo=groups, photo_mean=balance,
                positive=sum(r['delta'] > 0 for r in measured.values()), negative=sum(r['delta'] < 0 for r in measured.values()))


def load_controls(row, pixels):
    src = T / row['src']
    assert row['input'] == {f: sha(src / f) for f in ('scene.npz', 'surface.npz')}
    with np.load(src / 'scene.npz', allow_pickle=False) as scene:
        photo, target, plate = (scene[k] for k in ('photo', 'target', 'support'))
    assert photo.shape == (*HW, 3) and photo.dtype == np.uint8
    assert target.shape == HW and plate.shape == (288, 384) and target.dtype == plate.dtype == bool
    assert target.sum() > 100 and plate.sum() > 100
    support = cv2.resize(plate.astype(np.uint8), HW[::-1], interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    trace = read(T / row['ray1'] / 'orientation.json')
    labels, clips = [], []
    for arm, digest, key in zip(ARMS, row['controls'], ('old_sha256', 'new_sha256'), strict=True):
        folder = T / row[arm]
        meta = read(folder / 'complete.json')
        assert meta['request'] == row['input'] and meta['tool'] == row['key'].split('_')[1]
        assert sha(folder / 'motion.npz') == trace[key]
        assert sha(folder / 'control.npz') == digest == meta['control_sha256']
        if arm == 'ray1':
            assert meta['prior_sha256'] == row['controls'][0]
        with np.load(folder / 'control.npz', allow_pickle=False) as data:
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
    assert np.array_equal(labels[0][:31], labels[1][:31])
    if pixels:
        assert np.array_equal(clips[0][:31], clips[1][:31]) and not np.array_equal(clips[0][31:], clips[1][31:])
    return photo, target, support, labels, clips


def decode(path, hw):
    flags = [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE]
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, flags)
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_N_THREADS) == 1, path
    try:
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 65 and cap.get(cv2.CAP_PROP_FPS) == 24.
        movie = np.empty((65, *HW, 3), np.uint8)
        for i in range(65):
            ok, image = cap.read()
            assert ok and image.shape == (*hw, 3) and image.dtype == np.uint8, (path, i)
            assert abs(cap.get(cv2.CAP_PROP_POS_MSEC)-i*1000/24) < 1., (path, i)
            if hw != HW:
                assert hw == (576, 768)
                image = cv2.resize(image, HW[::-1], interpolation=cv2.INTER_AREA)
            movie[i] = image[..., ::-1]
        assert not cap.read()[0]
    finally:
        cap.release()
    return movie


def raw_pair(row, kind, photo):
    key = row['key']
    if kind == 'ltx':
        tags = ['ltx_extra' if key.endswith('_spoon') else 'ltx_transfer', 'ltx_ray']
        arms = ['planned', 'planned']
        hw = (576, 768)
    else:
        assert kind == 'vace'
        tags = ['vace_ray', 'vace_ray']
        arms = ['old', 'ray']
        hw = HW
        settings = read(OUT / 'vace_ray/settings.json')
        assert settings['protocol'] == sha(OUT / 'vace_ray_input/protocol.json')
        assert settings['script'] == sha(ROOT / 'scripts/run_ray_vace.py')
        assert settings['settings']['seed'] == 11
        completed = read(OUT / 'vace_ray/finished.json')
        assert len(completed) == 22
    files, records, evidence = [], [], []
    for arm, tag, digest in zip(arms, tags, row['controls'], strict=True):
        path = OUT / tag / arm / key / '11' / 'raw.mp4'
        rec = read(path.with_name('complete.json'))
        inputs = OUT / (tag + '_input')
        proto = read(inputs / 'protocol.json')
        assert rec['case'] == key and rec['arm'] == arm and rec['seed'] == 11
        assert rec['frames'] == 65 and rec['fps'] == 24 and sha(path) == rec['raw_sha256']
        if kind == 'ltx':
            spec, = [s for s in proto['cases'] if s['key'] == key]
            assert spec['archive' if tag == 'ltx_transfer' else 'condition_sha'] == digest
            assert (rec['height'], rec['width']) == hw
            assert sha(inputs / key / 'first.png') == spec['first_sha256'] == rec['first_sha256']
            assert sha(inputs / key / 'planned.mp4') == spec['control']['sha256']
            assert rec['layout_sha256'] == [spec['control']['sha256']]
        else:
            spec, = [s for s in proto['pairs'] if s['key'] == key]
            assert rec in completed and sha(inputs / arm / (key + '.npz')) == spec[arm] == digest == rec['control_sha256']
            assert spec['source'] == rec['source_sha256'] == sha256(photo.tobytes()).hexdigest()
        assert spec['prompt'] == rec['prompt']
        evidence.append(dict(file=path.relative_to(ROOT).as_posix(), raw_sha256=rec['raw_sha256'],
                             receipt_sha256=sha(path.with_name('complete.json')), input_sha256=sha(inputs / 'protocol.json')))
        records.append(rec)
        files.append(path)
    assert records[0]['prompt'] == records[1]['prompt']
    if kind == 'ltx':
        assert records[0]['first_sha256'] == records[1]['first_sha256']
        assert records[0]['layout_sha256'] != records[1]['layout_sha256']
    return [decode(p, hw) for p in files], evidence


def run(kind, protocol, folder):
    controls = kind == 'control'
    if not controls:
        receipt = read(DEST / 'control/complete.json')
        p = DEST / receipt['summary']
        assert sha(p) == receipt['sha256'] and receipt['lock'] == sha(LOCK)
        baseline = read(p)['cases']
    records = {}
    for row in protocol['roster']:
        key = row['key']
        photo, target, support, labels, clips = load_controls(row, controls)
        masks = {name: regions(photo, target, support, labels, *ab) for name, ab in WINDOWS.items()}
        if controls:
            arrays = {name+'_'+k: m for name, (_, _, group) in masks.items() for k, m in group.items()}
            with (folder / (key + '.npz')).open('xb') as f:
                np.savez_compressed(f, **arrays)
            evidence = row['controls']
        else:
            for name, (facts, _, _) in masks.items():
                assert facts == baseline[key]['windows'][name]['mask'], (key, name)
            clips, evidence = raw_pair(row, kind, photo)
        results = {name: paired(photo, clips, ab, *masks[name], controls) for name, ab in WINDOWS.items()}
        rec = dict(inputs=evidence, windows=results)
        records[key] = rec
        save(folder / (key + '.json'), rec)
        print(key, [(k, v['delta'], v['reasons']) for k, v in results.items()], flush=True)
        del clips, labels
    overview = {name: summary(records, name) for name in WINDOWS}
    path = folder / 'summary.json'
    save(path, dict(kind=kind, lock=sha(LOCK), script=sha(SCRIPT), completed=utc(), cases=records, summary=overview))
    save(folder.parent / 'complete.json', dict(summary=path.relative_to(DEST).as_posix(), sha256=sha(path), lock=sha(LOCK)))
    print('late', overview['late'], flush=True)


if __name__ == '__main__':
    assert __debug__
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assert cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('freeze', 'control', 'ltx', 'vace'))
    job = parser.parse_args().kind
    registered = lock_fields()
    if job == 'freeze':
        DEST.mkdir()
        save(LOCK, dict(registered, frozen=utc(), script_sha256=sha(SCRIPT)))
        print(LOCK, sha(LOCK), flush=True)
    else:
        protocol = read(LOCK)
        assert all(protocol[k] == v for k, v in registered.items()), 'Rules, numerical code, roster or inputs have changed'
        stage = DEST / job
        stage.mkdir(exist_ok=True)
        assert not (stage / 'complete.json').exists(), 'Existing completed run is immutable'
        attempt = stage / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        attempt.mkdir()
        save(attempt / 'start.json', dict(utc=utc(), kind=job, lock=sha(LOCK), script=sha(SCRIPT)))
        try:
            run(job, protocol, attempt)
        except Exception:
            save(attempt / 'failure.json', dict(utc=utc(), traceback=traceback.format_exc()))
            raise

