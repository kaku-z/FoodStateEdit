"""Known-image-coordinate unit check on the same 22 rendered controls, without generated video."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from track_residual import (T, ROOT, ARMS, DEST, np, cv2, read, sha, load, as_gray, boundary, distribution, NORM)
from surface_trace import SHIFTS


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    assert args.out.resolve().parent == DEST.resolve() and args.out.suffix == '.json' and not args.out.exists()
    inputs = read(T/'surface_trace/controls.json')['cases']
    assert len(inputs) == 11
    rows = []
    for key, case in inputs.items():
        old = T/('cross/equilibrium4' if key.endswith('_spoon') else 'grid1')/key
        for arm, folder in zip(ARMS, (old, T/'ray1'/key), strict=True):
            path = folder/'control.npz'
            assert sha(path) == case['hashes'][arm]['control']
            data = load(path)
            clip = data['xor']
            assert clip.shape == (65, 480, 640, 3) and clip.dtype == np.uint8
            np.bitwise_xor.accumulate(clip, axis=0, out=clip)
            for t in (30, 47, 64):
                g = cv2.GaussianBlur(as_gray(clip[t]).astype('float32'), (0, 0), .65)
                for shift in SHIFTS:
                    # Integer coordinate offsets only. All sampled profile pixels lie >=2 px from the border.
                    b = np.roll(g, tuple(shift[::-1]), axis=(0, 1))
                    for kind, name in [(1, 'food'), (2, 'tool')]:
                        fit = boundary(data['labels'][t], g, b, kind)
                        row = dict(key=key, arm=arm, frame=t, object=name, shift=shift.tolist(), error=None)
                        if fit['offset'] is not None:
                            expected = shift if fit['rank'] == 2 else np.array([shift@fit['direction']])
                            row.update(rank=fit['rank'], error=float(NORM(fit['offset']-expected)))
                            if not shift.any():
                                assert row['error'] < 1.e-8
                        else:
                            row['unmeasurable'] = fit['reason']
                        rows.append(row)
    assert len(rows) == 22*3*9*2
    summary = {}
    for name in ('food', 'tool'):
        for r in (0, 1, 2):
            subset = [q for q in rows if q['object'] == name and max(map(abs, q['shift'])) == r]
            values = {str(d)+'d': distribution([q['error'] for q in subset if q['error'] is not None
                                                and q['rank'] == d]) for d in (1, 2)}
            values.update(possible=len(subset), missing=sum(q['error'] is None for q in subset))
            summary[name+'_'+str(r)] = values
    record = dict(type='known image coordinate offsets on existing control frames only', data=rows, summary=summary,
                  estimator=sha(ROOT/'scripts/track_residual.py'), script=sha(Path(__file__)))
    DEST.mkdir(exist_ok=True)
    with args.out.open('x', encoding='utf8') as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print(summary)


if __name__ == '__main__':
    main()
