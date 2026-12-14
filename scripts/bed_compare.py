"""Single-CPU comparison on the six pre-rendered fork receivers, never on a decoded model video."""
from bed_samples import (BED, ROOT, T, cv2, np, npz, read, sha, save, run, tile, write_npz,
                         Path, argparse)
from scipy.ndimage import distance_transform_edt

SOURCE = BED/'observed2'
Y = np.array([.2126, .7152, .0722])
PROTOCOL = dict(
    sample='Six development photographs, one existing ray1 fork control each. No generated videos.',
    region='Only the original native target pixels may differ. Freeze all other RGB, geometry, tool and material fields.',
    edge='For every horizontal and vertical four-pixel run out2,out,in,in2, report the central absolute '
         'luma jump, mean absolute second difference of the two central samples, and maximum local overshoot '
         'outside the interval of the two immediate neighbours. Luma in 8-bit codes, no thresholds for success.',
    texture='RMS of Y - Gaussian(1.5) and Gaussian(1.5) - Gaussian(5) over target at least 6 px inside. '
            'Reference is normalized masking on active, low-height, colour-compatible exterior donors. '
            'Distance from reference has no calibrated interpretation. Real material edges need not be smooth.',
    honesty='Hidden support has no ground truth. Inspect crops, do not use the seam statistic alone to choose a model.',
)


def metrics(image, target, donors, exposed):
    def blur(arr, sigma):
        return cv2.GaussianBlur(arr, (0,0), sigma)
    def stats(x):
        assert x.ndim == 1 and x.size > 20 and np.isfinite(x).all()
        return dict(mean=float(x.mean()), median=float(np.median(x)), p90=float(np.quantile(x, .9)))
    y = image.astype(float) @ Y
    assert y.shape == target.shape == donors.shape and not np.any(target & donors)
    rows = []
    for k in range(4):
        m = np.rot90(target, k)
        val = np.rot90(y, k)
        r, s = np.nonzero(~m[:, :-3] & ~m[:, 1:-2] & m[:, 2:-1] & m[:, 3:])
        rows.append(np.stack([val[r,s+j] for j in range(4)], axis=1))
    a, b, c, d = np.vstack(rows).T
    jump = abs(c-b)
    bend = .5*(abs(2*b-a-c) + abs(2*c-b-d))
    excess = np.maximum.reduce([b-np.maximum(a,c), np.minimum(a,c)-b, c-np.maximum(b,d), np.minimum(b,d)-c, np.zeros_like(a)])
    core = distance_transform_edt(target) >= 6
    assert core.sum() >= 100
    def rms(x):
        return float(np.sqrt((x*x).mean()))
    def energy(luma, valid, active):
        signals = [luma[active]]
        for s in [1.5, 5.]:
            w = blur(valid.astype(float), s)[active]
            assert w.min() > 0.
            signals.append(blur(luma*valid, s)[active] / w)
        return dict(fine_RMS=rms(signals[0]-signals[1]), mid_RMS=rms(signals[1]-signals[2]))
    return dict(edges=len(a), edge_jump=stats(jump), edge_bend=stats(bend), edge_overshoot=stats(excess),
                core=int(core.sum()), inside=energy(y, target, core),
                donor=int(donors.sum()), reference=energy(exposed @ Y, donors, donors))


def compare(row, folder):
    from bed_receiver import complete_receiver, observations
    key = row['key']
    identity = read(SOURCE/'summary.json')['cases'][key]
    archive = SOURCE / (key+'.npz')
    assert identity['archive'] == sha(archive)
    assert identity['control'] == read(T/'ray1'/key/'complete.json')['control_sha256']
    cam = npz(archive)
    state = {k:cam[k] for k in ('intrinsics','T_plate','original_depth','after_depth')}
    plate = cam['plate_donors']
    src = cam['high']
    mask = cam['target']
    old = cam['clean']
    for x in cam.values():
        x.setflags(write=False)
    new, params = complete_receiver(cam, state, plate)
    assert new.dtype == old.dtype == np.float32 and new.shape == old.shape == src.shape
    assert np.array_equal(new[~mask], old[~mask]) and np.isfinite(new).all() and new.min() >= 0 and new.max() <= 255
    changed = np.any(new != old, axis=2)
    assert np.any(changed) and not np.any(changed & ~mask)
    obs = observations(cam, state, plate)
    donors, light = obs['trusted'], obs['exposed']
    checks = [metrics(z, mask, donors, light) for z in (old, new)]
    assert checks[0]['reference'] == checks[1]['reference']
    box = tile([src, old, new], mask, ['原照片', '原底图 · ray1 叉取', '新底图 · 未加动态影子'], folder/(key+'.png'))
    assert box == identity['reference_crop_xywh']
    result = folder/(key+'.npz')
    write_npz(result, dict(target=mask, donor=donors, clean=new))
    info = dict(key=key, archive=sha(result), inputs=identity, changed=int(changed.sum()),
                outside_changed=int((changed & ~mask).sum()), delta_l1=float(abs(new[mask]-old[mask]).mean()),
                params=params, old=checks[0], new=checks[1])
    print(key, 'delta_l1', round(info['delta_l1'], 4), 'outside', info['outside_changed'], flush=True)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    tag = parser.parse_args().tag
    assert tag.isalnum()
    if tag == 'protocol':
        save(BED/'protocol.json', dict(PROTOCOL, metrics_sha256=sha(Path(__file__)), source=sha(SOURCE/'summary.json')))
    else:
        assert read(BED/'protocol.json') == dict(PROTOCOL, metrics_sha256=sha(Path(__file__)), source=sha(SOURCE/'summary.json'))
        def execute(row, folder):
            if not (folder/'method.json').exists():
                code = ROOT/'scripts/bed_receiver.py'
                save(folder/'method.json', dict(sha256=sha(code), protocol=sha(BED/'protocol.json')))
                with (folder/'bed_receiver.py.txt').open('xb') as f:
                    f.write(code.read_bytes())
            return compare(row, folder)
        run(BED/tag, execute)

