"""Photometrically aligned paired evaluation for reverse-addition removal pairs.

The "after" scan of a Nutrition5k reverse-addition pair is a different exposure
from the "before" scan. Methods operate in the before photometry, so comparing
them to the raw after pixels mixes method error with scan-to-scan exposure
change. Here the after scan is mapped into the before photometry with a
per-channel affine model fitted on pixels that the edit did not touch, and all
interior metrics are computed against that aligned truth.

Two fits are reported:
  global  every stable pixel outside the dilated operation domain;
  ring    stable pixels in a 16..64 px (per 640 px) ring around the domain, which
          also absorbs smooth local illumination differences.
Stable pixels exclude any pixel whose before/after difference is an outlier
(other moved items, the removed item's cast shadow outside the mask).
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.color import rgb2lab, deltaE_ciede2000


def _scale(shape):
    return max(shape[:2]) / 640.


def stable_pixels(before, after, operation, margin=6.):
    """Pixels away from the operation whose scan-to-scan change is not an outlier."""
    s = _scale(operation.shape)
    away = distance_transform_edt(~operation) > margin * s
    diff = np.abs(before.astype(float) - after.astype(float)).mean(2)
    med = np.median(diff[away])
    mad = np.median(np.abs(diff[away] - med)) + 1e-6
    return away & (diff < med + 6 * 1.4826 * mad)


def fit_affine(before, after, sample):
    """Per-channel after = a*before + b on sample pixels; returns (a, b) arrays."""
    a, b = np.ones(3), np.zeros(3)
    x_all, y_all = before[sample].astype(float), after[sample].astype(float)
    for c in range(3):
        x, y = x_all[:, c], y_all[:, c]
        keep = np.ones(len(x), bool)
        for _ in range(4):  # trimmed least squares
            A = np.c_[x[keep], np.ones(keep.sum())]
            coef = np.linalg.lstsq(A, y[keep], rcond=None)[0]
            r = np.abs(coef[0] * x + coef[1] - y)
            keep = r <= max(np.quantile(r[keep], .9), 1.)
        a[c], b[c] = coef
    return a, b


def align_after(before, after, operation, mode='ring'):
    """Map the after scan into the before photometry; returns (aligned, record)."""
    s = _scale(operation.shape)
    stable = stable_pixels(before, after, operation)
    if mode == 'ring':
        d = distance_transform_edt(~operation)
        sample = stable & (d > 16 * s) & (d < 64 * s)
        if sample.sum() < 2000:
            sample = stable
    elif mode == 'global':
        sample = stable
    else:
        raise ValueError(mode)
    a, b = fit_affine(before, after, sample)
    aligned = np.clip((after.astype(float) - b) / a, 0, 255)
    check = stable & ~sample if (stable & ~sample).sum() > 500 else stable
    record = dict(mode=mode, gain=a.tolist(), offset=b.tolist(), samples=int(sample.sum()),
                  stable_mae_raw=float(np.abs(before.astype(float) - after.astype(float)).mean(2)[check].mean()),
                  stable_mae_aligned=float(np.abs(before.astype(float) - aligned).mean(2)[check].mean()))
    return aligned, record


def regions(operation):
    s = _scale(operation.shape)
    d = distance_transform_edt(operation)
    return dict(band=operation & (d <= 8 * s), core=d > 16 * s, all=operation)


def _crop(operation, pad):
    y, x = np.nonzero(operation)
    return (slice(max(0, y.min() - pad), y.max() + pad + 1), slice(max(0, x.min() - pad), x.max() + pad + 1))


def metrics(image, truth, operation, removed=None, source=None):
    """Interior fidelity against an (aligned) truth; source-like refill fraction."""
    s = _scale(operation.shape)
    r = regions(operation)
    box = _crop(operation, int(24 * s))  # all statistics are local; crop for speed
    image, truth, operation = image[box], truth[box], operation[box]
    removed = None if removed is None else removed[box]
    source = None if source is None else source[box]
    r = {name: region[box] for name, region in r.items()}
    a, b = image.astype(float), truth.astype(float)
    hp = lambda z: z - gaussian_filter(z, (3 * s, 3 * s, 0))
    lab_a, lab_b = rgb2lab(np.clip(a, 0, 255) / 255.), rgb2lab(np.clip(b, 0, 255) / 255.)
    de = np.zeros(operation.shape)
    de[operation] = deltaE_ciede2000(lab_a[operation], lab_b[operation])
    highpass_error = np.abs(hp(a) - hp(b)).mean(2)
    lo = lambda z: gaussian_filter(z, (4 * s, 4 * s, 0))
    lowpass_error = np.abs(lo(a) - lo(b)).mean(2)
    out = {}
    for name, m in r.items():
        if not m.any():
            continue
        out[f'{name}_rgb_mae'] = float(np.abs(a - b).mean(2)[m].mean())
        out[f'{name}_de00'] = float(de[m].mean())
        out[f'{name}_highpass_mae'] = float(highpass_error[m].mean())
        out[f'{name}_lowpass_mae'] = float(lowpass_error[m].mean())
    if removed is not None and source is not None:
        # Pixels inside the removed footprint that still look like the removed
        # item (close to source, far from truth): a refill / residue indicator.
        m = removed & operation
        if m.any():
            lab_s = rgb2lab(source[m].astype(float)[None] / 255.)[0]
            near_src = deltaE_ciede2000(lab_a[m], lab_s) < 10
            out['source_like_fraction'] = float((near_src & (de[m] > 15)).mean())
        else:
            out['source_like_fraction'] = None
    return out
