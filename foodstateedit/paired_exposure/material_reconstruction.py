"""Visible-material construction for removal, using source RGB and SAM3 masks.

The paired change mask locates the action, not the identity of every removed
pixel. Class masks distinguish the requested ingredient from retained food.
Unknown support is estimated from visible retained-food contours; this is a
hypothesis, not recovered hidden geometry or ground truth.
"""
import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter


def dilate(mask, radius):
    radius = max(1, int(round(radius)))
    return cv2.dilate(mask.astype('uint8'), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius*2+1, radius*2+1))) > 0


def convex(mask):
    y, x = np.nonzero(mask)
    out = np.zeros(mask.shape, 'uint8')
    if len(x) >= 3:
        cv2.fillConvexPoly(out, cv2.convexHull(np.c_[x, y].astype('int32')), 1)
    return out.astype(bool)


def identify(masks, removed):
    """Find the ingredient whose observed area is most covered by the action."""
    records = []
    for name, m in masks.items():
        if name in ('plate', 'food') or m.sum() < 250:
            continue
        overlap = int((m & removed).sum())
        coverage = overlap / m.sum()
        # Coverage alone selects tiny false positives. Reward explained action.
        score = coverage**2 * np.sqrt(overlap / max(removed.sum(), 1))
        records.append(dict(name=name, pixels=int(m.sum()), overlap=overlap,
                            coverage=float(coverage), score=float(score)))
    records.sort(key=lambda r: r['score'], reverse=True)
    recognized = records and records[0]['coverage'] >= .65
    target_name = records[0]['name'] if recognized else 'selected topping'
    target = masks[target_name] if recognized else removed.copy()
    candidates = records[1:] if recognized else records
    retained_names = [r['name'] for r in candidates
        if (masks[r['name']] & ~target).sum() > 700
        and (masks[r['name']] & target).sum() / r['pixels'] < .45]
    retained = np.zeros(removed.shape, bool)
    for name in retained_names:
        retained |= masks[name]
    if not recognized:
        target &= ~retained
    retained |= masks['food'] & ~dilate(target, 8)
    retained &= ~dilate(target, 2)
    return target_name, target, retained_names, retained, records


def plate_field(source, sample):
    """Smooth illumination from spatially distributed, visible plate samples."""
    h, w = sample.shape
    points, values = [], []
    step = max(12, round(max(h, w)/40))
    for y in range(0, h, step):
        for x in range(0, w, step):
            m = sample[y:y+step, x:x+step]
            if m.sum() < .3 * step**2:
                continue
            yy, xx = np.nonzero(m)
            points.append([(x+xx.mean())/w, (y+yy.mean())/h])
            values.append(np.median(source[y:y+step, x:x+step][m], axis=0))
    xy, rgb = np.asarray(points), np.asarray(values)
    basis = lambda q: np.c_[np.ones(len(q)), q, q[:, 0]**2, q[:, 0]*q[:, 1], q[:, 1]**2]
    keep = np.ones(len(xy), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(basis(xy[keep]), rgb[keep], rcond=None)[0]
        err = np.abs(basis(xy) @ coef-rgb).mean(1)
        keep = err < max(12, np.quantile(err[keep], .9))
    field = RBFInterpolator(xy[keep], rgb[keep], kernel='thin_plate_spline', smoothing=.002)
    hh, ww = h//4, w//4
    y, x = np.mgrid[:hh, :ww]
    low = field(np.c_[x.ravel()/ww, y.ravel()/hh]).reshape(hh, ww, 3)
    image = cv2.resize(low.astype('float32'), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(image, 0, 255), dict(plate_samples=len(xy), plate_inliers=int(keep.sum()))


def quilt(source, donor, fill, coarse, seed=11):
    """Source texture patches, matched to already known overlap and coarse color."""
    h, w = donor.shape
    rng = np.random.default_rng(seed)
    size, stride = 48, 28
    donor = donor & ~fill
    coverage = cv2.boxFilter(donor.astype('float32'), -1, (size, size))
    valid = coverage > .85
    valid[:size//2] = False; valid[-size//2:] = False
    valid[:, :size//2] = False; valid[:, -size//2:] = False
    if valid.sum() < 20:
        valid = (coverage > .60) & donor
        valid[:size//2] = False; valid[-size//2:] = False
        valid[:, :size//2] = False; valid[:, -size//2:] = False
    ys, xs = np.nonzero(valid)
    ids = rng.choice(len(xs), min(160, len(xs)), replace=False)
    patches = np.array([source[y-size//2:y+size//2, x-size//2:x+size//2]
                        for y, x in zip(ys[ids], xs[ids])], dtype='float32')
    material = np.array([donor[y-size//2:y+size//2, x-size//2:x+size//2]
                         for y, x in zip(ys[ids], xs[ids])])
    out = coarse.astype('float32').copy()
    known = ~fill
    fy, fx = np.nonzero(fill)
    window = np.maximum(.01, np.outer(np.hanning(size), np.hanning(size)))
    accum, weight = np.zeros_like(out), np.zeros((h, w), 'float32')
    for y in range(max(0, fy.min()-size//2), min(h-size+1, fy.max()+1), stride):
        for x in range(max(0, fx.min()-size//2), min(w-size+1, fx.max()+1), stride):
            sl = np.s_[y:y+size, x:x+size]
            if not fill[sl].any():
                continue
            observed = known[sl]
            err = ((patches-out[sl])**2).mean(3)
            scores = (err * observed[None]).sum((1, 2)) / max(observed.sum(), 1)
            scores += .08 * ((patches.mean((1, 2))-coarse[sl].mean((0, 1)))**2).mean(1)
            best = np.argsort(scores)[:min(3, len(scores))]
            idx = rng.choice(best)
            ww = window * material[idx] * fill[sl]
            accum[sl] += patches[idx] * ww[..., None]
            weight[sl] += ww
            ready = weight[sl] > .001
            out[sl][ready] = accum[sl][ready]/weight[sl][ready, None]
            known[sl] |= ready
    return out, dict(donor_patch_count=len(patches), synthesized_texture_pixels=int((weight > .001).sum()))


def place_instances(source, plate, hidden, retained, instances, seed=11, complete_silhouettes=False):
    """Place visible instance donors behind retained food; masks can be occluded.

    Optional convex completion is a geometric ablation, not true amodal recovery.
    """
    rng = np.random.default_rng(seed)
    h, w = hidden.shape
    donors = []
    for mask in instances:
        # Reject detections contaminated by the action, before extracting RGB.
        m = mask & retained
        if m.sum() < 180 or m.sum() < .85*mask.sum():
            continue
        if any((m & other).sum()/max((m | other).sum(), 1) > .65 for other in donors):
            continue
        donors.append(m)
    result = plate.copy().astype('float32')
    occupied = retained.copy()
    placements = []
    allowed = dilate(hidden, 6)
    prepared = []
    for donor in donors:
        yy, xx = np.nonzero(donor)
        box = np.s_[yy.min():yy.max()+1, xx.min():xx.max()+1]
        original = donor[box]
        patch = source[box].copy()
        shape = original
        if complete_silhouettes:
            shape = convex(original)
            indices = distance_transform_edt(~original, return_distances=False, return_indices=True)
            # RGB must come from this donor's visible material, never the occluder.
            patch[shape & ~original] = patch[indices[0], indices[1]][shape & ~original]
        prepared.append((patch, shape.astype('float32')))
    for _ in range(50):
        gap = hidden & ~occupied
        if gap.sum() < 150 or not donors:
            break
        depth = distance_transform_edt(gap)
        y, x = np.unravel_index(depth.argmax(), depth.shape)
        candidates = []
        for j, (patch, m) in enumerate(prepared):
            # Keep the original scale and silhouette. Coordinates are image-space.
            ph, pw = m.shape
            top, left = int(y-ph/2), int(x-pw/2)
            if top < 0 or left < 0 or top+ph > h or left+pw > w:
                continue
            dest = np.s_[top:top+ph, left:left+pw]
            exposed = (m > .5) & ~retained[dest]
            good = int((exposed & hidden[dest]).sum())
            spill = int((exposed & ~allowed[dest]).sum())
            score = good - 3*spill
            candidates.append((score, j, dest, patch, m))
        if not candidates:
            break
        candidates.sort(key=lambda x: x[0], reverse=True)
        score, j, dest, patch, m = candidates[0]
        if score < 100:
            break
        alpha = np.clip(distance_transform_edt(m > .5)/1.5, 0, 1)
        alpha *= ~retained[dest]
        result[dest] = result[dest]*(1-alpha[..., None]) + patch*alpha[..., None]
        occupied[dest] |= m > .5
        placements.append(dict(donor=j, y=int(y), x=int(x), filled=int((m > .5).sum())))
    return result, dict(whole_donors=len(donors), placements=placements,
                       donor_silhouettes_completed=complete_silhouettes,
                       completed_donor_pixels=int(sum((m > .5).sum()-donor.sum() for (_, m), donor in zip(prepared, donors))),
                       uncovered_hidden_pixels=int((hidden & ~occupied).sum()))


def construct(source, operation, removed, masks, lama, instances=None, complete_silhouettes=False):
    scale = max(operation.shape)/1024
    target_name, target, retained_names, retained, records = identify(masks, removed)
    # The paired mask can contain moved retained food. Preserve visible evidence.
    food = masks['food'] | target | retained
    plate = masks['plate']
    support = convex(plate | food)
    envelope = dilate(operation, 32*scale) & support
    domain = envelope & ~retained
    sat = (source.max(2).astype(float)-source.min(2))/np.maximum(source.max(2), 1)
    sample = plate & ~dilate(food, 20*scale) & ~dilate(operation, 24*scale) & (sat < .25)
    field, audit = plate_field(source, sample)
    underlying = np.zeros(operation.shape, bool)
    texture_names = []
    for name in retained_names:
        m = masks[name] & ~dilate(target, 4)
        hull = convex(m)
        hidden = hull & domain & dilate(target, 8)
        if hidden.sum() > 600:
            underlying |= hidden
            texture_names.append(name)
    # Soft transitions are only between hypothesized materials, not into source food.
    proposal = field.copy()
    texture_audit = {}
    if underlying.any():
        if instances is None:
            textured, texture_audit = quilt(source, retained, underlying, lama)
            a = np.clip(distance_transform_edt(underlying)/4, 0, 1)
            proposal = proposal*(1-a[..., None]) + textured*a[..., None]
        else:
            donors = [m for name in texture_names for m in instances.get(name, [])]
            coarse = field.copy()
            coarse[underlying] = lama[underlying]
            proposal, texture_audit = place_instances(source, coarse, underlying, retained, donors,
                                                      complete_silhouettes=complete_silhouettes)
            texture_audit['uncovered_material_prior'] = 'LaMa within inferred food support'
    proposal[retained] = source[retained]
    # Feather only in the outside skirt; do not solve Poisson across old shadows.
    alpha = np.clip(distance_transform_edt(envelope)/(24*scale), 0, 1)
    alpha[retained] = 0
    initial = source*(1-alpha[..., None]) + proposal*alpha[..., None]
    initial = np.clip(initial, 0, 255).astype('uint8')
    remain = ', '.join(retained_names) or 'the remaining food'
    texture = ', '.join(texture_names)
    prompt = (f'A realistic photograph of the same plate, containing only {remain}. '
        f'The {target_name} has been completely removed. '
        'Outside the remaining food, the ceramic plate has continuous illumination. ')
    if texture:
        prompt += (f'Where the removed ingredient covered {texture}, reconstruct the same underlying '
                   f'{texture} with intact natural shapes and texture. Maintain the food coverage there; '
                   'do not replace the food bed with bare plate. ')
    prompt += ('Preserve the existing food shapes, viewpoint, plate rim and background. '
               'Repair texture and local contact shadows; no new ingredients, no hand or utensil.')
    audit.update(target=target_name, retained=retained_names, target_candidates=records,
        exposed_food=texture_names, texture_pixels=int(underlying.sum()),
        retained_protected_pixels=int((retained & operation).sum()),
        domain_pixels=int(domain.sum()), expanded_pixels=int((domain & ~operation).sum()),
        texture_method='whole_instances' if instances is not None else 'patch_quilting',
        after_rgb_loaded=False, **texture_audit)
    return dict(initial=initial, plate=np.clip(field, 0, 255).astype('uint8'),
                domain=domain, retained=retained, texture=underlying, target=target,
                prompt=prompt, negative=f'{target_name}, extra food, black smudge, blurry food, hand, utensil, text',
                metadata=audit)
