"""Video conditioning aligned with the VACE latent grid, and a reprojected rigid known layer.

Why (docs/FIRST_BITE_VIDEO_V2_PLAN_20261103.md):

* Wan's causal VAE encodes frame 0 alone and every later run of 4 frames into
  one latent frame (49 frames -> 13 latents: [0], [1-4], ..., [45-48]).
* The installed GeoEdit/DiffSynth VACE resizes the per-frame generation mask
  to (n+3)//4 latent frames with ``nearest-exact``. Latent j therefore reads
  the mask of a single frame s_j; for 49 frames s = 1,5,9,13,16,...,43,47.
  Frame 0 and frame 48 are never read, and for j = 1..3 the frame read lies in
  the next group. The "known first/last frame" marks of the r9 video pilot
  were lost this way (scripts/diagnose_video_endpoint_masks.py).

This module does not change the backend. It writes per-frame masks such that,
whatever frame nearest-exact picks, the mask it reads covers every pixel that
must be generated anywhere in that latent's group ("conservative alignment"),
and it holds the first 5 and last 4 frames still so latents 0, 1 and 12 are
entirely known.

The rigid known layer (arm K) transfers the endpoint image's utensil and,
after detachment, carried-load pixels to every motion frame by reprojection
through the planned rigid pose: a pixel of frame f with rendered depth d is
lifted to 3D, moved by poses[-1] @ inv(poses[f]) and projected into the final
image; it is accepted only if the final render sees the same surface there
(same class, depth within tolerance). This is what keeps a thin metal utensil
from vanishing: those pixels are given, not generated.

Pure numpy/scipy; no model dependency.
"""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial.transform import Rotation, Slerp


# ------------------------------------------------------------ latent grid
def latent_groups(n):
    """Frames encoded into each latent frame by Wan's causal VAE (n = 4k+1)."""
    if n < 1 or (n - 1) % 4:
        raise ValueError('frame count must be 4k+1')
    return [[0]] + [list(range(4 * j - 3, 4 * j + 1)) for j in range(1, (n - 1) // 4 + 1)]


def nearest_exact_ids(n, m=None):
    """Frame index each latent frame reads under torch nearest-exact resize n -> m.

    torch: src = floor((dst + 0.5) * in/out), clamped. The infer stage of the
    runner re-derives this with the backend's own torch before any GPU work.
    """
    m = (n + 3) // 4 if m is None else m
    scale = n / m
    return [min(int(np.floor((j + .5) * scale)), n - 1) for j in range(m)]


def required_holds(n):
    """Smallest still runs at both ends that make the first and last latents fully known.

    Latent 0 (frame 0) reads frame s_0, which belongs to group 1 for n > 1, so
    groups 0 and 1 must both be known; the last latent reads a frame of the
    last group, so that whole group must be known.
    """
    groups, ids = latent_groups(n), nearest_exact_ids(n)
    owner = {f: j for j, G in enumerate(groups) for f in G}
    start_groups = {0, owner[ids[0]]}
    hold_start = max(max(groups[j]) for j in start_groups) + 1
    end_groups = {len(groups) - 1, owner[ids[-1]]}
    hold_end = n - min(min(groups[j]) for j in end_groups)
    return hold_start, hold_end


def align_generate(generate):
    """Conservative per-frame masks for nearest-exact latent sampling.

    out[f] = union of generate over f's own group, plus, if latent j samples
    frame f, the union over group j. Guarantees out >= generate and
    out[s_j] >= union(group j) for every latent j.
    """
    g = np.asarray(generate, bool)
    n = len(g)
    groups, ids = latent_groups(n), nearest_exact_ids(n)
    unions = [g[G].any(0) for G in groups]
    owner = np.empty(n, int)
    for j, G in enumerate(groups):
        owner[G] = j
    out = np.stack([unions[owner[f]].copy() for f in range(n)])
    for j, s in enumerate(ids):
        out[s] |= unions[j]
    return out


def alignment_report(generate_frame, generate_model):
    """Validity check V1: nothing that must be generated is read as known."""
    g, m = np.asarray(generate_frame, bool), np.asarray(generate_model, bool)
    groups, ids = latent_groups(len(g)), nearest_exact_ids(len(g))
    missed = [int((g[G].any(0) & ~m[s]).sum()) for G, s in zip(groups, ids)]
    known_latents = [j for j, s in enumerate(ids) if not m[s].any()]
    return dict(sampled_frame_ids=ids, missed_pixels_by_latent=missed,
                superset_of_frame_masks=bool((m | ~g).all()),
                fully_known_latents=known_latents,
                valid=bool(sum(missed) == 0 and (m | ~g).all()))


# ---------------------------------------------------------------- re-timing
def _slerp_pose(A, B, s):
    rot = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))([s]).as_matrix()[0]
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = (1 - s) * A[:3, 3] + s * B[:3, 3]
    return T


def retime_trajectory(poses, load_attached, opening, source_transition, hold_start, hold_end):
    """Compress the stored motion into the frames between the two still holds.

    Frames 0..hold_start-1 map to stored time 0 (the clean photograph; the
    caller blanks the utensil there), frames n-hold_end..n-1 to the final
    stored pose. In between, stored time runs linearly; poses are SLERP/lerp
    between neighbouring stored poses (no extra easing), opening is linear.
    """
    poses = np.asarray(poses, float)
    attached = np.asarray(load_attached, bool)
    opening = np.asarray(opening, float)
    n = len(poses)
    if attached.any() and not attached[np.argmax(attached):].all():
        raise ValueError('load_attached must stay True once attached')
    a, b = hold_start - 1, n - hold_end
    if not 0 <= a < b <= n - 1:
        raise ValueError('holds leave no motion frames')
    times = np.array([0. if f <= a else (n - 1. if f >= b else (f - a) / (b - a) * (n - 1)) for f in range(n)])
    new_poses = []
    for t in times:
        j = min(int(np.floor(t)), n - 2)
        new_poses.append(_slerp_pose(poses[j], poses[j + 1], t - j))
    new_poses = np.stack(new_poses)
    first_attached = int(np.argmax(attached)) if attached.any() else None
    new_attached = (times >= first_attached - 1e-9) if first_attached is not None else np.zeros(n, bool)
    new_attached[:hold_start] = False
    new_k = int(np.argmax(times >= source_transition - 1e-9))
    return dict(poses_camera=new_poses, load_attached=new_attached, opening=np.interp(times, np.arange(n), opening),
                times=times, source_transition_frame=max(new_k, hold_start), hold_start=hold_start, hold_end=hold_end,
                stored_detach_frame=first_attached,
                new_detach_frame=int(np.argmax(new_attached)) if new_attached.any() else None)


def background_video(first, source_after, source_mask, scoop_frame, n):
    """The no-utensil scene of every frame: original, source patch replaced after the scoop."""
    first, source_after = np.asarray(first), np.asarray(source_after)
    out = np.repeat(first[None], n, 0)
    out[scoop_frame:, source_mask] = source_after[source_mask]
    return out


def apply_holds(cond, hold_start, hold_end):
    """Make frames 0..hold_start-1 the photograph and the last hold_end frames the endpoint.

    Modifies a dict of conditions.npz arrays in place and returns it.
    """
    n = len(cond['known'])
    poses = cond['poses']
    for f in range(n - hold_end, n):
        if not np.allclose(poses[f], poses[-1], atol=1e-9):
            raise ValueError(f'frame {f} is in the end hold but its pose is not final')
    for f in range(hold_start):
        cond['known'][f] = cond['first']
        cond['control'][f] = cond['first']
        for key in ('generate', 'occlusion', 'food_masks', 'utensil_masks'):
            cond[key][f] = False
    for f in range(n - hold_end, n):
        cond['known'][f] = cond['last']
        cond['control'][f] = cond['control'][-1]
        cond['generate'][f] = False
        for key in ('occlusion', 'food_masks', 'utensil_masks'):
            cond[key][f] = cond[key][-1]
    return cond


# ------------------------------------------------------- rigid known layer
def _bilinear(image, u, v):
    image = np.asarray(image, float)
    h, w = image.shape[:2]
    u = np.clip(u, 0, w - 1)
    v = np.clip(v, 0, h - 1)
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (u - x0)[:, None], (v - y0)[:, None]
    return ((image[y0, x0] * (1 - fx) + image[y0, x1] * fx) * (1 - fy)
            + (image[y1, x0] * (1 - fx) + image[y1, x1] * fx) * fy)


def reproject_to_final(mask, depth, pose, final_pose, K, final_depth, final_class, depth_tol):
    """Pixels of `mask` (frame with `pose`) whose surface is visible in the final render.

    Returns (ys, xs, u, v): accepted pixel indices and their continuous index
    coordinates in the final image. Pixel centres are at index + 0.5 in the
    renderer's convention (foodstateedit.video.control_renderer).
    """
    ys, xs = np.nonzero(mask)
    z = depth[ys, xs]
    ok = np.isfinite(z) & (z > 0)
    ys, xs, z = ys[ok], xs[ok], z[ok]
    rays = np.c_[xs + .5, ys + .5, np.ones(len(xs))] @ np.linalg.inv(K).T
    points = rays * z[:, None]
    M = np.asarray(final_pose, float) @ np.linalg.inv(np.asarray(pose, float))
    pf = points @ M[:3, :3].T + M[:3, 3]
    q = pf @ np.asarray(K, float).T
    front = q[:, 2] > 1e-8
    u = np.where(front, q[:, 0] / np.maximum(q[:, 2], 1e-8), -1.) - .5
    v = np.where(front, q[:, 1] / np.maximum(q[:, 2], 1e-8), -1.) - .5
    h, w = final_depth.shape
    xi, yi = np.rint(u).astype(int), np.rint(v).astype(int)
    inside = front & (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    xi, yi = np.clip(xi, 0, w - 1), np.clip(yi, 0, h - 1)
    fd = final_depth[yi, xi]
    seen = inside & final_class[yi, xi] & np.isfinite(fd) & (np.abs(fd - pf[:, 2]) <= depth_tol * np.abs(pf[:, 2]))
    return ys[seen], xs[seen], u[seen], v[seen]


def rigid_known_layer(depth, food_masks, utensil_masks, poses, K, last, load_attached, frames,
                      food_from, erode=2, interior=2, depth_tol=.02):
    """Endpoint appearance carried along the planned rigid motion.

    frames: indices to fill (the motion frames; holds are known already).
    food_from: first frame whose attached load is given as known (detach + lag);
        before it, the load is left to the generator.
    erode: the accepted region of each frame is eroded so outlines, contact and
        shadows stay generated. interior: only sample endpoint pixels at least
        this far inside the final utensil/load masks (the endpoint image may not
        match the render exactly at the outline).
    Chopsticks open/close, so the sticks are not exactly rigid with the pose;
    the class and depth tests reject what does not land on a stick.
    """
    n, h, w = utensil_masks.shape
    last = np.asarray(last)
    layer_rgb = np.zeros((n, h, w, 3), np.uint8)
    layer = np.zeros((n, h, w), bool)
    final_depth = np.asarray(depth[-1], float)
    # 8-connected erosion: bilinear sampling also reads the diagonal neighbour.
    square = np.ones((3, 3), bool)
    final_tool = binary_erosion(utensil_masks[-1], square, iterations=interior) if interior else utensil_masks[-1]
    final_food = binary_erosion(food_masks[-1], square, iterations=interior) if interior else food_masks[-1]
    stats = []
    for f in frames:
        planned = utensil_masks[f].copy()
        classes = [(utensil_masks[f], final_tool)]
        if load_attached[f] and f >= food_from:
            classes.append((food_masks[f], final_food))
            planned |= food_masks[f]
        accepted = np.zeros((h, w), bool)
        colour = np.zeros((h, w, 3))
        for mask, final_class in classes:
            ys, xs, u, v = reproject_to_final(mask, np.asarray(depth[f], float), poses[f], poses[-1], K,
                                              final_depth, final_class, depth_tol)
            accepted[ys, xs] = True
            colour[ys, xs] = _bilinear(last, u, v)
        if erode:
            accepted = binary_erosion(accepted, iterations=erode)
        layer[f] = accepted
        layer_rgb[f][accepted] = np.uint8(np.clip(np.rint(colour[accepted]), 0, 255))
        stats.append(dict(frame=int(f), planned_pixels=int(planned.sum()), layer_pixels=int(accepted.sum()),
                          coverage=float(accepted.sum() / planned.sum()) if planned.any() else None,
                          load_included=bool(load_attached[f] and f >= food_from)))
    return layer_rgb, layer, stats


# ------------------------------------------------------- VACE input fill
VACE_GRAY = 128     # ali-vilab/VACE inpainting annotators fill masked pixels with MASK_COLOR = 128


def vace_input(known, generate_model, control=None, fill='background'):
    """The RGB video handed to VACE as vace_video.

    DiffSynth/VACE splits it into inactive = video*(1-mask) and reactive =
    video*mask. The r9 and v2 videos passed the clean, utensil-free scene
    inside the mask, i.e. told the model "this region contains plate" while
    the trajectory injection asked for a utensil there. VACE's own inpainting
    inputs fill the mask with neutral gray, which preprocesses to ~0 so the
    reactive stream carries no content.

    fill: 'background' (r9/v2 behaviour), 'gray' (VACE convention) or
    'control' (the CPU render of utensil/load inside the mask, a layout guide).
    Only the model input changes; compositing still uses `known`.
    """
    video = np.array(known, copy=True)
    m = np.asarray(generate_model, bool)
    if fill == 'background':
        return video
    if fill == 'gray':
        video[m] = VACE_GRAY
        return video
    if fill == 'control':
        if control is None:
            raise ValueError('control fill needs the control video')
        video[m] = np.asarray(control)[m]
        return video
    raise ValueError(fill)


# ------------------------------------------- complete layer and object reference
def _match_colours(src, dst, mask):
    """Per-channel gain/offset that maps src to dst statistics over mask (gain clipped to [0.5, 2])."""
    if mask.sum() < 20:
        return np.ones(3), np.zeros(3)
    a, b = np.asarray(src, float)[mask], np.asarray(dst, float)[mask]
    gain = np.clip(b.std(0) / np.maximum(a.std(0), 1e-6), .5, 2.)
    return gain, b.mean(0) - gain * a.mean(0)


def complete_rigid_layer(cond, food_from, erode=2):
    """Complete the reprojected rigid layer with the colour-matched control render.

    The reprojected layer (rigid_known_layer) only covers surfaces visible in
    the endpoint image (coverage 0.08-0.31 in v2). Here the rest of each motion
    frame's eroded utensil (and, from food_from on, attached load) interior is
    filled from the CPU control render, whose colours are matched per class to
    the endpoint over the final-frame interior. Outlines, contact and shadows
    stay generated; the shape is given. Mirrors the object-pixels-from-a-renderer
    split of DiffusionRenderer-style insertion and VideoAnydoor's pixel warping.
    Returns (known, layer, stats, colour_fit).
    """
    known = np.array(cond['known'], copy=True)
    layer = np.array(cond['layer'], copy=True)
    n = len(known)
    hs, he = required_holds(n)
    square = np.ones((3, 3), bool)
    fits = {}
    for name, masks in (('utensil', cond['utensil_masks']), ('food', cond['food_masks'])):
        final = binary_erosion(masks[-1], square, iterations=erode) if erode else masks[-1]
        fits[name] = _match_colours(cond['control'][-1], cond['last'], final)
    stats = []
    for f in range(hs, n - he):
        planned = np.zeros(layer.shape[1:], bool)
        classes = [('utensil', cond['utensil_masks'][f])]
        if cond['load_attached'][f] and f >= food_from:
            classes.append(('food', cond['food_masks'][f]))
        for name, mask in classes:
            interior = binary_erosion(mask, square, iterations=erode) if erode else mask
            planned |= mask
            fill = interior & ~layer[f]
            gain, offset = fits[name]
            colour = np.clip(np.rint(np.asarray(cond['control'][f], float) * gain + offset), 0, 255)
            known[f][fill] = colour[fill].astype(np.uint8)
            layer[f] |= fill
        stats.append(dict(frame=int(f), planned_pixels=int(planned.sum()), layer_pixels=int((layer[f] & planned).sum()),
                          coverage=float((layer[f] & planned).sum() / planned.sum()) if planned.any() else None))
    colour_fit = {k: dict(gain=v[0].tolist(), offset=v[1].tolist()) for k, v in fits.items()}
    return known, layer, stats, colour_fit


def object_reference(last, mask, size, margin=8, fill=.85, paper=248):
    """Endpoint utensil+load cut out onto a plain light canvas of the video size.

    VACE prepends reference images as extra context frames (zero mask) and
    builds its reference pairs from object instances; subject-reference video
    methods (e.g. VideoAnydoor) remove the background and centre the object.
    The r9-v3 runs instead passed the utensil-free scene photo as reference.
    """
    from PIL import Image
    last = np.asarray(last)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError('empty object mask')
    h, w = last.shape[:2]
    y0, y1 = max(0, ys.min() - margin), min(h, ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(w, xs.max() + margin + 1)
    crop = np.where(mask[..., None], last, paper).astype(np.uint8)[y0:y1, x0:x1]
    W, H = size
    scale = min(fill * W / crop.shape[1], fill * H / crop.shape[0])
    cw, ch = max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))
    canvas = Image.new('RGB', (W, H), (paper,) * 3)
    canvas.paste(Image.fromarray(crop).resize((cw, ch), Image.Resampling.LANCZOS), ((W - cw) // 2, (H - ch) // 2))
    return np.asarray(canvas)


# ------------------------------------------------------------- diagnostics
def spurious_change(frames, background, planned, generate_model, source_mask, frames_idx, margin=6, threshold=40.):
    """Fraction of generated pixels away from the planned utensil/load/source that differ from the empty scene.

    A proxy for duplicated utensils, ghosts and smears: inside the model's
    generation region but more than `margin` px from where anything was
    planned. Colour test only; legitimate shadows also count.
    """
    src = binary_dilation(np.asarray(source_mask, bool), iterations=margin)
    out = []
    for f in frames_idx:
        eligible = np.asarray(generate_model[f], bool) & ~binary_dilation(planned[f], iterations=margin) & ~src
        if eligible.sum() < 50:
            out.append(None)
            continue
        d = np.abs(np.asarray(frames[f], float) - np.asarray(background[f], float)).mean(-1)
        out.append(float((d[eligible] > threshold).mean()))
    return out


def utensil_opacity(frames, control, background, utensil_masks, erode=2, min_contrast=30., min_pixels=30):
    """Per-frame median of |frame - empty scene| / |control - empty scene| over measurable utensil pixels.

    ~1: the frame departs from the empty plate as much as the planned utensil
    does; ~0: the plate shows through (a "shadow" utensil). Clipped to [0, 2].
    A colour ratio, not an alpha matte: a correctly shaded but differently
    coloured utensil can also score away from 1. None if too few measurable pixels.
    """
    out = []
    for f in range(len(frames)):
        m = binary_erosion(utensil_masks[f], iterations=erode) if erode else utensil_masks[f]
        bg = np.asarray(background[f], float)
        c = np.abs(np.asarray(control[f], float) - bg).mean(-1)
        measurable = m & (c > min_contrast)
        if measurable.sum() < min_pixels:
            out.append(None)
            continue
        d = np.abs(np.asarray(frames[f], float) - bg).mean(-1)
        out.append(float(np.clip(np.median(d[measurable] / c[measurable]), 0, 2)))
    return out


def utensil_presence(frames, control, background, utensil_masks, erode=2, min_contrast=30., factor=.5,
                     absolute=20., min_pixels=30):
    """Per-frame fraction of planned utensil pixels that differ from the empty scene.

    Only pixels where the control render itself differs from the empty scene
    by > min_contrast are measurable. A pixel counts as present if the frame
    differs from the empty scene by more than max(absolute, factor * control
    contrast). None where too few pixels are measurable. This is a colour test
    of "something is there", not of utensil shape or realism.
    """
    out = []
    for f in range(len(frames)):
        m = binary_erosion(utensil_masks[f], iterations=erode) if erode else utensil_masks[f]
        bg = np.asarray(background[f], float)
        c = np.abs(np.asarray(control[f], float) - bg).mean(-1)
        measurable = m & (c > min_contrast)
        if measurable.sum() < min_pixels:
            out.append(None)
            continue
        d = np.abs(np.asarray(frames[f], float) - bg).mean(-1)
        out.append(float((d > np.maximum(absolute, factor * c))[measurable].mean()))
    return out


def longest_absent_run(scores, frames, threshold=.3):
    """Longest run of consecutive frames (within `frames`) scored below threshold."""
    best = run = 0
    for f in frames:
        s = scores[f]
        run = run + 1 if (s is not None and s < threshold) else 0
        best = max(best, run)
    return best


def jump_ratio(frames, foreground, entry, motion):
    """Foreground change entering frame `entry`, relative to the median change between motion frames."""
    frames = np.asarray(frames, float)

    def change(i):
        m = foreground[i - 1] | foreground[i]
        return float(np.abs(frames[i] - frames[i - 1]).mean(-1)[m].mean()) if m.any() else None
    steps = [c for c in (change(i) for i in motion if i >= 1) if c is not None]
    jump = change(entry)
    median = float(np.median(steps)) if steps else None
    return dict(entry_frame=int(entry), entry_change=jump, median_motion_change=median,
                ratio=(jump / median) if (jump is not None and median) else None)
