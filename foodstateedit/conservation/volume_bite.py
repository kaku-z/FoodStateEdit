"""Volume-conserving bite planning: one removed solid defines both states.

Problem with the current pipeline (OPTIMIZATION_ROADMAP section 2): the source
change (cavity / exposure) and the spoon load are produced by separate rules
(e.g. a fixed depression of 0.35 x half-width in material_source_exposure.py and
an independently sized lifted mesh), so each can look right while the pair is
inconsistent: a shallow dent next to a heaped spoon, or a full spoon with an
unchanged source.

Here a single *action state* is solved first, in the frame of the support
surface (plate), and both outputs are derived from it:

  removed solid R  =  food above the spoon-bowl surface inside its footprint,
                      capped by a heap above the rim
  source after     =  h'(x, y) = h(x, y) - delta(x, y)        (delta = R's thickness)
  spoon load       =  the same volume settled into the bowl (fill level by bisection)
  lineage          =  entropic optimal transport from R's columns to the load's
                      columns, so the observed top texture of exactly those
                      columns becomes the load's top (top stays top)

The bowl insertion depth is found by bisection so that |R| equals the target
volume (a level spoonful by default). Food thinner than the bowl cannot fill it
in place: the bowl then rests on the support and is dragged along its approach
direction (swept surface), again by bisection on the drag length. Cut and
whole-instance actions use the same bookkeeping.

Units are whatever the geometry uses (MoGe camera units); only ratios matter.
The model is a geometric hypothesis on an inferred height field, not a
measurement of real food volume or mechanics.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter


# ------------------------------------------------------------------ bowl
@dataclass(frozen=True)
class Bowl:
    a: float               # semi-axis along the approach / handle direction
    b: float               # semi-axis across
    c: float               # depth at the centre
    heap: float = 0.5      # dome height above the rim at the centre, as a fraction of c

    def level_capacity(self):
        return 2. / 3. * np.pi * self.a * self.b * self.c

    def heaped_capacity(self):
        return self.level_capacity() + .5 * np.pi * self.a * self.b * self.heap * self.c


def _local(X, Y, center, direction):
    t = np.asarray(direction, float) / np.linalg.norm(direction)
    dx, dy = X - center[0], Y - center[1]
    return dx * t[0] + dy * t[1], -dx * t[1] + dy * t[0]


def bowl_surfaces(u, v, bowl, z_bottom=0., drag=0.):
    """Interior surface and carry cap of a bowl whose final centre is at u=v=0.

    With drag L>0 the bowl travelled from u=-L to u=0 (pushing material ahead
    of it); the swept interior is the lowest surface any position reached.
    Returns (surface, cap, inside) arrays.
    """
    if drag > 0:
        # positions sigma in [-L, 0]; relative coordinate u - sigma in [u, u + L]
        u_eff = np.where((u <= 0) & (u + drag >= 0), 0., np.where(u > 0, u, u + drag))
    else:
        u_eff = u
    r2 = (u_eff / bowl.a) ** 2 + (v / bowl.b) ** 2
    inside = r2 < 1
    r2c = np.minimum(r2, 1)
    surface = z_bottom + bowl.c * (1 - np.sqrt(1 - r2c))
    cap = z_bottom + bowl.c + bowl.heap * bowl.c * (1 - r2c)
    return surface, cap, inside


# ------------------------------------------------------------------ grid
@dataclass
class HeightGrid:
    """Food height above the support plane, on a regular grid in plane coordinates."""
    height: np.ndarray          # (ny, nx), >= 0
    food: np.ndarray            # (ny, nx) bool
    origin: tuple               # plane coordinates of cell (0, 0) centre
    cell: float
    color: np.ndarray = None    # (ny, nx, 3) observed top colour, optional
    meta: dict = field(default_factory=dict)

    def coords(self):
        ny, nx = self.height.shape
        X = self.origin[0] + self.cell * np.arange(nx)[None, :].repeat(ny, 0)
        Y = self.origin[1] + self.cell * np.arange(ny)[:, None].repeat(nx, 1)
        return X, Y

    def volume(self, thickness=None):
        t = self.height if thickness is None else thickness
        return float(np.sum(np.where(self.food, t, 0)) * self.cell ** 2)


def removal(grid, bowl, center, direction, z_bottom, drag=0.):
    X, Y = grid.coords()
    u, v = _local(X, Y, center, direction)
    surface, cap, inside = bowl_surfaces(u, v, bowl, z_bottom, drag)
    top = np.minimum(grid.height, cap)
    delta = np.where(inside & grid.food, np.clip(top - surface, 0, None), 0.)
    return delta


def _bisect(f, lo, hi, target, increasing, iters=60):
    for _ in range(iters):
        mid = .5 * (lo + hi)
        if (f(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return .5 * (lo + hi)


def plan_scoop(grid, bowl, center, direction, fill=1.0, max_drag=None, tol=1e-3):
    """Solve the bowl pose so the removed volume equals fill x level capacity.

    Returns a dict with delta (removed thickness), the new height field,
    insertion level, drag length, achieved/target volume and a status:
      'inserted'   bowl bottom above the support, volume met in place
      'dragged'    food too thin: bowl on the support and pushed along -direction
      'underfilled' not enough food within max_drag: takes what is reachable
    """
    requested = fill * bowl.level_capacity()
    # The settled load must hold the same volume: never plan more than the bowl
    # (with its heap) can carry, measured on the same grid as load_field.
    capacity = load_field(bowl, np.inf, grid.cell)['volume']
    target = min(requested, capacity)
    cell2 = grid.cell ** 2
    vol = lambda zb, L=0.: float(removal(grid, bowl, center, direction, zb, L).sum() * cell2)
    hmax = float(grid.height[grid.food].max()) if grid.food.any() else 0.
    if max_drag is None:
        max_drag = 4 * bowl.a
    v0 = vol(0.)
    if v0 >= target:
        zb = _bisect(lambda z: vol(z), 0., hmax + bowl.c, target, increasing=False)
        L, status = 0., 'inserted'
    else:
        zb = 0.
        if vol(0., max_drag) >= target:
            L = _bisect(lambda d: vol(0., d), 0., max_drag, target, increasing=True)
            status = 'dragged'
        else:
            L, status = max_drag, 'underfilled'
    delta = removal(grid, bowl, center, direction, zb, L)
    achieved = float(delta.sum() * cell2)
    return dict(delta=delta, height_after=grid.height - delta, z_bottom=float(zb), drag=float(L),
                target_volume=float(target), removed_volume=achieved,
                relative_error=float(abs(achieved - target) / max(target, 1e-12)),
                requested_volume=float(requested), target_clamped_to_capacity=bool(requested > capacity),
                status=status, action='scoop', center=list(map(float, center)),
                direction=list(map(float, np.asarray(direction) / np.linalg.norm(direction))))


def plan_cut(grid, center, direction, target_volume, instance=None):
    """Edge cut: full-thickness columns beyond a line, offset solved for the volume."""
    food = grid.food if instance is None else (grid.food & instance)
    X, Y = grid.coords()
    u, _ = _local(X, Y, center, direction)
    lo, hi = float(u[food].min()) - grid.cell, float(u[food].max()) + grid.cell
    # cells straddling the cut line contribute the fraction beyond it (continuous in tau)
    part = lambda tau: np.where(food, grid.height * np.clip((u - tau) / grid.cell + .5, 0, 1), 0.)
    vol = lambda tau: float(part(tau).sum() * grid.cell ** 2)
    tau = _bisect(vol, lo, hi, target_volume, increasing=False)
    delta = part(tau)
    achieved = float(delta.sum() * grid.cell ** 2)
    return dict(delta=delta, height_after=grid.height - delta, cut_offset=tau, target_volume=float(target_volume),
                removed_volume=achieved, relative_error=float(abs(achieved - target_volume) / max(target_volume, 1e-12)),
                status='cut', action='edge_cut')


def plan_whole(grid, instance, bowl):
    """Whole instance: the solid is the instance; report whether a bowl can hold it."""
    delta = np.where(grid.food & instance, grid.height, 0.)
    V = float(delta.sum() * grid.cell ** 2)
    return dict(delta=delta, height_after=grid.height - delta, removed_volume=V, target_volume=V,
                relative_error=0., action='whole_instance',
                over_heaped_capacity=float(V / bowl.heaped_capacity()),
                status='whole', note='Rigid pieces may exceed the bowl capacity; support is checked elsewhere')


# ------------------------------------------------------------------ load
def load_field(bowl, volume, cell):
    """Settle `volume` into the bowl: flat fill level, then a dome up to the heap cap."""
    nu, nv = int(np.ceil(bowl.a / cell)), int(np.ceil(bowl.b / cell))
    U, V = np.meshgrid(cell * np.arange(-nu, nu + 1), cell * np.arange(-nv, nv + 1))
    surface, cap, inside = bowl_surfaces(U, V, bowl)
    vol = lambda lvl: float(np.where(inside, np.clip(np.minimum(lvl, cap) - surface, 0, None), 0).sum() * cell ** 2)
    top_max = bowl.c * (1 + bowl.heap)
    overflow = bool(volume > vol(top_max) * (1 + 1e-9))
    level = top_max if overflow else _bisect(vol, 0., top_max, volume, increasing=True)
    thickness = np.where(inside, np.clip(np.minimum(level, cap) - surface, 0, None), 0.)
    return dict(u=U, v=V, thickness=thickness, surface=surface, level=float(level),
                volume=float(thickness.sum() * cell ** 2), overflow=bool(overflow))


def rigid_load(grid, plan, bowl):
    """Rigid branch (whole pieces, cut chunks): the load IS the removed solid R.

    No settling and no capacity truncation: the spoon carries T(R), with T an
    SE(3) pose from the rigid pose solver (solve_scene_pose / build_whole_bite_lift.py).
    Whether the bowl can hold it is a support/stability question answered by the
    contact check and simulation, so the capacity ratio is reported, not enforced.
    Each column keeps its observed top texel (identity lineage).
    """
    m = plan['delta'] > 0
    X, Y = grid.coords()
    pts = np.c_[X[m], Y[m]]
    extent = None
    if len(pts) > 2:
        t = np.asarray(plan.get('direction') or [1, 0], float); n = np.array([-t[1], t[0]])
        extent = [float(np.ptp(pts @ t) / 2), float(np.ptp(pts @ n) / 2)]
    return dict(kind='rigid', volume=plan['removed_volume'], thickness=plan['delta'],
                bottom=plan['height_after'], top=grid.height,
                color=None if grid.color is None else np.where(m[..., None], grid.color, 0),
                over_heaped_capacity=float(plan['removed_volume'] / bowl.heaped_capacity()),
                half_extent_over_bowl=None if extent is None else [extent[0] / bowl.a, extent[1] / bowl.b],
                overflow=False, pose='SE(3) from the rigid pose solver; not decided here')


# --------------------------------------------------------------- lineage
def sinkhorn(a, b, cost, eps, iters=400):
    """Log-domain entropic OT; a, b are masses with equal totals."""
    a = a / a.sum(); b = b / b.sum()
    la, lb = np.log(a + 1e-300), np.log(b + 1e-300)
    f, g = np.zeros_like(a), np.zeros_like(b)
    M = -cost / eps
    for _ in range(iters):
        f = eps * (la - _lse(M + g[None, :] / eps, 1))
        g = eps * (lb - _lse(M + f[:, None] / eps, 0))
    return np.exp(M + f[:, None] / eps + g[None, :] / eps)


def _lse(x, axis):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def lineage(grid, plan, bowl, load, max_points=1500, eps_scale=.15, seed=0):
    """Volume-weighted transport of removed columns into the load's columns.

    Source cells carry mass delta*cell^2 at their plane position; load cells carry
    their thickness at the bowl's final plane position (same centre/direction,
    i.e. the spoon is lifted without turning in the plane). Returns the plan
    (coupling), per-load-cell carried colour (if the grid has colour) and the
    mean transport distance in units of the bowl's semi-axis a.
    """
    rng = np.random.default_rng(seed)
    X, Y = grid.coords()
    src = plan['delta'] > 0
    ps = np.c_[X[src], Y[src]]; ms = plan['delta'][src]
    tgt = load['thickness'] > 0
    t = np.asarray(plan.get('direction', [1, 0]), float); n = np.array([-t[1], t[0]])
    c = np.asarray(plan.get('center', ps.mean(0) if len(ps) else [0, 0]), float)
    pt = c + load['u'][tgt][:, None] * t + load['v'][tgt][:, None] * n
    mt = load['thickness'][tgt]
    if len(ps) == 0 or len(pt) == 0:
        return dict(coupling=None, carried_color=None, mean_transport_over_a=None)
    keep_s = rng.choice(len(ps), min(len(ps), max_points), replace=False, p=ms / ms.sum()) if len(ps) > max_points else np.arange(len(ps))
    ps_k, ms_k = ps[keep_s], (ms[keep_s] if len(ps) <= max_points else np.full(len(keep_s), ms.sum() / len(keep_s)))
    cost = ((ps_k[:, None, :] - pt[None, :, :]) ** 2).sum(-1)
    P = sinkhorn(ms_k, mt, cost / bowl.a ** 2, eps_scale ** 2)
    out = dict(coupling_shape=list(P.shape), source_mass=float(ms.sum() * grid.cell ** 2),
               target_mass=float(mt.sum() * grid.cell ** 2),
               mean_transport_over_a=float(np.sqrt((P * cost).sum() / P.sum()) / bowl.a),
               column_marginal_error=float(np.abs(P.sum(0) / P.sum() - mt / mt.sum()).sum()))
    # Provenance (the coupling) and texture are kept separate. Averaging colours
    # over the coupling would blur the texture; instead each load cell samples the
    # source top surface at its transport (barycentric) position, i.e. a smooth
    # warp of the observed texture.
    bary = (P.T @ ps_k) / np.maximum(P.sum(0)[:, None], 1e-300)
    out['source_position'] = bary
    out['texture_method'] = 'bilinear sample of the observed top at the OT barycentric source position'
    if grid.color is not None:
        from scipy.ndimage import map_coordinates
        r = (bary[:, 1] - grid.origin[1]) / grid.cell; q = (bary[:, 0] - grid.origin[0]) / grid.cell
        col = np.stack([map_coordinates(grid.color[..., k].astype(float), [r, q], order=1, mode='nearest')
                        for k in range(3)], -1)
        tex = np.zeros(load['thickness'].shape + (3,)); tex[tgt] = col
        out['carried_color'] = tex
        out['samples_outside_removed'] = float(1 - plan['delta'][np.clip(np.rint(r).astype(int), 0, grid.food.shape[0] - 1),
                                                                 np.clip(np.rint(q).astype(int), 0, grid.food.shape[1] - 1)].astype(bool).mean())
    return out


# ------------------------------------------------------------- image side
def grid_from_depth(depth, K, mask, plane_point, plane_axes, image=None, cell=None, instance=None):
    """Rasterise masked camera-space points into a plane height grid.

    plane_axes: 3x3, columns e1, e2, normal. The normal is flipped so that the
    masked food lies on its positive side. Returns (grid, pixel_cells) where
    pixel_cells maps each masked pixel to its grid cell (for writing back).
    """
    H, W = depth.shape
    yy, xx = np.nonzero(mask)
    rays = np.c_[xx + .5, yy + .5, np.ones(len(xx))] @ np.linalg.inv(K).T
    P = rays * depth[yy, xx][:, None]
    e1, e2, nrm = [np.asarray(plane_axes)[:, i] for i in range(3)]
    d = P - np.asarray(plane_point)
    h = d @ nrm
    if np.median(h) < 0:
        nrm, e2, h = -nrm, -e2, -h
    x, y = d @ e1, d @ e2
    h = np.clip(h, 0, None)
    if cell is None:
        cell = float(np.sqrt((np.ptp(x) * np.ptp(y)) / max(len(x), 1)) * 2)   # ~2x2 pixels per cell
    j = np.floor((x - x.min()) / cell).astype(int); i = np.floor((y - y.min()) / cell).astype(int)
    ny, nx = i.max() + 1, j.max() + 1
    acc = np.zeros((ny, nx)); cnt = np.zeros((ny, nx))
    np.add.at(acc, (i, j), h); np.add.at(cnt, (i, j), 1)
    # Closing fills sampling gaps; it must not discard valid observations at
    # the grid boundary (otherwise an instance can select cells outside food).
    food = binary_closing(cnt > 0, iterations=1) | (cnt > 0)
    height = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0)
    if (food & (cnt == 0)).any():                                            # fill small gaps by nearest
        _, (ii, jj) = distance_transform_edt(cnt == 0, return_indices=True)
        height = np.where(food & (cnt == 0), height[ii, jj], height)
    color = None
    if image is not None:
        cacc = np.zeros((ny, nx, 3)); np.add.at(cacc, (i, j), image[yy, xx].astype(float))
        color = cacc / np.maximum(cnt, 1)[..., None]
        if (food & (cnt == 0)).any():
            color = np.where((food & (cnt == 0))[..., None], color[ii, jj], color)
    inst = None
    if instance is not None:
        inst = np.zeros((ny, nx), bool); inst[i[instance[yy, xx]], j[instance[yy, xx]]] = True
    grid = HeightGrid(height=height, food=food, origin=(float(x.min() + cell / 2), float(y.min() + cell / 2)),
                      cell=cell, color=color, meta=dict(normal=nrm.tolist(), instance=inst))
    return grid, (yy, xx, i, j)


def lighting_fit(normals, luminance, albedo):
    """Least squares Y/A ~ k0 + k.n (first-order shading) on observed food pixels."""
    A = np.c_[np.ones(len(normals)), normals]
    coef, *_ = np.linalg.lstsq(A, luminance / np.maximum(albedo, 1e-3), rcond=None)
    return coef


def grid_normals(height, cell):
    gy, gx = np.gradient(gaussian_filter(height, 1.0), cell)
    n = np.stack([-gx, -gy, np.ones_like(height)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def source_after_proxy(image, grid, pixel_cells, plan, bowl, support_image=None, support_label=None,
                       ao_strength=.35, exposure_eps=.03):
    """Re-shade the source where the solid was removed.

    Shading ratio from a first-order lighting fit on the observed food, new
    normals from the after height field, and an occlusion term growing with the
    cavity depth. Columns removed down to the support become 'exposed' and take
    the support image (e.g. the semantic support surface or LaMa exposure).
    Returns (proxy image, cavity mask, exposed mask, info).

    What lies under the food is NOT answered by conservation: the support image
    is a separate input (semantic support surface, LaMa, ...) and its source is
    recorded. Without it, exposed pixels are left as the original food and
    flagged 'exposure_unresolved'; the proxy is then incomplete, not correct.
    """
    yy, xx, i, j = pixel_cells
    img = image.astype(float)
    delta = plan['delta'][i, j]
    after = plan['height_after'][i, j]
    n0 = grid_normals(grid.height, grid.cell)[i, j]
    n1 = grid_normals(np.where(grid.food, plan['height_after'], 0), grid.cell)[i, j]
    Y = img[yy, xx] @ np.array([.299, .587, .114])
    # One albedo per instance: a local blur would absorb the smooth shading we fit.
    albedo = np.full(len(Y), float(np.median(Y)))
    untouched = delta <= 0
    coef = lighting_fit(n0[untouched], Y[untouched], albedo[untouched]) if untouched.sum() > 20 else np.array([1, 0, 0, 0])
    shade = lambda n: np.clip(coef[0] + n @ coef[1:], .15, None)
    ratio = np.clip(shade(n1) / shade(n0), .4, 1.3)
    ao = 1 - ao_strength * np.clip(delta / bowl.c, 0, 1)
    out = img.copy()
    cav = delta > 0
    out[yy[cav], xx[cav]] = img[yy[cav], xx[cav]] * (ratio[cav] * ao[cav])[:, None]
    exposed_px = cav & (after <= exposure_eps * bowl.c)
    if support_image is not None:
        out[yy[exposed_px], xx[exposed_px]] = support_image[yy[exposed_px], xx[exposed_px]]
    cavity = np.zeros(image.shape[:2], bool); cavity[yy[cav], xx[cav]] = True
    exposed = np.zeros(image.shape[:2], bool); exposed[yy[exposed_px], xx[exposed_px]] = True
    info = dict(lighting_coefficients=coef.tolist(), cavity_pixels=int(cav.sum()), exposed_pixels=int(exposed_px.sum()),
                mean_shading_ratio=float(ratio[cav].mean()) if cav.any() else None,
                exposure_source=support_label or ('unlabelled support image' if support_image is not None else None),
                exposure_unresolved=bool(exposed_px.any() and support_image is None),
                note='Parallax between old and new surface ignored (near top-down views)')
    return np.clip(out, 0, 255).astype(np.uint8), cavity, exposed, info


def plan_bite(grid, bowl, action, center=None, direction=(1., 0.), fill=1.0, instance=None, motion=None):
    """One action state -> (plan, load, lineage).

    motion: 'rigid' (whole pieces, cut chunks; default for whole_instance/edge_cut)
            carries R itself; 'granular' (scooped soft or granular food; default
            for scoop) re-settles the same volume in the bowl.
    """
    if motion is None:
        motion = 'rigid' if action in ('whole_instance', 'edge_cut') else 'granular'
    if action == 'whole_instance' and motion != 'rigid':
        raise ValueError('a whole instance is carried rigidly')
    if action == 'whole_instance':
        plan = plan_whole(grid, instance if instance is not None else grid.food, bowl)
    elif action == 'edge_cut':
        plan = plan_cut(grid, center, direction, fill * bowl.level_capacity(), instance)
    else:
        plan = plan_scoop(grid, bowl, center, direction, fill)
    plan.setdefault('center', list(map(float, center)) if center is not None else None)
    plan.setdefault('direction', list(map(float, direction)))
    plan['motion'] = motion
    if motion == 'rigid':
        load = rigid_load(grid, plan, bowl)
        lin = dict(kind='identity', note='each column of R keeps its own top texel; T(R) applied by the pose solver')
    else:
        load = load_field(bowl, plan['removed_volume'], grid.cell)
        lin = lineage(grid, plan, bowl, load)
    plan['conservation'] = dict(removed=plan['removed_volume'], load=load['volume'],
                                relative_gap=float(abs(load['volume'] - plan['removed_volume']) / max(plan['removed_volume'], 1e-12)),
                                load_overflow=load['overflow'])
    return plan, load, lin
