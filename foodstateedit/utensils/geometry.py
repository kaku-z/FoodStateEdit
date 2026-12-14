"""Parametric utensil meshes (spoon, fork, chopsticks) and closed primitives.

Every utensil is built in its own *attachment frame*, the frame in which the
carried load is held:

  spoon       origin at the bowl bottom, +z out of the bowl, +x towards the tip
  fork        origin at the centre of the tine tips, +x along the tines (handle at -x),
              +z the convex (top) side of the fork head
  chopsticks  origin midway between the two tips, +x along the sticks (hands at -x),
              +y the grip axis joining the tips, +z = x cross y

Sizes are in units of the plate width W (the scene's own scale, e.g. MoGe units),
so `scale=W` gives scene coordinates. Typical real sizes for W = 26 cm are noted.
Meshes are dicts: vertices (N,3), faces (M,3), colors (N,3) in 0..255.
"""
from dataclasses import dataclass

import numpy as np

METAL = (182, 184, 188)
WOOD = (150, 104, 62)


def mesh(vertices, faces, color):
    v = np.asarray(vertices, float)
    return dict(vertices=v, faces=np.asarray(faces, int), colors=np.tile(np.asarray(color, float), (len(v), 1)))


def merge(*meshes):
    vs, fs, cs, n = [], [], [], 0
    for m in meshes:
        vs.append(m['vertices']); fs.append(m['faces'] + n); cs.append(m['colors']); n += len(m['vertices'])
    return dict(vertices=np.concatenate(vs), faces=np.concatenate(fs), colors=np.concatenate(cs))


def transform(m, T):
    T = np.asarray(T, float)
    out = dict(m); out['vertices'] = m['vertices'] @ T[:3, :3].T + T[:3, 3]
    return out


def _frames(path):
    """Parallel-transport frames along a polyline: tangents, normals, binormals."""
    path = np.asarray(path, float)
    t = np.gradient(path, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    ref = np.array([0, 0, 1.]) if abs(t[0, 2]) < .9 else np.array([0, 1., 0])
    n = [np.cross(ref, t[0])]; n[0] /= np.linalg.norm(n[0])
    for k in range(1, len(path)):
        v = n[-1] - np.dot(n[-1], t[k]) * t[k]
        n.append(v / np.linalg.norm(v))
    n = np.array(n)
    return t, n, np.cross(t, n)


def sweep(path, half_widths, half_heights, sides=None, color=METAL, round_section=False):
    """Closed bar along a path: rectangular (or round, `sides` gon) section, end caps."""
    path = np.asarray(path, float)
    P = len(path)
    hw = np.broadcast_to(np.asarray(half_widths, float), (P,))
    hh = np.broadcast_to(np.asarray(half_heights, float), (P,))
    t, n, b = _frames(path)
    if round_section:
        k = sides or 10
        ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
        prof = np.stack([np.cos(ang), np.sin(ang)], -1)
    else:
        k = 4
        prof = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1.]])
    ring = (path[:, None, :] + prof[None, :, 0, None] * hw[:, None, None] * n[:, None, :]
            + prof[None, :, 1, None] * hh[:, None, None] * b[:, None, :])
    V = ring.reshape(-1, 3)
    F = []
    for i in range(P - 1):
        for j in range(k):
            a, c = i * k + j, i * k + (j + 1) % k
            F += [[a, c, c + k], [a, c + k, a + k]]
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, path[0], path[-1]])
    for j in range(k):
        F += [[c0, (j + 1) % k, j], [c1, (P - 1) * k + j, (P - 1) * k + (j + 1) % k]]
    return mesh(V, F, color)


def box(center, half, color=METAL):
    c = np.asarray(center, float); h = np.asarray(half, float)
    return sweep([c - [h[0], 0, 0], c + [h[0], 0, 0]], h[1], h[2], color=color)


def annulus(r_in, r_out, x0, x1, sides=32, color=(200, 180, 120)):
    """Closed thick-walled cylinder around the x axis, from x0 to x1 (a spool)."""
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    def ring(r, x):
        return np.stack([np.full(sides, x), r * np.cos(ang), r * np.sin(ang)], -1)
    V = np.vstack([ring(r_out, x0), ring(r_out, x1), ring(r_in, x1), ring(r_in, x0)])
    F = []
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        for j in range(sides):
            p, q = a * sides + j, a * sides + (j + 1) % sides
            r, s = b * sides + (j + 1) % sides, b * sides + j
            F += [[p, q, r], [p, r, s]]
    return mesh(V, F, color)


# ------------------------------------------------------------------ utensils
@dataclass(frozen=True)
class SpoonSpec:              # W = 26 cm: bowl 6.2 x 4.0 cm, ~9 mm deep (level ~12 ml), total 21 cm
    bowl_a: float = .12
    bowl_aspect: float = 1.55
    # The category_bite pose search uses .18 (3.6 mm, ~4 ml): far shallower than a
    # real table spoon (level 10-15 ml), which made scooped portions too small.
    bowl_depth_over_b: float = .45
    total_over_bowl_length: float = 3.4
    shell: float = .004

    @property
    def bowl_b(self):
        return self.bowl_a / self.bowl_aspect

    @property
    def bowl_c(self):
        return self.bowl_depth_over_b * self.bowl_b


@dataclass(frozen=True)
class ForkSpec:               # W = 26 cm: 4 tines 3.4 cm, head 2.5 cm wide, total 19.5 cm
    tines: int = 4
    tine_length: float = .13
    tine_half_width: float = .0055
    head_width: float = .095
    head_length: float = .06
    thickness: float = .0035
    total: float = .75
    handle_rise_deg: float = 12.

    @property
    def tine_span(self):
        return self.head_width - 2 * self.tine_half_width


@dataclass(frozen=True)
class ChopsticksSpec:         # W = 26 cm: 23 cm sticks, 4.5 mm tips, opening up to ~4 cm for a firm pinch
    length: float = .9
    tip_radius: float = .009
    back_radius: float = .017
    back_half_spacing: float = .03
    back_lift: float = .02
    max_grip: float = .16
    max_bite_length: float = .22
    min_grip: float = .004


def spoon_mesh(spec=SpoonSpec(), scale=1., segments=(10, 28)):
    a, b, c, t = spec.bowl_a, spec.bowl_b, spec.bowl_c, spec.shell
    nr, nt = segments
    rho = np.linspace(0, 1, nr + 1)[1:]; th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    R, TH = np.meshgrid(rho, th, indexing='ij')
    def surf(off, s):
        x = a * s * R * np.cos(TH); y = b * s * R * np.sin(TH)
        z = c * (1 - np.sqrt(np.clip(1 - R ** 2, 0, 1))) - off
        return np.stack([x, y, z], -1).reshape(-1, 3)
    inner, outer = surf(0, 1), surf(t, 1 + t / a)
    V = np.vstack([[0, 0, 0], [0, 0, -t], inner, outer])
    F = []
    def idx(layer, i, j):
        return 2 + layer * nr * nt + i * nt + j % nt
    for layer, center in [(0, 0), (1, 1)]:
        for j in range(nt):
            F.append([center, idx(layer, 0, j), idx(layer, 0, j + 1)])
            for i in range(nr - 1):
                p, q, r, s = idx(layer, i, j), idx(layer, i, j + 1), idx(layer, i + 1, j + 1), idx(layer, i + 1, j)
                F += [[p, q, r], [p, r, s]]
    for j in range(nt):                                   # close the rim
        p, q = idx(0, nr - 1, j), idx(0, nr - 1, j + 1)
        F += [[p, q, idx(1, nr - 1, j + 1)], [p, idx(1, nr - 1, j + 1), idx(1, nr - 1, j)]]
    bowl = mesh(V, F, METAL)
    L = spec.total_over_bowl_length * 2 * a
    s = np.linspace(0, 1, 12)
    path = np.stack([-a * .92 - (L - 2 * a) * s, 0 * s, c + .05 * L * s ** 1.5], -1)
    handle = sweep(path, .022 * L * (1 - .45 * np.sin(np.pi * np.clip(s * 1.6, 0, 1)) + .5 * s ** 2) / 1.2,
                   spec.shell * .9, color=METAL)
    m = merge(bowl, handle)
    m['vertices'] = m['vertices'] * scale
    m['keypoints'] = dict(bowl_center=np.zeros(3), tip=np.array([a, 0, c]) * scale, handle_end=path[-1] * scale)
    return m


def fork_mesh(spec=ForkSpec(), scale=1.):
    parts = []
    lt, hw, th = spec.tine_length, spec.tine_half_width, spec.thickness
    xs = np.linspace(-spec.tine_span / 2, spec.tine_span / 2, spec.tines)
    for y in xs:                                          # tines: x in [-lt, 0], tapered tips
        s = np.linspace(0, 1, 6)
        path = np.stack([-lt * (1 - s), np.full(6, y), 0 * s], -1)
        parts.append(sweep(path, hw * (1 - .55 * s ** 3), th * (1 - .3 * s), color=METAL))
    hl = spec.head_length
    s = np.linspace(0, 1, 6)
    head_path = np.stack([-lt - hl * s, 0 * s, 0 * s], -1)
    parts.append(sweep(head_path, spec.head_width / 2 * (1 - .55 * s ** 1.5), th, color=METAL))
    rest = spec.total - lt - hl
    s = np.linspace(0, 1, 14)
    rise = np.tan(np.deg2rad(spec.handle_rise_deg))
    hpath = np.stack([-lt - hl - rest * s, 0 * s, rise * rest * np.clip(s - .15, 0, None)], -1)
    parts.append(sweep(hpath, .012 + .01 * s, th * (1 + .3 * s), color=METAL))
    m = merge(*parts)
    m['vertices'] = m['vertices'] * scale
    m['keypoints'] = dict(tine_tips=np.c_[np.zeros(spec.tines), xs, np.zeros(spec.tines)] * scale,
                          tine_root_x=-lt * scale, handle_end=hpath[-1] * scale)
    return m


def chopsticks_mesh(opening, spec=ChopsticksSpec(), scale=1., color=WOOD):
    """Two tapered sticks whose tips are `opening` apart (in W units) along +y."""
    s = np.linspace(0, 1, 8)
    parts, tips = [], []
    for sign in (-1, 1):
        tip = np.array([0, sign * opening / 2, 0.])
        back = np.array([-spec.length, sign * spec.back_half_spacing, spec.back_lift * (sign > 0)])
        path = tip[None] * (1 - s[:, None]) + back[None] * s[:, None]
        r = spec.tip_radius + (spec.back_radius - spec.tip_radius) * s
        parts.append(sweep(path, r, r, sides=8, color=color, round_section=True))
        tips.append(tip)
    m = merge(*parts)
    m['vertices'] = m['vertices'] * scale
    m['keypoints'] = dict(tips=np.array(tips) * scale)
    return m


def utensil_mesh(kind, scale=1., opening=None):
    if kind=='spork':
        from .articulated import spork_mesh
        return spork_mesh(scale=scale)
    if kind=='tongs':
        from .articulated import pinch_mesh
        gap=.08 if opening is None else opening
        return pinch_mesh(kind,gap,gap,scale=scale)
    if kind == 'spoon':
        return spoon_mesh(scale=scale)
    if kind == 'fork':
        return fork_mesh(scale=scale)
    if kind == 'chopsticks':
        return chopsticks_mesh(ChopsticksSpec().max_grip if opening is None else opening, scale=scale)
    raise ValueError(kind)
