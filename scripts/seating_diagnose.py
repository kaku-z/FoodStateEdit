"""Audit a spoon binding, keeping the existing gap, friction, ray count and force budget."""
from pathlib import Path
import sys
import os
from hashlib import sha256
import json

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'outputs/pickup_transfer_20261213'
OUT = T / 'seating_force'
if not __debug__:
    raise RuntimeError('Python assertions required')
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
for key in ('NUMBA_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
# Numba's atomic cache filenames may exceed MAX_PATH on this checkout.
cache = str(OUT / 'cache')
os.environ['NUMBA_CACHE_DIR'] = '\\\\?\\' + cache if os.name == 'nt' else cache

import cv2
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from foodstateedit.utensils.natural_motion import apply
from foodstateedit.utensils.geometry import SpoonSpec
from foodstateedit.utensils.support_wrench import contact_demand, bowl, force_cone
from foodstateedit.utensils.rolling_contact import solid_center
from foodstateedit.utensils.swept_spoon import spoon_shell
from foodstateedit.video.pickup_radiance import ray_tree, cast_first
from com_margin import measure, SCALE

cv2.setNumThreads(1)
H, MU = .0005, .4
RADII = np.array([SpoonSpec().bowl_a, SpoonSpec().bowl_b])


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def save(file, data):
    with file.open('x', encoding='utf8') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)


def load(file):
    with np.load(file, allow_pickle=False) as x:
        return dict(x)


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def unit(x):
    d = np.linalg.norm(x, axis=-1, keepdims=True)
    assert d.min() > 1e-12
    return x / d


def analytic_normal(p):
    return unit(np.c_[-.062 * p[:, :2] / RADII**2, np.ones(len(p))])


def aperture(y):
    return np.linalg.norm(y[:, :2] / RADII, axis=1)


def clip(points, signed):
    """Intersect a convex polygon in 3-D with an affine halfspace, keeping signed >= 0."""
    assert len(points) == len(signed)
    keep = signed >= 0.
    if np.all(keep):
        return points
    if not np.any(keep):
        return np.empty((0, 3))
    result = []
    for i, p in enumerate(points):
        if keep[i] != keep[i-1]:
            t = signed[i-1] / (signed[i-1] - signed[i])
            assert 0. <= t <= 1.
            result.append(points[i-1] + t * (p - points[i-1]))
        if keep[i]:
            result.append(p)
    return np.array(result)


def contact_regions(y, ff, steel, tf):
    """Every food triangle vs the upper shell. Cut each overlay by tool z gap <= H.

    This audit is valid strictly inside the regular 48-sided lip and away from the shaft.
    A food triangle can be edge-on in the tool view, so clip in 3-D, not by inverting
    the projected food triangle. Include boundary points for an outer approximation.
    """
    assert aperture(y).max() < np.cos(np.pi / 48)
    assert y[:, 0].min() > -.115 and np.max(steel[1010:, 0]) <= -.115 + 1e-12
    assert len(steel) == 1234 and tf[:2016].max() == 1009
    # Inner face vertices on z = .031 * r^2. The faceted interpolant is used for gaps.
    inside = np.abs(steel[:, 2] - .031 * aperture(steel)**2) < 1e-12
    top = steel[tf[inside[tf].all(axis=1)]]
    assert len(top) == 48 * 19
    normal_raw = np.cross(top[:, 1]-top[:, 0], top[:, 2]-top[:, 0])
    assert normal_raw[:, 2].min() > 0
    area = .5 * normal_raw[:, 2].sum()
    assert abs(area - 24 * np.sin(np.pi/24) * RADII.prod()) < 1e-12
    normals = unit(normal_raw)
    tri = y[ff]
    lo, hi = tri.min(1), tri.max(1)
    l, r = top.min(1), top.max(1)
    pairs = ((hi[:, None, 0] >= l[:, 0] - 1e-12) & (lo[:, None, 0] <= r[:, 0] + 1e-12)
             & (hi[:, None, 1] >= l[:, 1] - 1e-12) & (lo[:, None, 1] <= r[:, 1] + 1e-12)
             & (lo[:, None, 2] <= r[:, 2] + H + 1e-12))
    regions = []
    for i, j in zip(*np.nonzero(pairs), strict=True):
        p = tri[i]
        face = top[j]
        for k in range(3):
            a = face[k-1]
            e = face[k]-a
            signed = (p[:, 1]-a[1])*e[0] - (p[:, 0]-a[0])*e[1]
            p = clip(p, signed + 1e-15)
            if not len(p):
                break
        if not len(p):
            continue
        dz = (p-face[0]) @ normals[j] / normals[j, 2]
        assert dz.min() > -1e-8, (i, j, dz.min())
        p = clip(p, H + 1e-12 - dz)
        if len(p):
            regions.append((p, normals[j], int(i), int(j)))
    assert regions
    return regions


def outer_wrenches(regions, C, faceted, sides=32):
    """A polyhedral outer bound for every contact location and every circular friction ray.

    On a patch p, the analytic *unnormalized* normal is affine. Its angle to
    n(center) is bounded by the maximum at the vertices since that angular cone is
    convex. Enlarge the circular friction cone by this angle, then circumscribe
    a regular polygon. The torque for a fixed force is itself affine in p.
    """
    patches = []
    angles = []
    for p, facet, _, _ in regions:
        if faceted:
            n = facet
            spread = 0.
        else:
            n = analytic_normal(p.mean(0, keepdims=True))[0]
            spread = np.arccos(np.clip((analytic_normal(p) @ n).min(), -1., 1.))
        alpha = np.arctan(MU) + spread + 1e-9
        assert 0 < alpha < np.pi / 2
        slope = np.tan(alpha) / np.cos(np.pi/sides)
        patches.append(force_cone([(p, np.tile(n, (len(p), 1)))], C, slope, count=sides))
        angles.append(spread)
    return np.hstack(patches), float(np.rad2deg(max(angles)))


def separation(G, demands):
    """Find a strict common wrench separator. Zero means this bound was inconclusive."""
    assert G.shape[0] == demands.shape[1] == 6 and len(demands) == 35
    rows = np.vstack((G.T, -demands)) * SCALE
    result = linprog([0.]*6 + [-1.], A_ub=np.c_[rows, np.ones(len(rows))],
                     b_ub=np.zeros(len(rows)), bounds=[(-1., 1.)]*6 + [(0., None)],
                     method='highs-ds', options=dict(threads=1, primal_feasibility_tolerance=1e-9,
                                                     dual_feasibility_tolerance=1e-9))
    assert result.success, result.message
    y = result.x[:6] * SCALE
    support = float((G.T @ y).max())
    demand = float((demands @ y).min())
    assert support <= -result.x[-1] + 1e-7 and demand >= result.x[-1] - 1e-7
    return dict(strict=bool(support < -1.e-7 and demand > 1.e-7), normal=y.tolist(),
                max_contact_score=support, min_demand_score=demand, rays=G.shape[1])


def support_margin(points, C, vertical):
    """Signed distance to the projected polygon in a plane normal to gravity."""
    e = np.eye(3)[np.argmin(abs(vertical))]
    u = unit(np.cross(e, vertical))
    horizontal = np.stack([u, np.cross(vertical, u)])
    points2 = (points-C) @ horizontal.T
    hull = ConvexHull(points2)
    return float(-hull.equations[:, 2].max())


def inspect(cam, tool, P, M, support, out):
    W, n, food = cam['W'], cam['axes'][:, 2], cam['food']
    binding = np.linalg.solve(P[0], M[0])
    Y = apply(binding, food['vertices_source']) / W
    steel = tool['vertices'] / W
    C, demands, cloud = contact_demand(cam, tool, P, M, .25, thin=13)
    assert np.linalg.norm(C - apply(binding, solid_center(food)) / W) < 1e-12
    patches = bowl(cloud, tool, W, H)
    p, normal = patches[0]
    assert np.allclose(normal, analytic_normal(p), atol=1e-12, rtol=0.)
    arm = n @ P[0, :3, :3]
    pitch = np.degrees(np.arcsin(P[:, :3, 0] @ n))
    # The actual shaft curves upward relative to tool -x. Use the chord between
    # the first and last 16-vertex shaft sections, not the nominal pitch setting.
    sections = steel[1010:].reshape(14,16,3).mean(1)
    assert np.allclose(sections[[0,-1],0], [-.115,-.696])
    shaft = unit(sections[-1]-sections[0])
    shaft_pitch = np.degrees(np.arcsin((P[:,:3,:3] @ shaft) @ n))
    bowl_tilt = np.degrees(np.arccos(np.clip(P[:, :3, 2] @ n, -1., 1.)))
    regions = contact_regions(Y, food['faces'], steel, tool['faces'])
    vertices = np.vstack([r[0] for r in regions])
    nominal = force_cone(patches, C, MU, count=12)
    facet = np.vstack([np.tile(r[1], (len(r[0]), 1)) for r in regions])
    discrepancy = np.rad2deg(np.arccos(np.clip((analytic_normal(vertices)*facet).sum(1), -1., 1.)))
    outdata = dict(h_W=H, mu=MU, budget_mg=5., axis='spoon tool +z gaps, pitch of tool +x against plate',
                   x_pitch_deg_30_64=pitch.tolist(), shaft_chord_pitch_deg_30_64=shaft_pitch.tolist(),
                   bowl_z_vs_plate_normal_deg_30_64=bowl_tilt.tolist(),
                   vertical_in_tool=arm.tolist(), C_tool_W=C.tolist(),
                   max_projected_radius=float(aperture(Y).max()), shell_samples=len(cloud),
                   sampled_contacts=len(p), sampled_contact_min_W=p.min(0).tolist(),
                   sampled_contact_max_W=p.max(0).tolist(), overlay_patches=len(regions),
                   overlay_vertices=len(vertices), normal_discrepancy_max_deg=float(discrepancy.max()),
                   overlay_min_W=vertices.min(0).tolist(), overlay_max_W=vertices.max(0).tolist(),
                   plate_support_002_W=support['rows'][-1], sampled_gravity_margin_W=support_margin(p, C, arm),
                   overlay_gravity_margin_W=support_margin(vertices, C, arm),
                   primary_separation=separation(nominal, demands))
    for surface in ('analytic', 'faceted'):
        outer, spread = outer_wrenches(regions, C, surface == 'faceted')
        evidence = separation(outer, demands)
        outdata[surface] = dict(evidence, max_spread_deg=spread, circumscribed_sides=32)
    # Check the sampled contacts against the same mesh rays. Friction normals
    # in the primary test use a smooth analytic derivative, not face normals.
    tree = ray_tree(dict(vertices_source=steel, faces=tool['faces']))
    start = p.copy()
    start[:, 2] = steel[:, 2].max() + .1
    dz = p[:, 2]-start[:, 2]+cast_first(start, np.tile([0., 0., -1.], (len(p), 1)), *tree, 1.e-6)
    assert dz.min() > -1e-8 and dz.max() < H
    outdata.update(contact_min_gap_W=float(dz.min()), contact_max_gap_W=float(dz.max()))
    save(out/'geometry.json', outdata)
    save(out/'contact_polygons.json', dict(patches=[dict(points_W=p.tolist(), facet_normal=n.tolist(),
         food_face=i, upper_shell_face=j) for p, n, i, j in regions], demands=demands.tolist()))
    print('shaft pitch endpoints', shaft_pitch[[0,-1]], 'contact sites', len(p), 'regions', len(regions),
          'strict separator analytic / facets', outdata['analytic']['strict'], outdata['faceted']['strict'],
          'support margin W', outdata['overlay_gravity_margin_W'], flush=True)
    return outdata


def diagnose(name, out):
    data = T / 'click/inputs' / name
    base = T / 'click/grid' / (name+'_spoon')
    out.mkdir(parents=True)
    keys = read(data/'identity.json')
    assert read(base/'request.json') == dict(kind='spoon', input_sha256=keys)
    assert keys == {f:sha(data/f) for f in ('surface.npz', 'scene.npz')}
    x = load(data/'scene.npz')
    food = load(data/'surface.npz')
    m = load(base/'motion.npz')
    cam = dict(kind='spoon', W=float(x['W']), food=food, axes=x['plate'][:3, :3])
    tool = spoon_shell(cam['W'])[0]
    assert np.array_equal(tool['vertices'], m['tool_vertices'][30])
    assert np.array_equal(tool['faces'], m['tool_faces'])
    P, M = m['poses_camera'][30:], m['material_poses_camera'][30:]
    result = measure(cam, tool, P, M)
    prior = read(T/'ray_click1'/(name+'_spoon')/'force_before.json')
    assert result == prior
    save(out/'force_before.json', result)
    print(name, 'primary', len(result['infeasible']), result['radius_W'], flush=True)
    inspect(cam, tool, P, M, read(base/'solid_support.json'), out)
    save(out/'source.json', dict(original=base.relative_to(T).as_posix(), input_sha256=keys,
                                motion_sha256=sha(base/'motion.npz')))


if __name__ == '__main__':
    assert len(sys.argv) == 3 and sys.argv[1].isalnum() and sys.argv[2] in ('s01', 's03')
    diagnose(sys.argv[2], OUT/sys.argv[1]/(sys.argv[2]+'_spoon'))
