"""Offline line-of-action tolerance for a bound pickup, frames 30 through 64."""
import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs/pickup_transfer_20261213'
OUT = DATA / 'com_margin'
if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['NUMBA_CACHE_DIR'] = str(OUT / 'numba')

import numpy as np
from scipy.optimize import linprog
from foodstateedit.utensils.support_wrench import bowl, contact_demand, force_cone, shafts


SCALE = np.array([1., 1., 1., 20., 20., 20.])
CORNERS = np.array(list(product((-1, 1), repeat=3)))


def _ray(G, planes, base, direction, budget):
    """Maximize r with G x = base + r direction, x >= 0, sum(x) <= budget."""
    # Solve the seven-variable dual. Recover the primal forces from LP marginals.
    size = np.linalg.norm(direction * SCALE)
    assert size > 0.
    unit = np.r_[direction * SCALE / size, 0.]
    cost = np.r_[-base * SCALE, budget]
    sol = linprog(cost, A_ub=planes, b_ub=np.zeros(len(planes)), A_eq=unit[None],
                  b_eq=[1.], bounds=[(None, None)] * 6 + [(0., None)], method='highs-ds',
                  options=dict(threads=1, presolve=False, primal_feasibility_tolerance=1.e-9,
                               dual_feasibility_tolerance=1.e-9))
    assert sol.success, sol.message
    force = -sol.ineqlin.marginals
    radius = float(sol.fun / size)
    y, q = sol.x[:6] * SCALE / size, float(sol.x[6] / size)
    err = max(abs(unit @ sol.x - 1.), (planes @ sol.x).max(), -sol.x[6],
              -force.min(), force.sum() - budget,
              np.max(np.abs((G @ force - base - radius * direction) * SCALE)),
              abs((budget * q - y @ base - radius) * size))
    assert np.isfinite(radius) and err < 2.e-7 and radius * size >= -2.e-7, (radius, err)
    return max(radius, 0.), y, q, float(err)


def box_margin(G, b, budget=5.):
    """Maximum half-width in tool coordinates, or None when nominally unsupported."""
    assert __debug__ and G.ndim == 2 and G.shape[0] == 6 and G.shape[1] > 0
    assert b.shape == (6,) and G.dtype == b.dtype == np.float64
    assert np.isfinite(G).all() and np.isfinite(b).all() and np.linalg.norm(b[:3]) > .3
    assert np.isfinite(budget) and budget > 0.
    planes = np.c_[G.T * SCALE, -np.ones(G.shape[1])]
    # A ray from zero gives nominal capacity even when the budgeted set misses b.
    beta, y, q, error = _ray(G, planes, np.zeros(6), b, 1.)
    row = dict(beta=beta, required_normal_mg=1. / beta if beta > 0. else None,
               demand=b.tolist(), max_lp_residual=error)
    if budget * beta < 1.:
        return dict(row, status='outside_cone' if beta == 0. else 'over_budget',
                    radius_W=None, corner=None, dual=dict(normal=y.tolist(), budget_price=q))

    # Any interior offset is a convex mixture of the eight vertex offsets.
    # A vertex parallel to f leaves the wrench unchanged, hence has no limit.
    radii = []
    best = np.inf
    for corner, moment in zip(CORNERS, np.cross(CORNERS, b[:3]), strict=True):
        if not moment.any():
            radii.append(None)
            continue
        r, y, q, err = _ray(G, planes, b, np.r_[np.zeros(3), moment], budget)
        error = max(error, err)
        radii.append(r)
        if r < best:
            best = r
            row.update(corner=corner.tolist(), dual=dict(normal=y.tolist(), budget_price=q))
    assert np.isfinite(best)
    # The winning normal must support the entire box, including the other corners.
    u = np.array(row['dual']['normal'])
    price = row['dual']['budget_price']
    support = u @ b + best * np.abs(np.cross(b[:3], u[3:])).sum()
    assert abs(support - budget * price) < 2.e-7
    row.update(status='feasible', radius_W=best, corner_radii_W=radii, max_lp_residual=error)
    return row


def _mesh(vertices, faces):
    assert vertices.ndim == faces.ndim == 2 and vertices.shape[1] == faces.shape[1] == 3
    assert vertices.dtype == np.float64 and np.isfinite(vertices).all()
    assert faces.dtype.kind in 'iu' and faces.min() >= 0 and faces.max() < len(vertices)


def measure(cam, tool, P, M, *, budget=5., h=.0005, mu=.4):
    """Measure 35 bound poses sampled at 24 Hz, using the tool mesh at f30."""
    assert __debug__ and cam['kind'] in ('spoon', 'chopsticks')
    assert np.isfinite(cam['W']) and cam['W'] > 0. and np.isfinite(h) and h > 0.
    assert cam['axes'].shape == (3, 3) and np.isclose(np.linalg.norm(cam['axes'][:, 2]), 1.)
    _mesh(cam['food']['vertices_source'], cam['food']['faces'])
    _mesh(tool['vertices'], tool['faces'])
    for poses in (P, M):
        assert poses.shape == (35, 4, 4) and poses.dtype == np.float64
        assert np.isfinite(poses).all() and np.allclose(poses[:, 3], [0., 0., 0., 1.])
        assert np.allclose(np.linalg.det(poses[:, :3, :3]), 1.)
    # The pinched shape includes fixed isochoric strain at closure. Only its
    # subsequent motion and the tool poses must be proper rigid transforms.
    for R in (P[:, :3, :3], M[:, :3, :3] @ np.linalg.inv(M[0, :3, :3])):
        assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3))
    C, demands, sample = contact_demand(cam, tool, P, M, .25, thin=13)
    assert demands.shape == (35, 6)
    contact = shafts if cam['kind'] == 'chopsticks' else bowl
    patches = contact(sample, tool, cam['W'], h)
    G = force_cone(patches, C, mu, count=12)
    frames = [dict(frame=i, **box_margin(G, b, budget)) for i, b in enumerate(demands, 30)]
    bad = [f['frame'] for f in frames if f['radius_W'] is None]
    hardest = min(frames, key=lambda f: f['beta'])
    worst = hardest if bad else min(frames, key=lambda f: f['radius_W'])
    return dict(kind=cam['kind'], budget_mg=budget, h_W=h, mu=mu, rays_per_contact=12,
                assumed_plate_m=.25, fps=24, thin=13, center_tool_W=C.tolist(),
                contact_samples=[len(p) for p, n in patches], worst_frame=worst['frame'],
                peak_required_normal_mg=hardest['required_normal_mg'], infeasible=bad,
                radius_W=worst['radius_W'], frames=frames)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def saved(src, plan, **settings):
    """Check scene identity and a saved 65-frame trajectory before measuring."""
    req = _read(plan / 'request.json')
    keys = _read(src / 'identity.json')
    complete = _read(plan / 'complete.json')
    assert complete['tool'] == req['kind'] and complete['request'] == req['input_sha256'] == keys
    for file in ('scene.npz', 'surface.npz'):
        assert sha256((src / file).read_bytes()).hexdigest() == keys[file]
    with np.load(src / 'scene.npz') as scene, np.load(src / 'surface.npz') as surface:
        assert scene['plate'].shape == (4, 4) and scene['W'].shape == ()
        food = dict(vertices_source=surface['vertices_source'], faces=surface['faces'])
        # contact_demand reads only column 2, exactly plate_camera's normal.
        cam = dict(kind=req['kind'], axes=scene['plate'][:3, :3], W=float(scene['W']), food=food)
    with np.load(plan / 'motion.npz') as motion:
        attached = motion['load_attached']
        assert attached.dtype == bool and np.array_equal(attached, np.arange(65) >= 30)
        P, M = motion['poses_camera'], motion['material_poses_camera']
        vertices = motion['tool_vertices']
        assert vertices.ndim == 3 and vertices.shape[0] == len(attached)
        assert np.abs(vertices[30:] - vertices[30]).max() < 1.e-8 * cam['W']
        tool = dict(vertices=vertices[30], faces=motion['tool_faces'])
        result = measure(cam, tool, P[30:], M[30:], **settings)
    result.update(input_sha256=keys, motion_sha256=sha256((plan / 'motion.npz').read_bytes()).hexdigest())
    return result


def run(group, label):
    assert group in ('cross', 'click') and label.isidentifier()
    if group == 'cross':
        plans = [DATA / 'grid1' / (food + '_chopsticks') for food in ('potato', 'broccoli', 'pineapple')]
        plans += [DATA / 'cross/equilibrium4' / (food + '_spoon') for food in ('potato', 'pineapple')]
    else:
        grid = DATA / 'click/grid'
        plans = [grid / item['id'] for item in _read(grid / 'protocol.json')['attempts']
                 if item['tool'] in ('chopsticks', 'spoon')]
        assert len(plans) == len(set(plans)) == 12
    OUT.mkdir(exist_ok=True)
    folder = OUT / label
    folder.mkdir()
    for plan in plans:
        name, kind = plan.name.split('_')
        item = dict(plan=plan.relative_to(DATA).as_posix(), group=group)
        if group == 'click':
            entry = _read(plan.with_suffix('.exit.json'))
            assert entry['id'] == plan.name and entry['sample'] == name and entry['tool'] == kind
            assert entry['observed'] and entry['status'] in ('control', 'planning_failed')
            assert (entry['exit_code'] == 0) == (entry['status'] == 'control')
            item['planning'] = entry
            if entry['status'] == 'planning_failed':
                assert not (plan / 'motion.npz').exists()
                item['status'] = 'planning_failed'
        if 'status' not in item:
            result = saved(DATA / group / 'inputs' / name, plan)
            assert result['kind'] == kind
            item.update(status='measured', **result)
            print(plan.name, 'radius_W', result['radius_W'], 'worst', result['worst_frame'],
                  'infeasible', len(result['infeasible']), 'peak mg', result['peak_required_normal_mg'],
                  flush=True)
        else:
            print(plan.name, item['status'], flush=True)
        with (folder / (plan.name + '.json')).open('x', encoding='utf-8') as f:
            json.dump(item, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=('cross', 'click'))
    parser.add_argument('label', help='new output subdirectory name under com_margin')
    args = parser.parse_args()
    run(args.group, args.label)
