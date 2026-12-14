"""Enforce the measured neighbouring columns on the *lift* as well as on spoon insertion."""
from itertools import chain
from seating_diagnose import T, OUT, np, sys, apply, load, read, save, spoon_shell, measure, solid_center
from seating_arc import extensions
from foodstateedit.utensils.pressure_contact import neighbour_points
from foodstateedit.utensils.wrist_lift import acquired, arcs, minimum_margin, project
from foodstateedit.utensils.camera_carry import reach_points
from foodstateedit.utensils.vertical_clearance import vertex_face


def column_gap(Q, v, faces):
    xy = v[:, :2]
    near = np.all((Q[:, :2] >= xy.min(0)) & (Q[:, :2] <= xy.max(0)), axis=1)
    h, x, y = vertex_face(Q[near], v, faces, 1.)
    assert np.isfinite(h) or np.isneginf(h)
    return -h


def nullable(x):
    assert np.isfinite(x) or np.isposinf(x)
    return float(x) if np.isfinite(x) else None


class Sweep:
    def __init__(self, cam, tool, points):
        self.cam, self.tool, self.Q = cam, tool, points
        self.U, self.O, self.W = cam['axes'], cam['origin'], cam['W']
        self.head = reach_points('spoon', tool, self.W)
        self.F = cam['food']
        assert self.Q.shape[1] == 3 and len(self.Q) > 100
        self.times = np.linspace(15., 30., 481)

    def row(self, at, t):
        mesh, P, M = at(t)
        assert mesh is self.tool
        A, B = apply(P, mesh['vertices']), apply(M, self.F['vertices_source'])
        steel, food = (A-self.O) @ self.U/self.W, (B-self.O) @ self.U/self.W
        head = apply(P, self.head)
        frame = minimum_margin(project(np.vstack([head, B]), self.cam['K']), 640, 480)
        return [column_gap(self.Q, steel, mesh['faces']), column_gap(self.Q, food, self.F['faces']),
                steel[:, 2].min(), food[:, 2].min(), frame]

    def audit(self, at, grid, dest):
        values = np.array([self.row(at, t) for t in grid])
        assert values.shape == (len(grid), 5) and np.isfinite(values[:, 2:]).all()
        assert (np.isfinite(values[:, :2]) | np.isposinf(values[:, :2])).all()
        names = ('spoon_neighbour_W', 'food_neighbour_W', 'spoon_plate_W', 'food_plate_W', 'head_frame_px')
        data = dict(t12=grid.tolist(), neighbours=len(self.Q), fields=list(names),
                    minimum={k:nullable(v.min()) for k, v in zip(names, values.T, strict=True)},
                    samples=[[nullable(x) for x in r] for r in values])
        save(dest, data)
        print(dest.name, data['minimum'], flush=True)
        return values

    def choose(self, path, record, folder):
        # The same endpoint and wrist orientation admit several smooth lift arcs.
        # Test the originally selected one first. Preserve it if no further constraint binds.
        v = self.audit(path, self.times, folder/'lift_initial.json')
        assert v[:, 2].min() > 0 and v[:, 3].min() >= -1.e-7 and v[:, 4].min() >= 17.
        gap = v[:, :2].min(1)
        if gap.min() > .0005:
            save(folder/'arc_search.json', dict(required=False, original_passed=True))
            return path, record

        tool, p0, m0 = path(15.)
        _, p1, m1 = path(30.)
        state = acquired(self.cam, tool, p0, m0)
        destination = apply(m1, solid_center(self.F)) / self.W
        tests = [int(gap.argmin())]
        trials = []
        given = self.cam, state, destination, p1[:3,:3], record
        for arc, detail in chain(arcs(*given), extensions(*given)):
            # A failed time is a valid witness for rejecting another candidate.
            order = tests + [j for j in range(len(self.times)) if j not in tests]
            reason = 'clear'
            gaps = np.full(len(self.times), np.nan)
            for k, idx in enumerate(order, 1):
                q = self.row(arc, self.times[idx])
                gaps[idx] = min(q[:2])
                if min(q[:2]) <= .0005:
                    reason = 'neighbour'
                elif q[2] <= 0 or q[3] < -1.e-7:
                    reason = 'plate'
                elif q[4] < 17.:
                    reason = 'frame'
                if reason != 'clear':
                    if idx not in tests:
                        tests.append(idx)
                    break
            last_t = self.times[idx]
            dense = []
            if reason == 'clear':
                # Crossing the projected edge of a neighbouring column can change
                # the gap abruptly. Subdivide intervals bordering the closest approach.
                assert not np.isnan(gaps).any()
                intervals = np.flatnonzero(np.minimum(gaps[:-1], gaps[1:]) < .012)
                for i in intervals:
                    for t in np.linspace(self.times[i], self.times[i+1], 33)[1:-1]:
                        q = self.row(arc, t)
                        dense.append([float(t), nullable(q[0]), nullable(q[1])])
                        last_t = float(t)
                        if min(q[:2]) <= .0005:
                            reason = 'interleaved_neighbour'
                            break
                    if reason != 'clear':
                        break
            trials.append(dict(offsets=detail['offsets'], expanded_clock='expanded_clock' in detail,
                               result=reason, tested=k, last_t12=last_t, close_approach=dense,
                               last_row=[nullable(x) for x in q]))
            if reason == 'clear':
                assert k == len(self.times)
                assert np.max(abs(arc(30.)[1]-p1)) < 1e-8 and np.max(abs(arc(30.)[2]-m1)) < 1e-8
                print('lift changed under neighbour constraint', len(trials), record['offsets'], detail['offsets'], flush=True)
                save(folder/'arc_search.json', dict(required=True, original_passed=False,
                                                    trials=trials, witnesses=self.times[tests].tolist()))
                def revised(t):
                    return path(t) if t < 15. else arc(t)
                return revised, detail
        save(folder/'arc_search.json', dict(required=True, original_passed=False,
                                            trials=trials, witnesses=self.times[tests].tolist()))
        raise RuntimeError(('No admissible lift arc at the chosen destination', len(trials)))


def probe(name, out):
    """Use the cached 30th and 60th poses to study the arc constraint alone. Do not emit."""
    src, base = T/'click/inputs'/name, T/'click/grid'/(name+'_spoon')
    out.mkdir(parents=True)
    x, food, m = load(src/'scene.npz'), load(src/'surface.npz'), load(base/'motion.npz')
    W, n = float(x['W']), x['plate'][:3, 2]
    ex = np.array([1., 0., 0.]) - n[0]*n
    ex /= np.linalg.norm(ex)
    U = np.column_stack([ex, np.cross(ex,n), n])
    cam = dict(kind='spoon', W=W, food=food, axes=U, origin=x['plate'][:3, 3],
               K=np.diag([5/3, 5/3, 1.]) @ x['K'], target=x['target'])
    tool = spoon_shell(W)[0]
    Q = neighbour_points(cam, dict(state=dict(intrinsics=x['K'],original_depth=x['depth']),
                                   distance_to_other=x['distance']))
    solver = Sweep(cam, tool, Q)
    P, M = m['poses_camera'][30:], m['material_poses_camera'][30:]
    data = acquired(cam, tool, P[0], M[0])
    end = apply(M[-1], solid_center(food)) / W
    record = read(base/'withdraw.json')
    arc, detail = next(arcs(cam, data, end, P[-1, :3, :3], record))
    assert np.max(abs(P-np.stack([arc(i/2.)[1] for i in range(30,65)]))) < 1e-9
    path, revised = solver.choose(arc, record, out)
    save(out/'probe_arc.json', revised)
    PP, MM = [np.stack([path(t/2.)[i] for t in range(30,65)]) for i in (1,2)]
    result = measure(cam, tool, PP, MM)
    save(out/'probe_force.json', result)
    print('probe only', result['infeasible'], result['radius_W'], flush=True)
    assert not result['infeasible'] and result['radius_W'] > 0.


if __name__ == '__main__':
    assert len(sys.argv) == 3 and sys.argv[1].isalnum() and sys.argv[2] in ('s01', 's03')
    probe(sys.argv[2], OUT/sys.argv[1]/(sys.argv[2]+'_spoon'))
