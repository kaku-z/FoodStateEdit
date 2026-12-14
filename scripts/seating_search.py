"""Re-seat a rigid load on its last support pose by a small change in the terminal tilt."""
from seating_diagnose import (OUT, T, aperture, load, read, save, inspect, measure, np, sys, apply,
                              spoon_shell, solid_center)
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from foodstateedit.utensils.rolling_contact import tilt
from foodstateedit.utensils.swept_spoon import separation_cam, full_support
from foodstateedit.utensils.rolling_contact import support_record
from foodstateedit.utensils.contact_actions import smooth


class Tilt:
    """Hold the horizontal projection of the leading toe fixed. Resolve vertical height exactly."""

    def __init__(self, cam, tool, approach):
        self.cam, self.tool = cam, tool
        self.U, self.O, self.W = cam['axes'], cam['origin'], cam['W']
        self.n = self.U[:, 2]
        f = cam['food']
        self.C = solid_center(f)
        self.B = self.C - ((self.C-self.O) @ self.n)*self.n
        self.v = f['vertices_source']
        xy = self.U[:, :2]
        offsets = f['underside_source'] - self.B
        self.toe = offsets[np.argmax((offsets @ xy) @ ((approach[:3, 3] - self.B) @ xy))]
        self.gap = separation_cam(cam, tool)

    def slope(self, M):
        a = M[:3, :3] @ self.n @ self.U
        assert a[2] > .6
        return a[:2] / a[2]

    def pose(self, P, g):
        assert g.shape == (2,) and np.isfinite(g).all()
        R = tilt(self.U, -g / np.sqrt(1. + g @ g))
        A = np.eye(4)
        A[:3, :3] = R
        axes = self.U[:, :2]
        A[:3, 3] = self.B + axes @ (axes.T @ (self.toe - R @ self.toe)) - R @ self.B
        dz = self.gap(P, A)[0]
        assert np.isfinite(dz)
        floor = -np.min((apply(A, self.v) - self.O) @ self.n)/self.W
        A[:3, 3] += max(dz, floor)*self.n*self.W
        assert np.linalg.norm(g-self.slope(A)) < 1e-10
        return A

    def height(self, A):
        return float((apply(A, self.C)-self.O) @ self.n / self.W)

    def solve(self, P, M, folder):
        g0 = self.slope(M)
        assert np.max(np.abs(self.pose(P, g0)-M)) < 1e-9
        history = []
        def loss(x):
            m = self.pose(P, x)
            value = self.height(m)
            history.append(dict(g=x.tolist(), height_W=value))
            return value
        radius = .05
        res = minimize(loss, g0, method='Nelder-Mead',
                       bounds=list(zip(g0-radius, g0+radius, strict=True)),
                       options=dict(maxiter=260, xatol=1e-9, fatol=1e-12,
                                    initial_simplex=g0+np.array([[0., 0.], [.005, 0.], [0., .005]])))
        save(folder/'potential_trace.json', dict(success=bool(res.success), message=res.message,
                                                  evaluations=history, optimum=res.x.tolist(), radius=radius))
        assert res.success and np.isfinite(res.fun), res.message
        dg = res.x - g0
        assert 0 < np.max(abs(dg)) < radius - 1e-6, dg
        final = self.pose(P, res.x)
        height0, height1 = self.height(M), self.height(final)
        assert height1 < height0 and abs(height1-res.fun) < 1e-10
        L = np.linalg.solve(P, final)
        rho = aperture(apply(L, self.v)/self.W)
        angle = np.rad2deg(Rotation.from_matrix(final[:3, :3] @ M[:3, :3].T).magnitude())
        d = float(np.abs(final-M).mean())
        assert np.isfinite(d) and d > 0 and np.all(rho < 1.)
        info = dict(original_slope=g0.tolist(), delta_slope=dg.tolist(), evaluations=len(history),
                    old_com_W=height0, new_com_W=height1, max_projected_radius=float(rho.max()),
                    change_deg=float(angle), matrix_delta_l1=d)
        save(folder/'seat.json', info)
        print('terminal tilt', info, flush=True)
        return final, dg

    def blend(self, path, contact, dg):
        # Before the final quarter of the entry, keep the initial pivot and first contact.
        begin = 14. - .25*(14. - contact)
        assert contact < begin < 14.
        _, P, M = path(14.)
        end = self.pose(P, self.slope(M)+dg)
        link = np.linalg.solve(P, end)

        def sample(t):
            mesh, pose, state = path(t)
            assert mesh is self.tool
            if t <= begin:
                return mesh, pose, state
            if t >= 14.:
                return mesh, pose, pose @ link
            g = self.slope(state) + smooth((t-begin)/(14.-begin))*dg
            return mesh, pose, self.pose(pose, g)
        return sample


def probe(name, out):
    """Diagnosis only. Reuse the old utensil poses here to isolate the changed binding."""
    src = T / 'click/inputs' / name
    base = T / 'click/grid' / (name+'_spoon')
    out.mkdir(parents=True)
    x, food = load(src/'scene.npz'), load(src/'surface.npz')
    W, n = float(x['W']), x['plate'][:3, 2]
    ex = np.array([1., 0., 0.]) - n[0]*n
    ex /= np.linalg.norm(ex)
    U = np.column_stack([ex, np.cross(ex,n), n])
    cam = dict(kind='spoon', W=W, food=food, axes=U, origin=x['plate'][:3, 3])
    tool = spoon_shell(W)[0]
    traj = load(base/'motion.npz')
    P, M = traj['poses_camera'][30:], traj['material_poses_camera'][30:]
    assert np.allclose(P[0], traj['poses_camera'][28])
    assert np.allclose(M[0], traj['material_poses_camera'][28])
    assert np.array_equal(tool['vertices'], traj['tool_vertices'][30])
    solver = Tilt(cam, tool, traj['poses_camera'][14])
    final, dg = solver.solve(P[0], M[0], out)
    row = support_record(cam, 14., (tool, P[0], final), full_support(cam, tool))
    print('seated support', row, flush=True)
    assert row['min_clearance'] > -1e-8 and row['gravity_margin_W'] > 0
    moved = P @ np.linalg.solve(P[0], final)
    result = measure(cam, tool, P, moved)
    save(out/'probe_force.json', result)
    print('diagnostic only, revised binding at old spoon poses, infeasible', result['infeasible'],
          'radius_W', result['radius_W'], 'max mg', result['peak_required_normal_mg'], flush=True)
    inspect(cam, tool, P, moved, dict(rows=[row]), out)
    assert not result['infeasible'] and result['radius_W'] > 0.


if __name__ == '__main__':
    assert len(sys.argv) == 3 and sys.argv[1].isalnum() and sys.argv[2] in ('s01','s03')
    probe(sys.argv[2], OUT/sys.argv[1]/(sys.argv[2]+'_spoon'))
