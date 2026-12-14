"""Complete the monotonic coefficient range of the current 1/3-waypoint lift spline."""
import numpy as np
from scipy.spatial.transform import Rotation
from foodstateedit.utensils.wrist_lift import lift_basis, smooth, project, pose, unit


def extensions(cam, state, X1, R1, record):
    """Keep endpoint, knot time, jerk cost, framing and grip fixed. Search between grid cells."""
    P0, M0, X0, A, B, H, finger, tool = state
    W, n, K = cam['W'], cam['axes'][:, 2], cam['K']
    Z = float((X1-X0) @ n)
    up, side = Z*n, (X1-X0)-Z*n
    initial = P0[:3, :3]
    spin = Rotation.from_matrix(R1 @ initial.T).as_rotvec()
    X0_px = project(X0, K)
    direction = unit(project(X1,K)-X0_px)
    radius = np.sqrt(cam['target'].sum()/np.pi)
    link = np.linalg.solve(P0, M0)
    u = np.linspace(0., 1., 61)
    s, k = smooth(u), lift_basis(u)
    # For the original quintic basis, max(k'/s')=81/8, min(k'/s')=-81/16.
    # Thus s+q*k is monotone exactly on [-8/81,16/81]. The old grid ended at -.08.
    qmin, qmax = -8/81, 16/81
    high = min(qmax, .12/Z-s[20])
    low = max(0., .075/Z-s[20])
    assert high > low
    def jerk(x):
        return np.mean(np.sum((np.diff(x, 3, axis=0)*60**3)**2, axis=1))
    def schedule(q):
        phase = s+q*k
        assert np.diff(phase).min() > -1e-10
        return phase
    opts = []
    for a in np.linspace(high, low, 9):
        rise = schedule(a)
        for b in np.linspace(qmin, -.08, 7):
            side_clock = schedule(b)
            assert b < a - .015
            X = X0 + np.outer(rise, up) + np.outer(side_clock, side)
            screen = project(X, K)
            if (np.diff(screen, axis=0) @ direction).min() < -.02:
                continue
            progress = np.linalg.norm(screen[20]-X0_px)/radius
            for c in [qmin, -.08, -.06, -.04, -.02, 0.]:
                ang = schedule(c)
                R = Rotation.from_rotvec(ang[:,None]*spin).as_matrix() @ initial
                wrist = X + R@finger
                energy = jerk(wrist) + .5*jerk(X) + .06*jerk(ang[:,None]*spin)
                cost = energy/400. + (progress-1.)**2 + .5*((c+.04)/.08)**2
                opts.append((float(cost), a, b, c, energy, progress))
    assert opts
    for cost, a, b, c, energy, progress in sorted(opts):
        def sample(t, a=a, b=b, c=c):
            assert 15. <= t <= 32.
            u = np.clip((2*t-30.)/30., 0., 1.)
            s, k = smooth(u), lift_basis(u)
            C = X0 + (s+a*k)*up + (s+b*k)*side
            R = Rotation.from_rotvec(spin*(s+c*k)).as_matrix() @ initial
            P = pose(R,W*(C-R@A))
            return tool, P, P@link
        assert np.max(abs(sample(15.)[1]-P0)) < 1e-8
        assert np.max(abs(sample(15.)[2]-M0)) < 1e-8
        info = dict(record, offsets=[float(a),float(b),float(c)], jerk=float(energy),
                    waypoint_height=float(Z*(s[20]+a)), progress_radii=float(progress),
                    expanded_clock=True, waypoint_time=10/24, source_frame=30, last_moving_frame=60)
        yield sample, info
