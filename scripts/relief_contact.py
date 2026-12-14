"""One frozen A=B angle on a force-checked reference. No change to binding time."""
import os
import sys
from ray_batch import T

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
for library in ("OPENBLAS", "OMP", "MKL", "NUMBA", "NUMEXPR", "BLIS"):
    os.environ[library + "_NUM_THREADS"] = "1"
WORK = T / "relief_contact1"
os.environ["NUMBA_CACHE_DIR"] = str(WORK / "numba")

from relief_balance import (balance, np, load, read, save, Path, sha, validate, prepare, calibrated_scene,
    motion_state, movement, T35, T61, curve, solid_center, project, triangle_volume,
    ConvexHull, raster_depth_normal, reach_points, minimum_margin, cv2, ray_system)
from solve_ray_motion import axes, plan_obstacles, budget_test
from transfer_density import support, current
from threadpoolctl import threadpool_info


def admit(cam, s, tool, path, rec, theta, out):
    """Same geometric gates as solve_ray_motion.solve, evaluated once, with margins logged."""
    kind, W, K, food = cam["kind"], cam["W"], cam["K"], cam["food"]
    chop = kind == "chopsticks"
    angle = float(np.rad2deg(np.linalg.norm(theta)))
    assert 0. < angle <= (20. if chop else 7.), ("rotation", angle)
    q, G, g, score = ray_system(cam, path)
    before, after = score(np.zeros(3)), score(theta)
    P0, M0, C0 = path(T61, np.zeros(3))
    P, M, C = path(T61, theta)
    assert np.array_equal(C, C0)
    baseline, effort = movement(P0, W), movement(P, W)
    v, V = food["vertices_source"], tool["vertices"]

    def visible(p, m):
        f = raster_depth_normal(v @ m[:3, :3].T + m[:3, 3], food["faces"], K, 640, 480)[0]
        t = raster_depth_normal(V @ p[:3, :3].T + p[:3, 3], tool["faces"], K, 640, 480)[0]
        assert np.isfinite(f).any() and np.isfinite(t).any()
        return float((f < t).sum() / np.isfinite(f).sum()), int(np.isfinite(np.minimum(f, t))[cam["target"]].sum())

    vis0, left0 = visible(P0[-1], M0[-1])
    assert left0 == 0 and abs(vis0 - rec["visibility"]) < .002, ("original visibility", vis0, left0)
    settings = dict(q=q.tolist(), G=G.tolist(), g=g.tolist(), pre=before, old_motion=baseline, old_visibility=vis0)
    save(out / "tangent.json", settings)
    assert effort["wrist_jerk"] <= 1.25 * baseline["wrist_jerk"], ("wrist jerk", effort, baseline)
    assert effort["angular_peak"] <= 1.15 * baseline["angular_peak"], ("angular peak", effort, baseline)
    n, o = cam["axes"][:, 2], cam["origin"]
    handle = P[:, :3, :3] @ np.array([-.45, 0., .03]) + P[:, :3, 3] / W
    back = handle[0] - C0[0] / W
    back -= n * (back @ n)
    assert np.linalg.norm(back) > 0.
    back /= np.linalg.norm(back)
    pull = handle[-1] - handle[0]
    assert np.linalg.norm(pull) < .53 and pull @ n > .02 and pull @ back > .015, ("reach", pull)

    def apply(Q, points):
        return points @ Q[:, :3, :3].transpose(0, 2, 1) + Q[:, None, :3, 3]

    rods = axes(tool, W) if chop else np.array([[[-.18, 0., .01], [-.62, 0., .04]]])
    handle_xy = project(apply(P, rods.reshape(-1, 3) * W), K).reshape(len(P), len(rods), 2, 2)
    a, b = handle_xy[:, :, 0], handle_xy[:, :, 1]
    if not chop:
        a, b = a[-1:], b[-1:]
    assert np.all(b[:, :, 0] > 644) and np.all(b[:, :, 0] > a[:, :, 0]), "right exit"
    y = a[:, :, 1] + (640 - a[:, :, 0]) * (b[:, :, 1] - a[:, :, 1]) / (b[:, :, 0] - a[:, :, 0])
    assert y.min() > 22 and y.max() < 458, ("exit height", y.min(), y.max())
    head = apply(P, reach_points(kind, tool, W))
    item = apply(M, v[ConvexHull(v).vertices])
    full = apply(P, V[ConvexHull(V).vertices])
    food_floor = float(((item - o) @ n).min() / W)
    tool_floor = float(((full - o) @ n).min() / W)
    assert full[..., 2].min() > .05 * W and tool_floor > 0. and food_floor >= -1.e-7, ("clearance", tool_floor, food_floor)
    margin = minimum_margin(project(np.concatenate([item, head], axis=1), K), 640, 480)
    assert margin.min() >= 17. and margin[-1] >= 18., ("framing", margin.min(), margin[-1])
    vis, left = visible(P[-1], M[-1])
    assert left == 0 and vis >= max(.54, vis0 - .025), ("visibility", left, vis, vis0)
    assert after["cost"] < before["cost"] and after["end_px"] < before["end_px"], ("actual cost", after, before)
    checks = dict(plate_clearance_W=tool_floor, food_clearance_W=food_floor, end_margin_px=float(margin[-1]),
                  exit_y_px=[float(y.min()), float(y.max())], final_target_pixels=left,
                  pull_W=[float(np.linalg.norm(pull)), float(pull @ n), float(pull @ back)])
    if chop:
        checks["exit_gap_px"] = float((y[:, 1] - y[:, 0]).min())
        assert checks["exit_gap_px"] > 7., ("shaft exit gap", checks)
        gap = plan_obstacles(cam, s)
        dense = path(np.linspace(0., 1., 481), theta)[0]
        clearance = np.array([gap(p, rods) for p in dense])
        assert clearance.shape == (481, 2) and np.isfinite(clearance).all()
        assert clearance.min() > 0., ("neighbour", clearance.min())
        checks["neighbour_gap_W"] = clearance.min(axis=0).tolist()
    return dict(**settings, post=after, visibility=vis, margin_px=float(margin.min()), motion=effort,
                angle_deg=angle, theta=theta.tolist(), rejected={}, candidates=1, geometry=checks)


def verify_support(cam, tool, old, motion, out):
    # f30..64 is the solver's binding interval. f28..64 additionally includes two true dwell samples.
    pressure = budget_test(cam, tool, old, out)
    verdict = pressure(motion["poses_camera"][30:], motion["material_poses_camera"][30:])
    assert verdict == "admissible", ("solve_ray_motion.budget_test", verdict)
    reports = {}
    for tag, m in (("before", old), ("after", motion)):
        for k in ("poses_camera", "material_poses_camera", "tool_vertices"):
            assert np.max(np.abs(m[k][28:30] - m[k][30])) < 1.e-8, ("dwell", k)
        force = support(cam, tool, m["poses_camera"][28:], m["material_poses_camera"][28:])
        save(out / ("support_" + tag + ".json"), force)
        assert [f["frame"] for f in force["frames"]] == list(range(28, 65))
        assert all(f["status"] == "feasible" and f["radius_W"] > 0. for f in force["frames"])
        assert 0. < force["peak_required_normal_mg"] <= 5., ("5 mg", tag, force["peak_required_normal_mg"])
        solver = read(out / ("force_" + tag + ".json"))
        assert not solver["infeasible"] and 0. < solver["peak_required_normal_mg"] <= 5.
        reports[tag] = {k: force[k] for k in ("peak_required_normal_mg", "radius_W")}
        print("support", tag, reports[tag], flush=True)
    assert reports["after"]["radius_W"] >= .95 * reports["before"]["radius_W"], ("tolerance", reports)
    return reports


def plan(src, base, out):
    assert out.parent == WORK and not out.exists()
    item, = [r for r in read(WORK / "plan.json")["cases"] if r["key"] == out.name]
    assert src == Path(item["src"]) and base == Path(item["base"])
    ref, prior = current(item)
    kind = read(base / "request.json")["kind"]
    assert kind in ("chopsticks", "spoon") and out.name.endswith("_" + kind)
    keys, x, s, target = prepare(src, kind, out)
    for folder in (base, ref):
        info = read(folder / "complete.json")
        assert info["request"] == keys and info["tool"] == kind
        assert read(folder / "request.json") == dict(kind=kind, input_sha256=keys)
        assert info["control_sha256"] == sha(folder / "control.npz")
    assert read(ref / "complete.json")["prior_sha256"] == sha(base / "control.npz")
    cam = calibrated_scene(s, dict(target=target), x["photo"], x["support"])
    assert np.array_equal(cam["target"], x["target"])
    old, ray = [load(f / "motion.npz") for f in (base, ref)]
    assert np.array_equal(old["load_attached"], np.arange(65) >= 30)
    for k in ("load_attached", "tool_vertices", "tool_faces"):
        assert np.array_equal(old[k], ray[k]), ("reference", k)
    rec = read(base / "withdraw.json")
    path = curve(cam, old, rec)
    expected = path(T35, np.array(prior["theta"]))
    for k, predicted in zip(("poses_camera", "material_poses_camera"), expected[:2], strict=True):
        assert old[k].shape == ray[k].shape == (65, 4, 4) and old[k].dtype == ray[k].dtype == np.float64
        assert np.array_equal(old[k][:31], ray[k][:31]) and np.max(abs(predicted - ray[k][30:])) < 1.e-8, k
    theta, frontier = balance(cam, path, prior)
    save(out / "frontier.json", frontier)
    print(out.name, "eta", frontier["eta"], "A B", frontier["gain"], frontier["retained"],
          "D L", frontier["old"], frontier["balanced"], frontier["ray"], flush=True)
    tool = motion_state(old, 30)[0]
    result = admit(cam, s, tool, path, rec, theta, out)
    assert np.max(np.abs(np.array(result["post"]["series_px"]) - frontier["series_px"][0])) < 1.e-8
    P, M, C = path(T35, theta)
    new = {k: a.copy() for k, a in old.items()}
    new["poses_camera"][31:] = P[1:]
    new["material_poses_camera"][31:] = M[1:]
    motion, test = validate([motion_state(new, i) for i in range(65)], cam)
    assert test["bind_frame"] == 30 and np.array_equal(motion["load_attached"], old["load_attached"])
    for k in ("poses_camera", "material_poses_camera"):
        assert np.array_equal(motion[k][:31], old[k][:31]) and np.isfinite(motion[k]).all()
        assert np.max(abs(motion[k][60:] - motion[k][60])) < 1.e-10
    delta = float(np.abs(P - old["poses_camera"][30:]).mean())
    changed = float(np.abs(P[1:] - ray["poses_camera"][31:]).mean())
    assert 0. < delta < np.inf and 0. < changed < np.inf
    food = s["model"]
    center = solid_center(food)
    dc = float(np.max(np.abs(M[:, :3, :3] @ center + M[:, :3, 3] - C)) / cam["W"])
    volume = triangle_volume(food["vertices_source"], food["faces"])
    assert dc < 1.e-8 and volume > 0.
    ev = max(abs(triangle_volume(food["vertices_source"] @ R[:3, :3].T + R[:3, 3], food["faces"]) / volume - 1) for R in M)
    assert ev < 1.e-8, ("volume", ev)
    print("pose delta_l1 vs base", delta, "vs ray", changed, "geometry", result["geometry"], flush=True)
    force = verify_support(cam, tool, old, motion, out)
    with (out / "motion.npz").open("xb") as f:
        np.savez_compressed(f, **motion)
    result.update(binding=test, relative_volume_error=float(ev), max_center_error_W=dc,
                  pose_delta_l1=delta, vs_ray_delta_l1=changed, old_sha256=prior["old_sha256"],
                  new_sha256=sha(out / "motion.npz"), parent=sha(ref / "orientation.json"), support=force)
    save(out / "orientation.json", result)


if __name__ == "__main__":
    assert len(sys.argv) == 4
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    threads = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
    assert threads and all(n == 1 for n in threads) and cv2.getNumThreads() == 1
    plan(*map(Path, sys.argv[1:]))
