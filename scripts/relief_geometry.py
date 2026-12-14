"""Fixed-pair geometry only. Run with py -3.13 -Bu scripts/relief_geometry.py [--verify]."""
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

if not __debug__:
    raise RuntimeError("relief_geometry requires Python assertions")
for name in ("OPENBLAS", "MKL", "OMP", "BLIS", "NUMBA", "NUMEXPR"):
    os.environ[name + "_NUM_THREADS"] = "1"

import cv2
import numpy as np
from threadpoolctl import threadpool_info

from ray_batch import ROOT, T, output, prior

sys.path.insert(0, str(ROOT))
from ray_lift import endpoints, forward_jacobian, smooth, solid_center, source_rays

RAY = T / "ray1"
DEST = T / "relief_geometry"
FRAMES = np.arange(31, 61)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(error, tol):
    peak = float(np.max(np.abs(error)))
    assert peak < tol, (peak, tol)
    return peak


def geometry(src):
    hashes = {k: digest(src / k) for k in ("scene.npz", "surface.npz")}
    assert hashes == read(src / "identity.json")
    with np.load(src / "scene.npz", allow_pickle=False) as scene:
        assert scene["photo"].shape == (480, 640, 3) and scene["depth"].shape == (288, 384)
        K = np.diag([5 / 3, 5 / 3, 1.]) @ scene["K"]
    assert K.shape == (3, 3) and np.isfinite(K).all() and np.linalg.det(K) > 0
    assert np.array_equal(K[2], [0., 0., 1.])
    with np.load(src / "surface.npz", allow_pickle=False) as f:
        s = dict(f)
    faces, mask = s["faces"], s["observed_faces"]
    assert mask.dtype == bool and mask.shape == (len(faces),) and mask.any()
    assert faces.shape[1:] == (3,) and faces.min() >= 0 and faces.max() < len(s["vertices_source"])
    a, b, w = source_rays(s, K)
    assert a.dtype == b.dtype == w.dtype == K.dtype == np.float64
    assert np.array_equal(s["vertices_source"], np.vstack((a, b)))
    assert (0 < w).all() and abs(w.sum() - 1) < 1.e-12 and (0 < a[:, 2]).all()
    assert (b[:, 2] > a[:, 2]).all()  # Strict thickness is needed for the ratio, not the difference formula.
    r = a / a[:, 2, None]
    check(b - r * b[:, 2, None], 1.e-12)
    gram = r.T @ (w[:, None] * r)
    assert np.linalg.eigvalsh(gram)[0] > 0 and np.linalg.cond(gram) < 1.e6
    c = np.linalg.solve(gram, r.T @ (w / a[:, 2]))
    assert np.isfinite(c).all() and (r @ c > 0).all()
    check(r.T @ (w * (r @ c - 1 / a[:, 2])), 1.e-12)
    flat = r / (r @ c)[:, None]
    check(flat @ c - 1, 1.e-12)
    fit = dict(source_sha256=hashes, vertices=len(a), K=K.tolist(), plane=c.tolist(),
               min_thickness=float((b[:, 2] - a[:, 2]).min()),
               plane_in_front_weight=float(w[flat[:, 2] < a[:, 2]].sum()))
    return (a, b, flat, w, K, solid_center(s)), fit


def motion(folder, expected, request):
    assert read(folder / "request.json") == request
    assert digest(folder / "motion.npz") == expected
    with np.load(folder / "motion.npz", allow_pickle=False) as data:
        attached = data["load_attached"]
        assert attached.dtype == bool and np.array_equal(attached, np.arange(65) >= 30)
        P, M = data["poses_camera"], data["material_poses_camera"]
    for x in (P, M):
        assert x.shape == (65, 4, 4) and x.dtype == np.float64 and np.isfinite(x).all()
        check(x[:, 3] - [0., 0., 0., 1.], 1.e-12)
        check(x[60:] - x[60], 1.e-12)
        check(np.linalg.det(x[30:, :3, :3]) - 1, 1.e-9)
    R = P[30:, :3, :3]
    check(R @ R.transpose(0, 2, 1) - np.eye(3), 1.e-9)
    link = np.linalg.solve(P[30], M[30])
    check(P[30:] @ link - M[30:], 1.e-9)
    return P, M, link


def measure(data, path, recorded):
    a, b, flat, w, K, C = data
    P, M, link = path
    M = M[FRAMES]
    R = P[FRAMES, :3, :3]
    beta = smooth((FRAMES - 30) / 30.)
    assert M.shape == (30, 4, 4) and np.all(beta > 0)

    def point(y):
        X = y @ M[:, :3, :3].transpose(0, 2, 1) + M[:, None, :3, 3]
        pixel, J = forward_jacobian(X, K)
        assert np.array_equal(pixel, endpoints(y, M, K))
        assert pixel.shape == (30, len(w), 2) and np.isfinite(pixel).all()
        # Differential at this stored arm, in local utensil axes about the fixed material centre.
        lever = (y - C) @ link[:3, :3].T
        spin = np.cross(np.eye(3)[:, None, :], lever).transpose(1, 2, 0)
        dX = (R[:, None] @ spin) * beta[:, None, None, None]
        return pixel, J @ dX, X[:, :, 2], dX[:, :, 2, :] / X[:, :, 2, None]

    pa, Ja, da, _ = point(a)
    pb, Jb, db, gb = point(b)
    pf, Jf, df, gf = point(flat)
    za, zb, zf = a[:, 2], b[:, 2], flat[:, 2]
    r = a / za[:, None]
    ell = r @ (K @ M[:, :3, :3]).transpose(0, 2, 1)
    m = M[:, :3, 3] @ K.T
    v = ell[:, :, :2] * m[:, None, 2, None] - ell[:, :, 2, None] * m[:, None, :2]
    d, h = pa - pb, pa - pf
    rho = ((zf - za) / (zb - za)) * (db / df)
    errors = dict(
        d_px=check(d - v * ((za - zb) / (da * db))[:, :, None], 1.e-9),
        h_px=check(h - v * ((za - zf) / (da * df))[:, :, None], 1.e-9),
        ratio_px=check(h - rho[:, :, None] * d, 1.e-8))

    def gradient(e, J):
        e2 = np.sum(e * e, axis=2)
        series = np.sqrt(e2 @ w)
        assert series.shape == (30,) and np.isfinite(series).all() and np.all(series > 0)
        rms = float(np.sqrt(np.mean(series ** 2)))
        ej = np.einsum("tij,tijk->tik", e, J)
        g = np.einsum("tik,i->k", ej, w) / (30 * rms ** 2)
        assert 0 < np.linalg.norm(g) < np.inf
        return rms, series, g, e2, ej

    D, Dt, gD, d2, dJ = gradient(d, Ja - Jb)
    L, Lt, gL, _, _ = gradient(h, Ja - Jf)
    errors["stored_D_px"] = check(Dt - recorded["series_px"], 1.e-9)
    check([D - recorded["rms_px"], Dt[-1] - recorded["end_px"]], 1.e-9)
    weight = w * d2 / (30 * D ** 2)
    check(weight.sum() - 1, 1.e-12)
    errors["L2_over_D2"] = check(np.sum(weight * rho ** 2) - (L / D) ** 2, 1.e-10)
    # Differentiate h = rho d without dividing by d or by rho, either of which can vanish.
    term = rho[:, :, None] ** 2 * (dJ + d2[:, :, None] * (gb - gf))
    errors["grad_log_L"] = check(np.einsum("tik,i->k", term, w) / (30 * L ** 2) - gL, 1.e-9)
    scaled = np.linalg.norm(gD) * np.linalg.norm(gL)
    cosine = float(gD @ gL / scaled)
    fraction = float(np.linalg.norm(np.cross(gD, gL)) / scaled)
    check(cosine ** 2 + fraction ** 2 - 1, 1.e-12)
    report = dict(D_px=D, L_px=L, L_over_D=L / D, D_series_px=Dt.tolist(), L_series_px=Lt.tolist(),
                  max_abs_rho=float(np.max(abs(rho))), max_abs_db_over_df_minus_one=float(np.max(abs(db / df - 1))),
                  grad_log_D=gD.tolist(), grad_log_L=gL.tolist(), gradient_cosine=cosine,
                  D_slope_fraction_at_constant_L=fraction, max_abs_error=errors)
    return report, weight, rho ** 2, d, h


def pair(q):
    key, src, base = q["key"], Path(q["src"]), Path(q["base"])
    new = RAY / key
    data, fit = geometry(src)
    request = dict(kind=key.split("_")[1], input_sha256=fit["source_sha256"])
    ori = read(new / "orientation.json")
    old = motion(base, ori["old_sha256"], request)
    ray = motion(new, ori["new_sha256"], request)
    for before, after in zip(old[:2], ray[:2]):
        assert np.array_equal(before[:31], after[:31])
    check(old[2] - ray[2], 1.e-12)
    C = np.r_[data[-1], 1.]
    check((old[1] - ray[1]) @ C, 1.e-10)
    pose_change = float(np.abs(ray[0][30:] - old[0][30:]).mean())
    check(pose_change - ori["pose_delta_l1"], 1.e-10)
    o, p0, s0, d0, h0 = measure(data, old, ori["pre"])
    n, p1, s1, d1, h1 = measure(data, ray, ori["post"])
    assert ori["pre"]["cost"] > 0
    g_error = check(o["grad_log_D"] - np.array(ori["g"]) / ori["pre"]["cost"], 1.e-9)
    reweight = float(np.sum((p1 - p0) * (s0 + s1) / 2))
    perspective = float(np.sum((s1 - s0) * (p0 + p1) / 2))
    delta_F = n["L_over_D"] ** 2 - o["L_over_D"] ** 2
    check(delta_F - reweight - perspective, 1.e-10)
    delta = dict(pose=pose_change, d_px=float(np.abs(d1 - d0).mean()), h_px=float(np.abs(h1 - h0).mean()))
    assert all(0. < v < np.inf for v in delta.values()), (key, delta)
    dt = np.array(n["D_series_px"]) - o["D_series_px"]
    lt = np.array(n["L_series_px"]) - o["L_series_px"]
    counts = dict(both_down=int(np.sum((dt < 0) & (lt < 0))), both_up=int(np.sum((dt > 0) & (lt > 0))),
                  opposite=int(np.sum(dt * lt < 0)), tied=int(np.sum((dt == 0) | (lt == 0))))
    assert sum(counts.values()) == 30
    print(key, "D", o["D_px"], "->", n["D_px"], "L", o["L_px"], "->", n["L_px"],
          "delta_l1", delta, "frames", counts, flush=True)
    return dict(key=key, source=src.relative_to(T).as_posix(), baseline=base.relative_to(T).as_posix(),
                motion_sha256=dict(old=ori["old_sha256"], new=ori["new_sha256"]),
                orientation_sha256=digest(new / "orientation.json"), fit=fit, old=o, new=n, delta_l1=delta,
                frames=FRAMES.tolist(), frame_counts=counts, grad_log_D_record_error=g_error,
                relative_L_over_D_change=n["L_over_D"] / o["L_over_D"] - 1,
                change_L2_over_D2=dict(total=delta_F, redistribution=reweight, perspective=perspective))


def summarize(rows):
    arms = [r[a] for r in rows for a in ("old", "new")]
    totals = {k: sum(r["frame_counts"][k] for r in rows) for k in rows[0]["frame_counts"]}
    errors = {k: max(a["max_abs_error"][k] for a in arms) for k in arms[0]["max_abs_error"]}
    errors["grad_log_D_record"] = max(r["grad_log_D_record_error"] for r in rows)
    stats = dict(pairs=len(rows), photos=len({r["source"] for r in rows}),
                 paired_vertices=sum(r["fit"]["vertices"] for r in rows), frame_counts=totals,
                 max_abs_error=errors, max_abs_rho=max(a["max_abs_rho"] for a in arms),
                 max_abs_db_over_df_minus_one=max(a["max_abs_db_over_df_minus_one"] for a in arms))
    shifts = [abs(r["relative_L_over_D_change"]) for r in rows]
    stats["median_abs_relative_L_over_D_change"] = float(np.median(shifts))
    stats["max_abs_relative_L_over_D_change"] = max(shifts)
    for label in ("old", "new"):
        paths = [r[label] for r in rows]
        fractions = [a["D_slope_fraction_at_constant_L"] for a in paths]
        stats[label] = dict(min_gradient_cosine=min(a["gradient_cosine"] for a in paths),
                            median_slope_fraction=float(np.median(fractions)), max_slope_fraction=max(fractions))
    for k in ("D", "L"):
        o, n = [np.array([r[label][k + "_px"] for r in rows]) for label in ("old", "new")]
        stats[k] = dict(mean_old_px=float(o.mean()), mean_new_px=float(n.mean()),
                        reduction_of_mean=float(1 - n.mean() / o.mean()), decreased=int(np.sum(n < o)))
    return stats


def main():
    assert sys.argv[1:] in ([], ["--verify"])
    verify = len(sys.argv) == 2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    pools = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
    assert pools and all(n == 1 for n in pools) and cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
    np.seterr(all="raise")
    cases = prior()
    plan = read(RAY / "plan.json")
    assert cases == plan["cases"] and len({q["key"] for q in cases}) == 11
    assert len({q["src"] for q in cases}) == 6
    assert digest(ROOT / "scripts/ray_lift.py") == plan["sources"][str(Path("scripts/ray_lift.py"))]
    files = [ROOT / "scripts" / (p + ".py") for p in ("relief_geometry", "ray_batch", "ray_lift")]
    files += [ROOT / "foodstateedit/utensils" / (p + ".py")
              for p in ("natural_motion", "rolling_contact", "contact_actions", "wrist_lift")]
    files += [T / "grid1/all_attempts.json", RAY / "plan.json"]
    sha = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}

    if not verify:
        DEST.mkdir()

    def record(path, report):
        if verify:
            assert read(path) == report, path
        else:
            output(path, report)

    rows = []
    for q in cases:
        row = pair(q)
        record(DEST / (q["key"] + ".json"), row)
        rows.append(row)
    stats = summarize(rows)
    assert stats["pairs"] == 11 and stats["photos"] == 6 and sum(stats["frame_counts"].values()) == 330
    assert all(digest(ROOT / name) == h for name, h in sha.items())
    cases_sha = {r["key"]: digest(DEST / (r["key"] + ".json")) for r in rows}
    record(DEST / "summary.json", dict(stats=stats, sources_sha256=sha, case_json_sha256=cases_sha,
                                       blas_threads=pools, opencv_threads=cv2.getNumThreads(),
                                       python=sys.version, numpy=np.__version__, opencv=cv2.__version__))
    print("verified" if verify else "created", stats, flush=True)


if __name__ == "__main__":
    main()
