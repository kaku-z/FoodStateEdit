"""Read back poses, force certificates and both endpoint controls for the fixed A=B trials."""
from relief_contact_batch import WORK, ROOT, T, cases, read, sha, output, Path, sys
import numpy as np


def data(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def compare_control(new, before):
    rgb = np.bitwise_xor.accumulate(before["xor"], axis=0)
    assert rgb.shape == new.shape == (65, 480, 640, 3) and rgb.dtype == new.dtype == np.uint8
    assert np.array_equal(new[:31], rgb[:31])
    diff = np.abs(new.astype(np.int16) - rgb)
    active = np.any(diff > 0, axis=-1)
    assert not active[:31].any() and active[31:].any() and active[-1].any()
    return dict(changed_pixels=int(active.sum()), mean_delta_l1=float(diff.mean()),
                active_delta_l1=float(diff[active].mean()), changed_per_frame=active.sum((1, 2)).tolist())


def case(item):
    key = item["key"]
    src, base, ref = (Path(item[k]) for k in ("src", "base", "reference"))
    out = WORK / key
    ori, fr, finished = [read(out / (n + ".json")) for n in ("orientation", "frontier", "complete")]
    assert ori["old_sha256"] == sha(base / "motion.npz") and ori["new_sha256"] == sha(out / "motion.npz")
    assert ori["parent"] == sha(ref / "orientation.json") and ori["binding"] == finished["binding"]
    assert ori["binding"]["bind_frame"] == 30 and ori["candidates"] == 1 and not ori["rejected"]
    angle = np.array(read(ref / "orientation.json")["theta"]) * fr["eta"]
    assert np.array_equal(np.array(ori["theta"]), angle)
    assert len(fr["knots"]) == len(fr["utilities"]) == 17
    assert np.all(np.diff(fr["utilities"], axis=0) * [1., -1.] > 0.)
    assert [r["frame"] for r in finished["reproduction"]] == [40, 60]
    assert all(r["mean"] < .0002 and r["max"] <= 1 and r["seg"] == 0 for r in finished["reproduction"])
    assert finished["request"] == read(src / "identity.json")
    assert all(sha(src / k) == h for k, h in finished["request"].items())
    delta = []
    old, new, full = [data(p / "motion.npz") for p in (base, out, ref)]
    scene, surf = [data(src / (n + ".npz")) for n in ("scene", "surface")]
    K = np.diag([5 / 3, 5 / 3, 1.]) @ scene["K"]
    a, b = surf["top_source"], surf["underside_source"]
    r = a / a[:, 2, None]
    assert (r @ fr["inverse_plane"] > 0.).all()
    f = r / (r @ fr["inverse_plane"])[:, None]
    tri = surf["faces"][surf["observed_faces"]]
    uv = (r @ K.T)[:, :2]
    points = uv[tri]
    area = np.abs(np.linalg.det(points[:, 1:] - points[:, :1])) / 2
    w = np.bincount(tri.ravel(), np.repeat(area / 3., 3), minlength=len(r))
    assert w.shape == (len(a),) and w.sum() > 100 and np.all(w > 0)
    w /= w.sum()
    for name, m in (("old", old), ("balanced", new), ("ray", full)):
        assert np.array_equal(m["load_attached"], np.arange(65) >= 30)
        for k in ("poses_camera", "material_poses_camera", "tool_vertices"):
            assert np.array_equal(m[k][:31], old[k][:31])
        M = m["material_poses_camera"][31:61]
        # Recompute both RMS with the common closed-form projective numerator.
        ell = r @ (K @ M[:, :3, :3]).transpose(0, 2, 1)
        t = M[:, :3, 3] @ K.T
        v = ell[:, :, :2] * t[:, None, 2, None] - ell[:, :, 2, None] * t[:, None, :2]
        v2 = np.sum(v ** 2, axis=-1)
        def depth(y):
            z = ell[:, :, 2] * y[:, 2] + t[:, None, 2]
            assert np.isfinite(z).all() and z.min() > 0.
            return z
        series = np.array([np.sqrt((v2 * ((a[:, 2] - y[:, 2]) / (depth(a) * depth(y))) ** 2) @ w)
                           for y in (b, f)])
        delta.append(float(np.max(abs(np.sqrt((series ** 2).mean(axis=1)) - fr[name]))))
        if name == "balanced":
            delta.append(float(np.max(abs(series - fr["series_px"]))))
    assert max(delta) < 1.e-8
    D0, L0 = fr["old"]
    D, L = fr["balanced"]
    D1, L1 = fr["ray"]
    assert D0 > D > D1 > 0. and L0 > L > L1 > 0.
    A, B = (D0 ** 2 - D ** 2) / (D0 ** 2 - D1 ** 2), (L / L0) ** 2
    assert max(abs(A - B), abs(A - fr["gain"]), abs(B - fr["retained"])) < 1.e-6
    support = {}
    for tag in ("before", "after"):
        for label, first in (("force", 30), ("support", 28)):
            p = read(out / (label + "_" + tag + ".json"))
            assert [z["frame"] for z in p["frames"]] == list(range(first, 65))
            assert all(z["status"] == "feasible" and z["max_lp_residual"] < 2.e-7 for z in p["frames"])
            assert p["peak_required_normal_mg"] == max(z["required_normal_mg"] for z in p["frames"]) <= 5.
            assert p["radius_W"] == min(z["radius_W"] for z in p["frames"]) > 0.
            support[label + "_" + tag] = {k: p[k] for k in ("peak_required_normal_mg", "radius_W")}
    for label in ("force", "support"):
        assert support[label + "_after"]["radius_W"] >= .95 * support[label + "_before"]["radius_W"]
    assert finished["prior_sha256"] == sha(base / "control.npz")
    assert finished["control_sha256"] == sha(out / "control.npz")
    ctl = data(out / "control.npz")
    rgb = np.bitwise_xor.accumulate(ctl["xor"], axis=0)
    assert np.array_equal(rgb[0], scene["photo"])
    assert ctl["labels"].shape == (65, 480, 640) and not ctl["labels"][-1, scene["target"]].any()
    assert all(np.all(np.any(ctl["labels"][31:] == k, axis=(1, 2))) for k in (1, 2))
    stats = {}
    for name, folder in (("base", base), ("ray", ref)):
        assert sha(folder / "control.npz") == read(folder / "complete.json")["control_sha256"]
        prior = data(folder / "control.npz")
        assert np.array_equal(ctl["labels"][:31], prior["labels"][:31])
        stats[name] = compare_control(rgb, prior)
        assert stats[name]["mean_delta_l1"] > 0.
    assert finished["active"] == stats["base"]["changed_per_frame"]
    for k in ("mean_delta_l1", "active_delta_l1", "changed_pixels"):
        assert finished[k] == stats["base"][k]
    print(key, "eta", fr["eta"], "A", A, "B", B, "mg", support["support_after"]["peak_required_normal_mg"],
          "changed pixels", [q["changed_pixels"] for q in stats.values()],
          "delta_l1", [q["mean_delta_l1"] for q in stats.values()], flush=True)
    files = ("orientation.json", "motion.npz", "frontier.json", "control.npz", "complete.json",
             "force_before.json", "force_after.json", "support_before.json", "support_after.json")
    return dict(key=key, eta=fr["eta"], A=A, B=B, old=fr["old"], balanced=fr["balanced"], ray=fr["ray"],
                max_formula_error_px=max(delta), angle_deg=ori["angle_deg"], geometry=ori["geometry"],
                margin_px=ori["margin_px"], visibility=ori["visibility"], support=support, vs=stats,
                sha256={k: sha(out / k) for k in files})


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["--verify"])
    jobs = cases()
    for stage in ("plan", "render"):
        meta = read(WORK / (stage + ".json"))
        assert meta["cases"] == jobs and all(sha(ROOT / p) == h for p, h in meta["sources"].items())
        results = read(WORK / (stage + "_results.json"))
        assert [(r["key"], r["exit_code"]) for r in results] == [(q["key"], 0) for q in jobs]
    rows = [case(q) for q in jobs]
    assert len(rows) == 4
    report = dict(rows=rows, code_sha256=sha(Path(__file__)), no_retime=True, bind_frame=30,
                  prior_failures=[p.relative_to(WORK).as_posix() for p in sorted(WORK.glob("failed_*/plan_results.json"))])
    if len(sys.argv) == 2:
        assert read(WORK / "summary.json") == report
    else:
        output(WORK / "summary.json", report)
