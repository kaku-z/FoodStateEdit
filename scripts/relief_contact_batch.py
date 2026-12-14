"""Plan, then render the four contact-checked relief controls from their matched endpoints."""
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from ray_batch import run, ROOT, T, output

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
WORK = T / "relief_contact1"
for library in ("OPENBLAS", "OMP", "MKL", "NUMBA", "NUMEXPR", "BLIS"):
    os.environ[library + "_NUM_THREADS"] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(WORK / "numba")
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"


def read(p):
    return json.loads(p.read_text("utf-8"))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def cases():
    result = []
    for tag, kind, reference in (("beat3", "chopsticks", "jaw_ray1"), ("clock_transfer2", "spoon", "seat_ray1")):
        src = read(T / tag / "plan.json")["cases"]
        parent = read(T / reference / "plan.json")
        assert len(parent["cases"]) == 2
        selected = [q for q in src if q["key"].endswith("_" + kind)]
        assert len(selected) == 2
        for q in selected:
            key = q["key"]
            assert Path(q["reference"]) == T / reference / key
            assert {k: q[k] for k in ("key", "src", "base")} in parent["cases"]
            if kind == "spoon":
                code = {"potato_spoon": "s01", "pineapple_spoon": "s03"}[key]
                assert q["path_type"] == "arc"
                assert Path(q["src"]) == T / "click/inputs" / code
                assert Path(q["base"]) == T / "seating_force/r3" / (code + "_spoon")
            else:
                assert key in ("broccoli_chopsticks", "pineapple_chopsticks")
                assert Path(q["base"]) == T / "force_grip/motion_b" / key
            result.append(q)
    for tag in ("relief1/plan", "relief1/render", "jaw_ray1/plan", "seat_ray1/plan"):
        hashes = read(T / (tag + ".json"))["sources"]
        assert all(sha(ROOT / k) == h for k, h in hashes.items()), tag
    assert len({q["key"] for q in result}) == 4
    return result


def main(stage):
    assert stage in ("plan", "render")
    jobs = cases()
    if stage == "plan":
        WORK.mkdir()
        (WORK / "numba").mkdir()
        names = ("relief_contact", "relief_balance", "solve_ray_motion", "ray_lift", "com_margin",
                 "transfer_density", "closure_lift", "retime_lift")
    else:
        assert read(WORK / "plan.json")["cases"] == jobs
        assert all(sha(ROOT / k) == h for k, h in read(WORK / "plan.json")["sources"].items())
        assert [(r["key"], r["exit_code"]) for r in read(WORK / "plan_results.json")] == [(q["key"], 0) for q in jobs]
        for job in jobs:
            folder = WORK / job["key"]
            assert sha(folder / "motion.npz") == read(folder / "orientation.json")["new_sha256"]
            assert not any((folder / s).exists() for s in ("render_input", "complete.json", "control.npz", "control.jpg"))
        names = ("render_ray_motion", "solve_ray_motion", "ray_lift")
    paths = [ROOT / "scripts" / (s + ".py") for s in (*names, "relief_contact_batch", "ray_batch")]
    paths += [T / (s + "/plan.json") for s in ("relief1", "beat3", "clock_transfer2", "jaw_ray1", "seat_ray1")]
    run(WORK, stage, jobs, paths, threads=2)


if __name__ == "__main__":
    assert len(sys.argv) == 2
    main(sys.argv[1])
