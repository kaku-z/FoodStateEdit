"""Windows long-path entry point for frozen relief contact controls."""
import os
from pathlib import Path
import sys
from ray_batch import ROOT, T, run
from relief_contact_batch import WORK, cases, main, read, sha

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
assert os.name == "nt" and WORK.is_absolute()
CACHE = "\\\\?\\" + str(WORK / "numba")
os.environ["NUMBA_CACHE_DIR"] = CACHE


def batch(stage):
    assert stage in ("plan", "resume_cache_failure", "render")
    if stage == "render":
        main(stage)
        return
    jobs = cases()
    if stage == "plan":
        WORK.mkdir()
        (WORK / "numba").mkdir()
    else:
        failed = WORK / "failed_cache_path"
        assert read(failed / "plan.json")["cases"] == jobs
        assert [(r["key"], r["exit_code"]) for r in read(failed / "plan_results.json")] == [(q["key"], 1) for q in jobs]
        assert {p.name for p in WORK.iterdir()} == {"failed_cache_path", "numba"}
        for q in jobs:
            log = (failed / (q["key"] + ".plan.log")).read_text("utf-8")
            assert "FileNotFoundError:" in log and "raster_depth_normal" in log
    scripts = ("relief_contact_run", "relief_contact", "relief_contact_batch", "ray_batch", "relief_balance",
               "solve_ray_motion", "ray_lift", "com_margin", "transfer_density", "closure_lift", "retime_lift")
    sources = [ROOT / "scripts" / (n + ".py") for n in scripts]
    sources += [T / d / "plan.json" for d in ("relief1", "beat3", "clock_transfer2", "jaw_ray1", "seat_ray1")]
    run(WORK, "plan", jobs, sources, threads=2)


def worker(src, base, out):
    # Initialise the compiled kernels with an extended-length path before importing the planning module.
    from relief_balance import raster_depth_normal, cv2
    from relief_contact import plan, threadpool_info
    os.environ["NUMBA_CACHE_DIR"] = CACHE
    assert raster_depth_normal._cache.cache_path.startswith(CACHE + "\\")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    threads = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
    assert threads and all(n == 1 for n in threads) and cv2.getNumThreads() == 1
    print("CPU only, BLAS threads", threads, "OpenCV threads", cv2.getNumThreads(), flush=True)
    plan(src, base, out)


if __name__ == "__main__":
    assert len(sys.argv) in (2, 4)
    if len(sys.argv) == 2:
        batch(sys.argv[1])
    else:
        worker(*map(Path, sys.argv[1:]))
