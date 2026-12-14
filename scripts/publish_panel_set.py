"""Publish the original three development cases from local decoder outputs only."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/pickup_contact_20261213"
CASES = ("fork_1562172600", "chopsticks_1561405332", "spoon_1560444892")

# Keep the VACE order of motion_lab, then the five lift_compare arms.
OLD = (
    "old640 native640 reveal640=native640 smooth24 optical24 framed24 photo24 "
    "seated24 photo_cone24=photo24 photo_surface24=photo24"
).split()
PANEL = ["panel24", "panel_surface24=panel24"]
ROLL = ["roll24", "roll_surface24=roll24"]
MATCHED = "glide24 legible24 legible_surface24=legible24 lift24 lift_surface24=lift24".split() + PANEL
ALIGN = [spec.partition("=")[0] for spec in MATCHED]


def vace(specs):
    return ["a100/" + spec for spec in specs]


def require(*paths):
    for path in paths:
        assert path.is_file(), path


def run(script, *args):
    cmd = [sys.executable, "-B", "-u", f"scripts/{script}.py", *args]
    print(*cmd, flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    for name in ("seq_all", "seq_wrist", "align_final", "shadow_extended", "showcase", "final_pair.mp4"):
        assert not (OUT / name).exists(), OUT / name
    for spec in OLD + MATCHED + ROLL:
        arm = spec.partition("=")[0]
        root = OUT / "a100" / arm / ("with_" + arm)
        if arm in ALIGN:
            require(root / "settings.json")
        for key in (CASES[1:2] if spec in ROLL else CASES):
            for seed in ("11", "23"):
                clip = root / key / seed
                require(clip / "raw.mp4", clip / "complete.json")
    ltx = OUT / "ltx_all/measures.json"
    require(ltx, OUT / "wrist_control.mp4")
    for row in json.loads(ltx.read_text(encoding="utf-8"))["clips"]:
        clip = OUT / row["model"] / row["arm"] / row["case"] / str(row["seed"])
        require(clip / "raw.mp4", clip / "complete.json")
    wrist = OUT / "ltx_roll/roll24" / CASES[1] / "11"
    require(wrist / "raw.mp4", wrist / "complete.json")

    run("measure_pickup_sequence", "seq_all", *vace(OLD + MATCHED))
    run("measure_pickup_sequence", "seq_wrist", *vace(PANEL + ROLL), "ltx_panel/panel24", "ltx_roll/roll24")
    run("measure_pickup_alignment", "align_final", *vace(ALIGN))
    run("measure_pickup_shadows", "shadow_extended", "paired", *vace(MATCHED), "ltx_panel/panel24")
    run("build_pickup_gallery", "showcase", "old640", "panel_surface24", "seq_all", "ltx_all")
    run("add_wrist_trial", "showcase")
    run("pickup_pair_movie", "final_pair.mp4", "old640", "panel_surface24")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        raise SystemExit("Usage: py -3.13 -u scripts/publish_panel_set.py (assertions required)")
    main()
