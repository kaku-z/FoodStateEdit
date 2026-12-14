"""Recompute target ranks from late RGB site readings, with no model dependencies."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def rank(row, prefix):
    target = int(row["site"])
    scores = [float(row[prefix + str(i)]) for i in range(3)]
    best_other = max(s for i, s in enumerate(scores) if i != target)
    return int(scores[target] > best_other)


if __name__ == "__main__":
    assert __debug__
    data = rows("clips.csv")
    indexed = {(x["key"], x["model"], x["mode"]): x for x in rows("input_output.csv")}
    assert len(data) == 78 and len(indexed) == 91
    for x in data:
        y = indexed[x["key"], x["model"], x["mode"]]
        assert max(abs(float(x[f"s{i}"]) - float(y[f"s{i}"])) for i in range(3)) < 1e-10
        assert rank(x, "s") == int(y["largest"]) == int(x["largest"])
    for model in ("ltx", "vace", "wan22"):
        for kind, n in (("action", 10), ("single_plate", 3)):
            pairs = [x for x in data if x["model"] == model and x["kind"] == kind]
            by_mode = [{x["key"]: x for x in pairs if x["mode"] == m} for m in ("photo", "planned")]
            a, b = by_mode
            assert len(pairs) == 2 * n and len(a) == n and a.keys() == b.keys()
            assert all(a[k]["prompt"] == b[k]["prompt"] and a[k]["seed"] == b[k]["seed"] == "11" for k in a)
            print(model, kind, *(f"{sum(rank(x, 's') for x in m.values())}/{n}" for m in by_mode))
    primary = rows("ltx/primary_clips.csv")
    assert len(primary) == 90
    for arm in ("image", "flat", "full"):
        group = [x for x in primary if x["arm"] == arm]
        assert len({(x["key"], x["seed"]) for x in group}) == 30
        print("ltx", arm, f"{sum(rank(x, 'd_site') for x in group)}/30")
