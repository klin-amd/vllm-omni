"""Run with Python and NumPy. This reads only the data files in this directory."""
import csv
import json
import math
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent


def l2(reference, sample):
    assert reference.shape == sample.shape and np.isfinite(sample).all()
    ref = reference.astype(np.float64)
    return float(np.linalg.norm(sample - ref) / np.linalg.norm(ref))


def score(file, error):
    with file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["frame"]) for row in rows] == list(range(49))
    sse = sum(float(row[error]) for row in rows)
    return -10 * math.log10(sse / (49 * 480 * 800 * 3)) if sse else "inf"


def predictions(file):
    with np.load(file, allow_pickle=False) as data:
        results = {k: l2(data["cfg"], data[k]) for k in data.files if k != "cfg"}
        print(file.name, results)
        if "base-on" in data:
            key = "pr-off" if "pr-off" in data else "off"
            print("base-on == " + key, np.array_equal(data["base-on"], data[key]))
        return results


historical = root / "historical"
for path in sorted(historical.glob("*.npz")):
    predictions(path)
for mode in ["cfg", "off", "on"]:
    print("Historical PSNR", mode, score(historical / f"{mode}.csv", "squared_error_sum_float64"))

for steps in ["2", "12"]:
    suite = root / "rerun" / steps
    expected = json.loads((suite / "metrics.json").read_text())
    measured = predictions(suite / ("step1-" + steps + ".npz"))
    for name, val in measured.items():
        assert math.isclose(val, expected[name]["rel_l2"], rel_tol=1e-10)
    if steps == "12":
        for name in ["cfg", "base-on", "pr-off", "pr-on"]:
            val = score(suite / name / "frames.csv", "squared_error")
            print("Rerun PSNR", name, val)
            assert val == expected[name]["psnr_db"] or math.isclose(val, expected[name]["psnr_db"])

