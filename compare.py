"""Compare raw records. The MP4s are for viewing only."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
names = ["cfg", "base-on", "pr-off", "pr-on"]
modes = [(2, 1, False), (1, 2, False), (1, 2, False), (1, 2, True)]


def read(name, key):
    return json.loads((root / name / (key + ".json")).read_text())


def psnr(mse):
    return 10 * math.log10(1.0 / mse) if mse else "inf"


for steps in [2, 12]:
    tag = lambda n: f"{steps}/{n}"
    ref = np.load(root / tag("cfg") / "noise.npy").astype(np.float64)
    ref_step = read(tag("cfg"), "step")
    ref_run = read(tag("cfg"), "run")
    results = {}
    if steps == 12:
        ref_rgb = np.load(next((root / tag("cfg")).glob("rgb*.npy")), mmap_mode="r")
    for name, mode in zip(names, modes):
        case = root / tag(name)
        step, run = read(tag(name), "step"), read(tag(name), "run")
        assert (step["cfg"], step["ulysses"], step["mask"]) == mode, step
        assert all(step[k] == ref_step[k] for k in ["initial_sha256", "timestep", "shape"])
        assert all(run[k] == ref_run[k] for k in ["settings", "prompts", "model", "torch", "vllm", "gpus"])
        x = np.load(case / "noise.npy").astype(np.float64)
        assert x.shape == ref.shape and np.isfinite(x).all()
        summary = dict(rel_l2=float(np.linalg.norm(x-ref) / np.linalg.norm(ref)))
        if steps == 12:
            rgb = np.load(next(case.glob("rgb*.npy")), mmap_mode="r")
            assert rgb.shape == ref_rgb.shape == (49, 480, 800, 3)
            errors = []
            with (case / "frames.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "rgb_sha256", "squared_error", "psnr_db"])
                for i, frame in enumerate(rgb):
                    delta = frame.astype(np.float64) - ref_rgb[i]
                    sse = float((delta**2).sum())
                    errors.append(sse)
                    w.writerow([i, hashlib.sha256(frame.tobytes()).hexdigest(), sse, psnr(sse/frame.size)])
            summary["psnr_db"] = psnr(sum(errors) / rgb.size)
            if "--encode" in sys.argv:
                import imageio.v2 as imageio
                with imageio.get_writer(case / "preview.mp4", fps=24, codec="libx264",
                                        pixelformat="yuv420p", quality=9) as writer:
                    for frame in rgb:
                        writer.append_data(np.rint(frame * 255).astype(np.uint8))
        results[name] = summary
    for filename in (["noise.npy"] if steps == 2 else ["noise.npy", "rgb*.npy"]):
        a, b = [np.load(next((root / tag(n)).glob(filename)), mmap_mode="r") for n in names[1:3]]
        results["base_on_equals_pr_off_" + filename.split(".")[0].strip("*")] = np.array_equal(a, b)
    print(steps, results)
    (root / str(steps) / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
