"""The synthetic ground truth of tools/eval_lk_seeding.py must be right for every --scale.
A good tracker (Shi-Tomasi seeds + pyramidal LK) on a noise-free shift must show a median error far below
1 px against the ground truth. With a wrong ground truth (the old hard-coded factor 2 used with --scale 1)
the median error is several pixels.

Run: python tests/test_eval_ground_truth.py     (needs opencv-python / python3-opencv)
"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    import cv2  # noqa: F401
except ImportError:
    print("SKIP  opencv is not installed")
    sys.exit(0)

spec = importlib.util.spec_from_file_location("ev", os.path.join(ROOT, "tools", "eval_lk_seeding.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

fails = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {detail}" if detail else ""))
    if not cond:
        fails.append(name)


rng = np.random.default_rng(4)
h, w = 960, 1280
yy, xx = np.mgrid[0:h, 0:w]
src = np.clip(110 + 50 * np.sin(xx / 29.0) * np.cos(yy / 23.0) + np.kron(rng.integers(0, 90, (h // 8, w // 8)), np.ones((8, 8)))
              + rng.normal(0, 4, (h, w)), 0, 255).astype(np.uint8)
scenario = [s for s in ev.SCENARIOS if s[0] == "shift_5px"][0]
ev.CORNER, ev.BORDER = 0, 0              # only the ground truth is tested here, not the border rules
ev.CFG["max_gap"] = 10

for scale in (1, 2, 3):
    ev.SCALE = float(scale)
    errs = []
    for trial in range(4):
        i0, i1, A, teff = ev.make_pair(src, scenario, np.random.default_rng(100 + trial))
        p0 = ev.seeds_shi(i0)
        p1, keep = ev.lk_track(i0, i1, p0)
        gt = (A @ p0.T).T + teff
        errs.extend(np.linalg.norm(p1 - gt, axis=1)[keep].tolist())
    med = float(np.median(errs)) if errs else float("nan")
    check(f"--scale {scale}: median error of tracked seeds against the ground truth is below 0.5 px",
          len(errs) >= 40 and med < 0.5, f"{len(errs)} tracks, median error {med:.3f} px")

print()
print("ALL CHECKS PASSED" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
