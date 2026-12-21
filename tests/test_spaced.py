"""aura_select_spaced() (C) must pick exactly the points of the reference rule used by
tools/eval_lk_seeding.py: strongest first (equal scores keep the input order), a point is dropped when it
lies closer than min_dist to a point that was already taken.

Run: python tests/test_spaced.py [path-to-image.bin]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from aura_py import AuraCore  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def reference(lm, min_dist, n):
    """the pure-Python rule of tools/eval_lk_seeding.py (greedy_spaced)"""
    order = np.argsort(-lm[:, 2].astype(np.int64), kind="stable")
    kept = []
    for i in order:
        p = lm[i]
        if all((int(p[0]) - int(q[0])) ** 2 + (int(p[1]) - int(q[1])) ** 2 >= min_dist ** 2 for q in kept):
            kept.append(p)
            if len(kept) >= n:
                break
    return np.array(kept, dtype=np.uint16).reshape(-1, 4)


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/AURA/leon3_project_v_0_3/image.bin")
    core = AuraCore(os.path.join(ROOT, "build", "libaura_core.so"))
    rng = np.random.default_rng(11)
    frames = {"asteroid 1020x1020": np.fromfile(img_path, np.uint8).reshape(1020, 1020)}
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]
    frames["textured 640x480"] = np.clip(100 + 60 * np.sin(xx / 17.0) * np.cos(yy / 13.0)
                                          + np.kron(rng.integers(0, 70, (h // 8, w // 8)), np.ones((8, 8)))
                                          + rng.normal(0, 5, (h, w)), 0, 255).astype(np.uint8)
    for name, img in frames.items():
        for step, arm, thr in ((8, 8, 45), (4, 4, 25)):
            core.setup(img, step, arm, thr)
            lm = core.landmarks(1000)
            for md in (0, 1, 10, 40, 200):
                for n in (1, 50, 100, 1000):
                    got, ref = core.select_spaced(lm, md, n), reference(lm, md, n)
                    if not np.array_equal(got, ref):
                        check(f"{name} {step}/{arm}/{thr} min_dist={md} max_out={n}", False, f"{len(got)} vs {len(ref)}")
                        break
                else:
                    continue
                break
            else:
                check(f"{name} step {step}: identical to the reference for 5 distances x 4 sizes", True, f"{len(lm)} candidates")

    # many equal scores: tie order must be the input order
    pts = np.array([[x, y, 100, 0] for y in range(0, 200, 7) for x in range(0, 200, 5)], dtype=np.uint16)
    pts = pts[rng.permutation(len(pts))]
    check("input of more than 1000 landmarks: only the first 1000 are used (documented)", len(pts) > 1000 and
          np.array_equal(core.select_spaced(pts, 20, 100), reference(pts[:1000], 20, 100)))
    pts = pts[:1000]
    check("equal scores: same points as the reference (input order decides)",
          np.array_equal(core.select_spaced(pts, 20, 100), reference(pts, 20, 100)))
    check("empty input gives an empty result", core.select_spaced(np.zeros((0, 4), np.uint16), 10, 10).shape == (0, 4))
    out = core.select_spaced(pts, 20, 100)
    d = np.hypot(out[:, 0, None].astype(float) - out[None, :, 0], out[:, 1, None].astype(float) - out[None, :, 1])
    np.fill_diagonal(d, 1e9)
    check("no two selected points are closer than min_dist", float(d.min()) >= 20.0, f"min distance {d.min():.1f}")

    print()
    print("ALL CHECKS PASSED" if not fails else f"FAILED: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
