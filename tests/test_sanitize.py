"""Safety of aura_core at frame sizes other than 1020x1020.

1. ASan + UBSan run over many sizes / configurations (incl. the simulator's 320x240).
2. Crop consistency: a block-aligned crop of a frame must give exactly the matching part of the
   full-frame entropy grid and lattice score grid. This shows that the run-time width/height
   generalisation did not change the arithmetic.

Run: python -I tests/test_sanitize.py [path-to-image.bin]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from aura_py import AuraCore  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def sanitize():
    exe = os.path.join(tempfile.mkdtemp(prefix="aura_san_"), "san")
    subprocess.run(["gcc", "-std=c99", "-g", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    "-DAURA_CLOUD_MAX_GRID=256", "-DAURA_MAX_ROI_GRID=256",
                    os.path.join(ROOT, "tests", "sanitize_driver.c"), os.path.join(ROOT, "core", "aura_core.c"),
                    "-o", exe], check=True)
    r = subprocess.run([exe], capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    check("ASan+UBSan: all sizes/configs clean", r.returncode == 0, tail)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])


def crop_consistency(img_path):
    img = np.fromfile(img_path, dtype=np.uint8).reshape(1020, 1020)
    lib = os.path.join(ROOT, "build", "libaura_core.so")
    full = AuraCore(lib)
    full.set_frame(img)
    full.landmarks(1000)
    sg_full = full.score_grid()
    ent_full, mean_full = full.entropy(16)

    # crop origin multiple of 16 (entropy blocks) and of 8 (lattice), size multiple of 16
    x0, y0, w, h = 64, 32, 640, 480
    crop = np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])
    c = AuraCore(lib)
    c.set_frame(crop)
    c.landmarks(1000)
    sg_c = c.score_grid()
    ent_c, mean_c = c.entropy(16)

    ex, ey = x0 // 16, y0 // 16
    check("crop 640x480: entropy grid == matching part of full grid",
          np.array_equal(ent_c, ent_full[ey:ey + h // 16, ex:ex + w // 16]))
    check("crop 640x480: block means == matching part of full grid",
          np.array_equal(mean_c, mean_full[ey:ey + h // 16, ex:ex + w // 16]))
    # lattice x = 8 + 8k  ->  crop origin x0=64 shifts the index by 8 cells
    gx, gy = x0 // 8, y0 // 8
    sub = sg_full[gy:gy + sg_c.shape[0], gx:gx + sg_c.shape[1]]
    check("crop 640x480: lattice score grid == matching part of full grid",
          sub.shape == sg_c.shape and np.array_equal(sub, sg_c), f"grid {sg_c.shape}")

    # a non-multiple-of-16 size exercises the clipped border blocks
    crop2 = np.ascontiguousarray(img[y0:y0 + 477, x0:x0 + 637])
    c.set_frame(crop2)
    ent2, _ = c.entropy(16)
    check("crop 637x477 (clipped border blocks): interior blocks equal full grid",
          np.array_equal(ent2[:-1, :-1], ent_full[ey:ey + ent2.shape[0] - 1, ex:ex + ent2.shape[1] - 1]),
          f"grid {ent2.shape}")


def atomic_setup():
    """aura_setup(): switching between very different frame sizes works, and a refused request
    leaves the previous (valid) frame/config untouched."""
    lib = os.path.join(ROOT, "build", "libaura_core_flight.so")       # flight capacity: 128 lattice cells
    c = AuraCore(lib)
    rng = np.random.default_rng(3)
    small = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    big = rng.integers(0, 256, (960, 1280), dtype=np.uint8)
    c.setup(small, 3, 3, 45)
    ref = c.landmarks(1000)
    refuse = False
    try:
        c.setup(big, 3, 3, 45)                 # 424 x 318 cells > 128 -> must be refused
    except Exception:
        refuse = True
    check("aura_setup: oversize request refused", refuse)
    check("aura_setup: refused request leaves previous state intact", np.array_equal(c.landmarks(1000), ref))
    c.setup(big, 10, 10, 45)                    # 125 x 94 cells: fits
    check("aura_setup: 320x240/step3 -> 1280x960/step10 accepted", len(c.landmarks(1000)) > 0)
    c.setup(small, 3, 3, 45)
    check("aura_setup: ... and back, same result as the first time", np.array_equal(c.landmarks(1000), ref))
    bad = False
    try:
        c.setup(small, 0, 3, 45)
    except Exception:
        bad = True
    check("aura_setup: invalid config rejected", bad)


if __name__ == "__main__":
    sanitize()
    img = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/AURA/leon3_project_v_0_3/image.bin")
    crop_consistency(img)
    atomic_setup()
    print()
    if fails:
        print(f"{len(fails)} FAILED: {fails}")
        sys.exit(1)
    print("ALL CHECKS PASSED")
