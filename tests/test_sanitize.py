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


def exact_top_selection():
    """Ties at the cut-off score. Flight takes the first `requested` candidates in raster order among
    those with score >= cut-off, so a strictly stronger landmark late in raster order can be lost.
    exact_top=1 keeps every landmark above the cut-off. Without overflow both modes must be identical."""
    img = np.full((400, 400), 128, np.uint8)
    for y in range(48, 200, 24):                 # many equal weak features in the upper half
        for x in range(40, 360, 24):
            img[y - 8, x] = 200                  # score 72 at four lattice cells around each dot
    for x in (104, 200):                         # two stronger features at the bottom (raster order: last)
        img[352, x] = 255                        # score 127
    c = AuraCore(os.path.join(ROOT, "build", "libaura_core.so"))
    c.setup(img, 8, 8, 45, exact_top=False)
    everything = c.landmarks(1000)
    strong = everything[everything[:, 2] == everything[:, 2].max()]
    n = 40
    flight = c.landmarks(n)
    c.setup(img, 8, 8, 45, exact_top=True)
    exact = c.landmarks(n)
    sset = lambda a: {(int(x), int(y)) for x, y, _, _ in a}
    check("exact_top: test frame has more candidates than requested", len(everything) > n, f"{len(everything)} candidates")
    check("flight mode loses stronger landmarks at the bottom (CONFIRMED review finding)",
          not sset(strong) <= sset(flight), f"{len(strong)} strongest, {len(sset(strong) & sset(flight))} kept")
    check("exact_top keeps every strongest landmark", sset(strong) <= sset(exact))
    check("both modes return the requested number", len(flight) == n and len(exact) == n)
    check("exact_top output stays in raster order",
          bool(np.all(np.diff(exact[:, 1].astype(np.int64) * 4096 + exact[:, 0]) > 0)))
    check("exact_top: no landmark below the cut-off score",
          int(exact[:, 2].min()) == int(np.sort(everything[:, 2])[::-1][n - 1]))
    c.setup(img, 8, 8, 45, exact_top=False)
    a = c.landmarks(1000)
    c.setup(img, 8, 8, 45, exact_top=True)
    check("no overflow (all candidates requested): both modes identical", np.array_equal(a, c.landmarks(1000)))


def stale_state_and_gate_overflow():
    """Two review findings: the score grid of the previous frame must not survive a new frame, and a
    gate above 25.5 bits must not wrap around in an unsigned char (2600 -> 4 = a gate of 0.4 bit)."""
    c = AuraCore(os.path.join(ROOT, "build", "libaura_core.so"))
    rng = np.random.default_rng(5)
    c.setup(rng.integers(0, 256, (240, 320), dtype=np.uint8), 8, 8, 45)
    c.landmarks(1000)
    check("score grid exists after aura_landmarks()", c.score_grid().size > 0)
    c.setup(rng.integers(0, 256, (200, 200), dtype=np.uint8), 8, 8, 45)
    check("score grid of the previous frame is dropped by aura_setup()", c.score_grid().size == 0)
    c.landmarks(1000)
    c.set_frame(rng.integers(0, 256, (120, 160), dtype=np.uint8))
    check("... and by aura_set_frame()", c.score_grid().size == 0)

    ent = np.tile(np.arange(10, 74, dtype=np.uint8), (4, 1))          # entropy 1.0 .. 7.3 bits
    none = np.zeros((0, 4), np.uint16)
    n_low = c.l3_select(ent, 16, none, gate_x100=40)[2]
    check("gate 0.4 bit selects blocks", n_low > 0, f"{n_low} blocks")
    check("gate 26 bits (2600) selects no block instead of wrapping to 0.4 bit",
          c.l3_select(ent, 16, none, gate_x100=2600)[2] == 0)
    check("gate 25.6 bits (2560) selects no block (256 would wrap to 0)", c.l3_select(ent, 16, none, gate_x100=2560)[2] == 0)
    check("gate 2.5 bits still selects the same blocks as before",
          c.l3_select(ent, 16, none, gate_x100=250)[2] == int((ent >= 25).sum()))


def top_mask_clamp():
    """Values above 80 are counted as 80 in the histogram, so the selection loop must compare the clamped value
    too (review finding): otherwise fewer blocks than the target are selected."""
    c = AuraCore(os.path.join(ROOT, "build", "libaura_core.so"))
    ent = np.full((4, 4), 10, np.uint8)
    ent[0, :] = [200, 100, 81, 80]                   # four values that count as 80
    mask, cnt = c.top_mask(ent, 25)                  # target = 4 blocks
    check("top_mask: values above 80 are selected like 80 (4 of 4)", cnt == 4 and int(mask[0].sum()) == 4,
          f"selected {cnt}, row 0 has {int(mask[0].sum())}")


def argument_guards():
    """Invalid arguments must not read or write outside the static buffers (review finding)."""
    c = AuraCore(os.path.join(ROOT, "build", "libaura_core.so"))
    lm = np.array([[10, 10, 100, 3]], dtype=np.uint16)
    mask = np.ones((4, 4), np.uint8)
    ent = np.full((4, 4), 50, np.uint8)
    check("compare(block=0) returns (0, 0) instead of dividing by zero", c.compare(mask, 0, lm) == (0, 0))
    big = np.ones((c.max_roi_grid + 1, 4), np.uint8)
    check("compare(rows > capacity) returns (0, 0) instead of writing out of bounds", c.compare(big, 16, lm) == (0, 0))
    check("l3_select(block=0) returns 0", c.l3_select(ent, 0, lm)[2] == 0)
    bigent = np.full((c.max_roi_grid + 1, 4), 50, np.uint8)
    check("l3_select(rows > capacity) returns 0", c.l3_select(bigent, 16, lm)[2] == 0)
    check("l3_select(negative radius) returns 0", c.l3_select(ent, 16, lm, radius_px=-1)[2] == 0)
    check("top_mask(rows > capacity) returns 0", c.top_mask(bigent, 10)[1] == 0)
    m, cnt = c.top_mask(ent, 1000)
    check("top_mask(percent > 100) is clamped to 100 %", cnt == 16)
    check("valid call still works: landmark (10,10) lies in a selected block", c.compare(mask, 16, lm) == (1, 1))


if __name__ == "__main__":
    sanitize()
    img = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/AURA/leon3_project_v_0_3/image.bin")
    crop_consistency(img)
    atomic_setup()
    exact_top_selection()
    stale_state_and_gate_overflow()
    top_mask_clamp()
    argument_guards()
    print()
    if fails:
        print(f"{len(fails)} FAILED: {fails}")
        sys.exit(1)
    print("ALL CHECKS PASSED")
