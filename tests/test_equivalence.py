"""aura_core.c must reproduce the ORIGINAL Hello_AURA.c exactly at 1020x1020.

The original is compiled natively (patched copy, see make_orig_harness.py), run on the same
frame, and its internal state is compared with aura_core.c: landmarks, entropy grid, means,
top-10% mask, compare stats, L3 block selection and the byte length of every telemetry level.

Run:  python -I tests/test_equivalence.py --aura-src .../Hello_AURA.c --aura-img .../image.bin
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from aura_py import AuraCore, AuraError, wire_sizes  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def finding(name, confirmed, detail=""):
    """Observation about the original code. Never fails the run."""
    print(("CONFIRMED  " if confirmed else "not confirmed  ") + name + (f"   {detail}" if detail else ""))


def build_harness(src, work, w, h):
    os.makedirs(work, exist_ok=True)
    subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tests", "make_orig_harness.py"),
                    src, work, str(w), str(h)], check=True, stdout=subprocess.DEVNULL)
    exe = os.path.join(work, "orig_harness")
    subprocess.run(["gcc", "-O2", "-std=gnu99", "-w", "-I", work,
                    os.path.join(ROOT, "tests", "orig_harness.c"), "-o", exe], check=True)
    return exe


def run_harness(exe, raw, w, h, out):
    os.makedirs(out, exist_ok=True)
    subprocess.run([exe, raw, str(w), str(h), out], check=True)
    meta = {}
    for line in open(os.path.join(out, "meta.txt")):
        k, v = line.split()
        meta[k] = int(v)
    return meta


def u16(path):
    return np.fromfile(path, dtype=np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aura-src", required=True)
    ap.add_argument("--aura-img", required=True)
    args = ap.parse_args()

    img = np.fromfile(args.aura_img, dtype=np.uint8)
    assert img.size == 1020 * 1020, "image.bin must be 1020x1020 8-bit"
    img2d = img.reshape(1020, 1020)

    tmp = tempfile.mkdtemp(prefix="aura_eq_")
    print(f"work dir: {tmp}\n")

    # ---------------------------------------------------------------- original @ 1020x1020
    exe = build_harness(args.aura_src, os.path.join(tmp, "orig1020"), 1020, 1020)
    out = os.path.join(tmp, "out1020")
    meta = run_harness(exe, args.aura_img, 1020, 1020, out)

    core = AuraCore(os.path.join(ROOT, "build", "libaura_core_flight.so"))
    core.set_frame(img2d)

    # landmarks (Top-1000 bank, raster order)
    lm = core.landmarks(1000)
    ref = u16(os.path.join(out, "landmarks.u16")).reshape(-1, 4)
    check("landmarks: count", len(lm) == meta["landmark_count"] == len(ref), f"{len(lm)} vs {meta['landmark_count']}")
    check("landmarks: x, y, score, angle identical", np.array_equal(lm, ref))

    # entropy grid + mean
    ent, mean = core.entropy(16)
    ref_ent = np.fromfile(os.path.join(out, "ent_x10.u8"), dtype=np.uint8).reshape(meta["entropy_rows"], meta["entropy_cols"])
    ref_mean = np.fromfile(os.path.join(out, "mean.u8"), dtype=np.uint8).reshape(meta["entropy_rows"], meta["entropy_cols"])
    check("entropy grid 64x64: identical", ent.shape == ref_ent.shape and np.array_equal(ent, ref_ent), f"shape {ent.shape}")
    check("block mean: identical", np.array_equal(mean, ref_mean))

    # top-10 % mask and compare stats
    top, ntop = core.top_mask(ent, 10)
    ref_top = np.fromfile(os.path.join(out, "top10.u8"), dtype=np.uint8).reshape(ref_ent.shape)
    check("top-10% mask: identical", np.array_equal(top, ref_top))
    overlap, hits = core.compare(top, 16, lm)
    check("compare stats: top10/overlap/hits identical",
          (ntop, overlap, hits) == (meta["cmp_top10"], meta["cmp_overlap"], meta["cmp_hits"]),
          f"core={(ntop, overlap, hits)} orig={(meta['cmp_top10'], meta['cmp_overlap'], meta['cmp_hits'])}")

    # L3 selection for three gates
    for gate in (250, 100, 400):
        uni, sel, cnt = core.l3_select(ent, 16, lm, gate_x100=gate, radius_px=8)
        ref_sel = np.fromfile(os.path.join(out, f"l3_{gate}.sel"), dtype=np.uint16).astype(np.int64)
        got = np.sort(np.flatnonzero(sel.ravel()))
        check(f"L3 gate {gate / 100:.2f}: same block set and count",
              np.array_equal(got, np.sort(ref_sel)) and cnt == meta[f"count_l3_{gate}"],
              f"{cnt} blocks")

    # wire sizes vs the real byte streams (without the 4-byte ACK sent by main())
    sel250 = core.l3_select(ent, 16, lm, 250, 8)[1]
    ws = wire_sizes(1020, 1020, len(lm), 16, sel250, include_ack=False)
    check("wire size L0", ws["L0"] == meta["len_l0"], f"{ws['L0']} vs {meta['len_l0']}")
    check("wire size L1", ws["L1"] == meta["len_l1"], f"{ws['L1']} vs {meta['len_l1']}")
    check("wire size L2", ws["L2"] == meta["len_l2"], f"{ws['L2']} vs {meta['len_l2']}")
    check("wire size L3 (gate 2.50)", ws["L3"] == meta["len_l3_250"], f"{ws['L3']} vs {meta['len_l3_250']}")
    check("wire size L4", ws["L4"] == meta["len_l4"], f"{ws['L4']} vs {meta['len_l4']}")

    # ---------------------------------------------------------------- findings (informational)
    print("\n--- behaviour of the ORIGINAL that the integration has to know about ---")
    # (1) L0 'Top-100' = first 100 of the bank in raster order
    l0 = lm[:100]
    thr100 = np.sort(lm[:, 2])[::-1][min(99, len(lm) - 1)]
    finding("L0 'Top-100' is the first 100 of the bank in raster order, not the 100 strongest",
            (not (l0[:, 2].min() >= thr100)) if len(lm) > 100 else False,
          f"bank={len(lm)}, L0 min score={int(l0[:, 2].min())}, 100th-best score={int(thr100)}, "
            f"L0 spans y={int(l0[:, 1].min())}..{int(l0[:, 1].max())} of 1020")
    # (2) L3 'UNION' reduces to entropy >= gate
    for gate in (250, 100, 400):
        uni, sel, cnt = core.l3_select(ent, 16, lm, gate_x100=gate, radius_px=8)
        thr_x10 = (gate + 5) // 10
        only_ent = (ent >= thr_x10)
        dropped = int(uni.sum() - sel.sum())
        finding(f"L3 gate {gate / 100:.2f}: selection == {{entropy >= gate}}, landmark dilation has no effect",
                np.array_equal(sel.astype(bool), only_ent), f"{dropped} landmark-dilated blocks below the gate are dropped")

    # ---------------------------------------------------------------- original @ 1280x960
    print("\n--- original flight file at 1280x960 (grid capacity 128) ---")
    rng = np.random.default_rng(1)
    tex = rng.integers(0, 256, (960 // 4 + 1, 1280 // 4 + 1)).astype(np.uint8)
    wide = np.kron(tex, np.ones((4, 4), dtype=np.uint8))[:960, :1280].copy()   # contrast everywhere
    wide_path = os.path.join(tmp, "wide.raw")
    wide.tofile(wide_path)
    exe_w = build_harness(args.aura_src, os.path.join(tmp, "orig1280"), 1280, 960)
    out_w = os.path.join(tmp, "out1280")
    meta_w = run_harness(exe_w, wide_path, 1280, 960, out_w)
    lm_o = u16(os.path.join(out_w, "landmarks.u16")).reshape(-1, 4)

    try:
        core.set_frame(wide)
        refused = False
    except AuraError:
        refused = True
    check("flight-capacity core refuses 1280 px wide frame explicitly (AURA_ERR_TOO_LARGE)", refused)

    core256 = AuraCore(os.path.join(ROOT, "build", "libaura_core.so"))
    core256.set_frame(wide)
    lm_c = core256.landmarks(1000)
    print(f"INFO  original: {len(lm_o)} landmarks, max x = {int(lm_o[:, 0].max())}; "
          f"core(256 grid): {len(lm_c)} landmarks, max x = {int(lm_c[:, 0].max())}")
    check("core(256 grid) produces landmarks across the full width", int(lm_c[:, 0].max()) > 1200)
    ref_pts = {(int(a), int(b)): int(c) for a, b, c, _ in lm_c}
    wrong = sum(1 for a, b, c, _ in lm_o if ref_pts.get((int(a), int(b))) != int(c))
    beyond = int((lm_o[:, 0] >= 1032).sum())
    finding("original flight file gives wrong landmarks on a 1280 px wide frame (grid aliasing beyond x~1032)",
            not np.array_equal(lm_o, lm_c),
            f"{wrong} of {len(lm_o)} original landmarks are absent/different in the correct result; {beyond} lie at x>=1032")

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
