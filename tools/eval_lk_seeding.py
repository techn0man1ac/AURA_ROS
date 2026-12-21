#!/usr/bin/env python3
"""Do AURA landmarks work as seeds for Astrobee's LK optical flow?

Astrobee's lk_optical_flow node (localization/lk_optical_flow/src/lk_optical_flow.cc):
  1. halves the image,
  2. seeds with cv::goodFeaturesToTrack(img, 100, 0.01, max_gap, mask=none, block=3, harris=false),
  3. tracks with pyramidal LK (win 31, 3 levels, 10 it), forward AND backward,
  4. keeps a track only if status ok, flow <= max_flow_magnitude, not near the border,
     not in a corner zone, and the backward error is < 0.5 px.
This script reproduces 2-4 with the parameters of astrobee/config/optical_flow.config and swaps
only the seed detector. Everything downstream is identical.

Two modes
  synthetic (default): one source frame is warped by a KNOWN transform (shift/rotation/zoom,
      noise, exposure change, blur). Ground truth is exact, so we can measure not only how many
      tracks survive the forward-backward check but how many of the survivors are RIGHT.
  --seq-dir DIR:       consecutive frames (pgm/png, e.g. dumped by aura_node.py). No ground truth;
      reports survival and the RANSAC fundamental-matrix inlier ratio as a consistency proxy
      (not meaningful for the strongly distorted 169-degree sim camera).

Detectors compared (all limited to 100 seeds, >= max_gap px apart, like Astrobee):
  shi            Astrobee's own call (the baseline)
  aura           AURA landmarks (strongest first)
  aura+tensor    AURA proposes candidates, the Shi-Tomasi criterion (min eigenvalue of the
                 structure tensor, same threshold as goodFeaturesToTrack) accepts or rejects them
  shi+entropy50  Shi-Tomasi restricted (mask) to the 50% highest-entropy AURA blocks
  random         random points: calibration floor
"""
import argparse
import glob
import os
import re
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "python"))
from aura_py import AuraCore  # noqa: E402

# Values of astrobee/config/optical_flow.config (read from --astrobee-config when given)
CFG = dict(max_flow_magnitude=180.0, max_feature=60, max_gap=40, max_lk_pyr_level=3,
           max_lk_itr=10, win_size_width=31, win_size_height=31)
SCALE = 2.0           # scale_factor_ in LKOpticalFlow::ReadParams
BORDER = 10           # RefineCorners: on_border
CORNER = 60           # RefineCorners: on_corner
SEEDS = 100           # cv::goodFeaturesToTrack maxCorners in GetNewFeatures
DETECTORS = ["shi", "aura", "aura+tensor", "shi+entropy50", "random"]
LAST = {"cand": 0}    # AURA landmarks before the 40 px spacing rule (diagnostic)


def load_cfg(path):
    for line in open(path):
        m = re.match(r"^\s*(\w+)\s*=\s*([-0-9.eE]+)", line)
        if m and m.group(1) in CFG:
            CFG[m.group(1)] = float(m.group(2)) if "." in m.group(2) else int(m.group(2))


# ------------------------------------------------------------------ seed detectors
def greedy_spaced(pts, scores, min_dist, n):
    order = np.argsort(-scores, kind="stable")
    kept = []
    for i in order:
        p = pts[i]
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= min_dist ** 2 for q in kept):
            kept.append(p)
            if len(kept) >= n:
                break
    return np.array(kept, dtype=np.float32).reshape(-1, 2)


def seeds_shi(img, mask=None):
    c = cv2.goodFeaturesToTrack(img, maxCorners=SEEDS, qualityLevel=0.01, minDistance=CFG["max_gap"],
                                mask=mask, blockSize=3, useHarrisDetector=False, k=0.04)
    return np.zeros((0, 2), np.float32) if c is None else c.reshape(-1, 2).astype(np.float32)


def seeds_aura(core, img):
    core.set_frame(img)
    lm = core.landmarks(1000)
    LAST["cand"] = len(lm)
    if len(lm) == 0:
        return np.zeros((0, 2), np.float32)
    # strongest first, >= max_gap apart: the C version of greedy_spaced (tests/test_spaced.py checks they agree)
    return core.select_spaced(lm, CFG["max_gap"], SEEDS)[:, :2].astype(np.float32)


def seeds_aura_tensor(core, img):
    core.set_frame(img)
    lm = core.landmarks(1000)
    if len(lm) == 0:
        return np.zeros((0, 2), np.float32)
    eig = cv2.cornerMinEigenVal(img, 3, 3)
    thr = 0.01 * eig.max()                       # goodFeaturesToTrack: qualityLevel * max
    vals = eig[lm[:, 1], lm[:, 0]]
    ok = vals >= thr
    if not ok.any():
        return np.zeros((0, 2), np.float32)
    return greedy_spaced(lm[ok, :2].astype(np.float32), vals[ok], CFG["max_gap"], SEEDS)


def seeds_shi_entropy(core, img, percent=50):
    core.set_frame(img)
    ent, _ = core.entropy(16)
    mask_b, _ = core.top_mask(ent, percent)
    mask = np.kron(mask_b, np.ones((16, 16), np.uint8))[:img.shape[0], :img.shape[1]] * 255
    return seeds_shi(img, mask=np.ascontiguousarray(mask))


def seeds_random(rng, shape, n=SEEDS):
    h, w = shape
    pts = np.stack([rng.uniform(0, w - 1, 4000), rng.uniform(0, h - 1, 4000)], 1).astype(np.float32)
    return greedy_spaced(pts, rng.random(4000), CFG["max_gap"], n)


def detect(name, core, img, rng):
    if name == "shi":
        return seeds_shi(img)
    if name == "aura":
        return seeds_aura(core, img)
    if name == "aura+tensor":
        return seeds_aura_tensor(core, img)
    if name == "shi+entropy50":
        return seeds_shi_entropy(core, img)
    if name == "random":
        return seeds_random(rng, img.shape)
    raise ValueError(name)


# ------------------------------------------------------------------ tracking, as in Astrobee
def lk_track(i0, i1, p0):
    """Returns (p1, keep_mask) with Astrobee's RefineCorners rules."""
    if len(p0) == 0:
        return p0, np.zeros(0, bool)
    win = (int(CFG["win_size_width"]), int(CFG["win_size_height"]))
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, int(CFG["max_lk_itr"]), 0.03)
    a = p0.reshape(-1, 1, 2)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(i0, i1, a, None, winSize=win, maxLevel=int(CFG["max_lk_pyr_level"]),
                                         criteria=crit, flags=0, minEigThreshold=0.001)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(i1, i0, p1, None, winSize=win, maxLevel=int(CFG["max_lk_pyr_level"]),
                                          criteria=crit, flags=0, minEigThreshold=0.001)
    p1 = p1.reshape(-1, 2)
    pb = pb.reshape(-1, 2)
    h, w = i1.shape
    too_far = np.linalg.norm(p0 - p1, axis=1) > CFG["max_flow_magnitude"]
    xb = np.minimum(p1[:, 0], w - p1[:, 0])
    yb = np.minimum(p1[:, 1], h - p1[:, 1])
    on_border = (xb < BORDER) | (yb < BORDER)
    on_corner = (xb < CORNER) & (yb < CORNER)
    back_ok = (np.linalg.norm(p0 - pb, axis=1) < 0.5) & (stb.ravel() == 1)
    keep = (st.ravel() == 1) & ~too_far & ~on_border & ~on_corner & back_ok
    return p1, keep


# ------------------------------------------------------------------ synthetic scenarios
def affine_half(theta_deg, scale, t, shape_half):
    h, w = shape_half
    c = np.array([w / 2.0, h / 2.0])
    th = np.deg2rad(theta_deg)
    A = scale * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return A, c - A @ c + np.asarray(t, float)          # p' = A p + t_eff  (half-res coordinates)


SCENARIOS = [
    # name,          theta, scale, shift px (half-res), gain, offset, noise sigma, blur sigma
    ("shift_1.8px",   0.0, 1.00, 1.8, 1.00, 0, 0.0, 0.0),
    ("shift_5px",     0.0, 1.00, 5.0, 1.00, 0, 0.0, 0.0),
    ("shift_12px",    0.0, 1.00, 12.0, 1.00, 0, 0.0, 0.0),
    ("rot_2deg",      2.0, 1.00, 2.2, 1.00, 0, 0.0, 0.0),
    ("zoom_3pct",     0.0, 1.03, 1.4, 1.00, 0, 0.0, 0.0),
    ("noise_sig4",    0.0, 1.00, 3.6, 1.00, 0, 4.0, 0.0),
    ("exposure_x0.8", 0.0, 1.00, 3.6, 0.80, 5, 0.0, 0.0),
    ("blur_1.2px",    0.0, 1.00, 3.6, 1.00, 0, 0.0, 1.2),
]


def make_pair(src, sc, rng):
    """src: full-resolution gray frame. Returns (half-res I0, half-res I1, A, t_eff)."""
    name, th, s, shift, gain, off, sig, blur = sc
    ang = rng.uniform(0, 2 * np.pi)
    t = shift * np.array([np.cos(ang), np.sin(ang)])
    hh, hw = int(round(src.shape[0] / SCALE)), int(round(src.shape[1] / SCALE))
    A, teff = affine_half(th, s, t, (hh, hw))
    # same warp at full resolution: p'_f = A p_f + SCALE*t_eff   (SCALE = 2 for Astrobee)
    M = np.hstack([A, (SCALE * teff).reshape(2, 1)]).astype(np.float64)
    i1 = cv2.warpAffine(src, M, (src.shape[1], src.shape[0]), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    i0 = src.astype(np.float32)
    if blur > 0:
        i1 = cv2.GaussianBlur(i1, (0, 0), blur * SCALE)
    i1 = i1 * gain + off
    if sig > 0:
        i0 = i0 + rng.normal(0, sig, i0.shape)
        i1 = i1 + rng.normal(0, sig, i1.shape)
    i0 = np.clip(i0, 0, 255).astype(np.uint8)
    i1 = np.clip(i1, 0, 255).astype(np.uint8)
    half = lambda im: cv2.resize(im, None, fx=1 / SCALE, fy=1 / SCALE)       # noqa: E731
    return half(i0), half(i1), A, teff


def coverage(pts, shape, grid=4):
    if len(pts) == 0:
        return 0.0
    h, w = shape
    cells = {(int(p[0] * grid / w), int(p[1] * grid / h)) for p in pts}
    return len(cells) / float(grid * grid)


def run_synthetic(sources, core, trials, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for src_name, src in sources:
        for sc in SCENARIOS:
            for _ in range(trials):
                i0, i1, A, teff = make_pair(src, sc, rng)
                for d in DETECTORS:
                    p0 = detect(d, core, i0, rng)
                    p1, keep = lk_track(i0, i1, p0)
                    gt = (A @ p0.T).T + teff if len(p0) else p0
                    err = np.linalg.norm(p1 - gt, axis=1) if len(p0) else np.zeros(0)
                    good = keep & (err < 1.0)
                    bad = keep & (err > 2.0)
                    rows.append(dict(src=src_name, scenario=sc[0], det=d, seeds=len(p0), kept=int(keep.sum()),
                                     cand=LAST["cand"] if d == "aura" else 0,
                                     good=int(good.sum()), bad=int(bad.sum()),
                                     err=err[keep].tolist(), cov=coverage(p1[good], i1.shape)))
    return rows


def summarize(rows, key):
    out = {}
    for d in DETECTORS:
        rs = [r for r in rows if r["det"] == d and key(r)]
        if not rs:
            continue
        seeds = sum(r["seeds"] for r in rs)
        kept = sum(r["kept"] for r in rs)
        good = sum(r["good"] for r in rs)
        bad = sum(r["bad"] for r in rs)
        errs = np.concatenate([np.asarray(r["err"]) for r in rs]) if kept else np.zeros(1)
        out[d] = dict(frames=len(rs), seeds=seeds / len(rs), kept=100.0 * kept / max(seeds, 1),
                      cand=float(np.mean([r["cand"] for r in rs])),
                      good_per_frame=good / len(rs), good_of_seeds=100.0 * good / max(seeds, 1),
                      wrong_of_kept=100.0 * bad / max(kept, 1), med_err=float(np.median(errs)),
                      cov=100.0 * np.mean([r["cov"] for r in rs]))
    return out


def print_table(title, summ):
    print(f"\n{title}")
    print(f"  {'detector':<14}{'candidates':>11}{'seeds/frame':>12}{'kept %':>9}{'accurate/frame':>16}{'accurate % seeds':>18}"
          f"{'wrong % of kept':>17}{'median err px':>15}{'coverage %':>12}")
    for d, s in summ.items():
        cand = f"{s['cand']:.0f}" if d == "aura" else "-"
        print(f"  {d:<14}{cand:>11}{s['seeds']:>12.1f}{s['kept']:>9.1f}{s['good_per_frame']:>16.1f}{s['good_of_seeds']:>18.1f}"
              f"{s['wrong_of_kept']:>17.1f}{s['med_err']:>15.2f}{s['cov']:>12.1f}")


def timing(core, img, reps=30):
    t = {}
    t0 = time.perf_counter()
    for _ in range(reps):
        seeds_shi(img)
    t["shi (goodFeaturesToTrack)"] = (time.perf_counter() - t0) / reps * 1e3
    core.set_frame(img)
    t0 = time.perf_counter()
    for _ in range(reps):
        core.landmarks(1000)
    t["AURA landmarks only (C core, bank of up to 1000)"] = (time.perf_counter() - t0) / reps * 1e3
    t0 = time.perf_counter()
    for _ in range(reps):
        core.select_spaced(core.landmarks(1000), CFG["max_gap"], SEEDS)
    t["AURA landmarks + spaced selection (C core; compare this with shi)"] = (time.perf_counter() - t0) / reps * 1e3
    t0 = time.perf_counter()
    for _ in range(reps):
        core.entropy(16)
    t["AURA entropy grid 16px (C core)"] = (time.perf_counter() - t0) / reps * 1e3
    return t


# ------------------------------------------------------------------ sequence mode (no ground truth)
def run_sequence(frames, core, seed):
    rng = np.random.default_rng(seed)
    rows = {d: [] for d in DETECTORS}
    for a, b in zip(frames[:-1], frames[1:]):
        i0 = cv2.resize(a, None, fx=1 / SCALE, fy=1 / SCALE)
        i1 = cv2.resize(b, None, fx=1 / SCALE, fy=1 / SCALE)
        for d in DETECTORS:
            p0 = detect(d, core, i0, rng)
            p1, keep = lk_track(i0, i1, p0)
            inl = np.nan
            if keep.sum() >= 12:
                F, m = cv2.findFundamentalMat(p0[keep], p1[keep], cv2.FM_RANSAC, 1.0, 0.99)
                if m is not None:
                    inl = float(m.sum()) / keep.sum()
            rows[d].append((len(p0), int(keep.sum()), inl))
    print(f"\n{len(frames) - 1} consecutive pairs (scale {SCALE}, border {BORDER}, corner {CORNER})")
    print(f"  {'detector':<14}{'seeds/pair':>11}{'kept/pair':>11}{'kept %':>9}{'F-inlier % of kept':>20}")
    for d, r in rows.items():
        s = np.array([x[0] for x in r], float)
        k = np.array([x[1] for x in r], float)
        inl = np.array([x[2] for x in r], float)
        print(f"  {d:<14}{s.mean():>11.1f}{k.mean():>11.1f}{100 * k.sum() / max(s.sum(), 1):>9.1f}"
              f"{100 * np.nanmean(inl) if np.isfinite(inl).any() else float('nan'):>20.1f}")


def read_gray(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise SystemExit(f"cannot read {path}")
    return im


def main():
    global SCALE, BORDER, CORNER, DETECTORS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib", default=os.path.join(os.path.dirname(HERE), "build", "libaura_core.so"))
    ap.add_argument("--image", action="append", default=[], metavar="PATH",
                    help="source frame (png/jpg/pgm) or 1020x1020 .bin; repeatable")
    ap.add_argument("--seq-dir", help="directory with consecutive frames instead of the synthetic test")
    ap.add_argument("--astrobee-config", help="path to astrobee/config/optical_flow.config")
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scale", type=float, default=SCALE, help="image reduction before tracking (Astrobee: 2)")
    ap.add_argument("--border", type=int, default=BORDER)
    ap.add_argument("--corner", type=int, default=CORNER)
    ap.add_argument("--max-gap", type=int, default=None,
                    help="override max_gap = minimum distance between seeds after the reduction (Astrobee: 40)")
    ap.add_argument("--detectors", default=",".join(DETECTORS), help="comma list; default all")
    ap.add_argument("--aura-step", type=int, default=8)
    ap.add_argument("--aura-arm", type=int, default=8)
    ap.add_argument("--aura-threshold", type=int, default=45)
    ap.add_argument("--aura-exact-top", action="store_true",
                    help="keep every landmark above the cut-off score when more than 1000 candidates exist")
    ap.add_argument("--quiet", action="store_true", help="only the pooled table")
    a = ap.parse_args()
    DETECTORS = [d for d in a.detectors.split(",") if d]
    SCALE, BORDER, CORNER = a.scale, a.border, a.corner
    if a.astrobee_config:
        load_cfg(a.astrobee_config)
    if a.max_gap is not None:
        CFG["max_gap"] = a.max_gap
    print(f"cv2 {cv2.__version__} | LK: win {CFG['win_size_width']}, levels {CFG['max_lk_pyr_level']}, "
          f"it {CFG['max_lk_itr']}, max_gap {CFG['max_gap']}, max_flow {CFG['max_flow_magnitude']}")
    core = AuraCore(a.lib)
    core.configure(a.aura_step, a.aura_arm, a.aura_threshold, a.aura_exact_top)
    print(f"AURA: step {a.aura_step}, arm {a.aura_arm}, threshold {a.aura_threshold}")

    if a.seq_dir:
        files = sorted(glob.glob(os.path.join(a.seq_dir, "*.pgm")) + glob.glob(os.path.join(a.seq_dir, "*.png")))
        frames = [read_gray(f) for f in files]
        if len(frames) < 2:
            raise SystemExit("need at least two frames")
        run_sequence(frames, core, a.seed)
        return

    sources = []
    for p in a.image:
        if p.endswith(".bin"):
            sources.append((os.path.basename(p), np.fromfile(p, np.uint8).reshape(1020, 1020)))
        else:
            sources.append((os.path.basename(p), read_gray(p)))
    if not sources:
        raise SystemExit("give at least one --image")
    rows = run_synthetic(sources, core, a.trials, a.seed)
    if not a.quiet:
        for name, _ in sources:
            print_table(f"source: {name}  ({len(SCENARIOS)} scenarios x {a.trials} trials)", summarize(rows, lambda r, n=name: r["src"] == n))
    print_table("ALL sources pooled", summarize(rows, lambda r: True))
    if a.quiet:
        return
    print("\nper scenario, accurate tracks per frame (kept AND error < 1 px):")
    print(f"  {'scenario':<15}" + "".join(f"{d:>15}" for d in DETECTORS))
    for sc in SCENARIOS:
        s = summarize(rows, lambda r, n=sc[0]: r["scenario"] == n)
        print(f"  {sc[0]:<15}" + "".join(f"{s[d]['good_per_frame']:>15.1f}" for d in DETECTORS))
    half = cv2.resize(sources[0][1], None, fx=1 / SCALE, fy=1 / SCALE)
    print(f"\ntiming on this PC, {half.shape[1]}x{half.shape[0]} frame (x86, NOT flight hardware):")
    for k, v in timing(core, half).items():
        print(f"  {k:<64}{v:8.3f} ms")


if __name__ == "__main__":
    main()
