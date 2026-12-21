"""Frame -> AURA products, overlay image and statistics. No ROS dependency (numpy only),
so the same code is exercised by the unit tests and by the ROS node.
"""
import time

import numpy as np

from aura_py import AuraCore, TOP_N_L1, wire_sizes

CSV_FIELDS = ["stamp", "seq", "width", "height", "landmarks", "top10_blocks", "overlap_blocks",
              "landmark_hits", "hit_pct", "top_n", "top_hits", "top_hit_pct", "l3_blocks", "t_landmarks_ms", "t_entropy_ms", "t_total_ms",
              "bytes_raw", "bytes_l0", "bytes_l1", "bytes_l2", "bytes_l3", "bytes_l4", "wire_fields_fit"]

GREEN = (0, 255, 0)      # BGR
RED = (0, 0, 255)
WHITE = (255, 255, 255)


def to_gray(data, height, width, step, encoding, bigendian=False):
    """sensor_msgs/Image payload -> 2-D uint8 array, or None for an unsupported encoding or an inconsistent size."""
    bpp = {"mono8": 1, "8UC1": 1, "rgb8": 3, "bgr8": 3, "mono16": 2}.get(encoding)
    if bpp is None:
        return None
    # a malformed message (empty image, step smaller than a row, short buffer) must not raise in the callback
    if height < 1 or width < 1 or step < width * bpp or len(data) < height * step or (bpp == 2 and step % 2):
        return None
    data = bytes(data[:height * step]) if len(data) != height * step else data
    buf = np.frombuffer(data, dtype=np.uint8)
    if encoding in ("mono8", "8UC1"):
        return np.ascontiguousarray(buf.reshape(height, step)[:, :width])
    if encoding in ("rgb8", "bgr8"):
        px = buf.reshape(height, step)[:, :width * 3].reshape(height, width, 3).astype(np.uint16)
        r, b = (px[..., 0], px[..., 2]) if encoding == "rgb8" else (px[..., 2], px[..., 0])
        return ((77 * r + 150 * px[..., 1] + 29 * b) >> 8).astype(np.uint8)
    if encoding == "mono16":
        px = np.frombuffer(data, dtype=">u2" if bigendian else "<u2").reshape(height, step // 2)[:, :width]
        return (px >> 8).astype(np.uint8)
    return None


def _jet(v):
    """v in [0,1] -> (r,g,b) in [0,1] (classic 'jet')."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1)


def render_overlay(gray, ent_x10, top_mask, lm, block, alpha=0.35):
    """BGR image: entropy heat tint, red borders on the top-10% blocks, green landmarks with
    their 4-bit tangent direction. Numpy only."""
    h, w = gray.shape
    rows, cols = ent_x10.shape
    heat = _jet(np.clip(ent_x10.astype(np.float32) / 80.0, 0, 1))[..., ::-1]        # RGB -> BGR
    heat = np.repeat(np.repeat(heat, block, 0), block, 1)[:h, :w] * 255.0
    base = np.repeat(gray[..., None], 3, 2).astype(np.float32)
    out = ((1 - alpha) * base + alpha * heat).astype(np.uint8)

    for r, c in zip(*np.nonzero(top_mask)):
        y0, x0 = r * block, c * block
        y1, x1 = min(y0 + block, h), min(x0 + block, w)
        out[y0, x0:x1] = RED
        out[y1 - 1, x0:x1] = RED
        out[y0:y1, x0] = RED
        out[y0:y1, x1 - 1] = RED

    if len(lm):
        x = lm[:, 0].astype(np.int32)
        y = lm[:, 1].astype(np.int32)
        ang = (lm[:, 3].astype(np.float32) + 0.5) * (np.pi / 8.0)          # sector centre, image axes
        for d in range(-3, 4):                                             # plus sign
            out[np.clip(y, 0, h - 1), np.clip(x + d, 0, w - 1)] = GREEN
            out[np.clip(y + d, 0, h - 1), np.clip(x, 0, w - 1)] = GREEN
        for t in range(4, 12):                                             # edge-tangent tick
            out[np.clip((y + t * np.sin(ang)).astype(np.int32), 0, h - 1),
                np.clip((x + t * np.cos(ang)).astype(np.int32), 0, w - 1)] = WHITE
    return out


class AuraProcessor:
    def __init__(self, core=None, top_n=100, block=16, gate_bits=2.5, radius_px=8,
                 cloud_step=-1, cloud_arm=-1, cloud_threshold=45, exact_top=False):
        if not 1 <= block <= 16:
            raise ValueError("block must be between 1 and 16 pixels, got %r" % block)
        if not 1 <= top_n <= 1000:
            raise ValueError("top_n must be between 1 and 1000, got %r" % top_n)
        if not 0 <= cloud_threshold <= 510:
            raise ValueError("cloud_threshold must be between 0 and 510, got %r" % cloud_threshold)
        if cloud_step == 0 or cloud_arm == 0 or cloud_step < -1 or cloud_arm < -1:
            raise ValueError("cloud_step and cloud_arm must be -1 (automatic) or at least 1, got %r and %r"
                             % (cloud_step, cloud_arm))
        if not 0.0 <= gate_bits <= 8.0:
            raise ValueError("gate must be between 0 and 8 bits (the entropy of an 8-bit block is at most 8 bits), "
                             "got %r" % gate_bits)
        self.core = core or AuraCore()
        self.top_n = top_n
        self.block = block
        self.gate_x100 = int(round(gate_bits * 100))
        self.radius_px = radius_px
        self.cloud_step = cloud_step
        self.cloud_arm = cloud_arm
        self.cloud_threshold = cloud_threshold
        self.exact_top = exact_top
        self._cfg_for = None
        self.seq = 0

    def _lattice_for(self, width):
        """Flight constants (stride 8, arm 8) were tuned for 1020 px; scale them with the frame
        width unless the user fixed them."""
        scaled = max(2, int(round(8 * width / 1020.0)))
        step = self.cloud_step if self.cloud_step > 0 else scaled
        arm = self.cloud_arm if self.cloud_arm > 0 else scaled
        self._cfg_for = (width, step, arm)
        return step, arm

    def process(self, gray, stamp=0.0, want_overlay=True):
        """gray: 2-D uint8. Returns dict(stats=..., top=(N,4) strongest-first, overlay=BGR or None).
        Raises AuraError for a frame the core cannot take (the previous state stays valid)."""
        t_all = time.perf_counter()
        h, w = gray.shape
        step, arm = self._lattice_for(w)
        self.core.setup(gray, step, arm, self.cloud_threshold, self.exact_top)   # atomic: safe when the size changes

        t0 = time.perf_counter()
        bank = self.core.landmarks(TOP_N_L1)                    # flight behaviour: raster order bank
        t_lm = (time.perf_counter() - t0) * 1e3
        top = bank[np.argsort(-bank[:, 2].astype(np.int32), kind="stable")[:self.top_n]] if len(bank) else bank

        t0 = time.perf_counter()
        ent, _mean = self.core.entropy(self.block)
        t_ent = (time.perf_counter() - t0) * 1e3
        top_mask, ntop = self.core.top_mask(ent, 10)
        overlap, hits = self.core.compare(top_mask, self.block, bank)
        _ov_top, top_hits = self.core.compare(top_mask, self.block, top)   # the landmarks that ~overlay shows
        _uni, sel, l3_blocks = self.core.l3_select(ent, self.block, bank, self.gate_x100, self.radius_px)
        ws = wire_sizes(w, h, len(bank), self.block, sel)

        stats = {
            "stamp": float(stamp), "seq": self.seq, "width": w, "height": h,
            "landmarks": int(len(bank)), "top10_blocks": int(ntop), "overlap_blocks": int(overlap),
            # landmarks / landmark_hits / hit_pct describe the whole bank (up to 1000, raster order, as in flight);
            # top_n / top_hits / top_hit_pct describe the strongest landmarks that ~overlay and ~landmarks show
            "landmark_hits": int(hits), "hit_pct": round(100.0 * hits / len(bank), 1) if len(bank) else 0.0,
            "top_n": int(len(top)), "top_hits": int(top_hits),
            "top_hit_pct": round(100.0 * top_hits / len(top), 1) if len(top) else 0.0,
            "l3_blocks": int(l3_blocks),
            "t_landmarks_ms": round(t_lm, 3), "t_entropy_ms": round(t_ent, 3),
            "bytes_raw": ws["raw"], "bytes_l0": ws["L0"], "bytes_l1": ws["L1"], "bytes_l2": ws["L2"],
            "bytes_l3": ws["L3"], "bytes_l4": ws["L4"],
            # the flight wire format has 10-bit X/Y fields and 8-bit block indices
            "wire_fields_fit": bool(w <= 1024 and h <= 1024 and ent.shape[0] <= 255 and ent.shape[1] <= 255),
        }
        overlay = render_overlay(gray, ent, top_mask, top, self.block) if want_overlay else None
        stats["t_total_ms"] = round((time.perf_counter() - t_all) * 1e3, 3)
        self.seq += 1
        return {"stats": stats, "top": top, "overlay": overlay}
