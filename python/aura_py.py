"""ctypes binding for aura_core.c plus the wire-size model of the AURA downlink levels.

No ROS dependency: this module is importable (and testable) on any machine with numpy.
"""
import ctypes as C
import os

import numpy as np

AURA_OK = 0
AURA_ERR_ARG = -1
AURA_ERR_TOO_LARGE = -2

TOP_N_L0 = 100
TOP_N_L1 = 1000


class AuraError(RuntimeError):
    pass


class _Landmark(C.Structure):
    _fields_ = [("x", C.c_ushort), ("y", C.c_ushort), ("score", C.c_ushort), ("angle", C.c_ushort)]


class _Config(C.Structure):
    _fields_ = [("cloud_step", C.c_int), ("cloud_arm", C.c_int), ("cloud_threshold", C.c_int),
                ("cloud_exact_top", C.c_int)]


def _default_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.environ.get("AURA_CORE_LIB"),
                 os.path.join(here, "..", "build", "libaura_core.so"),
                 os.path.join(here, "libaura_core.so")):
        if cand and os.path.exists(cand):
            return cand
    raise AuraError("libaura_core.so not found: run `make` in the package root or set AURA_CORE_LIB")


class AuraCore:
    """Thin, stateful wrapper. The C core keeps a pointer to the frame, so the numpy array
    passed to set_frame() is referenced here until the next set_frame()."""

    def __init__(self, lib_path=None):
        self._lib = C.CDLL(lib_path or _default_lib())
        L = self._lib
        L.aura_config_default.argtypes = [C.POINTER(_Config)]
        L.aura_configure.argtypes = [C.POINTER(_Config)]
        L.aura_configure.restype = C.c_int
        L.aura_set_frame.argtypes = [C.c_void_p, C.c_int, C.c_int]
        L.aura_set_frame.restype = C.c_int
        L.aura_setup.argtypes = [C.POINTER(_Config), C.c_void_p, C.c_int, C.c_int]
        L.aura_setup.restype = C.c_int
        L.aura_cloud_max_grid.restype = C.c_int
        L.aura_max_roi_grid.restype = C.c_int
        L.aura_landmarks.argtypes = [C.c_uint, C.POINTER(_Landmark), C.c_uint]
        L.aura_landmarks.restype = C.c_uint
        L.aura_score_grid.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_int), C.POINTER(C.c_int)]
        L.aura_score_grid.restype = C.c_int
        L.aura_entropy_grid.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int)]
        L.aura_entropy_grid.restype = C.c_int
        L.aura_top_mask.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_uint, C.c_void_p]
        L.aura_top_mask.restype = C.c_uint
        L.aura_compare_stats.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.POINTER(_Landmark), C.c_uint,
                                         C.POINTER(C.c_uint), C.POINTER(C.c_uint)]
        L.aura_l3_select.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.POINTER(_Landmark), C.c_uint,
                                     C.c_uint, C.c_int, C.c_void_p, C.c_void_p]
        L.aura_l3_select.restype = C.c_uint
        L.aura_select_spaced.argtypes = [C.POINTER(_Landmark), C.c_uint, C.c_int, C.c_uint, C.POINTER(_Landmark)]
        L.aura_select_spaced.restype = C.c_uint
        self._frame = None
        self.width = self.height = 0
        self.cloud_max_grid = L.aura_cloud_max_grid()
        self.max_roi_grid = L.aura_max_roi_grid()

    # -- configuration / frame -------------------------------------------------
    def configure(self, step=8, arm=8, threshold=45, exact_top=False):
        cfg = _Config(step, arm, threshold, int(bool(exact_top)))
        rc = self._lib.aura_configure(C.byref(cfg))
        if rc != AURA_OK:
            raise AuraError(f"aura_configure(step={step}, arm={arm}, thr={threshold}) failed: {rc}")

    def set_frame(self, img):
        """img: 2-D uint8 array, shape (height, width). Made C-contiguous if needed."""
        img = np.ascontiguousarray(img, dtype=np.uint8)
        if img.ndim != 2:
            raise AuraError("frame must be a 2-D uint8 array")
        h, w = img.shape
        rc = self._lib.aura_set_frame(img.ctypes.data, w, h)
        if rc != AURA_OK:
            raise AuraError(f"aura_set_frame({w}x{h}) failed: {rc} "
                            f"({'frame too large for the compiled capacity' if rc == AURA_ERR_TOO_LARGE else 'bad argument'})")
        self._frame = img
        self.width, self.height = w, h

    def setup(self, img, step=8, arm=8, threshold=45, exact_top=False):
        """configure() + set_frame() atomically; the right call when the frame size can change.
        On error nothing is modified (the previous frame/config stay valid)."""
        img = np.ascontiguousarray(img, dtype=np.uint8)
        if img.ndim != 2:
            raise AuraError("frame must be a 2-D uint8 array")
        h, w = img.shape
        cfg = _Config(step, arm, threshold, int(bool(exact_top)))
        rc = self._lib.aura_setup(C.byref(cfg), img.ctypes.data, w, h)
        if rc != AURA_OK:
            raise AuraError(f"aura_setup({w}x{h}, step={step}, arm={arm}, thr={threshold}) failed: {rc} "
                            f"({'frame too large for the compiled capacity' if rc == AURA_ERR_TOO_LARGE else 'bad argument'})")
        self._frame = img
        self.width, self.height = w, h

    # -- algorithm -------------------------------------------------------------
    def landmarks(self, top_n=TOP_N_L1):
        """(N,4) uint16 array: x, y, score, angle. Raster order of the lattice (as in flight)."""
        buf = (_Landmark * TOP_N_L1)()
        n = self._lib.aura_landmarks(int(top_n), buf, TOP_N_L1)
        return np.frombuffer(buf, dtype=np.uint16).reshape(-1, 4)[:n].copy()

    def score_grid(self):
        buf = np.zeros(self.cloud_max_grid * self.cloud_max_grid, dtype=np.uint16)
        gw, gh = C.c_int(), C.c_int()
        rc = self._lib.aura_score_grid(buf.ctypes.data, buf.size, C.byref(gw), C.byref(gh))
        if rc != AURA_OK:
            raise AuraError("aura_score_grid failed")
        return buf[:gw.value * gh.value].reshape(gh.value, gw.value).copy()

    def entropy(self, block=16):
        """Returns (ent_x10[rows, cols], mean[rows, cols])."""
        n = self.max_roi_grid * self.max_roi_grid
        ent = np.zeros(n, dtype=np.uint8)
        mean = np.zeros(n, dtype=np.uint8)
        cols, rows = C.c_int(), C.c_int()
        rc = self._lib.aura_entropy_grid(block, ent.ctypes.data, mean.ctypes.data, C.byref(cols), C.byref(rows))
        if rc != AURA_OK:
            raise AuraError(f"aura_entropy_grid(block={block}) failed: {rc}")
        c, r = cols.value, rows.value
        return ent[:c * r].reshape(r, c).copy(), mean[:c * r].reshape(r, c).copy()

    def top_mask(self, ent, percent=10):
        ent = np.ascontiguousarray(ent, dtype=np.uint8)
        rows, cols = ent.shape
        mask = np.zeros(rows * cols, dtype=np.uint8)
        n = self._lib.aura_top_mask(ent.ctypes.data, cols, rows, int(percent), mask.ctypes.data)
        return mask.reshape(rows, cols), int(n)

    @staticmethod
    def _lm_array(lm):
        lm = np.ascontiguousarray(lm, dtype=np.uint16).reshape(-1, 4)
        return lm, lm.ctypes.data_as(C.POINTER(_Landmark)), len(lm)

    def compare(self, top_mask, block, lm):
        """Returns (overlap_blocks, landmark_hits)."""
        top_mask = np.ascontiguousarray(top_mask, dtype=np.uint8)
        rows, cols = top_mask.shape
        lm, ptr, n = self._lm_array(lm)
        ov, hits = C.c_uint(), C.c_uint()
        self._lib.aura_compare_stats(top_mask.ctypes.data, cols, rows, block, ptr, n, C.byref(ov), C.byref(hits))
        return ov.value, hits.value

    def select_spaced(self, lm, min_dist, max_out=100):
        """Strongest first, at least min_dist px apart, at most max_out (the rule of goodFeaturesToTrack
        minDistance). Returns an (N,4) uint16 array."""
        lm, ptr, n = self._lm_array(lm)
        out = (_Landmark * max(int(max_out), 1))()
        k = self._lib.aura_select_spaced(ptr, n, int(min_dist), int(max_out), out)
        return np.frombuffer(out, dtype=np.uint16).reshape(-1, 4)[:k].copy()

    def l3_select(self, ent, block, lm, gate_x100=250, radius_px=8):
        """Returns (union_mask, selected_mask, count). selected = what flight L3 would transmit."""
        ent = np.ascontiguousarray(ent, dtype=np.uint8)
        rows, cols = ent.shape
        lm, ptr, n = self._lm_array(lm)
        uni = np.zeros(rows * cols, dtype=np.uint8)
        sel = np.zeros(rows * cols, dtype=np.uint8)
        cnt = self._lib.aura_l3_select(ent.ctypes.data, cols, rows, block, ptr, n,
                                       int(gate_x100), int(radius_px), uni.ctypes.data, sel.ctypes.data)
        return uni.reshape(rows, cols), sel.reshape(rows, cols), int(cnt)


# --------------------------------------------------------------------------------
# Wire-size model (bytes on the UART), derived from the send_* functions of Hello_AURA.c.
# Validated against the byte streams of the original in tests/test_equivalence.py.
# --------------------------------------------------------------------------------
def _ceil_div(a, b):
    return -(-a // b)


def wire_sizes(width, height, n_landmarks, block, l3_sel_mask=None, include_ack=True):
    """Bytes each telemetry level would put on the link for this frame."""
    ack = 4 if include_ack else 0
    cols, rows = _ceil_div(width, block), _ceil_div(height, block)
    out = {
        "raw": width * height,
        "L0": ack + 4 + 3 * min(n_landmarks, TOP_N_L0) + 4,
        "L1": ack + 4 + 4 * n_landmarks + 4,
        "L2": ack + 4 + 4 + 4 * cols * rows + 12 + 4,
    }
    if l3_sel_mask is not None:
        rr, cc = np.nonzero(l3_sel_mask)
        bw = np.minimum(block, width - cc * block)
        bh = np.minimum(block, height - rr * block)
        out["L3"] = ack + 12 + int((4 + bw * bh).sum()) + 4
    c4, r4 = _ceil_div(width, 16), _ceil_div(height, 16)
    out["L4"] = ack + 4 + 4 * c4 * r4 + width * height + 4
    return out
