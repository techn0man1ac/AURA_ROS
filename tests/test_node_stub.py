"""Glue test for nodes/aura_node.py WITHOUT ROS: rospy / sensor_msgs / std_msgs are replaced by
small stand-ins, a synthetic mono8 Image (with row padding, like a real msg.step) is fed through
on_image(), and the published products are checked.

This verifies our code (conversion, processor, publishers, CSV, PGM dump). It does NOT verify
ROS itself (topic names, message definitions on a real master) - that needs the simulator.

Run: python -I tests/test_node_stub.py
"""
import csv
import importlib.util
import json
import os
import sys
import tempfile
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

fails = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {detail}" if detail else ""))
    if not cond:
        fails.append(name)


# ---------------------------------------------------------------- stand-ins for ROS ---------
class Time:
    def __init__(self, s=0.0):
        self.s = s

    def to_sec(self):
        return self.s


class Header:
    def __init__(self):
        self.stamp = Time()
        self.frame_id = ""
        self.seq = 0


class Image:
    def __init__(self):
        self.header = Header()
        self.height = self.width = self.step = self.is_bigendian = 0
        self.encoding = ""
        self.data = b""


class MultiArrayDimension:
    def __init__(self, label="", size=0, stride=0):
        self.label, self.size, self.stride = label, size, stride


class MultiArrayLayout:
    def __init__(self):
        self.dim = []
        self.data_offset = 0


class Float32MultiArray:
    def __init__(self):
        self.layout = MultiArrayLayout()
        self.data = []


class String:
    def __init__(self, data=""):
        self.data = data


class FakePublisher:
    instances = []

    def __init__(self, name, cls, queue_size=0):
        self.name, self.cls, self.sent, self.connections = name, cls, [], 1
        FakePublisher.instances.append(self)

    def publish(self, msg):
        self.sent.append(msg)

    def get_num_connections(self):
        return self.connections


class FakeSubscriber:
    last = None

    def __init__(self, topic, cls, cb, queue_size=0, buff_size=0):
        self.topic, self.cb = topic, cb
        FakeSubscriber.last = self


PARAMS = {}
LOGS = []

rospy = types.ModuleType("rospy")
rospy.get_param = lambda k, d=None: PARAMS.get(k, d)
rospy.Publisher, rospy.Subscriber = FakePublisher, FakeSubscriber
for lvl in ("loginfo", "logerr", "logwarn"):
    setattr(rospy, lvl, lambda *a, _l=lvl, **k: LOGS.append((_l, a)))
# old ROS releases: *_throttle(period, msg) takes NO format arguments -> the stub rejects them
for lvl in ("loginfo_throttle", "logerr_throttle"):
    setattr(rospy, lvl, lambda period, msg, _l=lvl: LOGS.append((_l, (msg,))))
rospy.init_node, rospy.spin = lambda *a, **k: None, lambda: None
SHUTDOWN = []
rospy.on_shutdown = SHUTDOWN.append

sm = types.ModuleType("sensor_msgs"); sm_msg = types.ModuleType("sensor_msgs.msg"); sm_msg.Image = Image
sd = types.ModuleType("std_msgs"); sd_msg = types.ModuleType("std_msgs.msg")
sd_msg.Float32MultiArray, sd_msg.MultiArrayDimension, sd_msg.String = Float32MultiArray, MultiArrayDimension, String
sys.modules.update({"rospy": rospy, "sensor_msgs": sm, "sensor_msgs.msg": sm_msg,
                    "std_msgs": sd, "std_msgs.msg": sd_msg})

spec = importlib.util.spec_from_file_location("aura_node", os.path.join(ROOT, "nodes", "aura_node.py"))
node_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(node_mod)


# ---------------------------------------------------------------- helpers ---------------------
def textured(h, w, seed=1):
    """Smooth gradient + coarse blocks + noise => landmarks and varied block entropy."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 90 + 60 * np.sin(xx / 23.0) * np.cos(yy / 31.0)
    blocks = np.kron(rng.integers(0, 80, (h // 8 + 1, w // 8 + 1)), np.ones((8, 8)))[:h, :w]
    noise = rng.normal(0, 6, (h, w))
    return np.clip(base + blocks + noise, 0, 255).astype(np.uint8)


def make_msg(gray, pad=0, stamp=12.5, encoding="mono8"):
    m = Image()
    h, w = gray.shape
    m.height, m.width, m.encoding = h, w, encoding
    m.step = w + pad
    rows = np.concatenate([gray, np.full((h, pad), 77, np.uint8)], 1) if pad else gray
    m.data = rows.tobytes()
    m.header.stamp = Time(stamp)
    return m


def get(name):
    return [p for p in FakePublisher.instances if p.name == name][-1]


# ---------------------------------------------------------------- tests -----------------------
tmp = tempfile.mkdtemp(prefix="aura_node_test_")
PARAMS.update({"~csv": os.path.join(tmp, "log.csv"), "~dump_dir": os.path.join(tmp, "frames"),
               "~dump_max": 2, "~image_topic": "/hw/cam_nav"})

os.chdir(tmp)                      # foreign cwd: the library must be found relative to the package, not to cwd
n = node_mod.AuraNode()
check("subscribes to the configured topic", FakeSubscriber.last.topic == "/hw/cam_nav")

# 1. Astrobee's simulated nav camera: 320x240 mono8 (+ row padding to exercise msg.step)
g = textured(240, 320)
n.on_image(make_msg(g, pad=8))
st = json.loads(get("~stats").sent[-1].data)
check("stats published, size 320x240", st["width"] == 320 and st["height"] == 240, str(st["landmarks"]) + " landmarks")
check("landmarks found on a textured frame", st["landmarks"] > 10)
check("step padding handled (same result with and without padding)",
      json.loads((n.on_image(make_msg(g, pad=0)) or get("~stats").sent[-1]).data)["landmarks"] == st["landmarks"])

lm = get("~landmarks").sent[-1]
arr = np.array(lm.data, dtype=np.float32).reshape(-1, 4)
check("stats carry both the bank numbers and the numbers of the shown landmarks",
      st["top_n"] == min(100, st["landmarks"]) and 0 <= st["top_hits"] <= st["top_n"] and "top_hit_pct" in st,
      f'bank {st["landmarks"]} lm / {st["hit_pct"]}%  shown {st["top_n"]} lm / {st["top_hit_pct"]}%')
check("landmarks message: <=100 rows, layout matches data", 0 < len(arr) <= 100 and lm.layout.dim[0].size == len(arr))
check("landmarks sorted strongest-first", bool(np.all(np.diff(arr[:, 2]) <= 0)))
check("landmark coordinates inside the frame", bool(arr[:, 0].max() < 320 and arr[:, 1].max() < 240))

ov = get("~overlay").sent[-1]
check("overlay is bgr8 320x240 with consistent step/data",
      ov.encoding == "bgr8" and (ov.width, ov.height) == (320, 240) and ov.step == 960 and len(ov.data) == 960 * 240)
check("overlay stamp copied from the source frame", ov.header.stamp.to_sec() == 12.5)

# 2. lattice constants scale with the frame width (8 px at 1020 -> 3 px at 320)
check("auto lattice for 320 px = 3 px", n.proc._cfg_for == (320, 3, 3), str(n.proc._cfg_for))

# 3. overlay is skipped when nobody listens
get("~overlay").connections = 0
before = len(get("~overlay").sent)
n.on_image(make_msg(g))
check("no overlay work/publish without subscribers", len(get("~overlay").sent) == before)
get("~overlay").connections = 1

# 4. other sizes / encodings
n.on_image(make_msg(textured(960, 1280, 2)))
st2 = json.loads(get("~stats").sent[-1].data)
check("1280x960 frame handled with the 256-grid build", st2["width"] == 1280 and st2["landmarks"] > 100, str(st2["landmarks"]))
check("wire_fields_fit flags >1024 px frames as not fitting the flight wire format", st2["wire_fields_fit"] is False)
check("320x240 fits the wire format", st["wire_fields_fit"] is True)

# switching back from 1280x960 to 320x240 must work (regression: configure() used to be validated
# against the previous, larger frame and the frame was dropped)
cnt = len(get("~stats").sent)
n.on_image(make_msg(g))
check("1280x960 -> 320x240 switch processes the frame", len(get("~stats").sent) == cnt + 1)
st_back = json.loads(get("~stats").sent[-1].data)
check("... and gives the same result as the first 320x240 frame", st_back["landmarks"] == st["landmarks"] and
      st_back["landmark_hits"] == st["landmark_hits"], f'{st_back["landmarks"]} vs {st["landmarks"]}')

rgb = np.repeat(g[..., None], 3, 2)
m = make_msg(g)
m.encoding, m.step, m.data = "rgb8", 320 * 3, rgb.tobytes()
cnt = len(get("~stats").sent)
n.on_image(m)
check("rgb8 input accepted", len(get("~stats").sent) == cnt + 1)
st3 = json.loads(get("~stats").sent[-1].data)
check("rgb8 of a grey image gives the same landmarks as mono8", st3["landmarks"] == st["landmarks"],
      f'{st3["landmarks"]} vs {st["landmarks"]}')

m = make_msg(g)
m.encoding = "yuv422"
cnt = len(get("~stats").sent)
n.on_image(m)
check("unsupported encoding: error logged, nothing published, no crash",
      len(get("~stats").sent) == cnt and any(l[0] == "logerr" for l in LOGS))

check("node found the library although cwd is not the package folder",
      os.path.realpath(os.getcwd()) != os.path.realpath(ROOT) and n.proc.core.cloud_max_grid > 0)
check("node uses *_throttle with a ready message (the stub accepts no format arguments)",
      any(l[0] == "loginfo_throttle" for l in LOGS))

# colours: the overlay is bgr8, so a top-10% block border must be pure red = (B,G,R) = (0,0,255)
from aura_py import AuraCore  # noqa: E402
n.on_image(make_msg(g))
ov = np.frombuffer(get("~overlay").sent[-1].data, np.uint8).reshape(240, 320, 3)
ent, _ = n.proc.core.entropy(16)
mask, _cnt = n.proc.core.top_mask(ent, 10)
r0, c0 = (int(v) for v in np.argwhere(mask)[0])
check("overlay colours are BGR: top-10% border = (0,0,255)", tuple(int(v) for v in ov[r0 * 16, c0 * 16]) == (0, 0, 255),
      str(ov[r0 * 16, c0 * 16]))

# mono16 and a Bayer encoding
m = make_msg(g)
m.encoding, m.step, m.data = "mono16", 320 * 2, (g.astype("<u2") * 257).tobytes()
cnt = len(get("~stats").sent)
n.on_image(m)
check("mono16 input accepted and equal to mono8", len(get("~stats").sent) == cnt + 1 and
      json.loads(get("~stats").sent[-1].data)["landmarks"] == st["landmarks"])
m = make_msg(g)
m.encoding = "bayer_rggb8"
cnt = len(get("~stats").sent)
n.on_image(m)
check("Bayer input: error logged, nothing published, no crash", len(get("~stats").sent) == cnt)

# malformed messages must not raise inside the callback
for label, mutate in (("height 0", lambda m: setattr(m, "height", 0)),
                      ("step smaller than a row", lambda m: setattr(m, "step", 100)),
                      ("short buffer", lambda m: setattr(m, "data", m.data[:1000])),
                      ("odd step for mono16", lambda m: (setattr(m, "encoding", "mono16"), setattr(m, "step", 641)))):
    m = make_msg(g)
    mutate(m)
    cnt = len(get("~stats").sent)
    try:
        n.on_image(m)
        ok = len(get("~stats").sent) == cnt
    except Exception as e:                                     # noqa: BLE001
        ok = False
        label += f" raised {e!r}"
    check(f"malformed image ({label}): nothing published, no exception", ok)

n.on_image(make_msg(np.zeros((8, 8), np.uint8)))          # absurdly small frame must not crash the node
check("tiny frame does not crash", True)

# 5. CSV + PGM dump
n._csv_file.flush()
rows = list(csv.DictReader(open(os.path.join(tmp, "log.csv"))))
check("CSV has exactly one row per published stats message, header once",
      len(rows) == len(get("~stats").sent) and rows[0]["width"] == "320", f"{len(rows)} rows / {len(get('~stats').sent)} msgs")
frames = sorted(f for f in os.listdir(os.path.join(tmp, "frames")) if f.startswith("frame_"))
check("PGM dump respects dump_max=2", len(frames) == 2, str(frames))
idx = open(os.path.join(tmp, "frames", "dump_index.csv")).read().strip().splitlines()
check("dump_index.csv links every frame to its time stamp", idx[0] == "file,seq,stamp" and len(idx) == 3 and
      idx[1].startswith("frame_000000.pgm,0,12.5"), str(idx))
with open(os.path.join(tmp, "frames", frames[0]), "rb") as f:
    hdr = f.read(15)
    body = f.read()
check("PGM header + payload size correct", hdr.startswith(b"P5\n320 240\n255\n") and len(body) == 320 * 240)

# 6. '~' in path parameters and a CSV in a folder that does not exist yet
home_tmp = tempfile.mkdtemp(prefix="aura_home_")
os.environ["HOME"] = home_tmp
PARAMS.update({"~csv": "~/logs/new/aura.csv", "~dump_dir": "~/frames_tilde", "~dump_max": 1, "~exact_top": True})
n2 = node_mod.AuraNode()
n2.on_image(make_msg(g))
check("'~' in ~dump_dir is expanded (no folder named '~' is created)",
      os.path.isdir(os.path.join(home_tmp, "frames_tilde")) and not os.path.exists(os.path.join(os.getcwd(), "~")))
check("~csv: missing parent folders are created", os.path.isfile(os.path.join(home_tmp, "logs", "new", "aura.csv")))
check("~exact_top reaches the core", n2.proc.exact_top is True)
check("node registered a shutdown hook that closes the CSV file", len(SHUTDOWN) >= 1)
SHUTDOWN[-1]()
check("CSV file is closed by the shutdown hook", n2._csv_file is None)
for text, expected in (("false", False), ("False", False), ("true", True), ("1", True), (False, False), (True, True)):
    check(f"bool parameter {text!r} -> {expected}", node_mod._as_bool(text) is expected)
rejected = False
try:
    PARAMS["~gate"] = 26.0
    node_mod.AuraNode()
except ValueError:
    rejected = True
PARAMS["~gate"] = 2.5
check("gate of 26 bits is rejected at start (valid range 0 to 8)", rejected)

# 7. parameter validation (review findings): a bad value must stop the node at start, not drop every frame later
from aura_processor import AuraProcessor  # noqa: E402
for label, kw in (("block 32", dict(block=32)), ("block 0", dict(block=0)), ("top_n -1", dict(top_n=-1)),
                  ("top_n 0", dict(top_n=0)), ("top_n 1001", dict(top_n=1001)),
                  ("cloud_threshold 600", dict(cloud_threshold=600)), ("cloud_step 0", dict(cloud_step=0)),
                  ("cloud_arm -3", dict(cloud_arm=-3))):
    try:
        AuraProcessor(**kw)
        bad = True
    except ValueError:
        bad = False
    check(f"AuraProcessor rejects {label}", not bad)
check("AuraProcessor accepts the defaults and the automatic -1", AuraProcessor(cloud_step=-1, cloud_arm=-1) is not None)
for key, val in (("~block", 32), ("~top_n", -1)):
    PARAMS[key] = val
    try:
        node_mod.AuraNode()
        started = True
    except ValueError:
        started = False
    del PARAMS[key]
    check(f"node does not start with {key}={val}", not started)

# 8. mono16 big-endian
m = make_msg(g)
m.encoding, m.step, m.is_bigendian, m.data = "mono16", 320 * 2, 1, (g.astype(np.uint16) << 8).astype(">u2").tobytes()          # bytes [v, 0]: little-endian reading would give 0
cnt = len(n.pub_stats.sent)                  # n, not get(): get() would return the publishers of the newest node
n.on_image(m)
check("mono16 big-endian (is_bigendian=1) gives the same landmarks as mono8",
      len(n.pub_stats.sent) == cnt + 1 and json.loads(n.pub_stats.sent[-1].data)["landmarks"] == st["landmarks"])

# 9. frame dump into a folder that already holds frames
def make_node_with(dump_dir, overwrite):
    PARAMS.update({"~csv": "", "~dump_dir": dump_dir, "~dump_max": 2, "~dump_overwrite": overwrite, "~exact_top": False})
    return node_mod.AuraNode()


old_dir = os.path.join(tmp, "old_session")
os.makedirs(old_dir)
for i in range(5):
    with open(os.path.join(old_dir, "frame_%06d.pgm" % i), "wb") as f:
        f.write(b"P5\n1 1\n255\nX")
n3 = make_node_with(old_dir, False)
n3.on_image(make_msg(g))
check("existing frames: dump is switched off, the old frames stay", n3.dump_dir == "" and
      len([f for f in os.listdir(old_dir) if f.startswith("frame_")]) == 5 and not os.path.exists(os.path.join(old_dir, "dump_index.csv")))
check("... and an error tells the user why", any(l[0] == "logerr" and "already holds" in str(l[1]) for l in LOGS))
n4 = make_node_with(old_dir, True)
n4.on_image(make_msg(g))
left = sorted(f for f in os.listdir(old_dir) if f.startswith("frame_"))
check("_dump_overwrite=true: old frames are removed, the new session starts at frame 0", left == ["frame_000000.pgm"], str(left))
with open(os.path.join(old_dir, left[0]), "rb") as f:
    check("... and the new frame is a real 320x240 PGM", f.read(15).startswith(b"P5\n320 240\n255\n"))

print()
print("ALL CHECKS PASSED" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
