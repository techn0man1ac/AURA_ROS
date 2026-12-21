#!/usr/bin/env python3
"""AURA side-car node for the Astrobee simulator (ROS 1 / Noetic, Python 3).

Subscribes to the nav-camera image and publishes what AURA would produce from it. It does NOT
feed the Astrobee localizer: it is a measurement / visualisation tap (see README for the seam
where AURA could replace the corner detector of lk_optical_flow).

Subscribes
  ~image_topic   sensor_msgs/Image   default /hw/cam_nav   (mono8 in the simulator)
Publishes
  ~overlay       sensor_msgs/Image   bgr8: entropy heat + top-10% blocks + landmarks with direction
  ~landmarks     std_msgs/Float32MultiArray  strongest ~top_n landmarks, layout [N x 4] = x, y, score, angle
  ~stats         std_msgs/String     one JSON line per frame (sizes, timings, hit ratio ...)
Parameters (private)
  ~top_n 100   ~block 16   ~gate 2.5 (bits)   ~cloud_step/-arm -1 (auto: 8 px scaled by width/1020)
  ~cloud_threshold 45   ~exact_top false   ~csv ~/aura_ros_log.csv   ~dump_dir ''   ~dump_every 1   ~dump_max 300
  ~dump_overwrite false   delete the old frame_*.pgm of ~dump_dir at start; without it the node does not
                          dump into a folder that already holds frames (two sessions would mix)
  ~lib ''   path to libaura_core.so (default: ../build next to this package)
"""
import csv
import glob
import json
import os
import sys
import threading

import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, MultiArrayDimension, String

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from aura_processor import CSV_FIELDS, AuraProcessor, to_gray  # noqa: E402
from aura_py import AuraCore, AuraError  # noqa: E402


def _as_bool(value):
    """A launch file can give 'false' as a string (<param type="str">): bool('false') would be True."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


class AuraNode:
    def __init__(self):
        p = rospy.get_param
        lib = os.path.expanduser(p("~lib", "")) or None
        self.proc = AuraProcessor(
            core=AuraCore(lib),
            top_n=int(p("~top_n", 100)),
            block=int(p("~block", 16)),
            gate_bits=float(p("~gate", 2.5)),
            cloud_step=int(p("~cloud_step", -1)),
            cloud_arm=int(p("~cloud_arm", -1)),
            cloud_threshold=int(p("~cloud_threshold", 45)),
            exact_top=_as_bool(p("~exact_top", False)),
        )
        # '~' is not expanded by the shell after ':=' (for example _dump_dir:=~/frames), so do it here
        self.dump_dir = os.path.expanduser(p("~dump_dir", ""))
        self.dump_every = max(1, int(p("~dump_every", 1)))
        self.dump_max = int(p("~dump_max", 300))
        self._dumped = 0
        self._lock = threading.Lock()
        self._warned_enc = False

        csv_path = os.path.expanduser(p("~csv", "~/aura_ros_log.csv"))
        self._csv_file = None
        self._csv = None
        if csv_path:
            new = not os.path.exists(csv_path)
            os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
            self._csv_file = open(csv_path, "a", newline="")
            self._csv = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                self._csv.writeheader()
            rospy.on_shutdown(self.close)
            rospy.loginfo("aura_node: logging per-frame statistics to %s", csv_path)
        if self.dump_dir:
            os.makedirs(self.dump_dir, exist_ok=True)
            old = sorted(glob.glob(os.path.join(self.dump_dir, "frame_*.pgm")))
            if old and _as_bool(p("~dump_overwrite", False)):
                for f in old + [os.path.join(self.dump_dir, "dump_index.csv")]:
                    if os.path.exists(f):
                        os.remove(f)
                rospy.logwarn("aura_node: removed %d old frames from %s (dump_overwrite)", len(old), self.dump_dir)
            elif old:
                # frames of two sessions in one folder would give false 'consecutive' pairs in eval_lk_seeding.py
                rospy.logerr("aura_node: %s already holds %d frames. Frame dump is OFF. Use another folder or "
                             "_dump_overwrite:=true.", self.dump_dir, len(old))
                self.dump_dir = ""

        self.pub_overlay = rospy.Publisher("~overlay", Image, queue_size=1)
        self.pub_lm = rospy.Publisher("~landmarks", Float32MultiArray, queue_size=1)
        self.pub_stats = rospy.Publisher("~stats", String, queue_size=10)

        topic = p("~image_topic", "/hw/cam_nav")
        # queue_size=1 and a large buffer: if we are slower than the camera we drop frames, not lag
        self.sub = rospy.Subscriber(topic, Image, self.on_image, queue_size=1, buff_size=2 ** 24)
        rospy.loginfo("aura_node: subscribed to %s", topic)
        rospy.loginfo("aura_node: the simulator only renders the nav camera while it has a subscriber AND "
                      "nav_cam_rate > 0 in astrobee/config/simulation/simulation.config")

    # ---------------------------------------------------------------------------------
    def close(self):
        with self._lock:
            if self._csv_file:
                self._csv_file.close()
                self._csv_file = None
                self._csv = None

    def on_image(self, msg):
        with self._lock:
            gray = to_gray(msg.data, msg.height, msg.width, msg.step, msg.encoding, bool(msg.is_bigendian))
            if gray is None:
                if not self._warned_enc:
                    rospy.logerr("aura_node: unsupported encoding '%s' or inconsistent image size "
                                 "(%dx%d, step %d, %d bytes)", msg.encoding, msg.width, msg.height, msg.step,
                                 len(msg.data))
                    self._warned_enc = True
                return
            stamp = msg.header.stamp.to_sec() if hasattr(msg.header.stamp, "to_sec") else 0.0
            want_overlay = self.pub_overlay.get_num_connections() > 0
            try:
                res = self.proc.process(gray, stamp=stamp, want_overlay=want_overlay)
            except AuraError as e:
                # message is formatted here: the *_throttle functions of old ROS releases take no format arguments
                rospy.logerr_throttle(5.0, "aura_node: %s" % e)
                return

            st = res["stats"]
            self.pub_stats.publish(String(data=json.dumps(st)))
            self._publish_landmarks(res["top"], msg.header)
            if want_overlay and res["overlay"] is not None:
                self._publish_overlay(res["overlay"], msg.header)
            if self._csv:
                self._csv.writerow(st)
                self._csv_file.flush()
            if self.dump_dir and self._dumped < self.dump_max and st["seq"] % self.dump_every == 0:
                self._dump_pgm(gray, st["seq"], stamp)
            rospy.loginfo_throttle(
                5.0, ("aura_node: %dx%d | %d landmarks | %.1f%% inside top-10%% entropy | L0 %d B, L1 %d B, L2 %d B, "
                      "L3 %d B (raw %d B) | %.2f ms") %
                (st["width"], st["height"], st["landmarks"], st["hit_pct"], st["bytes_l0"], st["bytes_l1"],
                 st["bytes_l2"], st["bytes_l3"], st["bytes_raw"], st["t_total_ms"]))

    def _publish_landmarks(self, top, header):
        m = Float32MultiArray()
        n = int(len(top))
        m.layout.dim = [MultiArrayDimension(label="landmark", size=n, stride=n * 4),
                        MultiArrayDimension(label="x,y,score,angle", size=4, stride=4)]
        m.data = [float(v) for v in top.reshape(-1)]
        self.pub_lm.publish(m)

    def _publish_overlay(self, bgr, header):
        out = Image()
        out.header = header
        out.height, out.width = bgr.shape[:2]
        out.encoding = "bgr8"
        out.is_bigendian = 0
        out.step = out.width * 3
        out.data = bgr.tobytes()
        self.pub_overlay.publish(out)

    def _dump_pgm(self, gray, seq, stamp):
        path = os.path.join(self.dump_dir, "frame_%06d.pgm" % seq)
        with open(path, "wb") as f:
            f.write(b"P5\n%d %d\n255\n" % (gray.shape[1], gray.shape[0]))
            f.write(gray.tobytes())
        index = os.path.join(self.dump_dir, "dump_index.csv")      # links a frame to its time stamp
        new = not os.path.exists(index)
        with open(index, "a") as f:
            if new:
                f.write("file,seq,stamp\n")
            f.write("%s,%d,%.9f\n" % (os.path.basename(path), seq, stamp))
        self._dumped += 1
        if self._dumped == self.dump_max:
            rospy.loginfo("aura_node: dumped %d frames to %s (dump_max reached)", self._dumped, self.dump_dir)


def main():
    rospy.init_node("aura_node")
    AuraNode()
    rospy.spin()


if __name__ == "__main__":
    main()
