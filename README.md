# AURA and Astrobee: side-car package

*Written in the style of ASD-STE100 (Simplified Technical English). No STE checker was used.*

## History

This package continues the project [AURA](https://github.com/techn0man1ac/AURA). AURA means Autonomous Unsupervised Feature-Tracking for Real-Time Deep-Space Navigation.

AURA started as a Python prototype. The prototype is [Entropy-Image-Prioritization](https://github.com/techn0man1ac/Entropy-Image-Prioritization). It uses Shannon entropy to select image blocks.

The project then tested the algorithm on an ESP32-S3 microcontroller (`EIP_ESP32S3`). After that, the project moved the code to bare-metal ANSI C for the LEON3 processor. The tests ran in the Renode emulator.

The folder `AURA_History` in the AURA repository keeps the versions 0.0, 0.1, 0.1.1 and 0.2. The current version is 0.3 (`leon3_project_v_0_3`).

This package is the next step. It tests the AURA algorithms with images from the Astrobee simulator.

## What this package is

The AURA core (version 0.3, file `leon3_project_v_0_3/Hello_AURA.c`) is now a separate library. The package also contains:

* a ROS 1 node that reads the camera images of the Astrobee simulator
* a tool that checks if AURA landmarks can start the optical flow of Astrobee
* tests.

![The overlay of the node in rqt_image_view next to the Astrobee simulator in RViz](imgs/AURA_ROS_Screenschot.png)

The picture shows the overlay of the node in `rqt_image_view` next to the Astrobee simulator in RViz. Most of the frame is black. The red frames and the green crosses are only on the bright structure at the right side.

This is not a catkin package. It has no `package.xml` and no `CMakeLists.txt`. Start the node with `python3`, not with `rosrun`. You do not need to build the Astrobee workspace again.

This package does not connect AURA to the Astrobee localization. The node only reads images. It publishes its own products: overlay, landmarks and statistics. The node does not change Astrobee.

Test status:

* Done in a container without ROS and Gazebo:
  * the core tests (equivalence with the original, ASan and UBSan)
  * the frame code (landmarks, entropy, overlay, statistics)
  * the node logic (with a stub of `rospy`).
* Done by the author: a run of the node with the Astrobee simulator (see the picture above).
* Not done: the evaluation of section 4 on frames from the simulator. The measured results in section 4 come from a synthetic test.

## 0. Requirements

You need a PC with Ubuntu 20.04. Astrobee must be installed on the PC.

Install `gcc`, `make` and `python3-numpy`. `python3-numpy` is usually present with ROS. The evaluation tool also needs `python3-opencv`.

## 1. Build and self-test

```bash
cd aura_ros
make                  # builds build/libaura_core.so (frames up to approximately 2000 px wide)
make flight           # builds build/libaura_core_flight.so (flight capacity: 128 cells)
make test-node        # tests the node with a stub of rospy, ROS is not necessary
make test-tools       # tests the spaced selection and the ground truth of the evaluation tool (needs python3-opencv)
make test sanitize AURA_SRC=~/AURA/leon3_project_v_0_3/Hello_AURA.c AURA_IMG=~/AURA/leon3_project_v_0_3/image.bin
```

`make test` compares the core with your original `Hello_AURA.c` bit by bit. It compares the landmarks, the entropy, the top 10 % mask and the L3 selection. It also compares the lengths of the L0 to L4 streams. Each test must end with `ALL CHECKS PASSED`.

## 2. Start the navigation camera in the simulator

By default, the navigation camera is OFF.

1. Open the file `astrobee/config/simulation/simulation.config`.
2. Change the value of `nav_cam_rate`:

```
nav_cam_rate   = 0.0;      ->      nav_cam_rate   = 5.0;
```

The simulator renders the camera only when two conditions are true. First, `nav_cam_rate` is more than 0. Second, `hw/cam_nav` has a subscriber. The simulator also stops all cameras when `/simulation_speed` is more than 1 (`disable_cameras_on_speedup = true`).

To find the configuration folder that Astrobee reads, enter `echo $ASTROBEE_CONFIG_DIR`.

Start the simulator with the commands from the Astrobee documentation:

```bash
source <your_build>/devel/setup.bash      # for example ~/astrobee_build/native/devel/setup.bash
roslaunch astrobee sim.launch dds:=false robot:=sim_pub rviz:=true
rostopic hz /hw/cam_nav                   # this command subscribes, so the camera starts to render
```

If the topic name is different in your simulator, find it with `rostopic list | grep cam_nav`. Give the name to the node with `_image_topic:=`.

The simulator camera has these properties: 320×240 pixels, mono8, field of view approximately 169°, strong distortion. The real camera has 1280×960 pixels.

## 3. Start the node

Use a second terminal. Enter the same `source` command first.

```bash
python3 nodes/aura_node.py _image_topic:=/hw/cam_nav
rosrun rqt_image_view rqt_image_view /aura_node/overlay
```

| Topic or file | Content |
|---|---|
| `~overlay` (bgr8) | Entropy heat map (16×16 blocks). Red frames show the top 10 % blocks. Green crosses show the landmarks. A white tick shows the edge direction (error up to 34°). |
| `~landmarks` (Float32MultiArray, N×4) | Up to 100 strongest landmarks: x, y, score, angle |
| `~stats` (String, JSON) | Frame size, times and bytes of L0 to L4 compared with the raw frame. The fields `landmarks`, `landmark_hits` and `hit_pct` are for the whole bank (up to 1000 landmarks, as in flight). The fields `top_n`, `top_hits` and `top_hit_pct` are for the strongest landmarks (up to 100) that `~overlay` and `~landmarks` show. |
| `$HOME/aura_ros_log.csv` | The same data for each frame (parameter `_csv:=path`) |

The topics with `~` are in the node namespace. For example, `~overlay` is `/aura_node/overlay`.

Parameters: `_top_n:=100 _block:=16 _gate:=2.5 _cloud_step:=-1 _cloud_arm:=-1 _cloud_threshold:=45 _exact_top:=false`.

The node does not start with a wrong value. The valid ranges are:

* `_gate`: 0 to 8 (bits)
* `_block`: 1 to 16
* `_top_n`: 1 to 1000
* `_cloud_threshold`: 0 to 510
* `_cloud_step` and `_cloud_arm`: -1 or at least 1.

The flight code can lose a strong landmark when many landmarks have the same score at the cut-off (section 6). `_exact_top:=true` prevents this. The default `false` is the flight behavior.

The simulator frame has only 20×15 blocks of 16×16 px. For more blocks, use `_block:=8` (40×30 blocks). Values 16, 8 and 4 work.

The value `-1` means automatic. The node scales the step and the arm length of the lattice with the frame width. The value is 8 px for a width of 1020 px. The value is 3 px for a width of 320 px. The node calculates the overlay only when the overlay has a subscriber.

## 4. Evaluation: can AURA landmarks start the optical flow of Astrobee?

### Step 1: Export the frames

The frames must change, so move the robot. For example, run `rosrun executive teleop_tool -undock`. Then run `rosrun executive teleop_tool -move -pos "X Y Z"`. The flags come from `teleop_tool.cc`. The author did not test them in a simulator.

Then start the node with the dump parameters:

```bash
python3 nodes/aura_node.py _dump_dir:=$HOME/aura_frames _dump_max:=300
```

The node does not write into a folder that already holds frames. Frames of two sessions in one folder give false consecutive pairs. Use a new folder, or add `_dump_overwrite:=true` to delete the old frames first. The file `dump_index.csv` in the folder links each frame to its time stamp.

### Step 2: Run the tool

```bash
# synthetic test with KNOWN motion (the ground truth is available), on one of your frames
python3 tools/eval_lk_seeding.py --image ~/aura_frames/frame_000010.pgm \
    --astrobee-config ~/astrobee/astrobee/config/optical_flow.config --aura-step 3 --aura-arm 3

# frame sequence (no ground truth, only the percentage of surviving tracks)
python3 tools/eval_lk_seeding.py --seq-dir ~/aura_frames --astrobee-config ... --aura-step 3 --aura-arm 3
```

The tool copies the pipeline of `localization/lk_optical_flow/src/lk_optical_flow.cc`. It halves the image, selects Shi-Tomasi seeds, runs the LK flow forward and backward, and applies the `RefineCorners` rules. The tool changes only the seed detector.

**Warning:** The simulator frame has 320×240 pixels (160×120 after the reduction). At this size, the `on_corner` rule (60 px from the edges) removes approximately 80 % of the frame. The `max_gap` rule (40 px between seeds) allows only approximately 12 seeds in a frame of 160×120. The LK pipeline of Astrobee gives no useful result at this size. A test with a 320×240 frame shows this: Shi-Tomasi gives only approximately 8 seeds and approximately 1 accurate track for each frame. AURA gives less. The comparison is empty.

For a useful comparison, use one of these options:

* Add `--corner 15 --border 3 --max-gap 10` to the tool command. This divides the Astrobee values 60, 10 and 40 by 4 (the value 10 becomes 3), for the size of 160×120. This is not the exact Astrobee pipeline. A test with one 320×240 frame gives approximately 50 Shi-Tomasi seeds for each frame with these flags. Without the flags it gives 8.
* Increase the camera resolution in `description/description/urdf/sensor_nav_cam.urdf.xacro`. The render cost increases a lot.
* Use frames from the real camera (1280×960).

### Measured results

The test is synthetic. It uses frames of 1280×960 reduced to 640×480, the Astrobee parameters, 3 frames, 8 scenarios and 5 runs.

| Seed detector | Accurate tracks for each frame | Accurate seeds | Time on x86, 640×480 |
|---|---|---|---|
| Shi-Tomasi (Astrobee) | 48.4 | 68 % | 2.47 ms |
| AURA landmarks (8/8/45) | 38.1 | 79 % | 0.11 ms (0.10 ms for the landmarks alone) |
| AURA, tuned (4/4/25) | 42.5 | 71 % | not measured |
| AURA seeds checked with the Shi-Tomasi test (`aura+tensor`) | 20.3 | 89 % | not measured |
| Shi-Tomasi inside the 50 % highest-entropy blocks (`shi+entropy50`) | 46.8 | 76 % | not measured |
| Random points | 36.1 | 36 % | not applicable |

The AURA seeds are not less accurate than the Shi-Tomasi seeds. But AURA gives 12 % to 21 % fewer usable tracks for each frame. AURA is cheaper on x86: approximately 20 times faster, when both include the selection of seeds that are at least `max_gap` apart. The time of the AURA landmarks alone (0.10 ms) is not comparable with `goodFeaturesToTrack`, because `goodFeaturesToTrack` includes this selection.

Observations from the table:

* AURA gives 48 seeds for each frame. Shi-Tomasi gives 71 seeds and the random detector gives 100 seeds. Each AURA seed is more accurate than a random seed (79 % against 36 %). But there are fewer AURA seeds. Thus the yield of AURA (38.1) is only a little above the random yield (36.1).
* The entropy mask does not help Shi-Tomasi: 46.8 tracks against 48.4.
* The Shi-Tomasi test removes more than half of the AURA seeds (48.0 to 22.7 seeds). Many AURA landmarks can be on edges and not on corners. This is a hypothesis. The test does not prove it.

The test has these limits:

* The test is synthetic. It uses global affine warps. It has no parallax, no occlusion and no distortion.
* The author selected the parameters with the same data.
* The times are not from the Astrobee processor.

The results do not prove that AURA is better. They give a reason to test with frames from your simulator or from the real camera.

## 5. Where the change can go in Astrobee (sketch, NOT compiled)

Open the file `localization/lk_optical_flow/src/lk_optical_flow.cc`. Find the function `GetNewFeatures()` (line approximately 122):

```cpp
cv::goodFeaturesToTrack(image_curr_, *new_corners, 100, 0.01, max_gap_, cv::Mat(), 3, false, 0.04);
```

You can replace the source of the seeds at this place. These rules are mandatory:

* AURA does not track points. AURA gives no persistent IDs. Keep the LK tracker. AURA only proposes new points instead of `goodFeaturesToTrack`.
* `ros_graph_vio` expects a `Feature2dArray` with persistent IDs. Do not publish the AURA result as a `Feature2dArray`.
* `AddNewFeatures()` removes the duplicates of existing points automatically.
* The input is the reduced `image_curr_` (after `cv::resize`). It is 8 bit and contiguous in memory.

The sketch uses the C core through `extern "C"`. Add `core/aura_core.c` to `add_library`. Add `core/` to `include_directories`. Compile `core/aura_core.c` with `-DAURA_CLOUD_MAX_GRID=256 -DAURA_MAX_ROI_GRID=256`. The default capacity is 128 cells for each axis. A frame of 640×480 with the automatic step of 5 px has 126×94 cells. This is close to the limit. With a step of 4 px, `aura_setup()` returns `AURA_ERR_TOO_LARGE`.

```cpp
extern "C" {
#include "aura_core.h"
}
// in GetNewFeatures(), instead of goodFeaturesToTrack:
aura_config_t cfg; aura_config_default(&cfg);
cfg.cloud_step = cfg.cloud_arm = std::max(2, (int)std::lround(8.0 * image_curr_.cols / 1020.0));
if (aura_setup(&cfg, image_curr_.data, image_curr_.cols, image_curr_.rows) == AURA_OK) {
  aura_landmark_t lm[AURA_TOP_N_L1], seeds[100];
  unsigned n = aura_landmarks(AURA_TOP_N_L1, lm, AURA_TOP_N_L1);
  // strongest first, at least max_gap_ apart, at most 100 (the rule of goodFeaturesToTrack)
  unsigned k = aura_select_spaced(lm, n, (int)max_gap_, 100, seeds);
  for (unsigned i = 0; i < k; ++i)
    new_corners->push_back(cv::Point2f(seeds[i].x, seeds[i].y));
} else {
  // the frame does not fit the compiled capacity: use the old detector
  cv::goodFeaturesToTrack(image_curr_, *new_corners, 100, 0.01, max_gap_, cv::Mat(), 3, false, 0.04);
}
```

The core keeps its state in global variables. It is not thread-safe. Use one instance for each process, or add a mutex.

The types and functions come from `core/aura_core.h`. The author did not compile this code in Astrobee. First, use the evaluation in section 4 to prove that the change is useful.

## 6. Findings in the original `Hello_AURA.c`

A test harness confirmed these findings with your `image.bin`.

* **L0 "Top-100".** The L0 list is the first 100 landmarks of the bank in raster order. It is not the 100 strongest landmarks. The lowest score in L0 is 46. The 100th best score is 137. L0 covers only y = 104 to 296 of 1020.
* **L3 "UNION (A∪B)".** The L3 selection is equal to {entropy ≥ gate}. The final filter in `build_l3_priority_order` removes the blocks that the landmark dilation adds. The filter removes 114, 11 and 185 blocks at gate 2.5, 1.0 and 4.0. Thus the landmark dilation has no effect. The AURA README describes this filter. But the comment in `Hello_AURA.c` says that the mask "guarantees retention of physical landmarks". This is not true for landmarks in blocks below the gate.
* **Landmark bank and equal scores.** The code finds the cut-off score and then takes the first landmarks in raster order with a score equal to or above the cut-off. When more landmarks than requested exist, a stronger landmark late in the raster order can be lost. The loss is small in the tests of the author. It is 0 landmarks for 12 of 13 combinations of test frames and settings (no overflow). It is 11 of 983 stronger landmarks for the cat frame at 1280×960 with a step of 5 px. A textured synthetic frame at 1280×960 loses 3 of 1000. A synthetic frame with many equal scores and a bank of 40 loses all 8 strongest landmarks. The core option `cloud_exact_top` (node parameter `_exact_top`) prevents the loss. The default is the flight behavior.
* **Frames wider than approximately 1032 px.** The grid has a limit of 128 cells. The code calculates `grid_w` separately. This causes an index shift. At 1280×960, 340 of 1000 landmarks are wrong. The core in this package returns `AURA_ERR_TOO_LARGE` instead of a silent error. The `make` build has a capacity of 256 cells.
* **The 4-bit tangent angle.** The code uses only 12 of the 16 codes. In two quadrants, the condition that splits the octant is wrong. The sectors 4, 7, 12 and 15 do not occur. The sectors 5, 6, 13 and 14 are twice as wide. The error is up to 34° and not 11°. The core copies this behavior on purpose (equivalence with the original). Thus the angle in `~landmarks` is coarse.
* **Wire coordinates.** The coordinates have 10 bits (maximum 1023). Wider frames need a different format.
* **Savings.** The savings of "98 %" and "80 %" in the AURA README are relative to the raw frame. For the 1020×1020 asteroid frame, the sizes are: L3 (gate 2.5) = 186 960 B, JPEG q75 = 50 824 B, PNG lossless = 154 977 B. The value of AURA is in the prioritization and in the small L0 to L2 products. It is not a size smaller than JPEG.

## 7. Structure

```
core/aura_core.{c,h}      core without UART, main and fixed frame address
python/aura_py.py         ctypes wrapper and size model of the L0 to L4 wire format
python/aura_processor.py  frame -> landmarks, entropy, overlay, statistics (numpy only)
nodes/aura_node.py        rospy node
tools/eval_lk_seeding.py  evaluation of the seeds for LK
tests/                    equivalence with the original, sanitizers, spaced selection, ground truth of the tool, node with a stub
```
