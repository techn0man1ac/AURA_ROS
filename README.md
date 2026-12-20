# AURA and Astrobee: side-car package

*Written in the style of ASD-STE100 (Simplified Technical English). No STE checker was used.*

![AURA ROS Screenschot.png](https://raw.githubusercontent.com/techn0man1ac/AURA_ROS/refs/heads/main/imgs/AURA_ROS_Screenschot.png)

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

This is not a catkin package. It has no `package.xml` and no `CMakeLists.txt`. Start the node with `python3`, not with `rosrun`. You do not need to build the Astrobee workspace again.

This package does not connect AURA to the Astrobee localization. The node only reads images. It publishes its own products: overlay, landmarks and statistics. The node does not change Astrobee.

Test status:

* Done in a container without ROS and Gazebo:
  * the core tests (equivalence with the original, ASan and UBSan)
  * the frame code (landmarks, entropy, overlay, statistics)
  * the node logic (with a stub of `rospy`).
* Not done: a run in a real ROS Noetic with your simulator. Small corrections can be necessary at the first start.

## 0. Requirements

You need a PC with Ubuntu 20.04. Astrobee must be installed on the PC.

Install `gcc`, `make` and `python3-numpy`. `python3-numpy` is usually present with ROS. The evaluation tool also needs `python3-opencv`.

## 1. Build and self-test

```bash
cd aura_ros
make                  # builds build/libaura_core.so (frames up to approximately 2000 px wide)
make flight           # builds build/libaura_core_flight.so (flight capacity: 128 cells)
make test-node        # tests the node with a stub of rospy, ROS is not necessary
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
| `~stats` (String, JSON) | Frame size, times, percentage of landmarks in the top 10 % entropy blocks, bytes of L0 to L4 compared with the raw frame |
| `$HOME/aura_ros_log.csv` | The same data for each frame (parameter `_csv:=path`) |

The topics with `~` are in the node namespace. For example, `~overlay` is `/aura_node/overlay`.

Parameters: `_top_n:=100 _block:=16 _gate:=2.5 _cloud_step:=-1 _cloud_arm:=-1 _cloud_threshold:=45`.

The simulator frame has only 20×15 blocks of 16×16 px. For more blocks, use `_block:=8` (40×30 blocks). Values 16, 8 and 4 work.

The value `-1` means automatic. The node scales the step and the arm length of the lattice with the frame width. The value is 8 px for a width of 1020 px. The value is 3 px for a width of 320 px. The node calculates the overlay only when the overlay has a subscriber.

## 4. Evaluation: can AURA landmarks start the optical flow of Astrobee?

### Step 1: Export the frames

The frames must change, so move the robot. For example, run `rosrun executive teleop_tool -undock`. Then run `rosrun executive teleop_tool -move -pos "X Y Z"`. The flags come from `teleop_tool.cc`. The author did not test them in a simulator.

Then start the node with the dump parameters:

```bash
python3 nodes/aura_node.py _dump_dir:=$HOME/aura_frames _dump_max:=300
```

### Step 2: Run the tool

```bash
# synthetic test with KNOWN motion (the ground truth is available), on one of your frames
python3 tools/eval_lk_seeding.py --image ~/aura_frames/frame_000010.pgm \
    --astrobee-config ~/astrobee/astrobee/config/optical_flow.config --aura-step 3 --aura-arm 3

# frame sequence (no ground truth, only the percentage of surviving tracks)
python3 tools/eval_lk_seeding.py --seq-dir ~/aura_frames --astrobee-config ... --aura-step 3 --aura-arm 3
```

The tool copies the pipeline of `localization/lk_optical_flow/src/lk_optical_flow.cc`. It halves the image, selects Shi-Tomasi seeds, runs the LK flow forward and backward, and applies the `RefineCorners` rules. The tool changes only the seed detector.

**Warning:** The simulator frame has 320×240 pixels (160×120 after the reduction). At this size, the `on_corner` rule (60 px from the edges) removes approximately 80 % of the frame. The LK pipeline of Astrobee gives no useful result at this size. A test with a 320×240 frame shows this: Shi-Tomasi gives only approximately 8 seeds and approximately 1 accurate track for each frame. AURA gives less. The comparison is empty.

For a useful comparison, use one of these options:

* Increase the camera resolution in `description/description/urdf/sensor_nav_cam.urdf.xacro`. The render cost increases a lot.
* Use frames from the real camera (1280×960).

### Measured results

The test is synthetic. It uses frames of 1280×960 reduced to 640×480, the Astrobee parameters, 3 frames, 8 scenarios and 5 runs.

| Seed detector | Accurate tracks for each frame | Accurate seeds | Time on x86, 640×480 |
|---|---|---|---|
| Shi-Tomasi (Astrobee) | 48.4 | 68 % | 2.55 ms |
| AURA landmarks (8/8/45) | 38.1 | 79 % | 0.07 ms |
| AURA, tuned (4/4/25) | 42.5 | 71 % | not measured |
| Random points | 36.1 | not measured | not measured |

The AURA seeds are not less accurate than the Shi-Tomasi seeds. But AURA gives 12 % to 21 % fewer usable tracks for each frame. AURA is much cheaper on x86 (approximately 35 times faster).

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

The sketch uses the C core through `extern "C"`. Add `core/aura_core.c` to `add_library`. Add `core/` to `include_directories`.

```cpp
extern "C" {
#include "aura_core.h"
}
// in GetNewFeatures(), instead of goodFeaturesToTrack:
aura_config_t cfg; aura_config_default(&cfg);
cfg.cloud_step = cfg.cloud_arm = std::max(2, (int)std::lround(8.0 * image_curr_.cols / 1020.0));
if (aura_setup(&cfg, image_curr_.data, image_curr_.cols, image_curr_.rows) == AURA_OK) {
  aura_landmark_t lm[1000];
  unsigned n = aura_landmarks(1000, lm, 1000);
  // sort by score (highest first), then select up to 100 points
  // with a distance of at least max_gap_ between them
  ...
}
```

The types and functions come from `core/aura_core.h`. The author did not compile this code in Astrobee. First, use the evaluation in section 4 to prove that the change is useful.

## 6. Findings in the original `Hello_AURA.c`

A test harness confirmed these findings with your `image.bin`.

* **L0 "Top-100".** The L0 list is the first 100 landmarks of the bank in raster order. It is not the 100 strongest landmarks. The lowest score in L0 is 46. The 100th best score is 137. L0 covers only y = 104 to 296 of 1020.
* **L3 "UNION (A∪B)".** The L3 selection is equal to {entropy ≥ gate}. The final filter in `build_l3_priority_order` removes the blocks that the landmark dilation adds. The filter removes 114, 11 and 185 blocks at gate 2.5, 1.0 and 4.0. Thus the landmark dilation has no effect. The AURA README describes this filter. But the comment in `Hello_AURA.c` says that the mask "guarantees retention of physical landmarks". This is not true for landmarks in blocks below the gate.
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
tests/                    equivalence with the original, sanitizers, node with a stub
```
