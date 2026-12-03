# reBot Arm B601 — Web Picking Station User Guide
*A quick and simple guide for operators, lab technicians, and new engineers.*

---

## 1. Quick 30-Second Overview

Welcome to the **reBot Arm B601 Picking Station**!

This automated workstation uses an overhead camera and AI vision to detect Falcon centrifuge test tubes sitting in a rack and pick them up one by one using a 6-axis robotic arm with an electric parallel gripper.

```
       [ Overhead Camera ]  -->  Finds tubes in rack & numbers them (#1, #2, #3...)
              |
              v
       [ Web Dashboard ]    -->  You select which tubes to pick & click GRASP
              |
              v
       [ reBot Arm B601 ]   -->  Moves to tube, picks it up, lifts, and tilts safely!
```

---

## 2. 🚀 Quick Start: How to Pick Tubes in 3 Steps

You only need 3 simple steps to pick tubes:

### Step 1: Move Arm to Ready Position 🦾
- When you first open the webpage, the robot is enabled but **holds still for safety**.
- Click the blue **"Ready Pose"** button.
- The robotic arm will smoothly move above the rack and open its gripper, giving the camera an unobstructed view of the tubes.

### Step 2: Select Tubes to Pick 🎯
- Look at the live video stream on the left side of the screen.
- Detected tubes have bright number badges numbered strictly from **left to right** (`#1`, `#2`, `#3`...).
- Click the tube buttons (`#1`, `#2`, `#3`...) in the exact order you want the robot to grasp them:
  - *Example:* Click `#3`, then `#1`. The robot will pick tube #3 first, then tube #1.
  - Selected tubes appear in the **PICKING QUEUE** box. If you made a mistake, click `✕` on any item or click `Clear All`.

### Step 3: Click "GRASP QUEUE" ▶
- Click the big green **"GRASP QUEUE"** button.
- The camera frame freezes to lock the 3D coordinates in place.
- The robot executes the grasp automatically:
  1. Hovers 10cm directly above the tube (**Pre-grasp hover**).
  2. Descends straight onto the tube.
  3. Clamps the gripper firmly.
  4. Lifts straight up by 10cm (**Retreat Waypoint 1**).
  5. Smoothly tilts away to safe transit height (**Retreat Waypoint 2**).
  6. Returns to the Ready Pose and opens the gripper.
- Once all selected tubes are grasped, the video unfreezes back to live mode!

---

## 3. Action Buttons Cheat Sheet

All buttons are on the right side of the main **Visual Grasping** screen:

| Button | Label | What it does | When to use |
|---|---|---|---|
| - | **GRASP QUEUE** | Freezes the frame and picks queued tubes one by one. | When you are ready to pick your selected tubes. |
| - | **EMERGENCY STOP** | Immediately stops any ongoing motion, opens gripper to Ready Open Width, returns arm safely to Home, and disables motors in strict order. | Any time during execution if a problem occurs or for emergency abort. |
| - | **Ready Pose** | Moves the arm to the default overhead scanning pose. | Always click this first before picking tubes. |
| - | **Enable Robot** | Activates motor holding torque without moving. | If motors were disabled, re-enable before motion. |
| - | **Disable Robot** | Moves arm to Safe Home first, then cuts motor torque (limp mode) for safety. | When powering off or moving the arm manually by hand. |
| - | **Safe Home** | Releases the gripper and smoothly parks arm at joint zero. | When finishing work, or to safely abort motion. |
| - | **Macro Center** | Centers the camera directly above the selected tube. | To inspect a tube directly beneath the camera. |
| - | **Reset / Unfreeze** | Cancels frozen frame and restores live camera view. | If you want to cancel a grasp or clear the view. |
| - | **Resume from Pause** | Resumes motion after a programmed waypoint pause. | Only appears if an active waypoint paused the arm. |

---

## 4. Top Status Badges & Hardware LED Indicator

Look at the top header bar and the action control panel to quickly check verified system status:

- `LIVE`: Camera is actively streaming and scanning the rack.
- `FROZEN`: Frame is locked while the robot is grasping to prevent coordinate drift.
- **Hardware Feedback LED Indicator** (in header & above action buttons):
  - `● Glowing Green LED (ROBOT ENABLED)`: **Real hardware feedback confirmed!** The robot driver verified via CAN bus communication that all joint motors are energized, holding torque is active, and the arm is holding pose.
  - `● Dim Gray LED (ROBOT DISABLED)`: Motor torque is released (limp mode, safe to move the arm by hand), or the hardware is unpowered/disconnected.
  - `● Pulsing Amber LED (VERIFYING FEEDBACK)`: The "Enable Robot" command was transmitted to the arm; the system is actively waiting for motor feedback frames before turning green. If hardware does not respond, the LED will remain dim gray and an error will be logged.
- `2 WPs (0 App / 2 Ret)`: Number of active motion waypoints (0 approach, 2 retreat waypoints). Click it to jump directly to the Waypoints Editor!
- `Connected / Hardware`: Indicates whether connected to physical arm or running in simulated dry-run mode.

---

## 5. Navigation Tabs Overview

The dashboard has 6 dedicated tabs at the top:

1. **Visual Grasping**:
   - The primary workstation screen.
   - Shows the live camera feed, tube selection buttons, picking queue, action buttons, and system telemetry console.
2. **Waypoints Editor**:
   - Allows viewing and editing robot via-points before grasping (**Approach**) and after grasping (**Retreat**).
   - Any changes are **automatically saved** to `config/waypoints.yaml` on disk.
   - Supports drag-and-drop reordering, interactive waypoint value editing, and real-time validation.
3. **Teach & Record**:
   - Manual teach mode with Pinocchio gravity compensation (\(\tau_g = g(q)\)) and real-time reverse kinematics.
   - Allows an operator to guide the arm by hand and capture waypoints in Cartesian (`XYZ RPY`) or Joint Angle (`J1-J6`) formats.
4. **Camera Calibration**:
   - Direct integration of camera intrinsics solver using a 6x9 checkerboard target.
   - Real-time subpixel corner detection grid overlay, sample collector with SPACE shortcut, and one-click solver for \(K\), \(D\), and RMS reprojection error.
   - Dedicated two-step artifact persistence: save to `.npz` and hot-apply to active runtime without server restarts.
5. **Hand-Eye Calibration**:
   - Eye-in-hand extrinsics solver with two operational modes:
     - **Automated Preset Sweep (50 Poses)**: Arm automatically steps through 50 preset Cartesian poses covering pitch/roll/yaw sweeps while observing an AprilTag 36h11 target.
     - **Manual Hand-Guiding**: Uses compliant zero-torque gravity compensation so operators can guide the arm to custom viewpoints.
   - Solves transformation matrix \(T_{\text{cam}\to\text{gripper}}\) using standard algorithms (TSAI, PARK, HORAUD, ANDREFF, DANIILIDIS) with instant hot-reload into the perception pipeline.
6. **Robot & Camera Config**:
   - Configure camera focus, table height, pre-grasp clearances, **grasp Z offset/depth** (e.g. `-0.010m` to plunge deeper onto the tube body without shifting horizontal X/Y), ready pose coordinates, **gripper width parameters** (Ready Open Width `0.055m`, Fixed Close Width `0.030m`, and Close Offset Margin `0.010m`), and **Gravity Compensation tuning** (wrist payload mass, Velocity Lock mode, and per-joint `tau_scale J1–J6`).
   - Includes an instant **"Test Gripper Width Now"** tool to verify jaw motion on hardware, and live hot-reload for gravity compensation changes during Teach Mode.
   - Saves directly to `config/default.yaml` and synchronizes automatically on disk.

---

## 6. 🦾 Teach & Record: Hand-Guided Teaching & Reverse IK

In addition to typing numbers into configuration files, you can teach the robot new waypoints by physically moving the arm by hand using the **Teach & Record** tab (Tab 3).

### Side-by-Side Layout

The Teach tab is organized into two adjacent boards:

```
+--------------------------------------------------+-------------------------------------------------+
|  [ LEFT BOARD: Teach Controls & Live Telemetry ] |  [ RIGHT BOARD: Recorded Waypoints Board ]      |
|                                                  |                                                 |
|  - Start / Stop Teach Mode (Gravity Comp)        |  - Review captured poses before saving          |
|  - Slide Mode Selector (XYZ RPY vs Joint Angles) |  - [XYZ RPY] or [JOINTS] format badge           |
|  - Live Reactive Telemetry HUD                   |  - Individual [Discard] button per item         |
|  - J7 Gripper Manual Control (0 - 96 mm slider)  |  - Export to Approach / Retreat / Ready Pose    |
|  - Duration & Gripper Snapshot + [Record]        |  - [Discard All]                                |
+--------------------------------------------------+-------------------------------------------------+
```

### How Velocity Lock Works While Hand-Guiding
By default (`enabled_velocity_lock: true`), Teach Mode uses **Hysteresis Velocity Lock** so the arm feels effortless to position yet rock-solid when released:
1. **Smooth Startup (`STARTUP`)**: Over the first `0.5s`, the arm blends smoothly from holding torque into gravity compensation without dropping or jerking.
2. **Locked Hold (`LOCKED`)**: When you stop moving the arm for ~`0.25s`, the badge indicates `LOCKED`—the arm holds its exact pose firmly against small residual gravity or cable torque so you can inspect coordinates or press **Record Current Pose** hands-free.
3. **Compliant Guiding (`GUIDING`)**: Gently push the wrist/arm above the release speed threshold—the arm smoothly softens into `GUIDING` so you can glide it to the next pose, then re-locks automatically when you let go.

### Step-by-Step Teaching Walkthrough

1. **Activate Teach Mode**:
   - Click the amber **"Start Teach Mode (Gravity Compensation)"** button.
   - The robot enters calibrated MIT gravity-compensation mode using B601-DM CAD masses plus the configured wrist payload (`payload_mass_kg`).
   - The status badge turns green (`TEACH MODE ACTIVE (LOCKED)` / `GUIDING`). If you switch off Velocity Lock in Settings, it operates in pure compliant float (`FLOATING`).

2. **Choose Your Desired Recording Format**:
   - Use the **Slide Mode Selector** to toggle between:
     - **Cartesian Mode (XYZ RPY)**: Captures spatial position in meters \((X, Y, Z)\) and orientation in radians/degrees \((Roll, Pitch, Yaw)\).
     - **Joint Angles Mode (J1–J6)**: Captures 6-axis joint angles in radians/degrees \((J_1 \dots J_6)\).
   - The Live Telemetry HUD updates dynamically to display the chosen format with high contrast.

3. **Guide the Arm & Capture Waypoints**:
   - Gently move the gripper to your desired waypoint (e.g. above an offloading rack or discard bin).
   - Set the expected **Trajectory Duration** (default `2.0s`) and **Gripper State** (`Keep Current`, `Open`, or `Close`).
   - Click **"Record Current Pose"**.
   - The pose is instantly added to the **Recorded Waypoints Board** on the right side with its format badge (`[XYZ RPY]` or `[JOINTS]`).

4. **Inspect & Filter Staged Points (Keep or Discard)**:
   - Examine each recorded card on the right-side board.
   - If a pose was captured poorly or is redundant, click **"Discard"** on that specific card. Poses left on the board are kept.
   - If you want to start over, click **"Discard All"**.

5. **Export Kept Poses into the Robot Workflow**:
   - Click **"Add to Fixed Motion (Joint Angles)"** to send exact motor encoder angles directly into the **Fixed Motion** sequence (recommended for high-precision fixed tasks like 96-well plate pick & place).
   - Click **"Add to Approach Waypoints"** to insert the points before visual grasping.
   - Click **"Add to Retreat Waypoints"** to insert the points after visual grasping.
   - Click **"Set as Ready Pose"** to update the default scanning height in `config/default.yaml`.

### Tweaking Joint-Space Fixed Motion Waypoints (96-Well Plate Workflow)
Fixed Motion executes `fixed_sequence` strictly in **Joint Space (`POS_VEL`)**—bypassing runtime IK so top-down poses around `pitch ≈ 80°` replay with exact encoder repeatability:
- **Degrees & FK Preview**: Waypoint cards and the **Quick Modify** panel display `J1–J6` in **degrees** (`0.1°` increments; saved as radians in `config/waypoints.yaml`) alongside a live **FK Preview (`X, Y, Z`, Roll/Pitch/Yaw°)**. Adjust **`J6`** alone in small `0.5°` steps to square the gripper jaws with a well-plate edge.
- **Seeded Cartesian Nudge Pad**: Need to drop `2 mm` deeper or shift `1 mm` along `X/Y` without converting coordinates? Select `1 mm`, `2 mm`, or `5 mm` and click **`-Z` / `+Z` / `±X` / `±Y` / `Yaw ±1°`** inside Quick Modify. The backend computes local IK seeded strictly from the saved joint pose (blocking branch flips and table collisions) and updates `joints` in place.
- **Pre-Flight Check (`Validate Sequence (FK)`)**: Checks URDF joint limits, endpoint FK table clearance (`Z >= 0.010 m`), intermediate joint-space arc clearance across transitions, and flags near-singularity poses if Cartesian Nudge dexterity is reduced.
- **Step-by-Step Touch-Up**: Switch Execution Mode to **Step-by-Step**, click **START STEP MODE (INIT)**, and press **STEP NEXT WAYPOINT** to inspect alignment at each stop before full cycles. Once all waypoints/cycles finish, the arm automatically returns smoothly to **Safe Home**.

6. **Safe Deactivation**:
   - Click **"Stop Teach Mode & Safe Home"**.
   - The arm automatically and smoothly computes a minimum-jerk trajectory back to the zero Safe Home pose before stiffening, ensuring safe transition without sudden shifts or drops.

---

## 7. 🎯 Camera & Hand-Eye Calibration

Optical accuracy in 2D ray-plane grasping relies directly on precise camera intrinsics and eye-in-hand kinematics. The GUI provides dedicated tabs for calibrating both without needing CLI commands.

### 7.1 Camera Calibration (Intrinsics)
Located on the **Camera Calibration** tab:
1. **Target Specification**: Uses a standard 9x6 checkerboard pattern (inner corners: `rows=6`, `cols=9`, square size: `0.023m` / 23mm).
2. **Fixed Focus Invariant**: Ensure fixed focus `focus: 0` and `autofocus: false` are active. Never adjust physical lens focus after calibrating.
3. **Capture Samples**:
   - Hold the checkerboard in the camera view until the status badge turns green (`CORNERS DETECTED`).
   - Press **SPACE** or click **"Capture Sample (SPACE)"**.
   - Move and tilt the checkerboard across varied distances, angles, and edges of the frame to capture 15+ diverse samples.
4. **Solve & Review**:
   - Click **"Calculate Camera Intrinsics"**.
   - Review the solved \(3 \times 3\) Camera Matrix \(K\), focal lengths (\(f_x, f_y\)), optical centers (\(c_x, c_y\)), distortion coefficients \(D\), and the RMS reprojection error badge (target: \(< 0.5\) px).
5. **Two-Step Persistence**:
   - Click **"Save to .npz"** to write the calibration artifact to `config/calibration/webcam/`.
   - Click **"Apply to Active System"** to hot-update `config/default.yaml` and reload the active perception pipeline without server restarts.

### 7.2 Hand-Eye Calibration (Extrinsics)
Located on the **Hand-Eye Calibration** tab:
Computes the rigid spatial transformation matrix \(T_{\text{cam}\to\text{gripper}}\) linking the camera optical center to the robotic end-effector tool frame using an AprilTag 36h11 target (ID 0, 100mm side length).

The tab supports two operational collection modes:

#### Mode A: Automated Preset Sweep (50 Poses)
- Arm systematically traverses 50 preset Cartesian poses (`CALIB_POSES_XYZ`) spanning pitch, roll, and yaw sweeps.
- **Interactive Step Controller**:
  - Click **"Start Auto Sweep"** to begin motion.
  - Click **"Pause"** / **"Resume"** at any time.
  - Click **"Stop & Home"** to safely abort the sweep and return the arm home.
  - The live progress bar displays `Pose X / 50` alongside the number of stationary ArUco samples recorded.

#### Mode B: Manual Hand-Guiding (Gravity Comp)
- Uses the shared calibrated gravity compensation controller (`robot.gravity_compensation` in `config/default.yaml`):
  1. Click **"Start Gravity Compensation"** to enter smooth MIT gravity compensation.
  2. Hand-guide the gripper to diverse viewpoints over the AprilTag target—with **Velocity Lock** enabled, releasing the arm holds it steady in place (`LOCKED`) so samples aren't blurred!
  3. Press **SPACE** or click **"Capture Pose (SPACE)"** to capture synchronized pose pairs \((T_{\text{gripper}\to\text{base}}, T_{\text{marker}\to\text{cam}})\).
  4. Collect 15+ diverse orientation samples.
  5. Click **"Stop Gravity Compensation"** to smoothly safe-home the arm.

#### Solving & Hot-Applying Hand-Eye:
- Select the desired solver algorithm (default: `TSAI`; alternatives: `PARK`, `HORAUD`, `ANDREFF`, `DANIILIDIS`).
- Click **"Calculate Hand-Eye Transformation"** to solve \(T_{\text{cam}\to\text{gripper}}\).
- Review the \(4 \times 4\) SE(3) matrix, translation vector \((X, Y, Z)\), and Euler RPY angles.
- Click **"Save to .npz"** to persist to disk.
- Click **"Apply to Active System"** to update `default.yaml` and instantly hot-reload `state.T_hand_eye` in the live grasp planner.

---

## 8. Tuning Gravity Compensation (Easy Operator Guide)

The same calibrated gravity compensation settings drive **Teach & Record**, **Hand-Eye Manual Mode**, and CLI scripts (`collect_handeye_eih.py --manual`, `waypoint_teach_playback.py`). Most day-to-day adjustments can be done straight from the Web UI without editing any files.

### 8.1 Quick Tuning in the Web UI (No YAML Editing Needed)

Go to **Settings -> Robot & Camera Config** and scroll to the **GRAVITY COMPENSATION (TEACH & HAND-EYE)** card:

| Setting | What it does (in plain English) | When to adjust it |
|---|---|---|
| **Wrist Camera + Mount Payload (kg)** | Tells the gravity model how much extra weight is bolted onto the wrist (`end_link`), shown live in grams (`0.050 kg = 50 g`). | Adjust whenever you weigh or swap the camera, lens hood, or 3D-printed mount. |
| **Holding Mode (Velocity Lock)** | **Enabled (Recommended)**: Smoothly locks the arm in place (`LOCKED`) ~0.25s after you let go, and softens (`GUIDING`) as soon as you push it.<br>**Pure Compliant Float**: Keeps the arm weightless with no position hold when released. | Keep **Enabled** for normal waypoint teaching & hand-eye capture. Switch to **Pure Compliant Float** only when testing raw feedforward balance. |
| **Per-Joint Torque Scale (`tau_scale J1–J6`)** | Multiplies the calculated gravity torque for each motor (`1.00` = unscaled CAD model). Useful for compensating cable tension, mount asymmetry, or minor motor differences. | Increase slightly if a joint droops/sags; decrease slightly if a joint pushes upward on its own (especially `J4` pitch or `J2`/`J3` shoulder/elbow). |

> **Live Hot-Reload:** Clicking **Save Configuration to default.yaml** saves your values to disk **and updates the active gravity controller live** even while Teach Mode is already running—no server restart required.

### 8.2 Quick Symptom -> Fix Troubleshooting Table

| What you feel / observe | Likely cause | What to change |
|---|---|---|
| **Wrist (`J4`) slowly lifts/pitches upward by itself** | Too much lifting torque on wrist | Lower **J4 (`tau_scale`)** in small steps (e.g. `2.00` -> `1.70`) or check `payload_mass_kg`. |
| **Wrist (`J4`) sags/droops downward** | Added camera/cable weight exceeds setting | Increase **Wrist Camera + Mount Payload (kg)** (e.g. `+0.01` to `+0.03` kg) or increase **J4 `tau_scale`**. |
| **Shoulder (`J2`) or Elbow (`J3`) feels heavy or drops** | Under-compensated upper arm/forearm load | Increase **J2** / **J3** `tau_scale` by `+0.05` to `+0.10`. |
| **Arm drifts slightly right after you let go** | Velocity Lock waiting too long or hold stiffness too soft | Ensure **Holding Mode** is `Velocity Lock Enabled`, or raise `lock_kp` / `ki` or lower `lock_settle_duration_s` in `config/default.yaml`. |
| **Takes too much force to start moving from `LOCKED`** | Release speed thresholds or `lock_kp` are high | In `config/default.yaml`, lower `linear_release_thresh_mps` / `joint_release_thresh_rps` or lower `follow_kp` / `follow_kd`. |
| **Feels "bumpy" switching between `LOCKED` and `GUIDING`** | Transition blend is too fast | Increase `mode_blend_duration_s` slightly in `config/default.yaml` (e.g. `0.25`–`0.40s`). |

### 8.3 Advanced Parameters (`config/default.yaml` -> `robot.gravity_compensation`)

If you want to fine-tune responsiveness, damping, or thresholds beyond the 3 Web UI controls, edit `robot.gravity_compensation` in `config/default.yaml` (every field has inline comments):

- **Model & Payload**:
  - `dynamics_profile`: Keep `"b601_dm_cad"` (uses verified CAD link masses instead of heavy placeholder URDF wrist masses).
  - `payload_com_m`: `[x, y, z]` center of mass of the camera + bracket in the `end_link` frame (meters). Adjust if the camera sits further forward/back/up on the wrist.
  - `tau_limits_nm`: Safety torque clamps `[J1..J6]` in N*m so a joint can never exert excessive force during hand-guiding.
- **Velocity Lock Stiffness & Integral (`LOCKED` / `GUIDING` / Startup)**:
  - `lock_kp` / `lock_kd`: Spring stiffness & damping while stationary in `LOCKED` state. Higher `lock_kp` holds tighter against drift.
  - `follow_kp` / `follow_kd`: Light spring & viscous damping while pushing by hand (`GUIDING`). Lower values make the arm feel lighter and freer; higher `follow_kd` adds smooth viscous drag.
  - `ki` & `integral_limit_nm`: Anti-windup integral gain active while `LOCKED` so any tiny residual sag is gradually trimmed to zero.
  - `hold_kp` / `hold_kd`: High gains used only during `safe_home()` trajectories and initial MIT capture.
- **Switching & Safety Timing**:
  - `linear_release_thresh_mps`, `angular_release_thresh_rps`, `joint_release_thresh_rps`: How fast you have to nudge the arm to unlock from `LOCKED` -> `GUIDING`.
  - `linear_lock_thresh_mps`, `angular_lock_thresh_rps`, `joint_lock_thresh_rps`, `lock_settle_duration_s`: How slow/steady the arm must be (and for how long) before automatically locking again (`GUIDING` -> `LOCKED`).
  - `transition_duration_s` / `mode_blend_duration_s`: Smoothstep startup ramp and `LOCKED <-> GUIDING` cross-fade durations (seconds).
  - `soft_limit_margin_rad`: Distance inside the URDF joint limits (rad) where a gentle spring wall pushes back so you don't hit mechanical hard stops by hand.

---

## 9. 📊 Running Batch Reliability & Cycle-Time Benchmarks

The **Visual Grasping** tab includes a built-in **BENCHMARK RECORDER** card to collect grasp reliability and per-stage cycle-time breakdown simultaneously across custom workspace areas (e.g., `5 areas × 30 batches × 4 tubes`):

1. **Enter Custom Area ID & Arm Recording**:
   - Type any custom **Area ID** in the free-text box (e.g., `center`, `rack_left`, `angled_far`; autocomplete suggests areas already recorded in this session).
   - Set **Tubes/Batch** (default `4`) and **Target/Area** (default `30`), then click **Arm Recorder** (badge turns green `RECORDING`).
   - Physical runs persist under `data/benchmarks/<session_id>/` across server restarts; `--dry-run` tests stay isolated in `data/benchmarks/dryrun_test/`.
2. **Run a Batch Quickly**:
   - Click **Queue All (#1..N)** in **PICKING QUEUE** (adds all detected tubes left-to-right in 1 click) and press **GRASP QUEUE**.
   - Each tube logs `yolo_ms`, `rayplane_ms`, `t_approach_s`, `t_pregrasp_s`, `t_plunge_s`, `t_close_s`, `t_retreat_s`, and `t_ready_s`, stopping its cycle timer immediately after **Return to Ready Pose** (`_move_ready`). Missing YOLO detections (`detected < expected`) are auto-recorded as `MISS_DETECT`.
3. **Fix Human Errors Anytime (No Ruined CSVs)**:
   - **Per-Tube Verdict / Exclude**: Click any `#1..#4` pill in **Last Batch** to cycle verdicts (`SUCCESS` → `MISS_XY` → `SLIP_RETREAT` → `MISS_DETECT` → `EXCLUDED`).
   - **Exclude / Restore Batch**: Click **Exclude Batch** to exclude a botched batch from statistics and automatically **decrement that area's active batch counter by 1** (click **Restore Batch** to undo).
   - **Undo Last Batch**: Click **Undo Last Batch** to permanently remove the latest batch from `trials.csv` / `batches.csv` and decrement the area counter by 1.
4. **Generate Presentation Charts & Summary Tables**:
   ```bash
   python3 scripts/benchmark_report.py --session experiment_default
   ```
   Exports `benchmark_summary.md`, `benchmark_summary.json`, `success_rate_by_area.png` (95% Wilson CI), `cycle_time_breakdown.png`, and `reliability_diagnostics.png` into `data/benchmarks/<session>/report/`.

---

## 10. 🚨 Troubleshooting & Safety FAQ

### Q: Why didn't the robot move when I started the server?
**A:** This is an intentional safety feature! On startup, the system powers on holding torque so the arm does not sag, but it **never moves automatically**. You must click **"Ready Pose"** when you are ready.

### Q: How do I stop or abort motion safely if there is a problem?
**A:** Click the red **"EMERGENCY STOP"** button on the station dashboard. No matter which step or trajectory the robot is currently performing, the system executes a strict 3-step safe abort sequence in exact order:
1. **STOP**: Immediately aborts the active motion and trajectory within 50ms, clearing remaining queued targets.
2. **RETURN HOME with gripper open**: Automatically commands the gripper open to Ready Open Width (`0.055m` / `5.5cm`) so any clamped object is released, then smoothly calculates and follows a minimum-jerk trajectory back to the zero safe home pose.
3. **DISABLE**: Cuts physical motor torque (`disable_all()`) once safely at home, putting motors in limp mode and updating the hardware feedback LED to dim gray.

### Q: What if an error occurs?
**A:** An alert banner (`RUNTIME ERROR DETECTED`) will appear above the System Telemetry console. Click **"View Stack Traceback"** to see what happened, or click `EMERGENCY STOP` or `Safe Home` and then restart the operation.

### Q: Can I pick tubes in reverse or random order?
**A:** Yes! Tubes are numbered #1 to #N from left to right. You can click `#4`, then `#2`, then `#1`—the robot will execute the exact order listed in your **PICKING QUEUE**.

### Q: How do I test the GUI without moving the physical robot?
**A:** Start the server with the `--dry-run` flag:
```bash
python3 scripts/web_grasp_gui.py --dry-run --port 8000
```
This runs the full vision and queue pipeline with a simulated robot.

### Q: What happens if I close the terminal or press Ctrl+C?
**A:** When `Ctrl+C` (or SIGINT/SIGTERM) is pressed in the terminal, the shutdown handler immediately cuts motor holding torque (`disable_all()`) and disconnects the CAN bus interface so the robot is safely disabled rather than left energized and holding torque.
