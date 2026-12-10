#!/usr/bin/env python3
"""
Web-Based Graphical User Interface for reBot Arm B601 Fixed-Path Visual Grasping.

Features:
  - Live Camera Feed with Left-to-Right Tube Indexing (#1, #2, #3...)
  - Interactive Picking Queue (select tubes in any custom order)
  - Freeze-on-Grasp Execution (locks 3D poses when Grasp is clicked)
  - Strict adherence to RETREAT_WAYPOINTS (no extra open_gripper calls)
  - Web Controls replacing keyboard shortcuts (Grasp, Macro Center, Reset/Unfreeze, Resume)
  - Dedicated Configuration Tab to edit and save config/default.yaml directly from the browser

Usage:
    python scripts/web_grasp_gui.py
    python scripts/web_grasp_gui.py --dry-run
    python scripts/web_grasp_gui.py --port 8000 --dry-run
"""

from __future__ import annotations

import argparse
import atexit
import collections
import copy
import fcntl
import glob
import json
import logging
import math
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import tornado.ioloop
import tornado.web
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_STR)

from drivers.camera import make_camera
from drivers.robot import (
    GraspDriver,
    SmoothGravityCompController,
    ensure_arm_bus_lock,
    ensure_rebot_sdk_in_syspath,
    read_arm_state_cached,
    selected_arm_config,
)

ensure_rebot_sdk_in_syspath()

try:
    from reBotArm_control_py.actuator import RebotArm
    from reBotArm_control_py.controllers import RebotArmEndPose
    from reBotArm_control_py.kinematics import (
        joint_to_pose,
        load_robot_model,
        compute_fk,
        pad_q_for_model,
        get_end_effector_frame_id,
        pos_rot_to_se3,
    )
    from reBotArm_control_py.kinematics.inverse_kinematics import IKParams as _SdkIKParams, solve_ik
except ImportError:
    RebotArm = None  # type: ignore
    RebotArmEndPose = None  # type: ignore
    joint_to_pose = None  # type: ignore
    load_robot_model = None  # type: ignore
    compute_fk = None  # type: ignore
    pad_q_for_model = None  # type: ignore
    get_end_effector_frame_id = None  # type: ignore
    pos_rot_to_se3 = None  # type: ignore
    _SdkIKParams = None  # type: ignore
    solve_ik = None  # type: ignore

try:
    import pinocchio as pin
except ImportError:
    pin = None  # type: ignore

from utils.camera_utils import (
    compose_cam_to_base_transform,
    hand_eye_compensation_matrix,
    load_config,
    load_hand_eye,
)
from utils.ordinary_grasp import GraspPose, draw_grasp, estimate_grasps
from utils.transforms import (
    canonicalize_parallel_gripper_tcp_rotation,
    pose6d_to_mat4,
    rotation_matrix_to_euler_zyx,
)
from utils.yolo_utils import DetectorMemoryError, load_yolo, warmup_yolo
from utils.benchmark_utils import BenchmarkRecorder, sanitize_identifier
from calibration.hand_eye import CalibMode, HandEyeCalibrator, CalibResult
from calibration.aruco_pose import ArUcoDetector, MarkerPose

# Disable noisy tornado access logs
logging.getLogger("tornado.access").setLevel(logging.WARNING)


# ==============================================================================
# FIXED PATH & WAYPOINT CONFIGURATION (Matching scripts/fixed_path_grasp.py)
# ==============================================================================

LOCAL_READY_POSE: dict[str, float] = {
    "x": 0.3,
    "y": 0.0,
    "z": 0.3,
    "roll": 0.0,
    "pitch": 0.7,
    "yaw": 0.0,
    "duration": 3.0,
}

FIXED_GRASP_RPY: dict[str, float] = {
    "roll": 0.0,
    "pitch": 0.0,
    "yaw": 0.0,
}

GRIPPER_READY_OPEN_M: float = 0.055
GRIPPER_CLOSE_OFFSET_M: float = 0.01
GRIPPER_FIXED_CLOSE_M: Optional[float] = 0.03

APPROACH_WAYPOINTS: list[dict[str, Any]] = []

ENABLE_PREGRASP: bool = True
PREGRASP_OFFSET_BASE: dict[str, float] = {
    "dx": 0.00,
    "dy": 0.00,
    "dz": 0.10,
    "duration": 5.0,
}

GRASP_MOVE_DURATION: float = 2.0

# Exact retreat waypoints from fixed_path_grasp.py (no extra injected open_gripper calls)
RETREAT_WAYPOINTS: list[dict[str, Any]] = [
    {"dx": 0.00, "dy": 0.00, "dz": 0.10, "duration": 2.0},
    {"x": 0.35, "y": 0.30, "z": 0.18, "roll": -0.8, "pitch": 0.0, "yaw": 1.2, "duration": 3.0},
]

# Default Joint-Space Fixed Sequence Waypoints (6-DOF radians; non-vision sequential execution)
DEFAULT_FIXED_WAYPOINTS: list[dict[str, Any]] = [
    {"joints": [0.0, -0.5, -0.7, 0.2, 0.5, 0.0], "duration": 2.5, "gripper": "open", "gripper_force": None},
    {"joints": [0.0, -0.8, -0.9, 0.2, 0.7, 0.0], "duration": 2.0, "gripper": "close", "gripper_force": 1.2},
    {"joints": [0.0, -0.5, -0.7, 0.2, 0.5, 0.0], "duration": 2.0, "gripper": None, "gripper_force": None},
    {"joints": [-0.4, -0.6, -0.8, 0.1, 0.6, 0.0], "duration": 3.0, "gripper": "open", "gripper_force": None},
]

# Preset 50 Cartesian Poses for Eye-in-Hand Calibration (from scripts/collect_handeye_eih.py)
CALIB_POSES_XYZ: list[tuple[float, float, float, float, float, float]] = [
    # Center region, large pitch, yaw sweep.
    (0.28, -0.16, 0.26, -0.30, 0.80, -0.90),
    (0.28, -0.08, 0.26,  0.30, 0.80, -0.45),
    (0.28,  0.00, 0.26, -0.30, 0.80,  0.00),
    (0.28,  0.08, 0.26,  0.30, 0.80,  0.45),
    (0.28,  0.16, 0.26, -0.30, 0.80,  0.90),
    # Center region, medium pitch.
    (0.27, -0.16, 0.31,  0.30, 0.55, -0.90),
    (0.27, -0.08, 0.31, -0.30, 0.55, -0.45),
    (0.27,  0.00, 0.31,  0.30, 0.55,  0.00),
    (0.27,  0.08, 0.31, -0.30, 0.55,  0.45),
    (0.27,  0.16, 0.31,  0.30, 0.55,  0.90),
    # Center region, small pitch.
    (0.26, -0.14, 0.34, -0.40, 0.35, -0.80),
    (0.26,  0.00, 0.34,  0.40, 0.35,  0.00),
    (0.26,  0.14, 0.34, -0.40, 0.35,  0.80),
    # Forward region, yaw +/- 1 rad.
    (0.37,  0.00, 0.27,  0.00, 0.65,  0.00),
    (0.37,  0.00, 0.27,  0.00, 0.65,  1.00),
    (0.37,  0.00, 0.27,  0.00, 0.65, -1.00),
    (0.37,  0.08, 0.27,  0.50, 0.65,  0.50),
    (0.37, -0.08, 0.27, -0.50, 0.65, -0.50),
    # Lateral poses with larger x.
    (0.33,  0.18, 0.27,  0.50, 0.50,  0.55),
    (0.33, -0.18, 0.27, -0.50, 0.50, -0.55),
    # Lateral poses with larger y.
    (0.20,  0.22, 0.28,  0.60, 0.40,  0.70),
    (0.20, -0.22, 0.28, -0.60, 0.40, -0.70),
    # Diagonal forward-y poses with large roll.
    (0.24, -0.20, 0.31,  0.70, 0.45, -1.00),
    (0.24,  0.20, 0.31, -0.70, 0.45,  1.00),
    (0.25, -0.15, 0.29, -0.60, 0.62, -0.50),
    (0.25,  0.15, 0.29,  0.60, 0.62,  0.50),
    # High poses.
    (0.21, -0.09, 0.40, -0.40, 0.25, -0.60),
    (0.21,  0.00, 0.40,  0.40, 0.25,  0.00),
    (0.21,  0.09, 0.40, -0.40, 0.25,  0.60),
    (0.20, -0.09, 0.40,  0.40, 0.28, -0.60),
    (0.20,  0.09, 0.40, -0.40, 0.28,  0.60),
    # Low poses.
    (0.30, -0.10, 0.24,  0.40, 0.70, -0.70),
    (0.30,  0.00, 0.24,  0.00, 0.75,  0.00),
    (0.30,  0.10, 0.24, -0.40, 0.70,  0.70),
    # Roll extremes.
    (0.26,  0.12, 0.30,  0.80, 0.50,  0.30),
    (0.26, -0.12, 0.30, -0.80, 0.50, -0.30),
    # Large roll and yaw combinations for rotation diversity.
    (0.29, -0.10, 0.28,  0.90, 0.60, -0.40),
    (0.29,  0.10, 0.28, -0.90, 0.60,  0.40),
    (0.28, -0.18, 0.30,  0.85, 0.55, -0.80),
    (0.28,  0.18, 0.30, -0.85, 0.55,  0.80),
    # Forward reach with different roll/yaw combinations.
    (0.35, -0.12, 0.30,  0.60, 0.58, -0.70),
    (0.35,  0.12, 0.30, -0.60, 0.58,  0.70),
    (0.34, -0.06, 0.28,  0.40, 0.72,  0.80),
    (0.34,  0.06, 0.28, -0.40, 0.72, -0.80),
    # High poses with large roll.
    (0.22, -0.14, 0.38,  0.75, 0.32, -0.70),
    (0.22,  0.14, 0.38, -0.75, 0.32,  0.70),
    # Lateral poses with large pitch and opposite yaw.
    (0.31,  0.20, 0.27,  0.30, 0.68,  0.95),
    (0.31, -0.20, 0.27, -0.30, 0.68, -0.95),
    # Mid-range poses covering roll, pitch, and yaw.
    (0.30,  0.05, 0.32,  0.75, 0.42,  0.65),
    (0.30, -0.05, 0.32, -0.75, 0.42, -0.65),
]


class ExecutionAborted(Exception):
    """Raised when an ongoing motion or sequence is aborted by Emergency Stop."""
    pass


def _wait_motion(
    controller: Any,
    duration: float,
    settle_time: float = 0.4,
    abort_event: Optional[threading.Event] = None,
) -> None:
    if abort_event is not None and abort_event.is_set():
        raise ExecutionAborted("Emergency stop requested.")

    if controller is None:
        if abort_event is not None:
            if abort_event.wait(timeout=duration):
                raise ExecutionAborted("Emergency stop requested during motion.")
        else:
            time.sleep(duration)
        if settle_time > 0:
            if abort_event is not None:
                if abort_event.wait(timeout=settle_time):
                    raise ExecutionAborted("Emergency stop requested during settling.")
            else:
                time.sleep(settle_time)
        return

    thread = getattr(controller, "_send_thread", None)
    if thread is not None and thread.is_alive():
        deadline = time.monotonic() + duration + 2.0
        while thread.is_alive() and time.monotonic() < deadline:
            if abort_event is not None and abort_event.is_set():
                if hasattr(controller, "_stop_send"):
                    controller._stop_send.set()
                thread.join(timeout=0.2)
                raise ExecutionAborted("Emergency stop requested during trajectory execution.")
            thread.join(timeout=0.05)
    else:
        if abort_event is not None:
            if abort_event.wait(timeout=duration):
                raise ExecutionAborted("Emergency stop requested during motion.")
        else:
            time.sleep(duration)

    if settle_time > 0:
        if abort_event is not None:
            if abort_event.wait(timeout=settle_time):
                raise ExecutionAborted("Emergency stop requested during settling.")
        else:
            time.sleep(settle_time)


def _move_ready(
    controller: Any,
    ready_cfg: dict[str, Any],
    grasp_driver: Optional[GraspDriver] = None,
    open_at_ready: bool = True,
    dry_run: bool = False,
    ready_open_m: Optional[float] = None,
    abort_event: Optional[threading.Event] = None,
) -> None:
    if abort_event is not None and abort_event.is_set():
        raise ExecutionAborted("Emergency stop requested before ready pose motion.")
    duration = float(ready_cfg.get("duration", 3.0))
    x = float(ready_cfg.get("x", 0.35))
    y = float(ready_cfg.get("y", 0.0))
    z = float(ready_cfg.get("z", 0.28))
    roll = float(ready_cfg.get("roll", 0.0))
    pitch = float(ready_cfg.get("pitch", 0.6))
    yaw = float(ready_cfg.get("yaw", 0.0))
    if not dry_run and controller is not None:
        controller.move_to_traj(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, duration=duration)
        _wait_motion(controller, duration, abort_event=abort_event)
        if abort_event is not None and abort_event.is_set():
            raise ExecutionAborted("Emergency stop requested during ready pose motion.")
        if open_at_ready and grasp_driver is not None:
            open_width = ready_open_m if ready_open_m is not None else GRIPPER_READY_OPEN_M
            grasp_driver.open_gripper(distance_m=open_width)
    else:
        if abort_event is not None:
            if abort_event.wait(timeout=0.1):
                raise ExecutionAborted("Emergency stop requested.")
        else:
            time.sleep(0.1)


def _cam_to_base(T_hand_eye: np.ndarray, grasp_driver: GraspDriver, cfg: dict[str, Any], dry_run: bool = False) -> np.ndarray:
    if dry_run or grasp_driver is None:
        T_mock = np.eye(4, dtype=np.float64)
        T_mock[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
        T_mock[2, 3] = 0.5
        return T_mock
    return compose_cam_to_base_transform(grasp_driver.get_tcp_pose(), T_hand_eye, cfg)


def _compute_camera_centering_tcp_pose(
    obj_xy: tuple[float, float],
    table_z_m: float,
    scan_z: float,
    scan_rpy: dict[str, float],
    T_hand_eye: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[float, float, float]:
    rot = pose6d_to_mat4(0, 0, 0, scan_rpy["roll"], scan_rpy["pitch"], scan_rpy["yaw"])[:3, :3]
    T_comp = hand_eye_compensation_matrix(cfg)
    R_cam = rot @ T_hand_eye[:3, :3]
    dir_b = R_cam[:, 2]
    p_cam_rel = rot @ T_hand_eye[:3, 3] + T_comp[:3, 3]
    z_cam = scan_z + p_cam_rel[2]
    if abs(dir_b[2]) < 1e-6:
        return float(obj_xy[0]), float(obj_xy[1]), float(scan_z)
    t = (table_z_m - z_cam) / dir_b[2]
    tcp_x = obj_xy[0] - p_cam_rel[0] - t * dir_b[0]
    tcp_y = obj_xy[1] - p_cam_rel[1] - t * dir_b[1]
    return float(tcp_x), float(tcp_y), float(scan_z)


_DEFAULT_B601_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-2.80, 2.80),
    (-3.14, 0.00),
    (-3.14, 0.00),
    (-1.87, 1.57),
    (-1.57, 1.57),
    (-3.14, 3.14),
)


def _get_pin_model_and_frame(ctrl: Any = None) -> tuple[Any, Any, Optional[int]]:
    """Resolve Pinocchio model, Data, and end-effector frame ID safely."""
    model = None
    fid: Optional[int] = None
    if ctrl is not None:
        m = getattr(ctrl, "_model", None)
        if m is not None and hasattr(m, "nq") and hasattr(m, "createData"):
            model = m
            fid_raw = getattr(ctrl, "_end_frame_id", None)
            if isinstance(fid_raw, (int, np.integer)):
                fid = int(fid_raw)
    if model is None and load_robot_model is not None:
        try:
            model = load_robot_model()
        except Exception:
            model = None
    if model is None:
        return None, None, None
    data = model.createData()
    if fid is None and get_end_effector_frame_id is not None:
        try:
            fid = int(get_end_effector_frame_id(model))
        except Exception:
            fid = None
    return model, data, fid


def _get_joint_limits_6(model: Any = None) -> list[tuple[float, float]]:
    if model is not None and hasattr(model, "lowerPositionLimit") and hasattr(model, "upperPositionLimit"):
        try:
            lo = np.asarray(model.lowerPositionLimit, dtype=np.float64)
            hi = np.asarray(model.upperPositionLimit, dtype=np.float64)
            if len(lo) >= 6 and len(hi) >= 6 and np.all(np.isfinite(lo[:6])) and np.all(np.isfinite(hi[:6])):
                return [(float(lo[i]), float(hi[i])) for i in range(6)]
        except Exception:
            pass
    return list(_DEFAULT_B601_JOINT_LIMITS)


def _extract_fixed_joints(wp: Any) -> tuple[Optional[np.ndarray], Optional[str]]:
    """Validate and extract a finite 6-DOF joint vector (radians) from a Fixed Motion waypoint."""
    if not isinstance(wp, dict):
        return None, "Waypoint entry must be a mapping containing 'joints'."
    raw = wp.get("joints")
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != 6:
        return None, "Fixed Motion requires a 6-element 'joints' vector in radians (re-record in Teach Mode)."
    try:
        arr = np.asarray([float(v) for v in raw], dtype=np.float64)
    except (TypeError, ValueError):
        return None, "Waypoint 'joints' contains non-numeric values."
    if arr.shape != (6,) or not np.all(np.isfinite(arr)):
        return None, "Waypoint 'joints' contains NaN or Inf values."
    return arr, None


def _compute_joint_fk_info(q_rad: Any, ctrl: Any = None) -> dict[str, Any]:
    """Compute Forward Kinematics pose, URDF joint-limit status, and manipulability advisory for 6-DOF q."""
    q = np.asarray(q_rad, dtype=np.float64).reshape(-1)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        raise ValueError("Joint configuration must contain 6 finite floats.")

    model, data, fid = _get_pin_model_and_frame(ctrl)
    limits = _get_joint_limits_6(model)
    limit_errors: list[str] = []
    near_limit_warnings: list[str] = []
    for i in range(6):
        lo, hi = limits[i]
        if q[i] < lo - 1e-4 or q[i] > hi + 1e-4:
            limit_errors.append(f"J{i + 1}={q[i]:.3f} rad outside URDF limit [{lo:.3f}, {hi:.3f}]")
        elif q[i] < lo + 0.05 or q[i] > hi - 0.05:
            near_limit_warnings.append(f"J{i + 1} within 0.05 rad of limit")

    pos = np.array([0.35, 0.0, 0.28], dtype=np.float64)
    rpy = np.array([0.0, 0.6, 0.0], dtype=np.float64)
    sigma_min: Optional[float] = None
    near_singularity = abs(float(q[4])) < 0.05

    if model is not None and data is not None and fid is not None and pin is not None:
        q_pad = pad_q_for_model(model, q, 6) if pad_q_for_model is not None else q
        pin.forwardKinematics(model, data, q_pad)
        pin.updateFramePlacements(model, data)
        oMf = data.oMf[fid]
        pos = oMf.translation.copy()
        rpy = pin.rpy.matrixToRpy(oMf.rotation)
        try:
            pin.computeJointJacobians(model, data, q_pad)
            J = pin.getFrameJacobian(model, data, fid, pin.ReferenceFrame.LOCAL)[:, :6]
            svals = np.linalg.svd(J, compute_uv=False)
            if len(svals) > 0 and np.isfinite(svals[-1]):
                sigma_min = float(svals[-1])
                if sigma_min < 0.025:
                    near_singularity = True
        except Exception:
            pass
    elif joint_to_pose is not None:
        pos, rpy = joint_to_pose(q)

    z_val = float(pos[2])
    return {
        "cartesian": {
            "x": round(float(pos[0]), 4),
            "y": round(float(pos[1]), 4),
            "z": round(z_val, 4),
            "roll": round(float(rpy[0]), 4),
            "pitch": round(float(rpy[1]), 4),
            "yaw": round(float(rpy[2]), 4),
            "roll_deg": round(float(np.degrees(rpy[0])), 2),
            "pitch_deg": round(float(np.degrees(rpy[1])), 2),
            "yaw_deg": round(float(np.degrees(rpy[2])), 2),
        },
        "limits_ok": len(limit_errors) == 0,
        "limit_errors": limit_errors,
        "near_limit_warnings": near_limit_warnings,
        "z_safe": z_val >= 0.01,
        "sigma_min": round(sigma_min, 5) if sigma_min is not None else None,
        "near_singularity": bool(near_singularity),
    }


def _nudge_joints_seeded_ik(
    q_rad: Any,
    axis: str,
    delta: float,
    ctrl: Any = None,
) -> dict[str, Any]:
    """Apply a small Cartesian XYZ/RPY nudge via IK seeded from q_rad, rejecting branch flips & floor collisions."""
    q = np.asarray(q_rad, dtype=np.float64).reshape(-1)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        raise ValueError("Joint configuration must contain 6 finite floats.")
    axis_norm = str(axis or "").strip().lower()
    if axis_norm not in ("x", "y", "z", "roll", "pitch", "yaw"):
        raise ValueError(f"Unsupported nudge axis: {axis!r}")
    delta_f = float(delta)
    if not math.isfinite(delta_f):
        raise ValueError("Nudge delta must be finite.")
    if axis_norm in ("x", "y", "z") and abs(delta_f) > 0.05:
        raise ValueError(f"Translation nudge |{delta_f}|m exceeds 0.05m per-step safety cap.")
    if axis_norm in ("roll", "pitch", "yaw") and abs(delta_f) > 0.35:
        raise ValueError(f"Rotation nudge |{delta_f}|rad exceeds 0.35rad per-step safety cap.")

    model, data, fid = _get_pin_model_and_frame(ctrl)
    if model is None or data is None or fid is None or solve_ik is None or pin is None:
        raise RuntimeError("Pinocchio IK solver unavailable for Cartesian nudge.")

    q_pad = pad_q_for_model(model, q, 6) if pad_q_for_model is not None else q
    pin.forwardKinematics(model, data, q_pad)
    pin.updateFramePlacements(model, data)
    T_cur = data.oMf[fid]
    pos_tgt = T_cur.translation.copy()
    rot_tgt = T_cur.rotation.copy()

    if axis_norm == "x":
        pos_tgt[0] += delta_f
    elif axis_norm == "y":
        pos_tgt[1] += delta_f
    elif axis_norm == "z":
        pos_tgt[2] += delta_f
    elif axis_norm == "roll":
        rot_tgt = pin.rpy.rpyToMatrix(delta_f, 0.0, 0.0) @ rot_tgt
    elif axis_norm == "pitch":
        rot_tgt = pin.rpy.rpyToMatrix(0.0, delta_f, 0.0) @ rot_tgt
    elif axis_norm == "yaw":
        rot_tgt = pin.rpy.rpyToMatrix(0.0, 0.0, delta_f) @ rot_tgt

    if float(pos_tgt[2]) < 0.01:
        raise ValueError(f"Nudge rejected: target Z={float(pos_tgt[2]):.3f}m violates table floor (0.010m).")

    ik_params = (
        _SdkIKParams(max_iter=300, tolerance=1e-5, step_size=0.5, damping=1e-6)
        if _SdkIKParams is not None
        else None
    )
    res = solve_ik(
        model,
        data,
        fid,
        pin.SE3(rot_tgt, pos_tgt),
        q.copy(),
        ik_params,
        controlled_joints=6,
    )
    if not getattr(res, "success", False) or float(getattr(res, "error", 0.0)) > 1e-3:
        raise RuntimeError(f"Seeded IK did not converge for {axis_norm} nudge (err={getattr(res, 'error', 0.0):.2e}).")

    q_new = np.asarray(res.q[:6], dtype=np.float64)
    if not np.all(np.isfinite(q_new)):
        raise RuntimeError("IK returned non-finite joint values.")

    max_jump = float(np.max(np.abs(q_new - q)))
    if max_jump > 0.35:
        raise RuntimeError(
            f"Nudge rejected: joint jump {max_jump:.3f} rad exceeds continuity limit (prevents branch flip)."
        )

    fk_info = _compute_joint_fk_info(q_new, ctrl=ctrl)
    if not fk_info["limits_ok"]:
        raise ValueError("; ".join(fk_info["limit_errors"]))
    if not fk_info["z_safe"]:
        raise ValueError(f"Nudge rejected: FK Z={fk_info['cartesian']['z']:.3f}m below table limit (0.010m).")

    return {
        "joints": [round(float(v), 5) for v in q_new],
        "joints_deg": [round(float(np.degrees(v)), 2) for v in q_new],
        "fk": fk_info,
    }


def _normalize_waypoint_motion_mode(raw: Any) -> str:
    """Return canonical motion mode ('joint' or 'cartesian')."""
    return "cartesian" if str(raw or "").strip().lower() == "cartesian" else "joint"


def _generate_cartesian_place_sequence(
    q_place_rad: Any,
    lift_z_m: float = 0.025,
    pre_duration_s: float = 2.0,
    insert_duration_s: float = 3.0,
    retract_duration_s: float = 1.5,
    settle_s: float = 0.4,
    gripper_open_m: Optional[float] = 0.072,
    ctrl: Any = None,
) -> dict[str, Any]:
    """Build [Pre-Place (+Z), Cartesian -Z Insert, Cartesian +Z Retract] around a taught seated Place pose."""
    q_place = np.asarray(q_place_rad, dtype=np.float64).reshape(-1)
    if q_place.shape != (6,) or not np.all(np.isfinite(q_place)):
        raise ValueError("Place joint configuration must contain 6 finite floats.")

    fk_place = _compute_joint_fk_info(q_place, ctrl=ctrl)
    if not fk_place["limits_ok"]:
        raise ValueError("; ".join(fk_place["limit_errors"]))
    if not fk_place["z_safe"]:
        raise ValueError(f"Place pose FK Z={fk_place['cartesian']['z']:.3f}m is below table limit (0.010m).")

    dz_total = _clamp_finite_float(lift_z_m, 0.025, 0.005, 0.12, 4)
    t_pre = _clamp_finite_float(pre_duration_s, 2.0, 0.2, 20.0, 2)
    t_ins = _clamp_finite_float(insert_duration_s, 3.0, 0.2, 20.0, 2)
    t_ret = _clamp_finite_float(retract_duration_s, 1.5, 0.2, 20.0, 2)
    t_settle = _clamp_finite_float(settle_s, 0.4, 0.0, 5.0, 2)
    open_m = _sanitize_gripper_open_m(gripper_open_m, "open")
    if open_m is None:
        open_m = 0.072

    # Solve hover pose above Place via seeded +Z IK steps (<=0.04m per call to stay branch-safe)
    q_hover = q_place.copy()
    rem = dz_total
    while rem > 1e-6:
        step = min(0.04, rem)
        nudged = _nudge_joints_seeded_ik(q_hover, "z", step, ctrl=ctrl)
        q_hover = np.asarray(nudged["joints"], dtype=np.float64)
        rem -= step

    q_place_list = [round(float(v), 5) for v in q_place]
    q_hover_list = [round(float(v), 5) for v in q_hover]
    waypoints = [
        {
            "joints": q_hover_list,
            "duration": t_pre,
            "motion_mode": "joint",
            "settle_s": t_settle,
            "gripper": None,
            "gripper_force": None,
            "gripper_open_m": None,
        },
        {
            "joints": q_place_list,
            "duration": t_ins,
            "motion_mode": "cartesian",
            "settle_s": t_settle,
            "gripper": "open",
            "gripper_force": None,
            "gripper_open_m": open_m,
        },
        {
            "joints": q_hover_list,
            "duration": t_ret,
            "motion_mode": "cartesian",
            "settle_s": 0.0,
            "gripper": None,
            "gripper_force": None,
            "gripper_open_m": None,
        },
    ]
    return {
        "waypoints": waypoints,
        "fk_list": _compute_fixed_sequence_fk_list(waypoints, ctrl=ctrl),
    }


def _pose_to_seeded_joints(
    wp: dict[str, Any],
    q_seed: Optional[np.ndarray] = None,
    ctrl: Any = None,
) -> list[float]:
    """Convert a Cartesian (or joints) waypoint into a validated 6-DOF joint list via seeded IK."""
    q_existing, err = _extract_fixed_joints(wp)
    if q_existing is not None:
        return [round(float(v), 5) for v in q_existing]

    model, data, fid = _get_pin_model_and_frame(ctrl)
    if model is None or data is None or fid is None or solve_ik is None or pos_rot_to_se3 is None:
        raise RuntimeError("Pinocchio IK solver unavailable to convert Cartesian pose to joints.")

    if "x" in wp or "y" in wp or "z" in wp:
        x = float(wp.get("x", 0.35))
        y = float(wp.get("y", 0.0))
        z = float(wp.get("z", 0.28))
    else:
        x = 0.35 + float(wp.get("dx", 0.0))
        y = 0.0 + float(wp.get("dy", 0.0))
        z = 0.14 + float(wp.get("dz", 0.0))

    roll = float(wp.get("roll", 0.0))
    pitch = float(wp.get("pitch", 0.70))
    yaw = float(wp.get("yaw", 0.0))

    seed = (
        np.asarray(q_seed, dtype=np.float64)[:6]
        if q_seed is not None and len(q_seed) >= 6
        else np.array([0.0, -0.6, -0.9, 0.3, 0.6, 0.0], dtype=np.float64)
    )
    T_tgt = pos_rot_to_se3(np.array([x, y, z], dtype=np.float64), roll=roll, pitch=pitch, yaw=yaw)
    ik_params = (
        _SdkIKParams(max_iter=300, tolerance=1e-4, step_size=0.5, damping=1e-6)
        if _SdkIKParams is not None
        else None
    )
    res = solve_ik(model, data, fid, T_tgt, seed, ik_params, controlled_joints=6)
    if not getattr(res, "success", False):
        raise RuntimeError(f"Pose ({x:.3f}, {y:.3f}, {z:.3f}) is unreachable by IK (err={getattr(res, 'error', 0.0):.2e}).")
    return [round(float(v), 5) for v in res.q[:6]]


def _clamp_finite_float(
    val: Any,
    default: float,
    lo: float,
    hi: float,
    decimals: int = 4,
) -> float:
    """Return rounded finite float clamped to [lo, hi], falling back to default on invalid inputs."""
    if val is not None and str(val).strip() != "":
        try:
            f = float(val)
            if math.isfinite(f):
                return round(float(np.clip(f, lo, hi)), decimals)
        except (TypeError, ValueError):
            pass
    return round(float(np.clip(float(default), lo, hi)), decimals)


def _default_lid_overrides() -> dict[str, Optional[float]]:
    """Default optional Lid pick overrides (None inherits primary Dish settings)."""
    return {
        "dx_pre_m": None,
        "dy_m": None,
        "slide_x_m": None,
        "lift_z_m": None,
        "open_m": None,
        "close_force_nm": None,
    }


def _resolve_rack_stage_params(rack_cfg: dict[str, Any], stage_kind: str = "dish") -> dict[str, float]:
    """Return effective offsets, lift, and gripper params for 'dish' or 'lid' picking."""
    off = rack_cfg.get("offsets", {}) or {}
    grp = rack_cfg.get("gripper", {}) or {}
    resolved = {
        "dx_pre_m": float(off.get("dx_pre_m", -0.080)),
        "dy_m": float(off.get("dy_m", 0.0)),
        "slide_x_m": float(off.get("slide_x_m", 0.080)),
        "lift_z_m": max(0.0, float(off.get("lift_z_m", 0.005))),
        "open_m": float(grp.get("open_m", 0.080)),
        "close_force_nm": float(grp.get("close_force_nm", 0.40)),
    }
    if stage_kind == "lid":
        ov = rack_cfg.get("lid_overrides") or {}
        if isinstance(ov, dict):
            for k in resolved:
                if ov.get(k) is not None:
                    resolved[k] = float(ov[k])
            resolved["lift_z_m"] = max(0.0, resolved["lift_z_m"])
    return resolved


def _build_rack_stage_sequence(
    selected_floors: list[dict[str, Any]],
    two_stage: bool,
    sequence_order: str = "per_floor",
) -> list[tuple[dict[str, Any], str]]:
    """Build ordered (floor_entry, stage_kind) sequence for single or two-stage execution."""
    if not two_stage:
        return [(fl, "dish") for fl in selected_floors]
    if str(sequence_order or "per_floor").strip().lower() == "lids_first":
        lids = [(fl, "lid") for fl in selected_floors if fl.get("lid_enabled", True)]
        dishes = [(fl, "dish") for fl in selected_floors]
        return lids + dishes
    stages: list[tuple[dict[str, Any], str]] = []
    for fl in selected_floors:
        if fl.get("lid_enabled", True):
            stages.append((fl, "lid"))
        stages.append((fl, "dish"))
    return stages


def _default_rack_picking_config(
    cfg: Optional[dict[str, Any]] = None,
    default_marker_id: int = 0,
) -> dict[str, Any]:
    """Return default persistent configuration for AprilTag Rack Picking (Option B)."""
    ready_cfg = ((cfg or {}).get("robot") or {}).get("ready_pose") or LOCAL_READY_POSE
    return {
        "two_stage_mode": False,
        "sequence_order": "per_floor",
        "lid_overrides": _default_lid_overrides(),
        "marker": {
            "dict_id": 20,      # cv2.aruco.DICT_APRILTAG_36h11
            "marker_id": int(default_marker_id),
            "size_m": 0.020,    # 20 mm
            "avg_frames": 8,
        },
        "scan_ready_pose": {
            "x": _clamp_finite_float(ready_cfg.get("x"), 0.25, -0.8, 0.8, 4),
            "y": _clamp_finite_float(ready_cfg.get("y"), 0.0, -0.8, 0.8, 4),
            "z": _clamp_finite_float(ready_cfg.get("z"), 0.33, 0.02, 0.8, 4),
            "roll": _clamp_finite_float(ready_cfg.get("roll"), 0.0, -3.1416, 3.1416, 4),
            "pitch": _clamp_finite_float(ready_cfg.get("pitch"), 0.7, -3.1416, 3.1416, 4),
            "yaw": _clamp_finite_float(ready_cfg.get("yaw"), 0.0, -3.1416, 3.1416, 4),
            "duration": _clamp_finite_float(ready_cfg.get("duration"), 3.0, 0.2, 20.0, 2),
        },
        "approach_rpy": {
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "offsets": {
            "dx_pre_m": -0.080,
            "dy_m": 0.000,
            "slide_x_m": 0.080,
            "lift_z_m": 0.005,
        },
        "gripper": {
            "open_m": 0.080,
            "close_force_nm": 0.40,
        },
        "durations": {
            "move_to_pregrasp_s": 2.5,
            "slide_in_s": 1.8,
            "lift_z_s": 0.8,
            "slide_out_s": 1.8,
        },
        "seed_joints": [0.8482, -1.2741, -0.4555, -0.8186, 0.8482, 0.0],
        "floors": [
            {"name": "Floor 1", "dz_m": -0.040, "enabled": True},
            {"name": "Floor 2", "dz_m": -0.070, "enabled": True},
            {"name": "Floor 3", "dz_m": -0.100, "enabled": True},
            {"name": "Floor 4", "dz_m": -0.130, "enabled": True},
        ],
        "lid_post_retreat_waypoints": [],
        "post_retreat_waypoints": [],
    }


def _sanitize_rack_picking_config(
    raw: Any,
    cfg: Optional[dict[str, Any]] = None,
    default_marker_id: int = 0,
) -> dict[str, Any]:
    """Validate and normalize rack/well-plate picking config fields safely without mutating caller data."""
    base = _default_rack_picking_config(cfg, default_marker_id=default_marker_id)
    if not isinstance(raw, dict):
        return base

    two_stage_mode = bool(raw.get("two_stage_mode", False))
    seq_raw = str(raw.get("sequence_order", "per_floor") or "per_floor").strip().lower()
    base["two_stage_mode"] = two_stage_mode
    base["sequence_order"] = "lids_first" if seq_raw == "lids_first" else "per_floor"

    ov_raw = raw.get("lid_overrides") if isinstance(raw.get("lid_overrides"), dict) else {}
    ov_bounds = {
        "dx_pre_m": (-0.5, 0.5, 4),
        "dy_m": (-0.5, 0.5, 4),
        "slide_x_m": (-0.25, 0.25, 4),
        "lift_z_m": (0.0, 0.080, 4),
        "open_m": (0.0, 0.096, 4),
        "close_force_nm": (0.05, 2.0, 2),
    }
    lid_ov = _default_lid_overrides()
    for k, (lo, hi, dec) in ov_bounds.items():
        val = ov_raw.get(k)
        if val is not None and str(val).strip() != "":
            lid_ov[k] = _clamp_finite_float(val, 0.0, lo, hi, dec)
    base["lid_overrides"] = lid_ov

    m_raw = raw.get("marker") if isinstance(raw.get("marker"), dict) else {}
    try:
        dict_id = int(m_raw.get("dict_id", base["marker"]["dict_id"]))
    except (TypeError, ValueError):
        dict_id = base["marker"]["dict_id"]
    try:
        marker_id = max(0, int(m_raw.get("marker_id", base["marker"]["marker_id"])))
    except (TypeError, ValueError):
        marker_id = base["marker"]["marker_id"]
    try:
        avg_frames = int(np.clip(int(m_raw.get("avg_frames", base["marker"]["avg_frames"])), 1, 30))
    except (TypeError, ValueError):
        avg_frames = base["marker"]["avg_frames"]
    base["marker"] = {
        "dict_id": dict_id,
        "marker_id": marker_id,
        "size_m": _clamp_finite_float(m_raw.get("size_m"), base["marker"]["size_m"], 0.005, 0.30, 4),
        "avg_frames": avg_frames,
    }

    sr_raw = raw.get("scan_ready_pose") if isinstance(raw.get("scan_ready_pose"), dict) else {}
    sr_def = base["scan_ready_pose"]
    base["scan_ready_pose"] = {
        "x": _clamp_finite_float(sr_raw.get("x"), sr_def["x"], -0.8, 0.8, 4),
        "y": _clamp_finite_float(sr_raw.get("y"), sr_def["y"], -0.8, 0.8, 4),
        "z": _clamp_finite_float(sr_raw.get("z"), sr_def["z"], 0.02, 0.8, 4),
        "roll": _clamp_finite_float(sr_raw.get("roll"), sr_def["roll"], -3.1416, 3.1416, 4),
        "pitch": _clamp_finite_float(sr_raw.get("pitch"), sr_def["pitch"], -3.1416, 3.1416, 4),
        "yaw": _clamp_finite_float(sr_raw.get("yaw"), sr_def["yaw"], -3.1416, 3.1416, 4),
        "duration": _clamp_finite_float(sr_raw.get("duration"), sr_def["duration"], 0.2, 20.0, 2),
    }

    rpy_raw = raw.get("approach_rpy") if isinstance(raw.get("approach_rpy"), dict) else {}
    rpy_def = base["approach_rpy"]
    base["approach_rpy"] = {
        "roll": _clamp_finite_float(rpy_raw.get("roll"), rpy_def["roll"], -3.1416, 3.1416, 4),
        "pitch": _clamp_finite_float(rpy_raw.get("pitch"), rpy_def["pitch"], -3.1416, 3.1416, 4),
        "yaw": _clamp_finite_float(rpy_raw.get("yaw"), rpy_def["yaw"], -3.1416, 3.1416, 4),
    }

    off_raw = raw.get("offsets") if isinstance(raw.get("offsets"), dict) else {}
    off_def = base["offsets"]
    base["offsets"] = {
        "dx_pre_m": _clamp_finite_float(off_raw.get("dx_pre_m"), off_def["dx_pre_m"], -0.5, 0.5, 4),
        "dy_m": _clamp_finite_float(off_raw.get("dy_m"), off_def["dy_m"], -0.5, 0.5, 4),
        "slide_x_m": _clamp_finite_float(off_raw.get("slide_x_m"), off_def["slide_x_m"], -0.25, 0.25, 4),
        "lift_z_m": _clamp_finite_float(off_raw.get("lift_z_m"), off_def["lift_z_m"], 0.0, 0.080, 4),
    }

    grp_raw = raw.get("gripper") if isinstance(raw.get("gripper"), dict) else {}
    grp_def = base["gripper"]
    base["gripper"] = {
        "open_m": _clamp_finite_float(grp_raw.get("open_m"), grp_def["open_m"], 0.0, 0.096, 4),
        "close_force_nm": _clamp_finite_float(grp_raw.get("close_force_nm"), grp_def["close_force_nm"], 0.05, 2.0, 2),
    }

    dur_raw = raw.get("durations") if isinstance(raw.get("durations"), dict) else {}
    dur_def = base["durations"]
    base["durations"] = {
        "move_to_pregrasp_s": _clamp_finite_float(dur_raw.get("move_to_pregrasp_s"), dur_def["move_to_pregrasp_s"], 0.2, 20.0, 2),
        "slide_in_s": _clamp_finite_float(dur_raw.get("slide_in_s"), dur_def["slide_in_s"], 0.2, 20.0, 2),
        "lift_z_s": _clamp_finite_float(dur_raw.get("lift_z_s"), dur_def["lift_z_s"], 0.2, 30.0, 2),
        "slide_out_s": _clamp_finite_float(dur_raw.get("slide_out_s"), dur_def["slide_out_s"], 0.2, 20.0, 2),
    }

    sj_raw = raw.get("seed_joints")
    if isinstance(sj_raw, (list, tuple)) and len(sj_raw) == 6:
        try:
            vals = [round(float(v), 5) for v in sj_raw]
            if all(math.isfinite(v) for v in vals):
                base["seed_joints"] = vals
        except (TypeError, ValueError):
            pass

    if "floors" in raw and isinstance(raw["floors"], list):
        cleaned_floors: list[dict[str, Any]] = []
        for idx, fl in enumerate(raw["floors"]):
            if not isinstance(fl, dict):
                continue
            name = str(fl.get("name") or f"Floor {idx + 1}").strip()[:40] or f"Floor {idx + 1}"
            dz_m = _clamp_finite_float(fl.get("dz_m"), -0.04 - 0.03 * idx, -0.60, 0.40, 4)
            fl_entry: dict[str, Any] = {
                "name": name,
                "dz_m": dz_m,
                "enabled": bool(fl.get("enabled", True)),
            }
            if two_stage_mode or ("lid_dz_m" in fl) or ("lid_enabled" in fl):
                raw_lid_dz = fl.get("lid_dz_m")
                if raw_lid_dz is None or str(raw_lid_dz).strip() == "":
                    raw_lid_dz = dz_m + 0.002
                fl_entry["lid_dz_m"] = _clamp_finite_float(raw_lid_dz, dz_m + 0.002, -0.60, 0.40, 4)
                fl_entry["lid_enabled"] = bool(fl.get("lid_enabled", True))
            cleaned_floors.append(fl_entry)
        base["floors"] = cleaned_floors

    if "lid_post_retreat_waypoints" in raw and isinstance(raw["lid_post_retreat_waypoints"], list):
        base["lid_post_retreat_waypoints"] = _sanitize_fixed_sequence_items(raw["lid_post_retreat_waypoints"])

    if "post_retreat_waypoints" in raw and isinstance(raw["post_retreat_waypoints"], list):
        base["post_retreat_waypoints"] = _sanitize_fixed_sequence_items(raw["post_retreat_waypoints"])

    return base


def _default_falcon_drop_rack() -> dict[str, Any]:
    """Default disabled fixed-rack Falcon Drop Slots configuration."""
    return {
        "enabled": False,
        "hover_dz_m": 0.06,
        "slots": [],
    }


def _wrap_angle_pi(angle_rad: float) -> float:
    """Wrap angle cleanly to [-pi, pi]."""
    return float((float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi)


def _sanitize_drop_slot(raw: Any, index: int = 0) -> dict[str, Any]:
    """Validate and normalize one Falcon Drop Rack hole pose & settings."""
    src = raw if isinstance(raw, dict) else {}
    name_raw = str(src.get("name") or f"Slot {index + 1}").strip()
    slot: dict[str, Any] = {
        "name": name_raw[:32] or f"Slot {index + 1}",
        "x": _clamp_finite_float(src.get("x"), 0.35, -0.80, 0.80, 4),
        "y": _clamp_finite_float(src.get("y"), 0.25, -0.80, 0.80, 4),
        "z": _clamp_finite_float(src.get("z"), 0.22, 0.010, 0.70, 4),
        "roll": _clamp_finite_float(src.get("roll"), 0.0, -3.1416, 3.1416, 4),
        "pitch": _clamp_finite_float(src.get("pitch"), 0.0, -3.1416, 3.1416, 4),
        "yaw": _clamp_finite_float(src.get("yaw"), 0.0, -3.1416, 3.1416, 4),
        "duration": _clamp_finite_float(src.get("duration"), 2.0, 0.2, 20.0, 2),
        "descend_duration": _clamp_finite_float(src.get("descend_duration"), 1.5, 0.2, 20.0, 2),
        "open_mm": int(round(_clamp_finite_float(src.get("open_mm"), 55, 0, 96, 0))),
        "enabled": bool(src.get("enabled", True)),
        "occupied": bool(src.get("occupied", False)),
    }
    for jkey in ("joints_drop", "joints_pre"):
        jraw = src.get(jkey)
        if isinstance(jraw, (list, tuple)) and len(jraw) == 6:
            try:
                vals = [round(float(v), 5) for v in jraw]
                if all(math.isfinite(v) for v in vals):
                    slot[jkey] = vals
            except Exception:
                pass
    return slot


def _sanitize_falcon_drop_rack(raw: Any) -> dict[str, Any]:
    """Sanitize complete falcon_drop_rack configuration block."""
    src = raw if isinstance(raw, dict) else {}
    slots_raw = src.get("slots") if isinstance(src.get("slots"), list) else []
    return {
        "enabled": bool(src.get("enabled", False)),
        "hover_dz_m": _clamp_finite_float(src.get("hover_dz_m"), 0.06, 0.0, 0.20, 4),
        "slots": [_sanitize_drop_slot(item, i) for i, item in enumerate(slots_raw)],
    }


def _next_available_drop_slot(falcon_cfg: Any) -> Optional[tuple[int, dict[str, Any]]]:
    """Return (0-based index, slot dict) of the first enabled unoccupied drop slot, or None."""
    if not isinstance(falcon_cfg, dict):
        return None
    for idx, sl in enumerate(falcon_cfg.get("slots") or []):
        if isinstance(sl, dict) and bool(sl.get("enabled", True)) and not bool(sl.get("occupied", False)):
            return idx, sl
    return None


def _drop_rack_summary(falcon_cfg: Any) -> dict[str, Any]:
    """Compact status summary for the Visual Grasping pill and Waypoints Editor header."""
    cfg = falcon_cfg if isinstance(falcon_cfg, dict) else _default_falcon_drop_rack()
    slots = cfg.get("slots") or []
    enabled_slots = [sl for sl in slots if isinstance(sl, dict) and bool(sl.get("enabled", True))]
    empty_slots = [sl for sl in enabled_slots if not bool(sl.get("occupied", False))]
    nxt = _next_available_drop_slot(cfg)
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "hover_dz_m": float(cfg.get("hover_dz_m", 0.06)),
        "total_count": len(slots),
        "enabled_count": len(enabled_slots),
        "empty_count": len(empty_slots),
        "next_slot_index": (nxt[0] + 1) if nxt is not None else None,
        "next_slot_name": nxt[1].get("name") if nxt is not None else None,
    }


def _resolve_drop_slot_ik(
    slot: dict[str, Any],
    hover_dz_m: float,
    q_seed: Optional[Any] = None,
    ctrl: Any = None,
) -> tuple[list[float], list[float]]:
    """Solve & safety-check seeded Pinocchio IK for Drop and Pre-Drop (+hover_dz_m) poses."""
    pose_only = {
        "x": float(slot["x"]),
        "y": float(slot["y"]),
        "z": float(slot["z"]),
        "roll": float(slot.get("roll", 0.0)),
        "pitch": float(slot.get("pitch", 0.0)),
        "yaw": float(slot.get("yaw", 0.0)),
    }
    if pose_only["z"] < 0.010:
        raise ValueError(f"Drop slot Z={pose_only['z']:.3f}m violates table floor limit (0.010m).")

    seed_arr: Optional[np.ndarray] = None
    for cand in (q_seed, slot.get("joints_drop")):
        if isinstance(cand, (list, tuple, np.ndarray)) and len(cand) >= 6:
            arr = np.asarray(cand[:6], dtype=np.float64)
            if np.all(np.isfinite(arr)):
                seed_arr = arr
                break

    q_drop_list = _pose_to_seeded_joints(pose_only, q_seed=seed_arr, ctrl=ctrl)
    q_drop = np.asarray(q_drop_list, dtype=np.float64)
    fk_drop = _compute_joint_fk_info(q_drop, ctrl=ctrl)
    if not fk_drop["limits_ok"]:
        raise ValueError("Drop pose: " + "; ".join(fk_drop["limit_errors"]))
    if not fk_drop["z_safe"]:
        raise ValueError(f"Drop pose Z={fk_drop['cartesian']['z']:.3f}m below table limit (0.010m).")

    dz = _clamp_finite_float(hover_dz_m, 0.06, 0.0, 0.20, 4)
    if dz <= 1e-6:
        return q_drop_list, list(q_drop_list)

    q_hover = q_drop.copy()
    rem = dz
    while rem > 1e-6:
        step = min(0.04, rem)
        nudged = _nudge_joints_seeded_ik(q_hover, "z", step, ctrl=ctrl)
        q_hover = np.asarray(nudged["joints"], dtype=np.float64)
        rem -= step
    return q_drop_list, [round(float(v), 5) for v in q_hover]


def _nudge_drop_slot_pose(
    slot: dict[str, Any],
    axis: str,
    delta: float,
    hover_dz_m: float,
    ctrl: Any = None,
) -> dict[str, Any]:
    """Apply an incremental XYZ (m) or RPY (rad) nudge to a Drop Slot and verify Drop+PreDrop IK."""
    axis_norm = str(axis or "").strip().lower()
    if axis_norm not in ("x", "y", "z", "roll", "pitch", "yaw"):
        raise ValueError(f"Unsupported drop slot nudge axis: {axis!r}")
    delta_f = float(delta)
    if not math.isfinite(delta_f):
        raise ValueError("Nudge delta must be finite.")
    if axis_norm in ("x", "y", "z") and abs(delta_f) > 0.05:
        raise ValueError(f"Translation nudge |{delta_f}|m exceeds 0.05m per-step cap.")
    if axis_norm in ("roll", "pitch", "yaw") and abs(delta_f) > 0.35:
        raise ValueError(f"Rotation nudge |{delta_f}|rad exceeds 0.35rad per-step cap.")

    cand = copy.deepcopy(slot)
    if axis_norm in ("x", "y", "z"):
        cand[axis_norm] = round(float(cand.get(axis_norm, 0.0)) + delta_f, 4)
    else:
        cand[axis_norm] = round(_wrap_angle_pi(float(cand.get(axis_norm, 0.0)) + delta_f), 4)

    q_drop, q_pre = _resolve_drop_slot_ik(cand, hover_dz_m, q_seed=cand.get("joints_drop"), ctrl=ctrl)
    cand["joints_drop"] = q_drop
    cand["joints_pre"] = q_pre
    return _sanitize_drop_slot(cand)


def _normalize_rack_profile(profile: Any = "rack") -> str:
    """Normalize station profile identifier ('rack' or 'well_plate')."""
    p = str(profile or "rack").strip().lower()
    if p in ("well_plate", "well-plate", "well_plate_picking", "well-plate-picking", "wellplate"):
        return "well_plate"
    return "rack"


def _rack_profile_meta(profile: Any = "rack") -> dict[str, Any]:
    """Return isolated attribute/API/log metadata for 'rack' vs 'well_plate' picking tabs."""
    norm = _normalize_rack_profile(profile)
    if norm == "well_plate":
        return {
            "profile": "well_plate",
            "cfg_attr": "well_plate_picking",
            "detected_attr": "well_plate_marker_detected",
            "pose_attr": "well_plate_marker_pose_base",
            "xyz_attr": "well_plate_marker_xyz",
            "floors_attr": "well_plate_computed_floors",
            "yaml_key": "well_plate_picking",
            "default_marker_id": 2,
            "log_tag": "[WELL PLATE]",
            "status_prefix": "Well Plate",
            "error_source": "WellPlatePicking",
            "detector_attr": "_well_plate_aruco_detector",
            "detector_key_attr": "_well_plate_aruco_key",
        }
    return {
        "profile": "rack",
        "cfg_attr": "rack_picking",
        "detected_attr": "rack_marker_detected",
        "pose_attr": "rack_marker_pose_base",
        "xyz_attr": "rack_marker_xyz",
        "floors_attr": "rack_computed_floors",
        "yaml_key": "rack_picking",
        "default_marker_id": 0,
        "log_tag": "[RACK PICK]",
        "status_prefix": "Rack Pick",
        "error_source": "RackPicking",
        "detector_attr": "_rack_aruco_detector",
        "detector_key_attr": "_rack_aruco_key",
    }


def _compute_rack_floor_plan(
    marker_xyz: Any,
    rack_cfg: dict[str, Any],
    ctrl: Any = None,
    floor_indices: Optional[list[int]] = None,
) -> dict[str, Any]:
    """Compute Option B Pregrasp/Grasp(+X)/Lift(+Z)/Retreat(-X) poses and chained Seeded IK validation per floor."""
    if not isinstance(marker_xyz, (list, tuple, np.ndarray)) or len(marker_xyz) != 3:
        raise ValueError("Valid 3D AprilTag position [x, y, z] is required.")
    xm, ym, zm = [float(v) for v in marker_xyz]
    if not all(math.isfinite(v) for v in (xm, ym, zm)):
        raise ValueError("AprilTag position must contain finite floats.")

    two_stage = bool(rack_cfg.get("two_stage_mode", False))
    dish_params = _resolve_rack_stage_params(rack_cfg, "dish")
    lift_z = dish_params["lift_z_m"]

    rpy = rack_cfg.get("approach_rpy", {})
    r_app = round(float(rpy.get("roll", 0.0)), 4)
    p_app = round(float(rpy.get("pitch", 0.0)), 4)
    yaw_app = round(float(rpy.get("yaw", 0.0)), 4)

    floors = rack_cfg.get("floors", [])
    seed_raw = rack_cfg.get("seed_joints", [0.8482, -1.2741, -0.4555, -0.8186, 0.8482, 0.0])
    chain_seed = np.asarray(seed_raw, dtype=np.float64).reshape(-1)[:6]
    prev_q_pre: Optional[np.ndarray] = None

    explicit_set = set(int(i) for i in floor_indices) if floor_indices is not None else None
    results: list[dict[str, Any]] = []
    all_selected_valid = True
    selected_count = 0

    def _solve_step_ik(step_label: str, pose: dict[str, float], q_ref: np.ndarray) -> np.ndarray:
        q_step = np.asarray(_pose_to_seeded_joints(pose, q_seed=q_ref, ctrl=ctrl), dtype=np.float64)
        fk_step = _compute_joint_fk_info(q_step, ctrl=ctrl)
        if not fk_step["limits_ok"]:
            raise ValueError(f"{step_label}: " + "; ".join(fk_step["limit_errors"]))
        if not fk_step["z_safe"]:
            raise ValueError(f"{step_label} FK Z={fk_step['cartesian']['z']:.3f}m below table limit (0.010m).")
        step_jump = float(np.max(np.abs(q_step - q_ref)))
        if step_jump > 0.8:
            raise ValueError(f"{step_label} jump {step_jump:.2f} rad exceeds branch-continuity limit.")
        return q_step

    def _compute_stage_pick_plan(dz_val: float, stage_params: dict[str, float], ref_seed: np.ndarray, check_chain_prev: Optional[np.ndarray]) -> dict[str, Any]:
        x_pre = round(xm + stage_params["dx_pre_m"], 4)
        y_pre = round(ym + stage_params["dy_m"], 4)
        z_k = round(zm + dz_val, 4)
        s_lift_z = stage_params["lift_z_m"]
        z_lift = round(z_k + s_lift_z, 4)
        x_grasp = round(x_pre + stage_params["slide_x_m"], 4)

        pre_pose = {"x": x_pre, "y": y_pre, "z": z_k, "roll": r_app, "pitch": p_app, "yaw": yaw_app}
        grasp_pose = {"x": x_grasp, "y": y_pre, "z": z_k, "roll": r_app, "pitch": p_app, "yaw": yaw_app}
        lift_pose = {"x": x_grasp, "y": y_pre, "z": z_lift, "roll": r_app, "pitch": p_app, "yaw": yaw_app}
        retreat_pose = {"x": x_pre, "y": y_pre, "z": z_lift, "roll": r_app, "pitch": p_app, "yaw": yaw_app}

        out: dict[str, Any] = {
            "dz_m": round(dz_val, 4),
            "lift_z_m": round(s_lift_z, 4),
            "pregrasp_pose": pre_pose,
            "grasp_pose": grasp_pose,
            "lift_pose": lift_pose,
            "retreat_pose": retreat_pose,
            "valid": False,
            "error": None,
        }
        try:
            if z_k < 0.010:
                raise ValueError(f"Floor Z={z_k:.3f}m violates table boundary (min 0.010m).")

            q_pre = np.asarray(_pose_to_seeded_joints(pre_pose, q_seed=ref_seed, ctrl=ctrl), dtype=np.float64)
            fk_pre = _compute_joint_fk_info(q_pre, ctrl=ctrl)
            if not fk_pre["limits_ok"]:
                raise ValueError("Pregrasp: " + "; ".join(fk_pre["limit_errors"]))
            if not fk_pre["z_safe"]:
                raise ValueError(f"Pregrasp FK Z={fk_pre['cartesian']['z']:.3f}m below table limit (0.010m).")

            if check_chain_prev is None:
                elbow_jump = float(np.max(np.abs(q_pre[1:4] - ref_seed[1:4])))
                if elbow_jump > 1.5:
                    raise ValueError(f"Pregrasp elbow/wrist jump {elbow_jump:.2f} rad from seed exceeds continuity limit.")
            else:
                floor_jump = float(np.max(np.abs(q_pre - check_chain_prev)))
                if floor_jump > 1.2:
                    raise ValueError(f"Floor jump {floor_jump:.2f} rad exceeds continuity limit (branch flip guard).")

            q_grasp = _solve_step_ik("Grasp slide", grasp_pose, q_pre)
            if s_lift_z > 1e-6:
                q_lift = _solve_step_ik("Lift", lift_pose, q_grasp)
                q_retreat = _solve_step_ik("Retreat", retreat_pose, q_lift)
            else:
                q_lift = q_grasp
                q_retreat = q_pre

            out["q_pre"] = [round(float(v), 5) for v in q_pre]
            out["q_pre_deg"] = [round(float(np.degrees(v)), 1) for v in q_pre]
            out["q_grasp"] = [round(float(v), 5) for v in q_grasp]
            out["q_grasp_deg"] = [round(float(np.degrees(v)), 1) for v in q_grasp]
            out["q_lift"] = [round(float(v), 5) for v in q_lift]
            out["q_lift_deg"] = [round(float(np.degrees(v)), 1) for v in q_lift]
            out["q_retreat"] = [round(float(v), 5) for v in q_retreat]
            out["q_retreat_deg"] = [round(float(np.degrees(v)), 1) for v in q_retreat]
            out["valid"] = True
        except Exception as exc:
            out["valid"] = False
            out["error"] = str(exc)
        return out

    lid_params = _resolve_rack_stage_params(rack_cfg, "lid") if two_stage else None

    for idx, fl in enumerate(floors):
        name = str(fl.get("name") or f"Floor {idx + 1}")
        dz_m = float(fl.get("dz_m", 0.0))
        enabled = bool(fl.get("enabled", True))
        selected = (idx in explicit_set) if explicit_set is not None else enabled

        dish_res = _compute_stage_pick_plan(dz_m, dish_params, chain_seed, prev_q_pre)
        entry: dict[str, Any] = {
            "index": idx,
            "name": name,
            "enabled": enabled,
            "selected": selected,
            **dish_res,
        }
        if selected:
            selected_count += 1

        if dish_res["valid"]:
            q_dish_pre = np.asarray(dish_res["q_pre"], dtype=np.float64)
            chain_seed = q_dish_pre.copy()
            prev_q_pre = q_dish_pre.copy()

        if two_stage:
            lid_enabled = bool(fl.get("lid_enabled", True))
            raw_lid_dz = fl.get("lid_dz_m")
            lid_dz_m = float(raw_lid_dz) if raw_lid_dz is not None else (dz_m + 0.002)
            entry["lid_enabled"] = lid_enabled
            entry["lid_dz_m"] = round(lid_dz_m, 4)
            if lid_enabled:
                lid_seed = np.asarray(entry["q_pre"], dtype=np.float64) if entry["valid"] else chain_seed
                lid_res = _compute_stage_pick_plan(lid_dz_m, lid_params or dish_params, lid_seed, None)
                entry["lid_plan"] = lid_res
                if not lid_res["valid"]:
                    entry["valid"] = False
                    lid_err = f"Lid: {lid_res['error']}"
                    entry["error"] = f"{entry['error']} | {lid_err}" if entry.get("error") else lid_err

        if selected and not entry["valid"]:
            all_selected_valid = False

        results.append(entry)

    if selected_count == 0:
        all_selected_valid = False

    return {
        "marker_xyz": [round(xm, 4), round(ym, 4), round(zm, 4)],
        "lift_z_m": round(lift_z, 4),
        "all_selected_valid": all_selected_valid,
        "selected_count": selected_count,
        "floors": results,
    }


def _project_point_to_pixel(p_base: Any, T_cam2base: np.ndarray, K: np.ndarray) -> Optional[tuple[int, int]]:
    """Project a 3D base-frame point onto rectified image coordinates."""
    try:
        T_inv = np.linalg.inv(np.asarray(T_cam2base, dtype=np.float64))
        p_h = np.array([float(p_base[0]), float(p_base[1]), float(p_base[2]), 1.0], dtype=np.float64)
        p_cam = (T_inv @ p_h)[:3]
        if not math.isfinite(float(p_cam[2])) or float(p_cam[2]) <= 0.02:
            return None
        uv = np.asarray(K, dtype=np.float64) @ (p_cam / p_cam[2])
        u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
        if -2000 <= u <= 4000 and -2000 <= v <= 4000:
            return (u, v)
    except Exception:
        pass
    return None


def _move_joints_min_jerk(
    ctrl: Any,
    q_target: np.ndarray,
    duration: float = 2.0,
    abort_event: Optional[threading.Event] = None,
    max_joint_vel_rps: float = 3.0,
) -> float:
    """Stream a smooth minimum-jerk joint-space trajectory directly through ctrl._q_target (no runtime IK)."""
    if ctrl is None:
        return float(duration)
    if hasattr(ctrl, "_running") and ctrl._running is False:
        raise RuntimeError("Robot controller is not running.")

    n_raw = getattr(ctrl, "_n", 6)
    n = int(n_raw) if isinstance(n_raw, (int, np.integer)) else 6
    q_end = np.asarray(q_target, dtype=np.float64).reshape(-1)
    if q_end.shape != (n,) or not np.all(np.isfinite(q_end)):
        raise ValueError(f"Invalid target joints shape/values (expected finite length-{n}).")

    q_start = np.zeros(n, dtype=np.float64)
    arm_obj = getattr(ctrl, "rebotarm", None)
    if arm_obj is not None and hasattr(arm_obj, "get_state"):
        state_res = arm_obj.get_state()
        if isinstance(state_res, (tuple, list)) and len(state_res) >= 1:
            q_raw = state_res[0]
            if isinstance(q_raw, (np.ndarray, list, tuple)) and len(q_raw) >= n:
                q_arr = np.asarray(q_raw[:n], dtype=np.float64)
                if not np.all(np.isfinite(q_arr)):
                    raise RuntimeError("Non-finite joint feedback received before joint-space move.")
                q_start = q_arr
    elif isinstance(getattr(ctrl, "_q_target", None), np.ndarray):
        q_start = np.asarray(ctrl._q_target[:n], dtype=np.float64).copy()

    eff_dur = float(duration) if (math.isfinite(duration) and duration > 0.0) else 2.0
    max_delta = float(np.max(np.abs(q_end - q_start)))
    if isinstance(getattr(ctrl, "_q_target", None), np.ndarray) and max_delta > 0.05 and max_joint_vel_rps > 0.0:
        min_safe_dur = max_delta / float(max_joint_vel_rps)
        if eff_dur < min_safe_dur:
            eff_dur = min_safe_dur

    dt_raw = getattr(ctrl, "_dt", 0.005)
    dt = float(dt_raw) if isinstance(dt_raw, (int, float, np.floating)) and dt_raw > 0 else 0.005
    num_steps = max(2, int(math.ceil(eff_dur / dt)) + 1)
    s_grid = np.linspace(0.0, 1.0, num_steps)
    # Quintic min-jerk profile guarantees zero velocity & zero acceleration at endpoints
    tau_s = 10.0 * s_grid ** 3 - 15.0 * s_grid ** 4 + 6.0 * s_grid ** 5
    pts = [q_start + (q_end - q_start) * float(s_val) for s_val in tau_s]
    pts[-1] = q_end.copy()

    stop_send = getattr(ctrl, "_stop_send", None)
    prev_thread = getattr(ctrl, "_send_thread", None)
    if isinstance(stop_send, threading.Event):
        stop_send.set()
    if isinstance(prev_thread, threading.Thread) and prev_thread.is_alive():
        prev_thread.join(timeout=5.0)

    ctrl._traj = pts
    ctrl._moving = True
    if isinstance(stop_send, threading.Event):
        stop_send.clear()

    def _send_joint_loop() -> None:
        n_pts = len(pts)
        step_dt = eff_dur / max(1, n_pts - 1)
        q_buf = getattr(ctrl, "_q_target", None)
        is_real_buf = isinstance(q_buf, np.ndarray)
        t_start = time.monotonic()
        for idx, q_pt in enumerate(pts):
            if (abort_event is not None and abort_event.is_set()) or (
                isinstance(stop_send, threading.Event) and stop_send.is_set()
            ):
                ctrl._moving = False
                return
            if is_real_buf:
                q_buf[:n] = q_pt
            else:
                ctrl._q_target = q_pt.copy()
            if idx >= n_pts - 1:
                break
            wait_s = (t_start + (idx + 1) * step_dt) - time.monotonic()
            if wait_s <= 0.0:
                continue
            if abort_event is not None:
                if abort_event.wait(timeout=wait_s):
                    ctrl._moving = False
                    return
            elif isinstance(stop_send, threading.Event):
                if stop_send.wait(timeout=wait_s):
                    ctrl._moving = False
                    return
            else:
                time.sleep(wait_s)
        ctrl._moving = False

    send_thread = threading.Thread(target=_send_joint_loop, daemon=True)
    ctrl._send_thread = send_thread
    send_thread.start()
    return eff_dur


def _is_pure_pause(wp: Any) -> bool:
    """Check if waypoint is a dedicated pause action rather than a motion waypoint."""
    if callable(wp):
        return True
    if isinstance(wp, dict):
        has_coords = any(k in wp for k in ("x", "y", "z", "dx", "dy", "dz", "joints"))
        return bool(wp.get("pause", False)) and not has_coords
    return False


def _resolve_waypoint_pose(
    wp: dict[str, Any],
    grasp_xyz: tuple[float, float, float],
    default_rpy: dict[str, float],
) -> tuple[float, float, float, float, float, float, float]:
    """Resolve a waypoint dict (relative dx/dy/dz, absolute x/y/z, or joint angles) to (x, y, z, r, p, y, duration)."""
    duration = float(wp.get("duration", 2.0))

    if "joints" in wp and wp["joints"] is not None:
        q_joints = np.asarray(wp["joints"], dtype=np.float64)
        if joint_to_pose is not None:
            try:
                pos, rpy = joint_to_pose(q_joints)
                return float(pos[0]), float(pos[1]), float(pos[2]), float(rpy[0]), float(rpy[1]), float(rpy[2]), duration
            except Exception:
                pass
        return float(wp.get("x", 0.35)), float(wp.get("y", 0.0)), float(wp.get("z", 0.28)), float(default_rpy.get("roll", 0.0)), float(default_rpy.get("pitch", 0.0)), float(default_rpy.get("yaw", 0.0)), duration

    gx, gy, gz = grasp_xyz
    if "x" in wp or "y" in wp or "z" in wp:
        x = float(wp.get("x", gx))
        y = float(wp.get("y", gy))
        z = float(wp.get("z", gz))
    else:
        x = gx + float(wp.get("dx", 0.0))
        y = gy + float(wp.get("dy", 0.0))
        z = gz + float(wp.get("dz", 0.0))

    roll = float(wp.get("roll", default_rpy.get("roll", 0.0)))
    pitch = float(wp.get("pitch", default_rpy.get("pitch", 0.0)))
    yaw = float(wp.get("yaw", default_rpy.get("yaw", 0.0)))
    return x, y, z, roll, pitch, yaw, duration


def _sanitize_gripper_force(
    raw_force: Any,
    gripper_cmd: Any,
    default_force: Optional[float] = None,
) -> Optional[float]:
    """Validate and clamp closing force (Nm) to [0.05, 2.0] when gripper action is 'close'."""
    if str(gripper_cmd or "").strip().lower() != "close":
        return None
    if raw_force is not None and str(raw_force).strip() != "":
        try:
            val = float(raw_force)
            if math.isfinite(val) and val > 0.0:
                return round(float(np.clip(val, 0.05, 2.0)), 2)
        except (TypeError, ValueError):
            pass
    if default_force is not None:
        return round(float(np.clip(float(default_force), 0.05, 2.0)), 2)
    return None


def _sanitize_gripper_open_m(
    raw_open_m: Any,
    gripper_cmd: Any,
) -> Optional[float]:
    """Validate and clamp custom opening width (m) to [0.0, 0.096] when gripper action is 'open'."""
    if str(gripper_cmd or "").strip().lower() != "open":
        return None
    if raw_open_m is not None and str(raw_open_m).strip() != "":
        try:
            val = float(raw_open_m)
            if math.isfinite(val):
                return round(float(np.clip(val, 0.0, 0.096)), 4)
        except (TypeError, ValueError):
            pass
    return None


def _handle_waypoint_gripper(
    grasp_driver: Optional[GraspDriver],
    gripper_cmd: Any,
    dry_run: bool = False,
    ready_open_m: Optional[float] = None,
    gripper_force: Optional[float] = None,
    gripper_open_m: Optional[float] = None,
) -> None:
    if gripper_cmd is None or dry_run or grasp_driver is None:
        return
    if isinstance(gripper_cmd, (int, float)):
        dist = round(float(np.clip(float(gripper_cmd), 0.0, 0.096)), 4)
        grasp_driver.open_gripper(distance_m=dist)
    elif isinstance(gripper_cmd, str):
        cmd = gripper_cmd.strip().lower()
        if cmd == "open":
            sanitized_open = _sanitize_gripper_open_m(gripper_open_m, "open")
            open_width = sanitized_open if sanitized_open is not None else (
                ready_open_m if ready_open_m is not None else GRIPPER_READY_OPEN_M
            )
            grasp_driver.open_gripper(distance_m=open_width)
        elif cmd == "close":
            # Compliant force-controlled closing
            if hasattr(grasp_driver, "grasp"):
                if gripper_force is not None and float(gripper_force) > 0.0:
                    grasp_driver.grasp(force=float(gripper_force))
                else:
                    grasp_driver.grasp()
            else:
                grasp_driver.open_gripper(distance_m=0.0)


def _get_live_arm_pose(state: Any) -> dict[str, Any]:
    """Reads live joint angles and computes end-effector Cartesian pose via Forward Kinematics."""
    dry_run = getattr(state, "dry_run", True)
    arm = getattr(state, "arm", None)
    grasp_driver = getattr(state, "grasp_driver", None)

    if dry_run or arm is None:
        # Dry run simulation: generate a gentle floating motion around nominal pose when active, or home at zero
        if getattr(state, "teach_mode_active", False):
            t = time.time() - getattr(state, "sim_teach_start_time", 0.0)
            q = np.array([
                0.00 + 0.15 * np.sin(0.4 * t),
                -0.65 + 0.10 * np.cos(0.3 * t),
                -0.85 + 0.12 * np.sin(0.35 * t),
                0.00 + 0.08 * np.cos(0.5 * t),
                0.45 + 0.10 * np.sin(0.25 * t),
                0.00 + 0.20 * np.cos(0.4 * t),
            ], dtype=np.float64)
        else:
            q = np.zeros(6, dtype=np.float64)
    else:
        try:
            q_cached = read_arm_state_cached(arm, 6)
            if q_cached is not None:
                q = q_cached
            elif grasp_driver is not None and hasattr(grasp_driver, "_arm"):
                q_raw = grasp_driver._arm.get_state(request_feedback=False)[0]
                q = np.asarray(q_raw[:6], dtype=np.float64)
            elif hasattr(arm, "arm") and hasattr(arm.arm, "get_positions"):
                q_raw = arm.arm.get_positions(request_feedback=False)
                q = np.asarray(q_raw[:6], dtype=np.float64)
            else:
                q = np.zeros(6, dtype=np.float64)
        except Exception:
            q = np.zeros(6, dtype=np.float64)

    # Compute FK
    pos = np.array([0.35, 0.0, 0.28])
    rpy = np.array([0.0, 0.60, 0.0])
    if joint_to_pose is not None:
        try:
            pos, rpy = joint_to_pose(q)
        except Exception:
            pass

    # Read gripper width (convert motor radians -> jaw opening distance in meters)
    gripper_width_m = float(getattr(state, "gripper_target_width_m", getattr(state, "gripper_ready_open_m", 0.055)))
    if not dry_run and grasp_driver is not None:
        try:
            if hasattr(grasp_driver, "get_gripper_distance_m"):
                gripper_width_m = float(grasp_driver.get_gripper_distance_m())
            else:
                pos_val, _, _ = grasp_driver.get_gripper_state()
                gripper_width_m = float(pos_val)
        except Exception:
            pass

    gc_ctrl = getattr(state, "gravity_controller", None)
    gc_diag = (
        gc_ctrl.get_diagnostics()
        if gc_ctrl is not None and hasattr(gc_ctrl, "get_diagnostics")
        else None
    )

    return {
        "active": getattr(state, "teach_mode_active", False),
        "gc_diagnostics": gc_diag,
        "joints": [round(float(v), 4) for v in q],
        "joints_deg": [round(float(np.degrees(v)), 2) for v in q],
        "cartesian": {
            "x": round(float(pos[0]), 4),
            "y": round(float(pos[1]), 4),
            "z": round(float(pos[2]), 4),
            "roll": round(float(rpy[0]), 4),
            "pitch": round(float(rpy[1]), 4),
            "yaw": round(float(rpy[2]), 4),
            "roll_deg": round(float(np.degrees(rpy[0])), 2),
            "pitch_deg": round(float(np.degrees(rpy[1])), 2),
            "yaw_deg": round(float(np.degrees(rpy[2])), 2),
        },
        "gripper_width_m": round(float(gripper_width_m), 4),
        "gripper_width_cm": round(float(gripper_width_m * 100.0), 2),
        "gripper_width_mm": round(float(gripper_width_m * 1000.0), 1),
    }


# ==============================================================================
# GLOBAL SYSTEM STATE & WORKERS
# ==============================================================================

class LogEntry(dict):
    """Structured log record that formats as a string when evaluated as str()."""

    def __str__(self) -> str:
        return self.get("text", "")


class WebGuiLoggingHandler(logging.Handler):
    """Pipes Python standard library warnings and errors into the SystemState telemetry."""

    def __init__(self, state: SystemState) -> None:
        super().__init__()
        self.state = state
        self.setLevel(logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = "error" if record.levelno >= logging.ERROR else "warning"
            tb_str = None
            if record.exc_info and record.exc_info[0] is not None:
                tb_str = "".join(traceback.format_exception(*record.exc_info))
            self.state.log(
                f"[{record.name}] {record.getMessage()}",
                level=level,
                traceback_str=tb_str,
                source=record.name,
            )
        except Exception:
            self.handleError(record)


class SystemState:
    """Thread-safe state container shared across Vision, Robot, and Web API."""

    def __init__(self, cfg_path: Path, waypoints_cfg_path: Optional[Path] = None, dry_run: bool = False) -> None:
        self.cfg_path = Path(cfg_path)
        self.waypoints_cfg_path = Path(waypoints_cfg_path) if waypoints_cfg_path else (self.cfg_path.parent / "waypoints.yaml")
        self.dry_run = dry_run
        self.cfg = load_config(cfg_path)
        self.lock = threading.RLock()

        # Operational states: 'live' | 'frozen' | 'executing' | 'paused'
        self.status = "live"
        self.status_detail = "Live Camera Preview"
        self.pause_prompt = ""
        self.pause_event = threading.Event()
        self.pause_event.set()

        # Video frames
        self.latest_jpeg: Optional[bytes] = None
        self.frozen_jpeg: Optional[bytes] = None
        self.new_frame_event = threading.Event()

        # Tube tracking & queue
        self.detected_tubes: list[dict[str, Any]] = []  # sorted left-to-right
        self.queue: list[dict[str, Any]] = []          # user-picked order
        self.queue_counter = 0
        self.selected_tube_id: Optional[int] = None
        self.last_yolo_ms: Optional[float] = None
        self.last_rayplane_ms: Optional[float] = None
        self.benchmark = BenchmarkRecorder(PROJECT_ROOT / "data" / "benchmarks", dry_run=dry_run)

        # Execution targets (locked at freeze)
        self.locked_queue: list[dict[str, Any]] = []
        self.current_execution_index = 0

        # Robot hardware handles & enablement
        self.robot_connected = False
        self.robot_enabled = False
        self.arm: Optional[Any] = None
        self.controller: Optional[Any] = None
        self.grasp_driver: Optional[GraspDriver] = None
        self.T_hand_eye: Optional[np.ndarray] = None

        # Approach and Retreat Waypoints & Motion Parameters
        self.approach_waypoints: list[dict[str, Any]] = []
        self.retreat_waypoints: list[dict[str, Any]] = []
        self.fixed_waypoints: list[dict[str, Any]] = []
        self.fixed_step_event: threading.Event = threading.Event()
        self.fixed_current_wp_idx: int = 0
        self.fixed_current_cycle: int = 0
        self.fixed_grasp_rpy: dict[str, float] = dict(FIXED_GRASP_RPY)
        self.pregrasp_config: dict[str, Any] = dict(PREGRASP_OFFSET_BASE)
        self.pregrasp_config["enabled"] = ENABLE_PREGRASP

        # AprilTag Rack Picking (Option B) state
        self.rack_picking: dict[str, Any] = _default_rack_picking_config(self.cfg)
        self.rack_marker_detected: bool = False
        self.rack_marker_pose_base: Optional[np.ndarray] = None
        self.rack_marker_xyz: Optional[list[float]] = None
        self.rack_computed_floors: Optional[dict[str, Any]] = None
        self.well_plate_picking: dict[str, Any] = _default_rack_picking_config(self.cfg, default_marker_id=2)
        self.well_plate_marker_detected: bool = False
        self.well_plate_marker_pose_base: Optional[np.ndarray] = None
        self.well_plate_marker_xyz: Optional[list[float]] = None
        self.well_plate_computed_floors: Optional[dict[str, Any]] = None
        self.rack_step_event: threading.Event = threading.Event()
        self.falcon_drop_rack: dict[str, Any] = _default_falcon_drop_rack()
        self.live_camera_K: Optional[np.ndarray] = None
        self.live_camera_D: Optional[np.ndarray] = None

        # Gripper configuration (in meters, matching fixed_path_grasp.py)
        self.gripper_ready_open_m: float = GRIPPER_READY_OPEN_M
        self.gripper_close_offset_m: float = GRIPPER_CLOSE_OFFSET_M
        self.gripper_fixed_close_m: Optional[float] = GRIPPER_FIXED_CLOSE_M

        # Teach & Record Mode state
        self.teach_mode_active: bool = False
        self.gravity_controller: Optional[Any] = None
        self.staged_waypoints: list[dict[str, Any]] = []
        self.sim_teach_start_time: float = time.time()
        self.gripper_target_width_m: float = self.gripper_ready_open_m

        # Active Video Overlay Mode ('station', 'camera_calib', 'hand_eye_calib')
        self.active_overlay_mode: str = "station"
        self.latest_raw_frame: Optional[np.ndarray] = None

        # Camera Intrinsics Calibration State
        self.camera_calib_rows: int = 6
        self.camera_calib_cols: int = 9
        self.camera_calib_square_size_m: float = 0.023
        self.camera_calib_samples: list[dict[str, Any]] = []
        self.camera_calib_objpoints: list[np.ndarray] = []
        self.camera_calib_imgpoints: list[np.ndarray] = []
        self.camera_calib_K: Optional[np.ndarray] = None
        self.camera_calib_D: Optional[np.ndarray] = None
        self.camera_calib_rms: Optional[float] = None
        self.camera_calib_status: str = "idle"  # "idle", "corners_found", "calibrating", "calibrated"
        self.camera_calib_current_corners: Optional[np.ndarray] = None

        # Hand-Eye Calibration State
        self.handeye_calib_mode: str = "auto"  # "auto" or "manual"
        self.handeye_auto_running: bool = False
        self.handeye_auto_paused: bool = False
        self.handeye_auto_current_pose: int = 0
        self.handeye_auto_total_poses: int = len(CALIB_POSES_XYZ)
        self.handeye_manual_running: bool = False
        self.handeye_samples: list[dict[str, Any]] = []
        self.handeye_calculated_T: Optional[np.ndarray] = None
        self.handeye_calculated_method: str = "TSAI"
        self.handeye_marker_detected: bool = False
        self.handeye_current_marker_pose: Optional[np.ndarray] = None
        self.handeye_current_marker_tvec: Optional[list[float]] = None
        self.handeye_current_marker_rpy: Optional[list[float]] = None

        # Activity log & Error telemetry
        self.logs: collections.deque[LogEntry] = collections.deque(maxlen=500)
        self.last_error: Optional[dict[str, Any]] = None
        self.error_count: int = 0

        # File timestamp tracking for auto-syncing external edits
        self.cfg_mtime: float = self.cfg_path.stat().st_mtime if self.cfg_path.exists() else 0.0
        self.waypoints_mtime: float = self.waypoints_cfg_path.stat().st_mtime if self.waypoints_cfg_path.exists() else 0.0

        # Load active waypoints from waypoints.yaml
        self.reload_waypoints_from_disk()
        self.log(f"System initialized. Dry run: {dry_run}")

    def log(self, msg: str, level: str = "info", traceback_str: Optional[str] = None, source: str = "") -> None:
        timestamp = time.strftime("%H:%M:%S")
        entry_text = f"[{timestamp}] {msg}"
        entry = LogEntry({
            "time": timestamp,
            "text": entry_text,
            "message": msg,
            "level": level.lower(),
            "traceback": traceback_str,
            "source": source,
        })
        with self.lock:
            self.logs.append(entry)
            if level.lower() == "error":
                self.error_count += 1
                self.last_error = {
                    "time": timestamp,
                    "text": msg,
                    "traceback": traceback_str,
                    "source": source,
                }
        lvl_prefix = f"[{level.upper()}] " if level.lower() != "info" else ""
        print(f"[WebGUI] {lvl_prefix}{entry_text}")

    def log_error(self, msg: str, exc: Optional[BaseException] = None, source: str = "") -> None:
        tb_str = None
        if exc is not None:
            tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        elif sys.exc_info()[0] is not None:
            tb_str = traceback.format_exc()
        self.log(msg, level="error", traceback_str=tb_str, source=source)

    def log_warning(self, msg: str, source: str = "") -> None:
        self.log(msg, level="warning", source=source)

    def log_success(self, msg: str, source: str = "") -> None:
        self.log(msg, level="success", source=source)

    def clear_logs(self) -> None:
        with self.lock:
            self.logs.clear()
            self.error_count = 0
            self.last_error = None
        self.log("Telemetry logs cleared.")

    def clear_last_error(self) -> None:
        with self.lock:
            self.last_error = None

    def reload_waypoints_from_disk(self) -> None:
        """Loads approach and retreat waypoints from config/waypoints.yaml (or falls back to default.yaml/hardcoded)."""
        with self.lock:
            loaded_from_yaml = False
            if self.waypoints_cfg_path.exists():
                try:
                    with open(self.waypoints_cfg_path, "r", encoding="utf-8") as f:
                        wps_doc = yaml.safe_load(f) or {}
                    wps = wps_doc.get("waypoints", {})
                    if "approach" in wps and isinstance(wps["approach"], list):
                        self.approach_waypoints = copy.deepcopy(wps["approach"])
                    else:
                        self.approach_waypoints = copy.deepcopy(APPROACH_WAYPOINTS)

                    if "retreat" in wps and isinstance(wps["retreat"], list):
                        self.retreat_waypoints = copy.deepcopy(wps["retreat"])
                    else:
                        self.retreat_waypoints = copy.deepcopy(RETREAT_WAYPOINTS)

                    if "fixed_sequence" in wps and isinstance(wps["fixed_sequence"], list):
                        self.fixed_waypoints = copy.deepcopy(wps["fixed_sequence"])
                    else:
                        self.fixed_waypoints = copy.deepcopy(DEFAULT_FIXED_WAYPOINTS)

                    if "rack_picking" in wps_doc and isinstance(wps_doc["rack_picking"], dict):
                        self.rack_picking = _sanitize_rack_picking_config(wps_doc["rack_picking"], cfg=self.cfg)
                    else:
                        self.rack_picking = _default_rack_picking_config(self.cfg)

                    if "well_plate_picking" in wps_doc and isinstance(wps_doc["well_plate_picking"], dict):
                        self.well_plate_picking = _sanitize_rack_picking_config(
                            wps_doc["well_plate_picking"], cfg=self.cfg, default_marker_id=2
                        )
                    else:
                        self.well_plate_picking = _default_rack_picking_config(self.cfg, default_marker_id=2)

                    if "falcon_drop_rack" in wps_doc and isinstance(wps_doc["falcon_drop_rack"], dict):
                        self.falcon_drop_rack = _sanitize_falcon_drop_rack(wps_doc["falcon_drop_rack"])
                    else:
                        self.falcon_drop_rack = _default_falcon_drop_rack()

                    m_params = wps_doc.get("motion_parameters", {})
                    if "fixed_grasp_rpy" in m_params and isinstance(m_params["fixed_grasp_rpy"], dict):
                        self.fixed_grasp_rpy = dict(m_params["fixed_grasp_rpy"])
                    else:
                        self.fixed_grasp_rpy = dict(FIXED_GRASP_RPY)

                    if "pregrasp" in m_params and isinstance(m_params["pregrasp"], dict):
                        self.pregrasp_config = dict(m_params["pregrasp"])
                    else:
                        self.pregrasp_config = dict(PREGRASP_OFFSET_BASE)
                        self.pregrasp_config["enabled"] = ENABLE_PREGRASP

                    if "grasp" in m_params and isinstance(m_params["grasp"], dict):
                        g_p = m_params["grasp"]
                        if "ready_open_m" in g_p and g_p["ready_open_m"] is not None:
                            self.gripper_ready_open_m = float(g_p["ready_open_m"])
                        if "close_offset_m" in g_p and g_p["close_offset_m"] is not None:
                            self.gripper_close_offset_m = float(g_p["close_offset_m"])
                        if "fixed_close_m" in g_p:
                            val = g_p["fixed_close_m"]
                            self.gripper_fixed_close_m = float(val) if val is not None and str(val).strip() != "" else None

                    loaded_from_yaml = True
                    self.log(f"Loaded active waypoints from {self.waypoints_cfg_path.name}: {len(self.approach_waypoints)} approach, {len(self.retreat_waypoints)} retreat.")
                except Exception as e:
                    self.log_error(f"Failed to parse {self.waypoints_cfg_path}: {e}", exc=e, source="WaypointsLoader")

            if not loaded_from_yaml:
                cfg_wps = self.cfg.get("waypoints", {})
                self.approach_waypoints = copy.deepcopy(cfg_wps.get("approach", APPROACH_WAYPOINTS))
                self.retreat_waypoints = copy.deepcopy(cfg_wps.get("retreat", RETREAT_WAYPOINTS))
                self.fixed_waypoints = copy.deepcopy(cfg_wps.get("fixed_sequence", DEFAULT_FIXED_WAYPOINTS))
                self.fixed_grasp_rpy = dict(FIXED_GRASP_RPY)
                self.pregrasp_config = dict(PREGRASP_OFFSET_BASE)
                self.pregrasp_config["enabled"] = ENABLE_PREGRASP
                self.rack_picking = _default_rack_picking_config(self.cfg)
                self.well_plate_picking = _default_rack_picking_config(self.cfg, default_marker_id=2)
                self.falcon_drop_rack = _default_falcon_drop_rack()
                self.log(f"Using default waypoints: {len(self.approach_waypoints)} approach, {len(self.retreat_waypoints)} retreat.")

    def save_waypoints_to_disk(self) -> bool:
        """Saves current approach, retreat, and fixed sequence waypoints to config/waypoints.yaml on disk."""
        with self.lock:
            try:
                wps_doc = {}
                if self.waypoints_cfg_path.exists():
                    try:
                        with open(self.waypoints_cfg_path, "r", encoding="utf-8") as f:
                            wps_doc = yaml.safe_load(f) or {}
                    except Exception:
                        wps_doc = {}

                wps_doc.setdefault("waypoints", {})
                wps_doc["waypoints"]["approach"] = copy.deepcopy(self.approach_waypoints)
                wps_doc["waypoints"]["retreat"] = copy.deepcopy(self.retreat_waypoints)
                wps_doc["waypoints"]["fixed_sequence"] = copy.deepcopy(self.fixed_waypoints)

                wps_doc.setdefault("motion_parameters", {})
                wps_doc["motion_parameters"]["fixed_grasp_rpy"] = getattr(self, "fixed_grasp_rpy", FIXED_GRASP_RPY)
                wps_doc["motion_parameters"]["pregrasp"] = getattr(self, "pregrasp_config", {
                    "enabled": ENABLE_PREGRASP,
                    "dx": PREGRASP_OFFSET_BASE.get("dx", 0.0),
                    "dy": PREGRASP_OFFSET_BASE.get("dy", 0.0),
                    "dz": PREGRASP_OFFSET_BASE.get("dz", 0.10),
                    "duration": PREGRASP_OFFSET_BASE.get("duration", 5.0),
                })
                wps_doc["motion_parameters"]["grasp"] = {
                    "move_duration": GRASP_MOVE_DURATION,
                    "ready_open_m": self.gripper_ready_open_m,
                    "close_offset_m": self.gripper_close_offset_m,
                    "fixed_close_m": self.gripper_fixed_close_m,
                }
                wps_doc["rack_picking"] = copy.deepcopy(getattr(self, "rack_picking", _default_rack_picking_config(self.cfg)))
                wps_doc["well_plate_picking"] = copy.deepcopy(
                    getattr(self, "well_plate_picking", _default_rack_picking_config(self.cfg, default_marker_id=2))
                )
                wps_doc["falcon_drop_rack"] = copy.deepcopy(
                    getattr(self, "falcon_drop_rack", _default_falcon_drop_rack())
                )

                with open(self.waypoints_cfg_path, "w", encoding="utf-8") as f:
                    yaml.dump(wps_doc, f, default_flow_style=False, sort_keys=False)
                try:
                    self.waypoints_mtime = self.waypoints_cfg_path.stat().st_mtime
                except Exception:
                    pass
                self.log_success(f"Waypoints saved to {self.waypoints_cfg_path.name} on disk.")
                return True
            except Exception as e:
                self.log_error(f"Failed to save waypoints to {self.waypoints_cfg_path}: {e}", exc=e, source="WaypointsSaver")
                return False

    def reload_config(self) -> None:
        with self.lock:
            self.cfg = load_config(self.cfg_path)
            self.reload_waypoints_from_disk()
            rob_grp = self.cfg.get("robot", {}).get("gripper", {})
            if "ready_open_m" in rob_grp and rob_grp["ready_open_m"] is not None:
                self.gripper_ready_open_m = float(rob_grp["ready_open_m"])
            if "close_offset_m" in rob_grp and rob_grp["close_offset_m"] is not None:
                self.gripper_close_offset_m = float(rob_grp["close_offset_m"])
            if "fixed_close_m" in rob_grp:
                val = rob_grp["fixed_close_m"]
                self.gripper_fixed_close_m = float(val) if val is not None and str(val).strip() != "" else None
            try:
                if self.cfg_path.exists():
                    self.cfg_mtime = self.cfg_path.stat().st_mtime
                if self.waypoints_cfg_path.exists():
                    self.waypoints_mtime = self.waypoints_cfg_path.stat().st_mtime
            except Exception:
                pass
            self.log("Configuration and waypoints reloaded from disk.")

    def check_and_reload_if_modified(self) -> bool:
        """Checks if default.yaml or waypoints.yaml have been modified externally on disk, and reloads them."""
        with self.lock:
            modified = False
            try:
                if self.cfg_path.exists():
                    cur_cfg_mtime = self.cfg_path.stat().st_mtime
                    if cur_cfg_mtime > getattr(self, "cfg_mtime", 0.0) + 1e-4:
                        modified = True
                if self.waypoints_cfg_path.exists():
                    cur_wps_mtime = self.waypoints_cfg_path.stat().st_mtime
                    if cur_wps_mtime > getattr(self, "waypoints_mtime", 0.0) + 1e-4:
                        modified = True
            except Exception as e:
                self.log_warning(f"Error checking file timestamps: {e}", source="ConfigWatcher")

            if modified:
                self.reload_config()
                return True
            return False

    def add_to_queue(self, tube_id: int) -> bool:
        with self.lock:
            # Find the tube in current detections
            match = next((t for t in self.detected_tubes if t["id"] == tube_id), None)
            if match is None:
                return False
            self.queue_counter += 1
            item = {
                "queue_uid": self.queue_counter,
                "tube_id": tube_id,
                "label": f"Tube #{tube_id}",
                "class_name": match["class_name"],
                "conf": float(match.get("conf", 0.0)),
                "bbox_xyxy": list(match["bbox_xyxy"]) if match.get("bbox_xyxy") is not None else None,
                "p_base": match["p_base"].copy() if hasattr(match["p_base"], "copy") else list(match["p_base"]),
                "position_cam": match["position_cam"].copy() if hasattr(match["position_cam"], "copy") else list(match["position_cam"]),
                "jaw_width_m": match["jaw_width_m"],
                "center_px": match["center_px"],
                "yolo_ms": self.last_yolo_ms,
                "rayplane_ms": self.last_rayplane_ms,
            }
            self.queue.append(item)
            self.log(f"Enqueued {item['label']} (Queue Size: {len(self.queue)})")
            return True

    def add_all_to_queue(self) -> int:
        with self.lock:
            existing_ids = {q["tube_id"] for q in self.queue}
            added = 0
            for t in sorted(self.detected_tubes, key=lambda x: x.get("id", 0)):
                tid = int(t["id"])
                if tid in existing_ids:
                    continue
                if self.add_to_queue(tid):
                    added += 1
                    existing_ids.add(tid)
            return added

    def remove_from_queue(self, queue_uid: int) -> None:
        with self.lock:
            self.queue = [item for item in self.queue if item["queue_uid"] != queue_uid]
            self.log(f"Removed item from queue (Remaining: {len(self.queue)})")

    def clear_queue(self) -> None:
        with self.lock:
            self.queue.clear()
            self.log("Picking queue cleared.")


# ==============================================================================
# VISION WORKER THREAD
# ==============================================================================

def _generate_synthetic_bench_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Generates a synthetic camera bench image with a green rack and Falcon tubes for dry-run/simulation."""
    img = np.full((height, width, 3), (35, 32, 30), dtype=np.uint8)
    # Workstation grid
    for y in range(0, height, 40):
        cv2.line(img, (0, y), (width, y), (45, 42, 40), 1)
    for x in range(0, width, 40):
        cv2.line(img, (x, 0), (x, height), (45, 42, 40), 1)

    # Green rack representation (green rectangle)
    cv2.rectangle(img, (140, 180), (500, 340), (40, 120, 50), -1)
    cv2.rectangle(img, (140, 180), (500, 340), (70, 180, 80), 2)
    cv2.putText(img, "GREEN TUBE RACK", (240, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1)

    # 4 Falcon tubes
    centers = [200, 280, 360, 440]
    for idx, cx in enumerate(centers, 1):
        # Tube cylinder body (translucent blueish)
        cv2.rectangle(img, (cx - 16, 185), (cx + 16, 295), (220, 205, 180), -1)
        cv2.rectangle(img, (cx - 16, 185), (cx + 16, 295), (160, 140, 120), 2)
        # Cap (orange)
        cv2.rectangle(img, (cx - 18, 170), (cx + 18, 190), (20, 100, 240), -1)
        # Graduation markings
        for my in range(210, 285, 15):
            cv2.line(img, (cx - 10, my), (cx - 2, my), (100, 80, 60), 1)
        # Tube label
        cv2.putText(img, f"T{idx}", (cx - 8, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 50, 20), 1)

    return img


def _generate_synthetic_tubes(table_z_m: float) -> list[dict[str, Any]]:
    """Generates synthetic detections for 4 Falcon tubes horizontally distributed."""
    centers_x = [200, 280, 360, 440]
    tubes = []
    for idx, cx in enumerate(centers_x, start=1):
        cy = 240
        w, h = 36, 120
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = cx + w // 2, cy + h // 2
        # Spread along Y in robot base frame (meters)
        y_base = -0.09 + (idx - 1) * 0.06
        p_base = np.array([0.350, y_base, table_z_m], dtype=np.float64)
        tubes.append({
            "class_name": "falcon_tube",
            "conf": 0.95,
            "bbox_xyxy": [x1, y1, x2, y2],
            "center_px": (cx, cy),
            "position_cam": [0.0, 0.0, 0.45],
            "jaw_width_m": 0.03,
            "p_base": p_base,
            "rect_points": np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32),
            "short_edge_points": np.array([[x1, cy], [x2, cy]], dtype=np.float32),
        })
    return tubes


class VisionWorker(threading.Thread):
    def __init__(self, state: SystemState) -> None:
        super().__init__(name="VisionWorker", daemon=True)
        self.state = state
        self.running = True

    def run(self) -> None:
        cfg = self.state.cfg
        cam_cfg = cfg.get("camera", {})
        self.state.log(f"Initializing camera ({cam_cfg.get('type')})...")
        last_err_time = 0.0
        cam = None
        use_synthetic_cam = False

        try:
            cam = make_camera(cfg)
            cam.open()
            cam.warm_up(5)
            self.state.log("Physical camera initialized successfully.")
        except Exception as e:
            self.state.log(f"Camera open note: {e}. Using synthetic test bench camera feed.")
            use_synthetic_cam = True

        K = None
        if cam is not None and getattr(cam, "K", None) is not None:
            K = cam.K.astype(np.float32)
        else:
            K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        cam_D_init = getattr(cam, "D", None) if cam is not None else None
        if cam_D_init is None:
            cam_D_init = np.zeros((1, 5), dtype=np.float64)
        with self.state.lock:
            self.state.live_camera_K = np.asarray(K, dtype=np.float64).copy()
            self.state.live_camera_D = np.asarray(cam_D_init, dtype=np.float64).copy()

        # Load YOLO model
        yolo_cfg = cfg.get("yolo", {})
        model_name = yolo_cfg.get("model_name", "best_with_green_rack.pt")
        model = None
        yolo_opts: dict[str, Any] = {}
        try:
            self.state.log(f"Loading YOLO model: {model_name}...")
            model, yolo_opts = load_yolo(cfg, project_root=PROJECT_ROOT)
            self.state.log("YOLO model loaded successfully.")
        except Exception as e:
            self.state.log(f"YOLO note: {e}. Using synthetic Falcon tube detector.")
            model = None

        infer_every = max(1, int(cfg.get("grasp_pipeline", {}).get("infer_every_live", 1)))
        frame_idx = 0
        last_results: list[Any] = []

        while self.running:
            try:
                with self.state.lock:
                    is_frozen = (self.state.status == "frozen")
                    is_executing = self.state.status in ("executing", "paused")
                    T_hand_eye = self.state.T_hand_eye
                    grasp_driver = self.state.grasp_driver
                    current_cfg = self.state.cfg

                is_synthetic_frame = bool(use_synthetic_cam or cam is None)
                if is_synthetic_frame:
                    color_bgr = _generate_synthetic_bench_frame()
                else:
                    color_bgr, _ = cam.get_frame()
                    if color_bgr is None:
                        color_bgr = _generate_synthetic_bench_frame()
                        is_synthetic_frame = True

                frame_idx += 1

                with self.state.lock:
                    self.state.latest_raw_frame = color_bgr.copy()
                    overlay_mode = getattr(self.state, "active_overlay_mode", "station")

                scale_ratio = color_bgr.shape[1] / 1280.0

                # ------------------------------------------------------------------
                # CAMERA CALIBRATION TAB OVERLAY
                # ------------------------------------------------------------------
                if overlay_mode == "camera_calib":
                    rows = self.state.camera_calib_rows
                    cols = self.state.camera_calib_cols
                    gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
                    ret_cb, corners = cv2.findChessboardCorners(gray, (cols, rows), None)

                    # In synthetic bench / dry-run, synthesize a realistic corner grid if physical board not detected
                    if not ret_cb and (use_synthetic_cam or self.state.dry_run):
                        h, w = color_bgr.shape[:2]
                        step_x = max(20, int(w * 0.05))
                        step_y = max(20, int(h * 0.06))
                        start_x = int(w * 0.5 - (cols - 1) * step_x / 2.0)
                        start_y = int(h * 0.5 - (rows - 1) * step_y / 2.0)
                        corners_list = []
                        for r in range(rows):
                            for c in range(cols):
                                corners_list.append([start_x + c * step_x, start_y + r * step_y])
                        corners = np.array(corners_list, dtype=np.float32).reshape(-1, 1, 2)
                        ret_cb = True

                    display = color_bgr.copy()
                    with self.state.lock:
                        self.state.camera_calib_status = "corners_found" if ret_cb else "no_corners"
                        self.state.camera_calib_current_corners = corners if ret_cb else None

                    if ret_cb and corners is not None:
                        cv2.drawChessboardCorners(display, (cols, rows), corners, True)
                        status_label = f"CORNERS FOUND ({cols*rows}/{cols*rows}) | Press SPACE or Capture"
                        banner_color = (0, 200, 50)
                    else:
                        status_label = f"NO CHECKERBOARD DETECTED ({cols}x{rows}) | Hold board in camera view"
                        banner_color = (0, 160, 255)

                    # Status Pill Banner
                    banner_w = max(380, int(len(status_label) * 8.5 * scale_ratio) + 50)
                    cv2.rectangle(display, (10, 10), (10 + banner_w, 42), (20, 24, 33), -1)
                    cv2.rectangle(display, (10, 10), (10 + banner_w, 42), banner_color, 1)
                    cv2.circle(display, (26, 26), 6, banner_color, -1)
                    cv2.putText(display, status_label, (40, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

                    # Bottom sample counter overlay
                    samples_count = len(self.state.camera_calib_samples)
                    counter_label = f"SAMPLES: {samples_count} / 15 (MIN 3)"
                    cv2.rectangle(display, (10, display.shape[0] - 40), (280, display.shape[0] - 10), (20, 24, 33), -1)
                    cv2.rectangle(display, (10, display.shape[0] - 40), (280, display.shape[0] - 10), (60, 70, 90), 1)
                    cv2.putText(display, counter_label, (20, display.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)

                    ok, jpeg = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        jpeg_bytes = jpeg.tobytes()
                        with self.state.lock:
                            self.state.latest_jpeg = jpeg_bytes
                            self.state.new_frame_event.set()
                    time.sleep(0.01)
                    continue

                # ------------------------------------------------------------------
                # HAND-EYE CALIBRATION TAB OVERLAY
                # ------------------------------------------------------------------
                if overlay_mode == "hand_eye_calib":
                    aruco_detector = getattr(self, "_aruco_detector", None)
                    if aruco_detector is None:
                        aruco_detector = ArUcoDetector(marker_length_m=0.10, aruco_dict_id=20, target_marker_id=0)
                        self._aruco_detector = aruco_detector

                    cam_D = getattr(cam, "D", None)
                    if cam_D is None:
                        cam_D = np.zeros((1, 5), dtype=np.float64)

                    marker_pose = aruco_detector.detect(color_bgr, K, cam_D)

                    # In synthetic bench / dry-run, synthesize a realistic marker pose if physical tag not detected
                    if marker_pose is None and (use_synthetic_cam or self.state.dry_run):
                        T_synth = np.eye(4, dtype=np.float64)
                        T_synth[:3, 3] = [0.02, 0.01, 0.45]
                        marker_pose = MarkerPose(id=0, T_marker2cam=T_synth)

                    display = color_bgr.copy()
                    with self.state.lock:
                        self.state.handeye_marker_detected = (marker_pose is not None)
                        if marker_pose is not None:
                            self.state.handeye_current_marker_pose = marker_pose.T_marker2cam
                            tvec_list = [float(v) for v in marker_pose.T_marker2cam[:3, 3]]
                            rpy_list = [float(v) for v in rotation_matrix_to_euler_zyx(marker_pose.T_marker2cam[:3, :3])]
                            self.state.handeye_current_marker_tvec = tvec_list
                            self.state.handeye_current_marker_rpy = rpy_list
                        else:
                            self.state.handeye_current_marker_pose = None
                            self.state.handeye_current_marker_tvec = None
                            self.state.handeye_current_marker_rpy = None

                    if marker_pose is not None:
                        # Draw 3D axis at marker center
                        R_m = marker_pose.T_marker2cam[:3, :3]
                        t_m = marker_pose.T_marker2cam[:3, 3]
                        rvec, _ = cv2.Rodrigues(R_m)
                        tvec = t_m.reshape(3, 1)
                        try:
                            cv2.drawFrameAxes(display, K, cam_D, rvec, tvec, 0.06, 2)
                        except Exception:
                            pass
                        dist = float(np.linalg.norm(t_m))
                        status_label = f"ARUCO TAG #0 DETECTED | Dist: {dist:.2f}m | Press SPACE or Capture"
                        banner_color = (0, 200, 50)
                    else:
                        status_label = "SEARCHING FOR ARUCO / APRILTAG 36H11 (ID 0)..."
                        banner_color = (0, 160, 255)

                    # Status Pill Banner
                    banner_w = max(380, int(len(status_label) * 8.5 * scale_ratio) + 50)
                    cv2.rectangle(display, (10, 10), (10 + banner_w, 42), (20, 24, 33), -1)
                    cv2.rectangle(display, (10, 10), (10 + banner_w, 42), banner_color, 1)
                    cv2.circle(display, (26, 26), 6, banner_color, -1)
                    cv2.putText(display, status_label, (40, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

                    # Bottom sample counter overlay
                    samples_count = len(self.state.handeye_samples)
                    mode_str = "AUTO" if getattr(self.state, "handeye_calib_mode", "auto") == "auto" else "MANUAL"
                    counter_label = f"[{mode_str}] SAMPLES: {samples_count} / 15 (MIN 5)"
                    cv2.rectangle(display, (10, display.shape[0] - 40), (320, display.shape[0] - 10), (20, 24, 33), -1)
                    cv2.rectangle(display, (10, display.shape[0] - 40), (320, display.shape[0] - 10), (60, 70, 90), 1)
                    cv2.putText(display, counter_label, (20, display.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)

                    ok, jpeg = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        jpeg_bytes = jpeg.tobytes()
                        with self.state.lock:
                            self.state.latest_jpeg = jpeg_bytes
                            self.state.new_frame_event.set()
                    time.sleep(0.01)
                    continue

                # ------------------------------------------------------------------
                # RACK / WELL PLATE PICKING (APRILTAG 36H11) OVERLAY
                # ------------------------------------------------------------------
                if overlay_mode in ("rack_picking", "well_plate_picking"):
                    pmeta = _rack_profile_meta("well_plate" if overlay_mode == "well_plate_picking" else "rack")
                    with self.state.lock:
                        rack_cfg = copy.deepcopy(
                            getattr(
                                self.state,
                                pmeta["cfg_attr"],
                                _default_rack_picking_config(current_cfg, default_marker_id=pmeta["default_marker_id"]),
                            )
                        )
                    m_cfg = rack_cfg.get("marker", {})
                    m_size = float(m_cfg.get("size_m", 0.020))
                    m_dict = int(m_cfg.get("dict_id", 20))
                    m_id = int(m_cfg.get("marker_id", pmeta["default_marker_id"]))
                    det_key = (round(m_size, 5), m_dict, m_id)
                    rack_det = getattr(self, pmeta["detector_attr"], None)
                    if rack_det is None or getattr(self, pmeta["detector_key_attr"], None) != det_key:
                        rack_det = ArUcoDetector(marker_length_m=m_size, aruco_dict_id=m_dict, target_marker_id=m_id)
                        setattr(self, pmeta["detector_attr"], rack_det)
                        setattr(self, pmeta["detector_key_attr"], det_key)

                    cam_D = getattr(cam, "D", None)
                    if cam_D is None:
                        cam_D = np.zeros((1, 5), dtype=np.float64)

                    T_cam2base = _cam_to_base(T_hand_eye, grasp_driver, current_cfg, dry_run=self.state.dry_run)
                    marker_pose = rack_det.detect(color_bgr, K, cam_D)
                    if marker_pose is None and (use_synthetic_cam or self.state.dry_run):
                        T_target_b = np.eye(4, dtype=np.float64)
                        T_target_b[:3, 3] = [0.333, 0.170, 0.270]
                        T_synth = np.linalg.inv(T_cam2base) @ T_target_b
                        marker_pose = MarkerPose(id=m_id, T_marker2cam=T_synth)

                    display = color_bgr.copy()
                    marker_xyz: Optional[list[float]] = None

                    if marker_pose is not None:
                        T_m2b = T_cam2base @ marker_pose.T_marker2cam
                        p_m = T_m2b[:3, 3]
                        marker_xyz = [round(float(p_m[0]), 4), round(float(p_m[1]), 4), round(float(p_m[2]), 4)]
                        with self.state.lock:
                            setattr(self.state, pmeta["detected_attr"], True)
                            setattr(self.state, pmeta["pose_attr"], T_m2b)
                            setattr(self.state, pmeta["xyz_attr"], list(marker_xyz))

                        R_m = marker_pose.T_marker2cam[:3, :3]
                        t_m = marker_pose.T_marker2cam[:3, 3]
                        rvec, _ = cv2.Rodrigues(R_m)
                        tvec = t_m.reshape(3, 1)
                        try:
                            cv2.drawFrameAxes(display, K, cam_D, rvec, tvec, max(0.025, m_size * 1.8), 2)
                        except Exception:
                            pass

                        # Project configured floor Pregrasp/Grasp/Lift/Retreat points into camera view
                        off = rack_cfg.get("offsets", {})
                        dx_pre = float(off.get("dx_pre_m", -0.080))
                        dy_off = float(off.get("dy_m", 0.0))
                        slide_x = float(off.get("slide_x_m", 0.080))
                        lift_z = max(0.0, float(off.get("lift_z_m", 0.005)))
                        for f_idx, fl in enumerate(rack_cfg.get("floors", [])):
                            if not fl.get("enabled", True):
                                continue
                            zk = p_m[2] + float(fl.get("dz_m", 0.0))
                            uv_pre = _project_point_to_pixel([p_m[0] + dx_pre, p_m[1] + dy_off, zk], T_cam2base, K)
                            uv_grasp = _project_point_to_pixel([p_m[0] + dx_pre + slide_x, p_m[1] + dy_off, zk], T_cam2base, K)
                            uv_lift = _project_point_to_pixel([p_m[0] + dx_pre + slide_x, p_m[1] + dy_off, zk + lift_z], T_cam2base, K) if lift_z > 1e-6 else None
                            uv_ret = _project_point_to_pixel([p_m[0] + dx_pre, p_m[1] + dy_off, zk + lift_z], T_cam2base, K) if lift_z > 1e-6 else None
                            if uv_pre is not None and uv_grasp is not None:
                                cv2.line(display, uv_pre, uv_grasp, (0, 220, 255), 1, cv2.LINE_AA)
                            if uv_grasp is not None and uv_lift is not None:
                                cv2.line(display, uv_grasp, uv_lift, (0, 185, 255), 1, cv2.LINE_AA)
                            if uv_lift is not None and uv_ret is not None:
                                cv2.line(display, uv_lift, uv_ret, (255, 100, 220), 1, cv2.LINE_AA)
                            if uv_pre is not None:
                                cv2.circle(display, uv_pre, 5, (255, 220, 0), -1)
                            if uv_grasp is not None:
                                cv2.circle(display, uv_grasp, 5, (0, 255, 120), -1)
                                cv2.putText(display, f"F{f_idx + 1}", (uv_grasp[0] + 6, uv_grasp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1, cv2.LINE_AA)
                            if uv_lift is not None:
                                cv2.circle(display, uv_lift, 4, (0, 185, 255), -1)
                            if uv_ret is not None:
                                cv2.circle(display, uv_ret, 4, (255, 100, 220), -1)

                        status_label = f"{pmeta['status_prefix'].upper()} APRILTAG #{m_id} ({round(m_size * 1000):.0f}mm) | Base: ({marker_xyz[0]:+.3f}, {marker_xyz[1]:+.3f}, {marker_xyz[2]:+.3f})"
                        banner_color = (0, 210, 90)
                    else:
                        with self.state.lock:
                            setattr(self.state, pmeta["detected_attr"], False)
                            setattr(self.state, pmeta["pose_attr"], None)
                            setattr(self.state, pmeta["xyz_attr"], None)
                        status_label = f"{pmeta['status_prefix'].upper()}: SEARCHING APRILTAG 36H11 (ID {m_id}, {round(m_size * 1000):.0f}mm)..."
                        banner_color = (0, 165, 255)

                    banner_w = max(400, int(len(status_label) * 8.4 * scale_ratio) + 48)
                    cv2.rectangle(display, (10, 10), (10 + banner_w, 42), (20, 24, 33), -1)
                    cv2.rectangle(display, (10, 10), (10 + banner_w, 42), banner_color, 1)
                    cv2.circle(display, (26, 26), 6, banner_color, -1)
                    cv2.putText(display, status_label, (40, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

                    ok, jpeg = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        jpeg_bytes = jpeg.tobytes()
                        with self.state.lock:
                            self.state.latest_jpeg = jpeg_bytes
                            self.state.new_frame_event.set()
                    time.sleep(0.01)
                    continue

                table_z_m = float(current_cfg.get("grasp_pipeline", {}).get("grasp", {}).get("table_z_m", 0.17))
                depth_quantile = float(current_cfg.get("grasp_pipeline", {}).get("grasp", {}).get("depth_quantile", 0.5))

                # Compute live camera-to-base transform
                T_cam2base = _cam_to_base(T_hand_eye, grasp_driver, current_cfg, dry_run=self.state.dry_run)

                # Detection only when live at observation pose (not frozen and not executing motion)
                if not is_frozen and not is_executing and (frame_idx % infer_every == 0 or not self.state.detected_tubes):
                    if model is not None and not is_synthetic_frame:
                        t_pred0 = time.perf_counter()
                        last_results = model.predict(
                            color_bgr,
                            verbose=False,
                            device=yolo_opts.get("device", "cpu"),
                            conf=float(yolo_opts.get("conf", 0.25)),
                            iou=float(yolo_opts.get("iou", 0.45)),
                        )
                        t_pred1 = time.perf_counter()

                        # Estimate candidate grasps
                        grasps = estimate_grasps(
                            last_results,
                            None,
                            K,
                            depth_quantile=depth_quantile,
                            T_cam2base=T_cam2base,
                            table_z_m=table_z_m,
                        )

                        # Filter for target items and compute 3D base coordinates
                        raw_tubes: list[dict[str, Any]] = []
                        for g in grasps:
                            if not g.is_valid:
                                continue
                            p_cam_h = np.array([g.position[0], g.position[1], g.position[2], 1.0], dtype=np.float64)
                            p_base = (T_cam2base @ p_cam_h)[:3]
                            raw_tubes.append({
                                "class_name": g.class_name,
                                "conf": g.conf,
                                "bbox_xyxy": g.bbox_xyxy,
                                "center_px": g.center_px,
                                "position_cam": g.position,
                                "jaw_width_m": g.jaw_width_m,
                                "p_base": p_base,
                                "rect_points": g.rect_points,
                                "short_edge_points": g.short_edge_points,
                            })
                        t_pred2 = time.perf_counter()
                        yolo_ms = round((t_pred1 - t_pred0) * 1000.0, 2)
                        rayplane_ms = round((t_pred2 - t_pred1) * 1000.0, 3)
                    else:
                        t_syn0 = time.perf_counter()
                        raw_tubes = _generate_synthetic_tubes(table_z_m)
                        yolo_ms = 0.0
                        rayplane_ms = round((time.perf_counter() - t_syn0) * 1000.0, 3)

                    # Simple Left-to-Right Tube Numbering (#1, #2, #3...)
                    raw_tubes.sort(key=lambda t: t["center_px"][0])
                    for idx, t in enumerate(raw_tubes, start=1):
                        t["id"] = idx

                    with self.state.lock:
                        self.state.detected_tubes = raw_tubes
                        self.state.last_yolo_ms = yolo_ms
                        self.state.last_rayplane_ms = rayplane_ms

                # Annotate Frame
                display = color_bgr.copy()
                with self.state.lock:
                    status_text = self.state.status.upper()
                    detail_text = self.state.status_detail
                    is_exec = self.state.status in ("executing", "paused")
                    tubes_to_draw = list(self.state.detected_tubes) if not is_exec else []
                    queued_ids = [item["tube_id"] for item in self.state.queue]

                # Clean, compact, highly legible badge sizing (proportional and balanced)
                scale_ratio = display.shape[1] / 1280.0
                font_scale = max(0.60, 0.85 * scale_ratio)
                font_thick = 2
                box_thick = max(1, int(2.0 * scale_ratio))

                # Camera optical-center crosshair (matches Macro Center ray target at (K[0,2], K[1,2]))
                if K is not None and not is_exec:
                    opt_cx = int(round(float(K[0, 2])))
                    opt_cy = int(round(float(K[1, 2])))
                    if 0 <= opt_cx < display.shape[1] and 0 <= opt_cy < display.shape[0]:
                        arm_len = max(10, int(14 * scale_ratio))
                        cv2.line(display, (opt_cx - arm_len, opt_cy), (opt_cx + arm_len, opt_cy), (0, 255, 255), 1, cv2.LINE_AA)
                        cv2.line(display, (opt_cx, opt_cy - arm_len), (opt_cx, opt_cy + arm_len), (0, 255, 255), 1, cv2.LINE_AA)
                        cv2.circle(display, (opt_cx, opt_cy), max(2, int(2.5 * scale_ratio)), (0, 255, 255), -1, cv2.LINE_AA)

                # Overlay Tubes (when in live observation mode)
                for t in tubes_to_draw:
                    tid = t["id"]
                    x1, y1, x2, y2 = t["bbox_xyxy"]
                    cx, cy = t["center_px"]
                    is_queued = tid in queued_ids

                    # Tube bounding box
                    box_color = (0, 255, 255) if is_queued else (0, 255, 128)
                    cv2.rectangle(display, (x1, y1), (x2, y2), box_color, box_thick)

                    # Orientation polygon if available
                    if "rect_points" in t and t["rect_points"] is not None:
                        pts = np.round(t["rect_points"]).astype(np.int32)
                        cv2.polylines(display, [pts], True, (255, 200, 0), max(1, int(1.2 * scale_ratio)), cv2.LINE_AA)

                    # Grasp short-axis line + red center dot (matching utils/ordinary_grasp.draw_grasp in CLI scripts)
                    if "short_edge_points" in t and t["short_edge_points"] is not None:
                        se_pts = np.round(t["short_edge_points"]).astype(np.int32)
                        if se_pts.shape == (2, 2):
                            cv2.line(display, tuple(se_pts[0]), tuple(se_pts[1]), (255, 255, 255), max(2, int(2.5 * scale_ratio)), cv2.LINE_AA)
                    dot_r = max(4, int(5 * scale_ratio))
                    cv2.circle(display, (int(cx), int(cy)), dot_r, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.circle(display, (int(cx), int(cy)), dot_r, (255, 255, 255), 1, cv2.LINE_AA)

                    # Number Badge: #1, #2, #3...
                    if is_queued:
                        q_pos = queued_ids.index(tid) + 1
                        badge_text = f"#{tid} [Q{q_pos}]"
                        badge_bg = (0, 140, 255)       # Amber orange
                        border_color = (255, 255, 255)
                    else:
                        badge_text = f"#{tid}"
                        badge_bg = (200, 50, 0)        # Bold blue
                        border_color = (255, 255, 255)

                    (bw, bh), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
                    pad_x = max(6, int(8 * scale_ratio))
                    pad_y = max(4, int(5 * scale_ratio))
                    badge_w = bw + 2 * pad_x
                    badge_h = bh + 2 * pad_y
                    badge_x1 = max(2, cx - badge_w // 2)
                    badge_y1 = max(2, y1 - badge_h - max(3, int(4 * scale_ratio)))
                    badge_x2 = min(display.shape[1] - 2, badge_x1 + badge_w)
                    badge_y2 = badge_y1 + badge_h

                    # Filled badge with crisp border
                    cv2.rectangle(display, (badge_x1, badge_y1), (badge_x2, badge_y2), badge_bg, -1)
                    cv2.rectangle(display, (badge_x1, badge_y1), (badge_x2, badge_y2), border_color, 1)

                    text_x = badge_x1 + (badge_w - bw) // 2
                    text_y = badge_y1 + bh + pad_y - 1
                    cv2.putText(display, badge_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

                    # Coordinate tooltip with dark backing
                    p_b = t["p_base"]
                    coord_text = f"X:{p_b[0]:.2f} Y:{p_b[1]:.2f} Z:{p_b[2]:.2f}"
                    coord_scale = max(0.38, 0.46 * scale_ratio)
                    (cw, ch), _ = cv2.getTextSize(coord_text, cv2.FONT_HERSHEY_SIMPLEX, coord_scale, 1)
                    coord_y1 = min(display.shape[0] - ch - 8, y2 + max(4, int(5 * scale_ratio)))
                    cv2.rectangle(display, (x1, coord_y1 - 2), (x1 + cw + 6, coord_y1 + ch + 5), (15, 18, 24), -1)
                    cv2.rectangle(display, (x1, coord_y1 - 2), (x1 + cw + 6, coord_y1 + ch + 5), (60, 70, 90), 1)
                    cv2.putText(display, coord_text, (x1 + 3, coord_y1 + ch + 1), cv2.FONT_HERSHEY_SIMPLEX, coord_scale, (0, 255, 255) if is_queued else (220, 220, 220), 1, cv2.LINE_AA)

                # Top Status Pill Banner: Active in all states
                if self.state.status == "paused":
                    banner_color = (0, 215, 255)  # Amber gold / cyan during paused state
                    status_label = f"PAUSED | {detail_text}"
                elif is_exec:
                    banner_color = (0, 140, 255)  # Amber orange during execution
                    status_label = f"{status_text} | {detail_text}"
                else:
                    banner_color = (0, 180, 0) if not is_frozen else (0, 120, 255)
                    status_label = f"{status_text} | {len(tubes_to_draw)} tubes"

                banner_w = max(280, int(len(status_label) * 8.5 * scale_ratio) + 50)
                cv2.rectangle(display, (10, 10), (10 + banner_w, 42), (20, 24, 33), -1)
                cv2.rectangle(display, (10, 10), (10 + banner_w, 42), banner_color, 1)
                cv2.circle(display, (26, 26), 6, banner_color, -1)
                cv2.putText(display, status_label, (40, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)

                if is_frozen and not is_exec:
                    cv2.putText(display, f"[ {detail_text} ]", (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)

                # JPEG Encode - Continuous Live Stream
                ok, jpeg = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    jpeg_bytes = jpeg.tobytes()
                    with self.state.lock:
                        self.state.latest_jpeg = jpeg_bytes
                        if not is_frozen and not is_exec:
                            self.state.frozen_jpeg = jpeg_bytes
                        self.state.new_frame_event.set()

                time.sleep(0.01)

            except Exception as e:
                now = time.time()
                if now - last_err_time > 4.0:
                    last_err_time = now
                    self.state.log_error(f"Vision capture/inference error: {e}", exc=e, source="VisionWorker")
                time.sleep(0.05)

        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass


# ==============================================================================
# ROBOT EXECUTION WORKER
# ==============================================================================

class RobotWorker(threading.Thread):
    def __init__(self, state: SystemState) -> None:
        super().__init__(name="RobotWorker", daemon=True)
        self.state = state
        self.running = True
        self.abort_event = threading.Event()
        self.command_queue: collections.deque[tuple[str, Any]] = collections.deque()
        self.command_event = threading.Event()

    def submit(self, action: str, data: Any = None) -> None:
        self.command_queue.append((action, data))
        self.command_event.set()

    def resume_motion(self) -> None:
        """Immediately unblocks the robot worker if paused at a waypoint (bypasses command queue to avoid deadlock)."""
        self.state.pause_event.set()

    def _wait_waypoint_pause(self, prompt: str, label: str, idx: int, total: int) -> None:
        """Pause execution at current waypoint pose until operator clicks 'Resume' or hits Emergency Stop."""
        with self.state.lock:
            self.state.status = "paused"
            self.state.pause_prompt = prompt
            self.state.status_detail = prompt
            self.state.pause_event.clear()

        self.state.log(f"  [PAUSED] {prompt} -> Arm holding pose steady. Click 'Resume from Pause' to continue...")
        while not self.abort_event.is_set():
            if self.state.pause_event.wait(timeout=0.2):
                break

        if self.abort_event.is_set():
            raise ExecutionAborted("Emergency stop requested during pause.")

        with self.state.lock:
            self.state.status = "executing"
            self.state.status_detail = f"Grasping {label} ({idx}/{total})"
            self.state.pause_prompt = ""
        self.state.log("  Resumed motion. Continuing remaining waypoints...")

    def step_fixed_motion(self) -> None:
        """Unblocks Step-by-Step execution in Fixed Motion."""
        with self.state.lock:
            self.state.fixed_step_event.set()
        self.state.log("  [STEP] Next waypoint step triggered by operator...")

    def trigger_emergency_stop(self) -> None:
        """Immediately aborts any running robot execution and initiates emergency stop:
        Follows strictly: 1. STOP & FREEZE -> 2. HOLD 3s -> 3. RETURN HOME (ctrl.safe_home()) -> 4. DISABLE.
        """
        self.abort_event.set()
        self.state.pause_event.set()
        self.state.fixed_step_event.set()
        if hasattr(self.state, "rack_step_event"):
            self.state.rack_step_event.set()

        with self.state.lock:
            self.state.status = "executing"
            self.state.status_detail = "Emergency Stop: Aborting Execution"
            self.state.queue.clear()
            ctrl = self.state.controller
            driver = self.state.grasp_driver

        if ctrl is not None and hasattr(ctrl, "_stop_send"):
            try:
                ctrl._stop_send.set()
                if hasattr(ctrl, "rebotarm") and hasattr(ctrl.rebotarm, "get_current_arm_pos"):
                    q_cur = ctrl.rebotarm.get_current_arm_pos()
                    if q_cur is not None and len(q_cur) == getattr(ctrl, "_n", 6):
                        ctrl._q_target[:] = q_cur
            except Exception:
                pass

        if driver is not None and hasattr(driver, "_state_lock"):
            try:
                with driver._state_lock:
                    if getattr(driver, "_grasp_result", None) is None:
                        driver._grasp_result = False
                    driver._position_reached = True
            except Exception:
                pass

        # Clear any pending commands and enqueue emergency stop immediately
        self.command_queue.clear()
        self.command_queue.appendleft(("emergency_stop", None))
        self.command_event.set()

    def _execute_emergency_stop(self) -> None:
        """
        Executes emergency stop strictly in order:
        1. STOP: Running step halted, abort flag cleared for safe homing motion.
        2. FREEZE: Freeze at current position for 3 seconds with live countdown.
        3. RETURN HOME: Open gripper to Ready Open Width, safely home robot arm via ctrl.safe_home().
           Does NOT query config file (config only defines ready_pose, NOT home pose).
        4. DISABLE: Disable robot motors (torque released).
        """
        self.abort_event.clear()
        self.state.log_warning("[EMERGENCY STOP] Step 1/4: Execution stopped immediately.")

        with self.state.lock:
            self.state.status = "executing"
            self.state.status_detail = "Emergency Stop: Freezing at Current Position (3s)..."
            ctrl = self.state.controller
            driver = self.state.grasp_driver
            arm = self.state.arm
            is_en = self.state.robot_enabled
            dry = self.state.dry_run or arm is None
            ready_open_w = self.state.gripper_ready_open_m if self.state.gripper_ready_open_m is not None else GRIPPER_READY_OPEN_M
            gc = self.state.gravity_controller
            self.state.teach_mode_active = False
            self.state.gravity_controller = None

        if gc is not None and getattr(gc, "_running", False):
            try:
                gc.end()
            except Exception:
                pass

        # Step 2: Freeze at stopped position for 3.0 seconds
        self.state.log_warning("[EMERGENCY STOP] Step 2/4: Freezing at current position for 3 seconds...")
        is_mock = str(type(ctrl)).find("Mock") != -1 or str(type(arm)).find("Mock") != -1
        for remaining in (3, 2, 1):
            with self.state.lock:
                self.state.status_detail = f"Emergency Stop: Frozen at current position ({remaining}s remaining)..."
            if not dry and not is_mock:
                time.sleep(1.0)
            else:
                time.sleep(0.02)

        if not is_en and not dry:
            self.state.log_warning("[EMERGENCY STOP] Robot motors already disabled; holding safe stopped state.")
            with self.state.lock:
                self.state.status = "live"
                self.state.status_detail = "Emergency Stop: Robot Disabled"
            return

        # Step 3: RETURN HOME with gripper state open (calling ctrl.safe_home(), matching CV tab logic)
        self.state.log(f"[EMERGENCY STOP] Step 3/4: Opening gripper to Ready Open Width ({ready_open_w * 100:.1f} cm) and returning to Safe Home...")
        with self.state.lock:
            self.state.status_detail = "Emergency Stop: Returning Home (Gripper Opening)"

        if not dry:
            if driver is not None:
                try:
                    driver.open_gripper(distance_m=ready_open_w)
                except Exception as e:
                    self.state.log_warning(f"[EMERGENCY STOP] Gripper open note: {e}")

            try:
                if ctrl is not None and getattr(ctrl, "_running", False):
                    if hasattr(ctrl, "safe_home"):
                        self.state.log("[EMERGENCY STOP] Moving arm to Safe Home pose (joint zeros)...")
                        ctrl.safe_home()
                self.state.log_success("[EMERGENCY STOP] Arm returned to Safe Home.")
            except Exception as e:
                self.state.log_error(f"[EMERGENCY STOP] Safe home motion error: {e}")
        else:
            time.sleep(0.1)
            self.state.log_success(f"[EMERGENCY STOP] [Dry Run] Gripper opened to {ready_open_w * 100:.1f} cm and arm returned to Safe Home.")

        # Step 4: DISABLE robot motors
        self.state.log("[EMERGENCY STOP] Step 4/4: Disabling robot motors (torque released)...")
        with self.state.lock:
            self.state.status_detail = "Emergency Stop: Disabling Motors"

        if not dry and arm is not None:
            try:
                arm.disable_all()
                self.state.log_success("[EMERGENCY STOP] Robot hardware confirmed DISABLED (torque released).")
            except Exception as e:
                self.state.log_error(f"[EMERGENCY STOP] Failed to disable robot motors: {e}")
        else:
            self.state.log("[EMERGENCY STOP] Robot motors disabled (simulated).")

        with self.state.lock:
            self.state.robot_enabled = False
            self.state.teach_mode_active = False
            self.state.handeye_auto_running = False
            self.state.handeye_manual_running = False
            self.state.status = "live"
            self.state.status_detail = "Emergency Stop Complete: Arm Homed & Disabled"
        self.state.log_success("[EMERGENCY STOP] Emergency stop procedure complete.")

    def run(self) -> None:
        # Initialize Robot
        robot_cfg = self.state.cfg.get("robot", {})
        ready_cfg = robot_cfg.get("ready_pose", LOCAL_READY_POSE)
        cam_cfg = self.state.cfg.get("camera", {})

        if not self.state.dry_run:
            self.state.log("Connecting to reBotArm B601-DM hardware...")
            try:
                selected = selected_arm_config(robot_cfg.get("repo_root"))
                rebotarm = RebotArm()
                controller = RebotArmEndPose(rebotarm, dt=0.005, arm_control_mode=selected.controller_mode)
                grasp_driver = GraspDriver(
                    rebotarm,
                    controller,
                    gripper_config=robot_cfg.get("gripper"),
                    repo_root=robot_cfg.get("repo_root"),
                )
                grasp_driver.start()
                rebotarm.enable_all()
                with self.state.lock:
                    self.state.arm = rebotarm
                    self.state.controller = controller
                    self.state.grasp_driver = grasp_driver
                    self.state.robot_connected = True
                    self.state.robot_enabled = True
                self.state.log_success(f"Robot connected and enabled in {selected.controller_mode} mode (holding current pose).")
            except Exception as exc:
                self.state.log_error(f"Robot hardware connection failed: {exc}", exc=exc, source="RobotWorker")
                self.state.log_warning("Robot hardware unavailable; motors remain DISABLED.")
                with self.state.lock:
                    self.state.robot_connected = False
                    self.state.robot_enabled = False
        else:
            self.state.log("Running in Dry-Run Simulation mode.")
            with self.state.lock:
                self.state.robot_enabled = True

        # Load Hand-Eye Calibration
        cam_type = str(cam_cfg.get("type", "webcam")).lower()
        hand_eye_filename = self.state.cfg.get("calibration", {}).get("hand_eye_file", "hand_eye.npz")
        T_he, mode = load_hand_eye(PROJECT_ROOT, cam_type, hand_eye_filename)
        with self.state.lock:
            self.state.T_hand_eye = T_he
        if T_he is not None:
            self.state.log(f"Loaded Hand-Eye matrix from {hand_eye_filename} ({mode})")
        else:
            self.state.log("Hand-Eye calibration file not found; using identity.")

        last_hw_check = time.monotonic()
        try:
            while self.running:
                self.command_event.wait(timeout=0.1)

                # Continuous hardware health monitor (every 1.0s)
                now = time.monotonic()
                if now - last_hw_check > 1.0:
                    last_hw_check = now
                    with self.state.lock:
                        arm = self.state.arm
                        is_en = self.state.robot_enabled
                        dry = self.state.dry_run or arm is None

                    if not dry and arm is not None and is_en:
                        try:
                            unresponsive = []
                            for gname, group in getattr(arm, "groups", {}).items():
                                for jc in getattr(group, "_jcfgs", []):
                                    m = getattr(group, "_mm", {}).get(jc.name)
                                    if m is not None:
                                        st = m.get_state()
                                        if st is None or not np.all(np.isfinite([st.pos, st.vel, st.torq])):
                                            unresponsive.append(jc.name)
                                    else:
                                        unresponsive.append(jc.name)
                            if unresponsive:
                                with self.state.lock:
                                    self.state.robot_enabled = False
                                self.state.log_error(
                                    f"Hardware feedback lost for motor(s): {', '.join(unresponsive)}. Status marked DISABLED.",
                                    source="RobotMonitor",
                                )
                        except Exception as hw_err:
                            with self.state.lock:
                                self.state.robot_enabled = False
                            self.state.log_error(f"Hardware feedback monitoring error: {hw_err}", exc=hw_err, source="RobotMonitor")

                if not self.command_queue:
                    self.command_event.clear()
                    continue

                action, data = self.command_queue.popleft()

                # Block robot motions if robot is disabled or in teach mode
                if action in ("grasp_queue", "macro_center", "safe_home", "ready_pose", "test_gripper", "start_auto_handeye", "run_fixed_sequence", "step_fixed_motion", "rack_scan", "rack_execute", "step_rack_picking", "test_drop_slot"):
                    with self.state.lock:
                        if not self.state.robot_enabled:
                            self.state.log_warning("Robot disabled. Enable robot first.", source="RobotWorker")
                            if self.state.status == "frozen":
                                self.state.status = "live"
                                self.state.status_detail = "Live Camera Preview"
                            continue
                        if self.state.teach_mode_active or getattr(self.state, "handeye_manual_running", False):
                            self.state.log_warning("Teach/Manual Mode is active. Stop it before executing automated motions.", source="RobotWorker")
                            if self.state.status == "frozen":
                                self.state.status = "live"
                                self.state.status_detail = "Live Camera Preview"
                            continue

                try:
                    if action == "emergency_stop":
                        self._execute_emergency_stop()
                    elif action == "grasp_queue":
                        self._execute_queue()
                    elif action == "run_fixed_sequence":
                        self._execute_fixed_sequence(data or {})
                    elif action == "step_fixed_motion":
                        self.step_fixed_motion()
                    elif action == "rack_scan":
                        self._execute_rack_scan(
                            move_to_ready=bool((data or {}).get("move_to_ready", True)),
                            profile=(data or {}).get("profile", "rack"),
                        )
                    elif action == "rack_execute":
                        self._execute_rack_picking(data or {})
                    elif action == "step_rack_picking":
                        self.step_rack_picking()
                    elif action == "test_drop_slot":
                        self._execute_test_drop_slot(data or {})
                    elif action == "macro_center":
                        self._execute_macro_center(data)
                    elif action == "test_gripper":
                        self._execute_test_gripper(data)
                    elif action == "enable_robot":
                        self._execute_enable()
                    elif action == "disable_robot":
                        self._execute_disable()
                    elif action == "safe_home":
                        self._execute_safe_home()
                    elif action == "ready_pose":
                        self._execute_ready_pose()
                    elif action == "start_teach_mode":
                        self._execute_start_teach_mode()
                    elif action == "stop_teach_mode":
                        self._execute_stop_teach_mode()
                    elif action == "start_auto_handeye":
                        self._execute_start_auto_handeye()
                    elif action == "start_manual_handeye":
                        self._execute_start_manual_handeye()
                    elif action == "stop_manual_handeye":
                        self._execute_stop_manual_handeye()
                    elif action == "resume":
                        self.state.pause_event.set()
                    elif action == "unfreeze":
                        with self.state.lock:
                            self.state.status = "live"
                            self.state.status_detail = "Live Camera Preview"
                except ExecutionAborted as ea:
                    self.state.log_warning(f"[STOP] Action '{action}' interrupted by Emergency Stop: {ea}")
                except Exception as e:
                    self.state.log_error(f"Robot action '{action}' error: {e}", exc=e, source="RobotWorker")
                    with self.state.lock:
                        self.state.status = "live"
                        self.state.status_detail = f"Error during {action}"
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """Safely shuts down the robot worker and unconditionally disables physical motors (Ctrl+C / terminal exit)."""
        self.running = False
        self.command_event.set()

        with self.state.lock:
            arm = self.state.arm
            ctrl = self.state.controller
            driver = self.state.grasp_driver
            dry = self.state.dry_run or arm is None

        if not dry and arm is not None:
            self.state.log("Terminal shutdown detected: Disabling robot motors (torque released)...", source="Shutdown")
            print("[Shutdown] Disabling robot motors (torque release)...")
            try:
                if driver is not None and hasattr(driver, "stop"):
                    driver.stop()
            except Exception as e:
                self.state.log_warning(f"Error stopping grasp driver: {e}", source="Shutdown")

            try:
                if ctrl is not None and getattr(ctrl, "_running", False):
                    if hasattr(ctrl, "rebotarm") and hasattr(ctrl.rebotarm, "stop_control_loop"):
                        ctrl.rebotarm.stop_control_loop()
                    ctrl._running = False
            except Exception as e:
                self.state.log_warning(f"Error stopping controller control loop: {e}", source="Shutdown")

            try:
                arm.disable_all()
                self.state.log_success("Robot hardware confirmed DISABLED on shutdown.", source="Shutdown")
                print("[Shutdown] Robot hardware confirmed DISABLED.")
            except Exception as e:
                self.state.log_error(f"Failed to disable robot motors on shutdown: {e}", exc=e, source="Shutdown")
                print(f"[Shutdown] Error disabling motors: {e}")

            try:
                if hasattr(arm, "disconnect"):
                    arm.disconnect()
            except Exception as e:
                pass
        else:
            self.state.log("Robot disabled on shutdown (simulated).", source="Shutdown")

        with self.state.lock:
            self.state.robot_enabled = False
            self.state.robot_connected = False

    def _execute_enable(self) -> None:
        self.state.log("Sending enable command to robot motors...")
        with self.state.lock:
            arm = self.state.arm
            dry = self.state.dry_run or arm is None

        if not dry and arm is not None:
            try:
                # 1. Send enable command to motor controllers
                arm.enable_all()
                time.sleep(0.08)

                # 2. Query hardware feedback to verify motors actually responded and are active
                missing = []
                groups = getattr(arm, "groups", {})
                for gname, group in groups.items():
                    if hasattr(group, "_request_feedback"):
                        try:
                            group._request_feedback()
                        except Exception:
                            pass
                    for jc in getattr(group, "_jcfgs", []):
                        m = getattr(group, "_mm", {}).get(jc.name)
                        if m is not None:
                            try:
                                st = m.get_state()
                                if st is None or not np.all(np.isfinite([st.pos, st.vel, st.torq])):
                                    missing.append(jc.name)
                            except Exception:
                                missing.append(jc.name)
                        else:
                            missing.append(jc.name)

                if missing:
                    raise RuntimeError(
                        f"Motor feedback verification failed. Unresponsive joint(s): {', '.join(missing)}. "
                        "Check motor power supply, CAN bus wiring, and emergency stop."
                    )

                with self.state.lock:
                    self.state.robot_enabled = True
                self.state.log_success(f"Hardware feedback verified: Robot motors ENABLED (torque active on {len(arm.joint_names)} joints).")
            except Exception as e:
                with self.state.lock:
                    self.state.robot_enabled = False
                self.state.log_error(f"Robot hardware failed to enable: {e}", exc=e, source="RobotWorker")
        else:
            self.state.log("Robot motors enabled (simulated).")
            with self.state.lock:
                self.state.robot_enabled = True

    def _execute_disable(self) -> None:
        with self.state.lock:
            is_en = self.state.robot_enabled
            is_teach = self.state.teach_mode_active
            is_manual_he = getattr(self.state, "handeye_manual_running", False)
            is_auto_he = getattr(self.state, "handeye_auto_running", False)

        if is_auto_he:
            with self.state.lock:
                self.state.handeye_auto_running = False
        if is_manual_he:
            self.state.log("Exiting Hand-Eye Manual Mode and safe-homing arm before disabling motors for safety...")
            self._execute_stop_manual_handeye()
        elif is_teach:
            self.state.log("Exiting Teach Mode and safe-homing arm before disabling motors for safety...")
            self._execute_stop_teach_mode()
        elif is_en:
            self.state.log("Safe homing arm before disabling motors for safety...")
            self._execute_safe_home()

        self.state.log("Sending disable command to robot motors...")
        with self.state.lock:
            arm = self.state.arm
            dry = self.state.dry_run or arm is None

        if not dry and arm is not None:
            try:
                arm.disable_all()
                self.state.log_success("Robot hardware confirmed DISABLED (torque released).")
            except Exception as e:
                self.state.log_error(f"Failed to disable robot motors: {e}", exc=e, source="RobotWorker")
        else:
            self.state.log("Robot motors disabled (simulated).")

        with self.state.lock:
            self.state.robot_enabled = False
            self.state.teach_mode_active = False
            self.state.handeye_manual_running = False
            self.state.handeye_auto_running = False

    def _execute_queue(self) -> None:
        self.state.check_and_reload_if_modified()
        with self.state.lock:
            if not self.state.robot_enabled:
                self.state.log_warning("Robot disabled. Enable robot first.", source="RobotWorker")
                self.state.status = "live"
                return
            if not self.state.queue:
                self.state.log("Queue is empty; nothing to grasp.")
                self.state.status = "live"
                return
            # Freeze snapshot and lock targets
            self.state.status = "executing"
            self.state.status_detail = "Executing Picking Queue"
            items_to_pick = list(self.state.queue)
            approach_wps = copy.deepcopy(self.state.approach_waypoints)
            retreat_wps = copy.deepcopy(self.state.retreat_waypoints)
            detected_count_at_start = len(self.state.detected_tubes)

        ready_cfg = self.state.cfg.get("robot", {}).get("ready_pose", LOCAL_READY_POSE)
        total = len(items_to_pick)
        gp_cfg = self.state.cfg.get("grasp_pipeline", {}).get("grasp", {})
        insertion_depth = float(gp_cfg.get("insertion_depth_m", 0.0))
        grasp_z_offset = float(gp_cfg.get("grasp_z_offset_m", -0.02))
        self.state.log(f"Starting sequential execution of {total} queued tube(s)...")

        bench = getattr(self.state, "benchmark", None)
        bench_armed = bool(bench is not None and getattr(bench, "armed", False))
        batch_id = ""
        batch_seq = 0
        bench_area = "area_1"
        expected_tubes_snap = 4
        t_batch_start = time.perf_counter()
        completed_tubes = 0
        batch_aborted = False
        batch_error = False
        if bench_armed:
            try:
                batch_id, batch_seq, bench_area = bench.allocate_batch_id()
                expected_tubes_snap = int(bench.expected_tubes)
            except Exception as be:
                self.state.log_warning(f"[BENCHMARK] Could not allocate batch ID: {be}", source="Benchmark")
                bench_armed = False

        for idx, item in enumerate(items_to_pick, start=1):
            if self.abort_event.is_set():
                if bench_armed:
                    batch_aborted = True
                raise ExecutionAborted("Emergency stop requested before starting item.")
            label = item["label"]
            p_base = item["p_base"]
            jaw_width = item.get("jaw_width_m", 0.03)

            with self.state.lock:
                drop_enabled = bool(self.state.falcon_drop_rack.get("enabled", False))
                slot_avail = _next_available_drop_slot(self.state.falcon_drop_rack) if drop_enabled else None
            if drop_enabled and slot_avail is None:
                self.state.log_warning(
                    f"Stopping before {label} ({idx}/{total}): no empty enabled Falcon Drop Slots remaining. Reset slots before continuing.",
                    source="RobotWorker",
                )
                with self.state.lock:
                    self.state.status_detail = "Drop Rack Full (Reset Slots to Continue)"
                break

            with self.state.lock:
                self.state.status_detail = f"Grasping {label} ({idx}/{total})"

            xg = float(p_base[0]) + insertion_depth
            yg = float(p_base[1])
            zg = float(p_base[2]) + grasp_z_offset
            self.state.log(f"--- Picking {label} ({idx}/{total}): target=({xg:.3f}, {yg:.3f}, {zg:.3f}) [z_offset={grasp_z_offset*100:+.1f}cm] ---")
            rpy_cfg = getattr(self.state, "fixed_grasp_rpy", FIXED_GRASP_RPY)
            pg_cfg = getattr(self.state, "pregrasp_config", PREGRASP_OFFSET_BASE)

            rxg, ryg, rzg = float(rpy_cfg.get("roll", 0.0)), float(rpy_cfg.get("pitch", 0.0)), float(rpy_cfg.get("yaw", 0.0))
            xp = xg + float(pg_cfg.get("dx", 0.0))
            yp = yg + float(pg_cfg.get("dy", 0.0))
            zp = zg + float(pg_cfg.get("dz", 0.10))

            grasp_xyz = (xg, yg, zg)
            ctrl = self.state.controller
            driver = self.state.grasp_driver
            dry = self.state.dry_run or ctrl is None

            t_item_start = time.perf_counter()
            t_approach_s = 0.0
            t_pregrasp_s = 0.0
            t_plunge_s = 0.0
            t_close_s = 0.0
            t_retreat_s = 0.0
            t_ready_s = 0.0
            t_pause_wait_s = 0.0
            t_app_pause_s = 0.0
            t_ret_pause_s = 0.0
            grasp_stalled: Optional[bool] = None
            closed_width_mm: Optional[float] = None
            tube_outcome = "SUCCESS"
            tube_notes = ""

            try:
                # 1. Approach waypoints (if configured)
                t_app0 = time.perf_counter()
                for aw_idx, wp in enumerate(approach_wps, start=1):
                    if self.abort_event.is_set():
                        raise ExecutionAborted("Emergency stop requested during approach.")
                    if _is_pure_pause(wp):
                        prompt = wp.get("prompt", f"Paused at Approach WP #{aw_idx}") if isinstance(wp, dict) else f"Paused at Approach WP #{aw_idx}"
                        tp0 = time.perf_counter()
                        self._wait_waypoint_pause(prompt, label, idx, total)
                        dt_p = time.perf_counter() - tp0
                        t_pause_wait_s += dt_p
                        t_app_pause_s += dt_p
                        continue

                    wx, wy, wz, wr, wpitch, wyaw, wdur = _resolve_waypoint_pose(wp, grasp_xyz, rpy_cfg)
                    self.state.log(f"  Approach WP #{aw_idx}: ({wx:.3f}, {wy:.3f}, {wz:.3f})")
                    if not dry:
                        ctrl.move_to_traj(wx, wy, wz, wr, wpitch, wyaw, duration=wdur)
                        _wait_motion(ctrl, wdur, abort_event=self.abort_event)
                        _handle_waypoint_gripper(
                            driver,
                            wp.get("gripper"),
                            dry_run=dry,
                            ready_open_m=self.state.gripper_ready_open_m,
                            gripper_force=wp.get("gripper_force") if isinstance(wp, dict) else None,
                            gripper_open_m=wp.get("gripper_open_m") if isinstance(wp, dict) else None,
                        )
                    else:
                        if self.abort_event.wait(timeout=0.2):
                            raise ExecutionAborted("Emergency stop requested.")

                    if isinstance(wp, dict) and wp.get("pause", False):
                        prompt = wp.get("prompt", f"Paused at Approach WP #{aw_idx}")
                        tp0 = time.perf_counter()
                        self._wait_waypoint_pause(prompt, label, idx, total)
                        dt_p = time.perf_counter() - tp0
                        t_pause_wait_s += dt_p
                        t_app_pause_s += dt_p
                t_approach_s = max(0.0, (time.perf_counter() - t_app0) - t_app_pause_s)

                # 2. Pre-Grasp Hover
                if self.abort_event.is_set():
                    raise ExecutionAborted("Emergency stop requested before pregrasp.")
                if pg_cfg.get("enabled", True):
                    t_pg0 = time.perf_counter()
                    pre_dur = float(pg_cfg.get("duration", 5.0))
                    self.state.log(f"  Move to Pregrasp: ({xp:.3f}, {yp:.3f}, {zp:.3f})")
                    if not dry:
                        ctrl.move_to_traj(xp, yp, zp, rxg, ryg, rzg, duration=pre_dur)
                        _wait_motion(ctrl, pre_dur, abort_event=self.abort_event)
                    else:
                        if self.abort_event.wait(timeout=0.3):
                            raise ExecutionAborted("Emergency stop requested.")
                    t_pregrasp_s = time.perf_counter() - t_pg0

                # 3. Move to Grasp Target
                if self.abort_event.is_set():
                    raise ExecutionAborted("Emergency stop requested before grasp plunge.")
                t_pl0 = time.perf_counter()
                self.state.log(f"  Move to Grasp: ({xg:.3f}, {yg:.3f}, {zg:.3f})")
                if not dry:
                    ctrl.move_to_traj(xg, yg, zg, rxg, ryg, rzg, duration=GRASP_MOVE_DURATION)
                    _wait_motion(ctrl, GRASP_MOVE_DURATION, abort_event=self.abort_event)
                else:
                    if self.abort_event.wait(timeout=0.3):
                        raise ExecutionAborted("Emergency stop requested.")
                t_plunge_s = time.perf_counter() - t_pl0

                # 4. Close Gripper
                if self.abort_event.is_set():
                    raise ExecutionAborted("Emergency stop requested before gripper close.")
                t_cl0 = time.perf_counter()
                fixed_close = self.state.gripper_fixed_close_m
                close_offset = self.state.gripper_close_offset_m
                target_jaw = max(0.0, float(fixed_close)) if fixed_close is not None else max(0.0, jaw_width - close_offset)
                self.state.log(f"  Closing gripper on {label} (target: {target_jaw*100:.1f}cm)...")
                if not dry and driver is not None:
                    raw_grasp = driver.grasp(force=1.5)
                    if isinstance(raw_grasp, (bool, np.bool_)):
                        grasp_stalled = bool(raw_grasp)
                        if not grasp_stalled:
                            tube_outcome = "MISS_XY"
                    else:
                        grasp_stalled = True
                    try:
                        if hasattr(driver, "get_gripper_distance_m"):
                            dist_m = driver.get_gripper_distance_m()
                            if isinstance(dist_m, (int, float, np.floating)) and math.isfinite(float(dist_m)):
                                closed_width_mm = round(float(dist_m) * 1000.0, 2)
                    except Exception:
                        pass
                else:
                    if self.abort_event.wait(timeout=0.2):
                        raise ExecutionAborted("Emergency stop requested.")
                    grasp_stalled = True
                    closed_width_mm = round(float(target_jaw) * 1000.0, 2)
                t_close_s = time.perf_counter() - t_cl0

                # 5. Strict Retreat Waypoints (as configured, no extra open_gripper)
                if self.abort_event.is_set():
                    raise ExecutionAborted("Emergency stop requested before retreat waypoints.")
                t_ret0 = time.perf_counter()
                self.state.log("  Executing Retreat Waypoints...")
                for rw_idx, wp in enumerate(retreat_wps, start=1):
                    if self.abort_event.is_set():
                        raise ExecutionAborted("Emergency stop requested during retreat waypoints.")
                    if _is_pure_pause(wp):
                        prompt = wp.get("prompt", f"Paused at Retreat WP #{rw_idx}") if isinstance(wp, dict) else f"Paused at Retreat WP #{rw_idx}"
                        tp0 = time.perf_counter()
                        self._wait_waypoint_pause(prompt, label, idx, total)
                        dt_p = time.perf_counter() - tp0
                        t_pause_wait_s += dt_p
                        t_ret_pause_s += dt_p
                        continue

                    wx, wy, wz, wr, wpitch, wyaw, wdur = _resolve_waypoint_pose(wp, grasp_xyz, rpy_cfg)
                    self.state.log(f"  Retreat WP #{rw_idx}: ({wx:.3f}, {wy:.3f}, {wz:.3f})")
                    if not dry:
                        ctrl.move_to_traj(wx, wy, wz, wr, wpitch, wyaw, duration=wdur)
                        _wait_motion(ctrl, wdur, abort_event=self.abort_event)
                        _handle_waypoint_gripper(
                            driver,
                            wp.get("gripper"),
                            dry_run=dry,
                            ready_open_m=self.state.gripper_ready_open_m,
                            gripper_force=wp.get("gripper_force") if isinstance(wp, dict) else None,
                            gripper_open_m=wp.get("gripper_open_m") if isinstance(wp, dict) else None,
                        )
                    else:
                        if self.abort_event.wait(timeout=0.3):
                            raise ExecutionAborted("Emergency stop requested.")

                    if isinstance(wp, dict) and wp.get("pause", False):
                        prompt = wp.get("prompt", f"Paused at Retreat WP #{rw_idx}")
                        tp0 = time.perf_counter()
                        self._wait_waypoint_pause(prompt, label, idx, total)
                        dt_p = time.perf_counter() - tp0
                        t_pause_wait_s += dt_p
                        t_ret_pause_s += dt_p
                t_retreat_s = max(0.0, (time.perf_counter() - t_ret0) - t_ret_pause_s)

                # 5b. Falcon Drop Rack sequential vertical placement (if enabled)
                drop_executed = False
                with self.state.lock:
                    drop_cfg_snap = copy.deepcopy(self.state.falcon_drop_rack)
                if drop_cfg_snap.get("enabled", False):
                    if self.abort_event.is_set():
                        raise ExecutionAborted("Emergency stop requested before Drop Rack placement.")
                    avail = _next_available_drop_slot(drop_cfg_snap)
                    if avail is None:
                        raise RuntimeError("Falcon Drop Rack enabled but no empty slot available after retreat.")
                    slot_idx, slot_dict = avail
                    hover_dz = float(drop_cfg_snap.get("hover_dz_m", 0.06))
                    slot_name = str(slot_dict.get("name") or f"Slot {slot_idx + 1}")
                    with self.state.lock:
                        self.state.status_detail = f"Dropping {label} into {slot_name}"
                    self.state.log(f"  Falcon Drop Rack -> {slot_name} (hover +{hover_dz*1000:.0f}mm)...")
                    self._run_drop_slot_sequence(
                        ctrl=ctrl,
                        driver=driver,
                        dry=dry,
                        slot_dict=slot_dict,
                        hover_dz_m=hover_dz,
                        open_gripper=True,
                    )
                    with self.state.lock:
                        slots_live = self.state.falcon_drop_rack.get("slots", [])
                        if 0 <= slot_idx < len(slots_live):
                            slots_live[slot_idx]["occupied"] = True
                            self.state.save_waypoints_to_disk()
                    self.state.log_success(f"  Placed {label} into {slot_name}.")
                    drop_executed = True

                # 6. Return to Ready Pose (Approach Waypoint 0)
                if self.abort_event.is_set():
                    raise ExecutionAborted("Emergency stop requested before returning to ready pose.")
                t_rd0 = time.perf_counter()
                self.state.log("  Returning to Ready Pose...")
                _move_ready(ctrl, ready_cfg, grasp_driver=driver, open_at_ready=(not drop_executed), dry_run=dry, ready_open_m=self.state.gripper_ready_open_m, abort_event=self.abort_event)
                t_ready_s = time.perf_counter() - t_rd0
                completed_tubes += 1

                # Remove item from state queue
                with self.state.lock:
                    self.state.queue = [q for q in self.state.queue if q["queue_uid"] != item["queue_uid"]]

            except ExecutionAborted as ea:
                tube_outcome = "ABORTED"
                tube_notes = str(ea)
                batch_aborted = True
                self.state.log_warning(f"[STOP] Grasping aborted immediately by operator: {ea}")
                with self.state.lock:
                    self.state.queue.clear()
                raise
            except Exception as e:
                tube_outcome = "ERROR"
                tube_notes = str(e)
                batch_error = True
                self.state.log_error(f"Grasp execution aborted on {label}: {e}", exc=e, source="RobotWorker")
                break
            finally:
                if bench_armed:
                    t_item_total = time.perf_counter() - t_item_start
                    t_item_active = max(0.0, t_item_total - t_pause_wait_s)
                    try:
                        bbox = item.get("bbox_xyxy") or ["", "", "", ""]
                        cpx = item.get("center_px") or ["", ""]
                        bench.record_trial({
                            "area_id": bench_area,
                            "batch_id": batch_id,
                            "batch_seq": batch_seq,
                            "expected_tubes": expected_tubes_snap,
                            "detected_tubes": detected_count_at_start,
                            "tube_pos_in_batch": idx,
                            "tube_id": item.get("tube_id", idx),
                            "label": label,
                            "conf": item.get("conf", ""),
                            "bbox_x1": bbox[0] if len(bbox) >= 4 else "",
                            "bbox_y1": bbox[1] if len(bbox) >= 4 else "",
                            "bbox_x2": bbox[2] if len(bbox) >= 4 else "",
                            "bbox_y2": bbox[3] if len(bbox) >= 4 else "",
                            "center_px_x": cpx[0] if len(cpx) >= 2 else "",
                            "center_px_y": cpx[1] if len(cpx) >= 2 else "",
                            "p_base_x": round(float(p_base[0]), 5),
                            "p_base_y": round(float(p_base[1]), 5),
                            "p_base_z": round(float(p_base[2]), 5),
                            "jaw_width_mm": round(float(jaw_width) * 1000.0, 2) if jaw_width is not None else "",
                            "yolo_ms": item.get("yolo_ms", self.state.last_yolo_ms),
                            "rayplane_ms": item.get("rayplane_ms", self.state.last_rayplane_ms),
                            "t_approach_s": round(t_approach_s, 4),
                            "t_pregrasp_s": round(t_pregrasp_s, 4),
                            "t_plunge_s": round(t_plunge_s, 4),
                            "t_close_s": round(t_close_s, 4),
                            "t_retreat_s": round(t_retreat_s, 4),
                            "t_ready_s": round(t_ready_s, 4),
                            "t_pause_wait_s": round(t_pause_wait_s, 4),
                            "t_pick_total_s": round(t_item_total, 4),
                            "t_pick_active_s": round(t_item_active, 4),
                            "grasp_stalled": "" if grasp_stalled is None else str(bool(grasp_stalled)),
                            "closed_width_mm": "" if closed_width_mm is None else closed_width_mm,
                            "outcome": tube_outcome,
                            "notes": tube_notes,
                        })
                    except Exception as bench_ex:
                        self.state.log_warning(f"[BENCHMARK] Failed to log tube trial: {bench_ex}", source="Benchmark")

                if batch_aborted and bench_armed:
                    try:
                        t_batch_s = time.perf_counter() - t_batch_start
                        bench.record_batch(
                            {
                                "area_id": bench_area,
                                "batch_id": batch_id,
                                "batch_seq": batch_seq,
                                "expected_tubes": expected_tubes_snap,
                                "detected_tubes": detected_count_at_start,
                                "queued_tubes": total,
                                "completed_tubes": completed_tubes,
                                "batch_duration_s": round(t_batch_s, 4),
                                "throughput_tpm": round((completed_tubes / (t_batch_s / 60.0)) if t_batch_s > 0 else 0.0, 2),
                                "batch_status": "ABORTED",
                            },
                            backfill_t_batch_s=t_batch_s,
                        )
                    except Exception as bench_ex:
                        self.state.log_warning(f"[BENCHMARK] Failed to log aborted batch: {bench_ex}", source="Benchmark")

        if bench_armed and not batch_aborted:
            try:
                t_batch_s = time.perf_counter() - t_batch_start
                if not batch_error and expected_tubes_snap > detected_count_at_start:
                    miss_cnt = expected_tubes_snap - detected_count_at_start
                    for m_i in range(miss_cnt):
                        bench.record_trial({
                            "area_id": bench_area,
                            "batch_id": batch_id,
                            "batch_seq": batch_seq,
                            "expected_tubes": expected_tubes_snap,
                            "detected_tubes": detected_count_at_start,
                            "tube_pos_in_batch": total + 1 + m_i,
                            "tube_id": 0,
                            "label": "Missed Detection (Auto)",
                            "t_batch_s": round(t_batch_s, 4),
                            "outcome": "MISS_DETECT",
                            "notes": f"detected={detected_count_at_start} < expected={expected_tubes_snap}",
                        })
                b_status = "PARTIAL_ERROR" if batch_error else "COMPLETED"
                bench.record_batch(
                    {
                        "area_id": bench_area,
                        "batch_id": batch_id,
                        "batch_seq": batch_seq,
                        "expected_tubes": expected_tubes_snap,
                        "detected_tubes": detected_count_at_start,
                        "queued_tubes": total,
                        "completed_tubes": completed_tubes,
                        "batch_duration_s": round(t_batch_s, 4),
                        "throughput_tpm": round((completed_tubes / (t_batch_s / 60.0)) if t_batch_s > 0 else 0.0, 2),
                        "batch_status": b_status,
                    },
                    backfill_t_batch_s=t_batch_s,
                )
            except Exception as bench_ex:
                self.state.log_warning(f"[BENCHMARK] Failed to finalize batch log: {bench_ex}", source="Benchmark")

        with self.state.lock:
            self.state.status = "live"
            self.state.status_detail = "Live Camera Preview"
        if not self.state.queue:
            self.state.log_success("All queued grasps completed successfully!")

    def _run_drop_slot_sequence(
        self,
        ctrl: Any,
        driver: Any,
        dry: bool,
        slot_dict: dict[str, Any],
        hover_dz_m: float,
        open_gripper: bool = True,
    ) -> None:
        """Execute Joint-Space Pre-Drop -> Cartesian -Z Drop -> Open -> Cartesian +Z Retract."""
        x = float(slot_dict["x"])
        y = float(slot_dict["y"])
        z = float(slot_dict["z"])
        roll = float(slot_dict.get("roll", 0.0))
        pitch = float(slot_dict.get("pitch", 0.0))
        yaw = float(slot_dict.get("yaw", 0.0))
        dur = max(0.2, float(slot_dict.get("duration", 2.0)))
        desc_dur = max(0.2, float(slot_dict.get("descend_duration", 1.5)))
        open_m = float(slot_dict.get("open_mm", 55)) / 1000.0
        z_pre = round(z + max(0.0, float(hover_dz_m)), 4)

        # Resolve Pre-Drop joints for Joint-Space travel (fallback to Cartesian if IK unavailable)
        q_pre_arr: Optional[np.ndarray] = None
        if isinstance(slot_dict.get("joints_pre"), (list, tuple)) and len(slot_dict["joints_pre"]) == 6:
            cand = np.asarray(slot_dict["joints_pre"], dtype=np.float64)
            if np.all(np.isfinite(cand)):
                q_pre_arr = cand
        if q_pre_arr is None and not dry:
            try:
                _, q_pre_list = _resolve_drop_slot_ik(slot_dict, hover_dz_m, q_seed=slot_dict.get("joints_drop"), ctrl=ctrl)
                q_pre_arr = np.asarray(q_pre_list, dtype=np.float64)
            except Exception:
                q_pre_arr = None

        # 1. Pre-Drop Hover (Joint Space)
        self.state.log(f"    Drop Pre-Drop (+Z): ({x:.3f}, {y:.3f}, {z_pre:.3f}) [{dur:.1f}s]")
        if not dry:
            if q_pre_arr is not None:
                eff_dur = _move_joints_min_jerk(ctrl, q_pre_arr, duration=dur, abort_event=self.abort_event)
                _wait_motion(ctrl, eff_dur, abort_event=self.abort_event)
            else:
                ok_pre = ctrl.move_to_traj(x, y, z_pre, roll, pitch, yaw, duration=dur)
                if ok_pre is False:
                    raise RuntimeError("Cartesian fallback move to Drop Pre-Drop failed.")
                _wait_motion(ctrl, dur, abort_event=self.abort_event)
        else:
            if self.abort_event.wait(timeout=min(dur, 0.12)):
                raise ExecutionAborted("Emergency stop requested at Drop Pre-Drop.")

        if self.abort_event.is_set():
            raise ExecutionAborted("Emergency stop requested before Drop descend.")

        # 2. Cartesian -Z Descend (when hover_dz_m > 0)
        if hover_dz_m > 1e-6:
            self.state.log(f"    Drop Descend (-Z): ({x:.3f}, {y:.3f}, {z:.3f}) [{desc_dur:.1f}s]")
            if not dry:
                ok_d = ctrl.move_to_traj(x, y, z, roll, pitch, yaw, duration=desc_dur)
                if ok_d is False:
                    raise RuntimeError("Cartesian -Z descend to Drop pose failed.")
                _wait_motion(ctrl, desc_dur, abort_event=self.abort_event)
            else:
                if self.abort_event.wait(timeout=min(desc_dur, 0.12)):
                    raise ExecutionAborted("Emergency stop requested during Drop descend.")

        # 3. Open Gripper at Hole
        if open_gripper:
            self.state.log(f"    Drop Open Gripper ({round(open_m * 1000)} mm)")
            if not dry:
                _handle_waypoint_gripper(
                    driver, "open", dry_run=False,
                    ready_open_m=self.state.gripper_ready_open_m,
                    gripper_open_m=open_m,
                )
            else:
                if self.abort_event.wait(timeout=0.08):
                    raise ExecutionAborted("Emergency stop requested at Drop open.")
                _handle_waypoint_gripper(
                    driver, "open", dry_run=True,
                    ready_open_m=self.state.gripper_ready_open_m,
                    gripper_open_m=open_m,
                )

        if self.abort_event.is_set():
            raise ExecutionAborted("Emergency stop requested before Drop +Z retract.")

        # 4. Cartesian +Z Retract Back to Pre-Drop
        if hover_dz_m > 1e-6:
            self.state.log(f"    Drop Retract (+Z): ({x:.3f}, {y:.3f}, {z_pre:.3f}) [{desc_dur:.1f}s]")
            if not dry:
                ok_r = ctrl.move_to_traj(x, y, z_pre, roll, pitch, yaw, duration=desc_dur)
                if ok_r is False:
                    raise RuntimeError("Cartesian +Z retract from Drop pose failed.")
                _wait_motion(ctrl, desc_dur, abort_event=self.abort_event)
            else:
                if self.abort_event.wait(timeout=min(desc_dur, 0.12)):
                    raise ExecutionAborted("Emergency stop requested during Drop retract.")

    def _execute_test_drop_slot(self, options: dict[str, Any]) -> None:
        """Safely test one Drop Slot motion step (pre_drop, descend, retract) without gripping."""
        step = str((options or {}).get("step") or "pre_drop").strip().lower()
        if step not in ("pre_drop", "descend", "retract"):
            raise ValueError(f"Unsupported test_drop_slot step: {step!r}")
        idx = int((options or {}).get("index", -1))

        with self.state.lock:
            slots = self.state.falcon_drop_rack.get("slots", [])
            if not (0 <= idx < len(slots)):
                raise ValueError(f"Drop slot index {idx} out of range.")
            slot_dict = copy.deepcopy(slots[idx])
            hover_dz = float(self.state.falcon_drop_rack.get("hover_dz_m", 0.06))
            self.state.status = "executing"
            self.state.status_detail = f"Testing {slot_dict.get('name', f'Slot {idx + 1}')} ({step})"
            ctrl = self.state.controller
            dry = self.state.dry_run or ctrl is None

        self.abort_event.clear()
        x = float(slot_dict["x"])
        y = float(slot_dict["y"])
        z = float(slot_dict["z"])
        roll = float(slot_dict.get("roll", 0.0))
        pitch = float(slot_dict.get("pitch", 0.0))
        yaw = float(slot_dict.get("yaw", 0.0))
        dur = max(0.2, float(slot_dict.get("duration", 2.0)))
        desc_dur = max(0.2, float(slot_dict.get("descend_duration", 1.5)))
        z_pre = round(z + max(0.0, hover_dz), 4)
        slot_name = str(slot_dict.get("name") or f"Slot {idx + 1}")

        try:
            if step == "pre_drop":
                q_pre_arr: Optional[np.ndarray] = None
                if isinstance(slot_dict.get("joints_pre"), (list, tuple)) and len(slot_dict["joints_pre"]) == 6:
                    q_pre_arr = np.asarray(slot_dict["joints_pre"], dtype=np.float64)
                elif not dry:
                    _, q_pre_list = _resolve_drop_slot_ik(slot_dict, hover_dz, q_seed=slot_dict.get("joints_drop"), ctrl=ctrl)
                    q_pre_arr = np.asarray(q_pre_list, dtype=np.float64)
                self.state.log(f"[TEST SLOT] {slot_name}: Go Pre-Drop ({x:.3f}, {y:.3f}, {z_pre:.3f})")
                if not dry:
                    if q_pre_arr is not None:
                        eff = _move_joints_min_jerk(ctrl, q_pre_arr, duration=dur, abort_event=self.abort_event)
                        _wait_motion(ctrl, eff, abort_event=self.abort_event)
                    else:
                        ok = ctrl.move_to_traj(x, y, z_pre, roll, pitch, yaw, duration=dur)
                        if ok is False:
                            raise RuntimeError("Pre-Drop move failed.")
                        _wait_motion(ctrl, dur, abort_event=self.abort_event)
                else:
                    self.abort_event.wait(timeout=0.1)
            elif step == "descend":
                self.state.log(f"[TEST SLOT] {slot_name}: Descend -Z to Drop ({x:.3f}, {y:.3f}, {z:.3f})")
                if not dry:
                    ok = ctrl.move_to_traj(x, y, z, roll, pitch, yaw, duration=desc_dur)
                    if ok is False:
                        raise RuntimeError("Cartesian descend to Drop pose failed.")
                    _wait_motion(ctrl, desc_dur, abort_event=self.abort_event)
                else:
                    self.abort_event.wait(timeout=0.1)
            else:  # retract
                self.state.log(f"[TEST SLOT] {slot_name}: Retract +Z to Pre-Drop ({x:.3f}, {y:.3f}, {z_pre:.3f})")
                if not dry:
                    ok = ctrl.move_to_traj(x, y, z_pre, roll, pitch, yaw, duration=desc_dur)
                    if ok is False:
                        raise RuntimeError("Cartesian retract +Z failed.")
                    _wait_motion(ctrl, desc_dur, abort_event=self.abort_event)
                else:
                    self.abort_event.wait(timeout=0.1)
            self.state.log_success(f"[TEST SLOT] {slot_name} ({step}) complete.")
        finally:
            with self.state.lock:
                self.state.status = "live"
                self.state.status_detail = "Live Camera Preview"

    def _execute_macro_center(self, tube_id: Optional[int]) -> None:
        self.state.check_and_reload_if_modified()
        with self.state.lock:
            if not self.state.robot_enabled:
                self.state.log_warning("Robot disabled. Enable robot first.", source="RobotWorker")
                return
            tubes = list(self.state.detected_tubes)
            T_hand_eye = self.state.T_hand_eye
            cfg = self.state.cfg
            ctrl = self.state.controller

        target_tube = None
        if tube_id is not None:
            target_tube = next((t for t in tubes if t["id"] == tube_id), None)
        if target_tube is None and tubes:
            target_tube = tubes[0]

        if target_tube is None:
            self.state.log_warning("Macro Center: No tube found to center on.", source="RobotWorker")
            return

        obj_xy = (float(target_tube["p_base"][0]), float(target_tube["p_base"][1]))
        ready_cfg = cfg.get("robot", {}).get("ready_pose", LOCAL_READY_POSE)
        table_z_m = float(cfg.get("grasp_pipeline", {}).get("grasp", {}).get("table_z_m", 0.17))
        scan_z = float(ready_cfg.get("z", 0.28))
        scan_rpy = {"roll": float(ready_cfg.get("roll", 0.0)), "pitch": float(ready_cfg.get("pitch", 0.6)), "yaw": float(ready_cfg.get("yaw", 0.0))}

        if T_hand_eye is None:
            self.state.log_error("Macro Center: Hand-Eye matrix unavailable.", source="RobotWorker")
            return

        cx, cy, cz = _compute_camera_centering_tcp_pose(obj_xy, table_z_m, scan_z, scan_rpy, T_hand_eye, cfg)
        self.state.log(f"Macro Centering over Tube #{target_tube['id']}: TCP target=({cx:.3f}, {cy:.3f}, {cz:.3f})")

        try:
            if not self.state.dry_run and ctrl is not None:
                ctrl.move_to_traj(cx, cy, cz, scan_rpy["roll"], scan_rpy["pitch"], scan_rpy["yaw"], duration=3.0)
                _wait_motion(ctrl, 3.0, abort_event=self.abort_event)
            else:
                if self.abort_event.wait(timeout=0.5):
                    raise ExecutionAborted("Emergency stop requested during macro center.")
            self.state.log_success("Macro Centering complete.")
        except ExecutionAborted as ea:
            self.state.log_warning(f"[STOP] Macro Centering aborted by Emergency Stop: {ea}")
            raise
        except Exception as e:
            self.state.log_error(f"Macro Centering failed: {e}", exc=e, source="RobotWorker")

    def _execute_safe_home(self) -> None:
        self.state.check_and_reload_if_modified()
        with self.state.lock:
            if not self.state.robot_enabled:
                self.state.log_warning("Robot disabled. Enable robot first.", source="RobotWorker")
                return
            self.state.status = "executing"
            self.state.status_detail = "Safe Homing Arm"
        self.state.log("Initiating Safe Home...")

        ctrl = self.state.controller
        driver = self.state.grasp_driver
        dry = self.state.dry_run or ctrl is None

        if not dry:
            # 1. Release gripper first (like original fixed_path_grasp.py)
            try:
                if driver is not None:
                    self.state.log("Releasing gripper...")
                    driver.release_gripper()
            except Exception as e:
                self.state.log_warning(f"Gripper release note: {e}", source="RobotWorker")

            # 2. Smoothly home the arm using controller.safe_home()
            try:
                if ctrl is not None and getattr(ctrl, "_running", False):
                    if hasattr(ctrl, "safe_home"):
                        self.state.log("Moving arm to joint zero home pose...")
                        ctrl.safe_home()
                    else:
                        ready_cfg = self.state.cfg.get("robot", {}).get("ready_pose", LOCAL_READY_POSE)
                        _move_ready(ctrl, ready_cfg, grasp_driver=driver, open_at_ready=True, ready_open_m=self.state.gripper_ready_open_m)
                self.state.log_success("Safe Home complete. Arm is in safe home configuration.")
            except Exception as e:
                self.state.log_error(f"Safe home motion error: {e}", exc=e, source="RobotWorker")
        else:
            time.sleep(0.1)
            self.state.log_success("Safe Home complete (simulated).")

        with self.state.lock:
            self.state.status = "live"
            self.state.status_detail = "Live Camera Preview"

    def _execute_ready_pose(self) -> None:
        self.state.check_and_reload_if_modified()
        with self.state.lock:
            if not self.state.robot_enabled:
                self.state.log_warning("Robot disabled. Enable robot first.", source="RobotWorker")
                return
            self.state.status = "executing"
            self.state.status_detail = "Moving to Ready Pose"
            ready_cfg = self.state.cfg.get("robot", {}).get("ready_pose", LOCAL_READY_POSE)
            rx = float(ready_cfg.get("x", 0.35))
            ry = float(ready_cfg.get("y", 0.0))
            rz = float(ready_cfg.get("z", 0.28))
            rpitch = float(ready_cfg.get("pitch", 0.6))
            gripper_w = self.state.gripper_ready_open_m

        self.state.log(f"Moving arm to Ready Pose: (x={rx:.3f}, y={ry:.3f}, z={rz:.3f}, pitch={rpitch:.2f}, gripper={gripper_w*100:.1f}cm)...")

        ctrl = self.state.controller
        driver = self.state.grasp_driver
        dry = self.state.dry_run or ctrl is None

        try:
            _move_ready(ctrl, ready_cfg, grasp_driver=driver, open_at_ready=True, dry_run=dry, ready_open_m=gripper_w, abort_event=self.abort_event)
            self.state.log_success("Arm returned to Ready Pose.")
        except ExecutionAborted as ea:
            self.state.log_warning(f"[STOP] Ready Pose motion aborted by Emergency Stop: {ea}")
            raise
        except Exception as e:
            self.state.log_error(f"Ready pose motion failed: {e}", exc=e, source="RobotWorker")

        with self.state.lock:
            self.state.status = "live"
            self.state.status_detail = "Live Camera Preview"

    def _execute_test_gripper(self, target_width: Any) -> None:
        self.state.check_and_reload_if_modified()
        with self.state.lock:
            if not self.state.robot_enabled:
                self.state.log_warning("Robot disabled. Enable robot first.", source="RobotWorker")
                return
        driver = self.state.grasp_driver
        dry = self.state.dry_run or driver is None
        try:
            width = float(target_width) if target_width is not None else self.state.gripper_ready_open_m
        except (ValueError, TypeError):
            width = self.state.gripper_ready_open_m
        width = max(0.0, min(0.096, width))
        self.state.log(f"Setting gripper width to {width * 100:.1f} cm ({width:.3f} m)...")
        if not dry and driver is not None:
            try:
                driver.open_gripper(distance_m=width)
                self.state.log_success(f"Gripper width set to {width * 100:.1f} cm ({width:.3f} m).")
            except Exception as e:
                self.state.log_error(f"Failed to set gripper width: {e}", exc=e, source="RobotWorker")
        else:
            time.sleep(0.2)
            self.state.log_success(f"[Dry Run] Gripper width set to {width * 100:.1f} cm ({width:.3f} m).")

    def validate_fixed_sequence_feasibility(self, waypoints: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        """Pre-flight URDF limits, endpoint + transition-arc FK table boundary, and singularity validator."""
        if waypoints is None:
            with self.state.lock:
                waypoints = copy.deepcopy(self.state.fixed_waypoints)

        ctrl = self.state.controller
        results = []
        warnings: list[str] = []
        all_valid = True
        q_prev = np.zeros(6, dtype=np.float64)
        p_prev: Optional[np.ndarray] = None

        for idx, wp in enumerate(waypoints):
            motion_mode = _normalize_waypoint_motion_mode(wp.get("motion_mode"))
            settle_s = _clamp_finite_float(wp.get("settle_s"), 0.0, 0.0, 5.0, 2)
            q_wp, parse_err = _extract_fixed_joints(wp)
            if q_wp is None:
                all_valid = False
                results.append({
                    "index": idx + 1,
                    "motion_mode": motion_mode,
                    "settle_s": settle_s,
                    "joints": None,
                    "joints_deg": None,
                    "z_safe": False,
                    "arc_z_safe": False,
                    "limits_ok": False,
                    "reachable": False,
                    "near_singularity": False,
                    "error": parse_err,
                })
                continue

            fk_info = _compute_joint_fk_info(q_wp, ctrl=ctrl)
            cart = fk_info["cartesian"]
            z_safe = bool(fk_info["z_safe"])
            limits_ok = bool(fk_info["limits_ok"])
            p_cur = np.array([float(cart["x"]), float(cart["y"]), float(cart["z"])], dtype=np.float64)

            # Sample intermediate path to guard against collisions along either Cartesian line or joint-space arc
            arc_z_min = float(cart["z"])
            if motion_mode == "cartesian":
                if p_prev is not None:
                    for s_val in np.linspace(0.1, 0.9, 9):
                        p_mid = p_prev + (p_cur - p_prev) * float(s_val)
                        arc_z_min = min(arc_z_min, float(p_mid[2]))
            else:
                for s_val in np.linspace(0.1, 0.9, 9):
                    q_mid = q_prev + (q_wp - q_prev) * float(s_val)
                    mid_fk = _compute_joint_fk_info(q_mid, ctrl=ctrl)
                    arc_z_min = min(arc_z_min, float(mid_fk["cartesian"]["z"]))
            arc_z_safe = (arc_z_min >= 0.01)

            err_parts: list[str] = []
            if not limits_ok:
                err_parts.extend(fk_info["limit_errors"])
            if not z_safe:
                err_parts.append(f"FK Z={cart['z']:.3f}m is below table safety limit (0.010m)")
            elif not arc_z_safe:
                kind_lbl = "Cartesian transition line" if motion_mode == "cartesian" else "Joint-space transition arc"
                err_parts.append(
                    f"{kind_lbl} dips to Z={arc_z_min:.3f}m (< 0.010m). Add a higher hover waypoint."
                )

            err_msg = "; ".join(err_parts) if err_parts else None
            if err_msg is not None:
                all_valid = False

            sing_warn = None
            if fk_info["near_singularity"]:
                sing_warn = (
                    f"WP #{idx + 1} is near wrist singularity (|J5|={abs(float(q_wp[4])):.3f} rad"
                    + (f", sigma_min={fk_info['sigma_min']}" if fk_info["sigma_min"] is not None else "")
                    + "): Joint-Space playback works normally, but Cartesian Nudge dexterity is reduced."
                )
                warnings.append(sing_warn)
            if fk_info["near_limit_warnings"]:
                warnings.append(f"WP #{idx + 1}: {', '.join(fk_info['near_limit_warnings'])}")

            results.append({
                "index": idx + 1,
                "motion_mode": motion_mode,
                "settle_s": settle_s,
                "joints": [round(float(v), 5) for v in q_wp],
                "joints_deg": [round(float(np.degrees(v)), 2) for v in q_wp],
                "cartesian": cart,
                "z_safe": z_safe,
                "arc_z_safe": arc_z_safe,
                "arc_z_min": round(arc_z_min, 4),
                "limits_ok": limits_ok,
                "reachable": limits_ok and z_safe and arc_z_safe,
                "near_singularity": fk_info["near_singularity"],
                "sigma_min": fk_info["sigma_min"],
                "singularity_warning": sing_warn,
                "error": err_msg,
            })
            q_prev = q_wp
            p_prev = p_cur

        return {
            "all_valid": all_valid,
            "count": len(waypoints),
            "details": results,
            "warnings": warnings,
        }

    def _execute_fixed_sequence(self, options: dict[str, Any]) -> None:
        """Executes the fixed Joint-Space sequence without computer vision or runtime IK."""
        self.state.check_and_reload_if_modified()
        with self.state.lock:
            if not self.state.robot_enabled:
                self.state.log_warning("Robot disabled. Enable robot first.", source="RobotWorker")
                return
            wps = copy.deepcopy(self.state.fixed_waypoints)
            self.state.status = "executing"
            self.state.status_detail = "Fixed Motion: Starting Execution"

        if not wps:
            self.state.log_warning("[FIXED MOTION] No waypoints in Fixed Sequence.", source="RobotWorker")
            with self.state.lock:
                self.state.status = "live"
                self.state.status_detail = "Fixed Motion: Sequence Empty"
            return

        mode = options.get("mode", "single")
        repeat_count = int(options.get("repeat_count", 1)) if mode == "repeat" else 1
        continuous = (mode == "loop")
        inter_cycle_delay = float(options.get("inter_cycle_delay_s", 1.0))
        is_step = (mode == "step")

        ctrl = self.state.controller
        driver = self.state.grasp_driver
        dry = self.state.dry_run or ctrl is None
        total_wps = len(wps)

        # Pre-validate entire sequence before moving arm
        preflight = self.validate_fixed_sequence_feasibility(wps)
        for warn in preflight.get("warnings", []):
            self.state.log_warning(f"[FIXED MOTION] {warn}", source="FixedMotion")
        if not preflight.get("all_valid", False):
            bad = next((d for d in preflight.get("details", []) if d.get("error")), None)
            err_reason = bad["error"] if bad else "Fixed sequence failed pre-flight validation."
            err_idx = bad["index"] if bad else 1
            self.state.log_error(f"[FIXED MOTION] Waypoint #{err_idx} invalid: {err_reason}. Halting.", source="FixedMotion")
            with self.state.lock:
                self.state.status = "live"
                self.state.status_detail = f"Fixed Motion failed WP #{err_idx}: {err_reason}"
            return

        cycle = 0
        self.abort_event.clear()
        self.state.fixed_step_event.clear()

        self.state.log(f"[FIXED MOTION] Starting Joint-Space Fixed Motion ({mode.upper()} mode, {total_wps} waypoints)...")

        try:
            while continuous or cycle < repeat_count:
                if self.abort_event.is_set():
                    raise ExecutionAborted("Emergency stop requested.")

                cycle += 1
                with self.state.lock:
                    self.state.fixed_current_cycle = cycle

                cycle_str = f"Cycle {cycle}" + (f"/{repeat_count}" if mode == "repeat" else "")
                self.state.log(f"[FIXED MOTION] --- {cycle_str} ({total_wps} waypoints) ---")

                for wp_idx, wp in enumerate(wps):
                    if self.abort_event.is_set():
                        raise ExecutionAborted("Emergency stop requested.")

                    with self.state.lock:
                        self.state.fixed_current_wp_idx = wp_idx

                    q_target, parse_err = _extract_fixed_joints(wp)
                    if q_target is None:
                        raise ValueError(f"Waypoint #{wp_idx + 1}: {parse_err}")

                    fk_info = _compute_joint_fk_info(q_target, ctrl=ctrl)
                    cart = fk_info["cartesian"]
                    wx, wy, wz = cart["x"], cart["y"], cart["z"]
                    q_deg_str = ", ".join(f"{np.degrees(v):.1f}°" for v in q_target)

                    wdur = float(wp.get("duration", 2.0))
                    if not math.isfinite(wdur) or wdur <= 0.0:
                        wdur = 2.0
                    grip_act = wp.get("gripper")
                    grip_force = wp.get("gripper_force")
                    grip_open_m = wp.get("gripper_open_m")

                    # Step mode handling: wait for operator to trigger next step
                    if is_step:
                        self.state.fixed_step_event.clear()
                        with self.state.lock:
                            self.state.status = "waiting_step"
                            self.state.status_detail = (
                                f"Step Mode: Waiting for Next Step -> WP #{wp_idx + 1}/{total_wps} "
                                f"(FK: {wx:.3f}, {wy:.3f}, {wz:.3f})"
                            )
                        self.state.log(f"[FIXED MOTION] [STEP] Waiting user trigger for WP #{wp_idx + 1}/{total_wps}...")
                        while not self.state.fixed_step_event.is_set():
                            if self.abort_event.wait(timeout=0.1):
                                raise ExecutionAborted("Emergency stop requested.")

                        with self.state.lock:
                            self.state.status = "executing"
                            self.state.status_detail = (
                                f"Step Mode: Executing WP #{wp_idx + 1}/{total_wps} "
                                f"(FK: {wx:.3f}, {wy:.3f}, {wz:.3f}) [Duration: {wdur:.1f}s]"
                            )
                    else:
                        with self.state.lock:
                            self.state.status = "executing"
                            self.state.status_detail = (
                                f"Fixed Motion: {cycle_str} - Executing WP #{wp_idx + 1}/{total_wps} "
                                f"(FK: {wx:.3f}, {wy:.3f}, {wz:.3f})"
                            )

                    if not fk_info["z_safe"]:
                        self.state.log_error(
                            f"[FIXED MOTION] Waypoint #{wp_idx + 1} FK Z ({wz:.3f}m) penetrates table boundary (min 0.010m). Halting.",
                            source="FixedMotion",
                        )
                        raise ValueError(f"Waypoint #{wp_idx + 1} FK Z={wz:.3f}m below table limit")

                    self.state.log(
                        f"  WP #{wp_idx + 1}/{total_wps}: joints=[{q_deg_str}] (FK: {wx:.3f}, {wy:.3f}, {wz:.3f}), "
                        f"dur={wdur:.1f}s, gripper={grip_act}"
                    )

                    if not dry:
                        eff_dur = _move_joints_min_jerk(ctrl, q_target, duration=wdur, abort_event=self.abort_event)
                        _wait_motion(ctrl, eff_dur, abort_event=self.abort_event)
                        _handle_waypoint_gripper(
                            driver,
                            grip_act,
                            dry_run=dry,
                            ready_open_m=self.state.gripper_ready_open_m,
                            gripper_force=grip_force,
                            gripper_open_m=grip_open_m,
                        )
                    else:
                        if self.abort_event.wait(timeout=min(wdur, 0.2)):
                            raise ExecutionAborted("Emergency stop requested.")
                        _handle_waypoint_gripper(
                            driver,
                            grip_act,
                            dry_run=dry,
                            ready_open_m=self.state.gripper_ready_open_m,
                            gripper_force=grip_force,
                            gripper_open_m=grip_open_m,
                        )

                # Inter-cycle delay for multi-cycle execution (uses abort_event for 0ms E-stop reaction)
                if (continuous or cycle < repeat_count) and inter_cycle_delay > 0:
                    with self.state.lock:
                        self.state.status_detail = f"Fixed Motion: Inter-cycle delay ({inter_cycle_delay:.1f}s)..."
                    self.state.log(f"[FIXED MOTION] Inter-cycle delay: {inter_cycle_delay:.1f}s...")
                    if self.abort_event.wait(timeout=inter_cycle_delay):
                        raise ExecutionAborted("Emergency stop requested during inter-cycle delay.")

            if self.abort_event.is_set():
                raise ExecutionAborted("Emergency stop requested before returning to Safe Home.")

            # Always return arm smoothly to Safe Home after completing all waypoints/cycles
            with self.state.lock:
                self.state.status_detail = "Fixed Motion: Returning to Safe Home..."
            self.state.log("[FIXED MOTION] All waypoints finished. Returning arm smoothly to Safe Home...")
            if not dry and ctrl is not None:
                if callable(getattr(ctrl, "safe_home", None)):
                    ctrl.safe_home()
                else:
                    n_raw = getattr(ctrl, "_n", 6)
                    n_arm = int(n_raw) if isinstance(n_raw, (int, np.integer)) else 6
                    homing_dur = _move_joints_min_jerk(
                        ctrl,
                        np.zeros(n_arm, dtype=np.float64),
                        duration=2.5,
                        abort_event=self.abort_event,
                        max_joint_vel_rps=0.5,
                    )
                    _wait_motion(ctrl, homing_dur, abort_event=self.abort_event)
                if self.abort_event.is_set():
                    raise ExecutionAborted("Emergency stop requested during Safe Home return.")
            else:
                if self.abort_event.wait(timeout=0.1):
                    raise ExecutionAborted("Emergency stop requested during Safe Home return.")

            self.state.log_success(
                f"[FIXED MOTION] Sequence completed successfully ({cycle} cycle(s), {total_wps} waypoints) and returned to Safe Home."
            )
            with self.state.lock:
                self.state.status = "live"
                self.state.status_detail = f"Fixed Motion: Completed successfully ({cycle} cycle(s), {total_wps} waypoints) - Safe Home"

        except ExecutionAborted as ea:
            self.state.log_warning(f"[STOP] Fixed Motion aborted: {ea}")
            raise
        except Exception as e:
            self.state.log_error(f"Fixed Motion execution failed: {e}", exc=e, source="FixedMotion")
            with self.state.lock:
                self.state.status = "live"
                self.state.status_detail = f"Fixed Motion Error: {e}"

    def step_rack_picking(self) -> None:
        """Advance one step in Rack Picking Step Mode."""
        if hasattr(self.state, "rack_step_event"):
            self.state.rack_step_event.set()

    def _wait_rack_step(self, prompt: str) -> None:
        self.state.rack_step_event.clear()
        with self.state.lock:
            self.state.status = "waiting_step"
            self.state.status_detail = prompt
        self.state.log(f"[STEP] {prompt}")
        while not self.state.rack_step_event.is_set():
            if self.abort_event.wait(timeout=0.1):
                raise ExecutionAborted("Emergency stop requested during step wait.")

    def _detect_rack_marker_sample(
        self,
        detector: ArUcoDetector,
        T_hand_eye: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Detect marker from latest frame and convert its 3D center into robot base coordinates."""
        with self.state.lock:
            frame = self.state.latest_raw_frame.copy() if self.state.latest_raw_frame is not None else None
            K = self.state.live_camera_K.copy() if self.state.live_camera_K is not None else None
            D = self.state.live_camera_D.copy() if self.state.live_camera_D is not None else np.zeros((1, 5), dtype=np.float64)
            driver = self.state.grasp_driver
            dry = self.state.dry_run
            cfg = self.state.cfg
            force_real = bool(getattr(self.state, "_rack_force_real_detect", False))

        if frame is None:
            if not dry or force_real:
                return None
            frame = _generate_synthetic_bench_frame()
        if K is None:
            K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        T_c2b = _cam_to_base(T_hand_eye, driver, cfg, dry_run=dry)
        pose = detector.detect(frame, K, D)
        if pose is None:
            if dry and not force_real:
                T_target_b = np.eye(4, dtype=np.float64)
                T_target_b[:3, 3] = [0.333, 0.170, 0.270]
                T_synth = np.linalg.inv(T_c2b) @ T_target_b
                pose = MarkerPose(id=int(getattr(detector, "_tid", 0) or 0), T_marker2cam=T_synth)
            else:
                return None

        T_m2b = T_c2b @ pose.T_marker2cam
        p_b = np.asarray(T_m2b[:3, 3], dtype=np.float64)
        if p_b.shape != (3,) or not np.all(np.isfinite(p_b)):
            return None
        return p_b

    def _execute_rack_scan(
        self,
        move_to_ready: bool = True,
        standalone: bool = True,
        profile: str = "rack",
    ) -> list[float]:
        """Move to Scan Ready Pose, average AprilTag 36h11 detections, and pre-compute Option B floor plan."""
        pmeta = _rack_profile_meta(profile)
        ltag = pmeta["log_tag"]
        spfx = pmeta["status_prefix"]
        with self.state.lock:
            ctrl = self.state.controller
            dry = self.state.dry_run or ctrl is None
            rack_cfg = copy.deepcopy(getattr(self.state, pmeta["cfg_attr"]))
            T_he = self.state.T_hand_eye
            cfg = self.state.cfg

        if T_he is None:
            cam_type = str(cfg.get("camera", {}).get("type", "webcam")).lower()
            he_file = cfg.get("calibration", {}).get("hand_eye_file", "hand_eye.npz")
            T_he, _ = load_hand_eye(PROJECT_ROOT, cam_type, he_file)
            if T_he is not None:
                with self.state.lock:
                    self.state.T_hand_eye = T_he
        if T_he is None:
            raise RuntimeError("Hand-Eye calibration matrix is missing; calibrate or load hand_eye file before scanning rack.")

        self.abort_event.clear()
        with self.state.lock:
            self.state.status = "executing"
            self.state.status_detail = f"{spfx}: Moving to Scan Ready Pose..."

        if move_to_ready:
            scan_pose = rack_cfg.get(
                "scan_ready_pose",
                _default_rack_picking_config(cfg, default_marker_id=pmeta["default_marker_id"])["scan_ready_pose"],
            )
            self.state.log(
                f"{ltag} Moving to Scan Ready Pose ({scan_pose['x']:.3f}, {scan_pose['y']:.3f}, {scan_pose['z']:.3f})..."
            )
            _move_ready(
                ctrl,
                scan_pose,
                grasp_driver=None,
                open_at_ready=False,
                dry_run=dry,
                abort_event=self.abort_event,
            )
            if self.abort_event.wait(timeout=0.25 if not dry else 0.02):
                raise ExecutionAborted("Emergency stop requested during scan settle.")

        m_cfg = rack_cfg.get("marker", {})
        avg_frames = max(1, int(m_cfg.get("avg_frames", 8)))
        m_id = int(m_cfg.get("marker_id", pmeta["default_marker_id"]))
        detector = ArUcoDetector(
            marker_length_m=float(m_cfg.get("size_m", 0.020)),
            aruco_dict_id=int(m_cfg.get("dict_id", 20)),
            target_marker_id=m_id,
        )

        with self.state.lock:
            self.state.status_detail = f"{spfx}: Scanning AprilTag #{m_id} ({avg_frames} frames)..."

        samples: list[np.ndarray] = []
        deadline = time.monotonic() + (1.0 if dry else 4.0)
        while len(samples) < avg_frames and time.monotonic() < deadline:
            if self.abort_event.is_set():
                raise ExecutionAborted("Emergency stop requested while scanning AprilTag.")
            self.state.new_frame_event.wait(timeout=0.05 if dry else 0.15)
            self.state.new_frame_event.clear()
            pt = self._detect_rack_marker_sample(detector, T_he)
            if pt is not None:
                samples.append(pt)
            if dry:
                time.sleep(0.01)

        if not samples:
            with self.state.lock:
                setattr(self.state, pmeta["detected_attr"], False)
                setattr(self.state, pmeta["xyz_attr"], None)
                setattr(self.state, pmeta["floors_attr"], None)
            raise RuntimeError(
                f"AprilTag 36h11 ID {m_id} ({round(float(m_cfg.get('size_m', 0.02)) * 1000):.0f}mm) not detected within timeout."
            )

        med = np.median(np.vstack(samples), axis=0)
        marker_xyz = [round(float(med[0]), 4), round(float(med[1]), 4), round(float(med[2]), 4)]
        plan = _compute_rack_floor_plan(marker_xyz, rack_cfg, ctrl=ctrl)

        with self.state.lock:
            setattr(self.state, pmeta["detected_attr"], True)
            setattr(self.state, pmeta["xyz_attr"], marker_xyz)
            setattr(self.state, pmeta["floors_attr"], plan)
            if standalone:
                self.state.status = "live"
                self.state.status_detail = f"{spfx}: Marker Scanned at ({marker_xyz[0]:.3f}, {marker_xyz[1]:.3f}, {marker_xyz[2]:.3f})"

        self.state.log_success(
            f"{ltag} Scanned AprilTag #{m_id} over {len(samples)} frame(s): "
            f"Base=({marker_xyz[0]:.4f}, {marker_xyz[1]:.4f}, {marker_xyz[2]:.4f})"
        )
        return marker_xyz

    def _execute_rack_picking(self, options: dict[str, Any]) -> None:
        """Execute Option B Rack/Well-Plate Picking: Pregrasp -> Grasp(+X) -> Lift(+Z) -> Retreat(-X) -> Post-Retreat."""
        pmeta = _rack_profile_meta(options.get("profile", "rack"))
        ltag = pmeta["log_tag"]
        spfx = pmeta["status_prefix"]
        with self.state.lock:
            ctrl = self.state.controller
            driver = self.state.grasp_driver
            dry = self.state.dry_run or ctrl is None
            rack_cfg = copy.deepcopy(getattr(self.state, pmeta["cfg_attr"]))
            cfg = self.state.cfg
            raw_cached = getattr(self.state, pmeta["xyz_attr"], None)
            cached_xyz = list(raw_cached) if raw_cached is not None else None

        mode = str(options.get("mode", "all")).lower()
        is_step = (mode == "step")
        scan_first = bool(options.get("scan_first", True))
        raw_indices = options.get("floor_indices")
        floor_indices = [int(i) for i in raw_indices] if isinstance(raw_indices, list) and len(raw_indices) > 0 else None

        self.abort_event.clear()
        self.state.rack_step_event.clear()

        try:
            # 1. Scan AprilTag (or reuse validated scan if explicitly requested)
            if scan_first or cached_xyz is None:
                marker_xyz = self._execute_rack_scan(move_to_ready=True, standalone=False, profile=pmeta["profile"])
            else:
                marker_xyz = cached_xyz

            if self.abort_event.is_set():
                raise ExecutionAborted(f"Emergency stop requested after {spfx} scan.")

            # 2. Pre-flight Seeded IK validation for all selected floors
            plan = _compute_rack_floor_plan(marker_xyz, rack_cfg, ctrl=ctrl, floor_indices=floor_indices)
            with self.state.lock:
                setattr(self.state, pmeta["floors_attr"], plan)

            selected_floors = [f for f in plan["floors"] if f.get("selected")]
            if not selected_floors:
                raise ValueError(f"No enabled/selected floors to pick in {spfx} configuration.")
            if not plan.get("all_selected_valid", False):
                bad = next((f for f in selected_floors if not f.get("valid")), None)
                reason = bad["error"] if bad and bad.get("error") else "Floor IK pre-flight failed."
                fname = bad["name"] if bad else "Selected floor"
                raise ValueError(f"Pre-flight check failed on {fname}: {reason}")

            # 3. Pre-flight validation for Post-Retreat Waypoints (Dish + optional Lid queue)
            two_stage = bool(rack_cfg.get("two_stage_mode", False))
            seq_order = str(rack_cfg.get("sequence_order", "per_floor") or "per_floor").strip().lower()
            stages = _build_rack_stage_sequence(selected_floors, two_stage=two_stage, sequence_order=seq_order)
            has_lid_stage = any(sk == "lid" for _, sk in stages)

            post_retreat = copy.deepcopy(rack_cfg.get("post_retreat_waypoints", []))
            if not post_retreat:
                raise ValueError(
                    "Post-Retreat Waypoints list is empty. Add transfer/place waypoints before starting so items are not held mid-air."
                )
            pr_check = self.validate_fixed_sequence_feasibility(post_retreat)
            if not pr_check.get("all_valid", False):
                bad_pr = next((d for d in pr_check.get("details", []) if d.get("error")), None)
                pr_err = bad_pr["error"] if bad_pr else "Post-Retreat Waypoint validation failed."
                pr_idx = bad_pr["index"] if bad_pr else 1
                raise ValueError(f"Post-Retreat WP #{pr_idx} invalid: {pr_err}")

            lid_post_retreat = copy.deepcopy(rack_cfg.get("lid_post_retreat_waypoints", []))
            if has_lid_stage:
                if not lid_post_retreat:
                    raise ValueError(
                        "Lid Post-Retreat Waypoints list is empty. Add lid-drop waypoints or uncheck 'Pick Lid' before running."
                    )
                lpr_check = self.validate_fixed_sequence_feasibility(lid_post_retreat)
                if not lpr_check.get("all_valid", False):
                    bad_lpr = next((d for d in lpr_check.get("details", []) if d.get("error")), None)
                    lpr_err = bad_lpr["error"] if bad_lpr else "Lid Post-Retreat Waypoint validation failed."
                    lpr_idx = bad_lpr["index"] if bad_lpr else 1
                    raise ValueError(f"Lid Post-Retreat WP #{lpr_idx} invalid: {lpr_err}")

            dish_params = _resolve_rack_stage_params(rack_cfg, "dish")
            dur = rack_cfg.get("durations", {})
            t_to_pre = float(dur.get("move_to_pregrasp_s", 2.5))
            t_in = float(dur.get("slide_in_s", 1.8))
            t_lift = float(dur.get("lift_z_s", 0.8))
            t_out = float(dur.get("slide_out_s", 1.8))

            self.state.log(
                f"{ltag} Starting Option B execution ({mode.upper()}, order={seq_order if two_stage else 'single'}) "
                f"for {len(selected_floors)} floor(s) ({len(stages)} stage(s)), "
                f"open={round(dish_params['open_m'] * 1000)}mm, force={dish_params['close_force_nm']:.2f}Nm, "
                f"lift={round(dish_params['lift_z_m'] * 1000)}mm..."
            )

            for fl, stage_kind in stages:
                if self.abort_event.is_set():
                    raise ExecutionAborted("Emergency stop requested before floor execution.")

                is_lid = (stage_kind == "lid")
                pose_src = fl["lid_plan"] if (is_lid and isinstance(fl.get("lid_plan"), dict)) else fl
                fname = (
                    f"{fl['name']} [LID]"
                    if (two_stage and is_lid)
                    else (f"{fl['name']} [DISH]" if two_stage else fl["name"])
                )
                stage_params = _resolve_rack_stage_params(rack_cfg, stage_kind)
                open_m = stage_params["open_m"]
                close_force_nm = stage_params["close_force_nm"]
                lift_z = stage_params["lift_z_m"]
                has_lift = lift_z > 1e-6
                n_steps = 5 if has_lift else 4
                ret_step = 4 if has_lift else 3
                pr_step = 5 if has_lift else 4
                stage_pr = lid_post_retreat if is_lid else post_retreat

                pre = pose_src["pregrasp_pose"]
                gr = pose_src["grasp_pose"]
                lift = pose_src.get("lift_pose") or gr
                ret = pose_src["retreat_pose"]
                q_pre = np.asarray(pose_src["q_pre"], dtype=np.float64)

                # Step A: Joint-space move outside rack -> Pregrasp + Open gripper
                if is_step:
                    self._wait_rack_step(
                        f"{spfx}: {fname} (1/{n_steps}): Next Step -> Joint Move to Pregrasp ({pre['x']:.3f}, {pre['y']:.3f}, {pre['z']:.3f}) & Open {round(open_m * 1000)}mm"
                    )
                with self.state.lock:
                    self.state.status = "executing"
                    self.state.status_detail = f"{spfx}: {fname} -> Pregrasp ({pre['x']:.3f}, {pre['y']:.3f}, {pre['z']:.3f})"
                self.state.log(
                    f"{ltag} {fname}: Pregrasp ({pre['x']:.3f}, {pre['y']:.3f}, {pre['z']:.3f}) [Joint Move, Open {round(open_m * 1000)}mm]"
                )
                if not dry:
                    eff_dur = _move_joints_min_jerk(ctrl, q_pre, duration=t_to_pre, abort_event=self.abort_event)
                    _wait_motion(ctrl, eff_dur, abort_event=self.abort_event)
                    _handle_waypoint_gripper(driver, "open", dry_run=dry, ready_open_m=open_m, gripper_open_m=open_m)
                else:
                    if self.abort_event.wait(timeout=min(t_to_pre, 0.15)):
                        raise ExecutionAborted("Emergency stop requested at Pregrasp.")
                    _handle_waypoint_gripper(driver, "open", dry_run=dry, ready_open_m=open_m, gripper_open_m=open_m)

                # Step B: Straight-line Cartesian +X slide into shelf -> Grasp + Close at force
                if is_step:
                    self._wait_rack_step(
                        f"{spfx}: {fname} (2/{n_steps}): Next Step -> Cartesian +X Slide to Grasp ({gr['x']:.3f}, {gr['y']:.3f}, {gr['z']:.3f}) & Close {close_force_nm:.2f}Nm"
                    )
                with self.state.lock:
                    self.state.status = "executing"
                    self.state.status_detail = f"{spfx}: {fname} -> Grasp +X Slide ({gr['x']:.3f}, {gr['y']:.3f}, {gr['z']:.3f})"
                self.state.log(
                    f"{ltag} {fname}: Grasp ({gr['x']:.3f}, {gr['y']:.3f}, {gr['z']:.3f}) [Cartesian +X, Force {close_force_nm:.2f}Nm]"
                )
                if not dry:
                    ok_in = ctrl.move_to_traj(
                        gr["x"], gr["y"], gr["z"], gr["roll"], gr["pitch"], gr["yaw"], duration=t_in
                    )
                    if not ok_in:
                        raise RuntimeError(f"{fname}: Cartesian +X slide to Grasp failed; halting before closing gripper.")
                    _wait_motion(ctrl, t_in, abort_event=self.abort_event)
                    _handle_waypoint_gripper(driver, "close", dry_run=dry, gripper_force=close_force_nm)
                else:
                    if self.abort_event.wait(timeout=min(t_in, 0.15)):
                        raise ExecutionAborted("Emergency stop requested at Grasp.")
                    _handle_waypoint_gripper(driver, "close", dry_run=dry, gripper_force=close_force_nm)

                # Step C: Straight-line Cartesian +Z lift to clear shelf lip (when lift_z_m > 0)
                if has_lift:
                    if is_step:
                        self._wait_rack_step(
                            f"{spfx}: {fname} (3/{n_steps}): Next Step -> Cartesian +Z Lift ({lift['x']:.3f}, {lift['y']:.3f}, {lift['z']:.3f})"
                        )
                    with self.state.lock:
                        self.state.status = "executing"
                        self.state.status_detail = f"{spfx}: {fname} -> Lift +Z ({lift['x']:.3f}, {lift['y']:.3f}, {lift['z']:.3f})"
                    self.state.log(
                        f"{ltag} {fname}: Lift ({lift['x']:.3f}, {lift['y']:.3f}, {lift['z']:.3f}) [Cartesian +Z +{round(lift_z * 1000)}mm]"
                    )
                    if not dry:
                        ok_lift = ctrl.move_to_traj(
                            lift["x"], lift["y"], lift["z"], lift["roll"], lift["pitch"], lift["yaw"], duration=t_lift
                        )
                        if not ok_lift:
                            raise RuntimeError(f"{fname}: Cartesian +Z Lift failed; halting before Retreat.")
                        _wait_motion(ctrl, t_lift, abort_event=self.abort_event)
                    else:
                        if self.abort_event.wait(timeout=min(t_lift, 0.15)):
                            raise ExecutionAborted("Emergency stop requested at Lift.")

                # Step D: Straight-line Cartesian -X slide out -> Retreat at Z_k + lift_z_m
                if is_step:
                    self._wait_rack_step(
                        f"{spfx}: {fname} ({ret_step}/{n_steps}): Next Step -> Cartesian -X Retreat ({ret['x']:.3f}, {ret['y']:.3f}, {ret['z']:.3f})"
                    )
                with self.state.lock:
                    self.state.status = "executing"
                    self.state.status_detail = f"{spfx}: {fname} -> Retreat -X ({ret['x']:.3f}, {ret['y']:.3f}, {ret['z']:.3f})"
                self.state.log(
                    f"{ltag} {fname}: Retreat ({ret['x']:.3f}, {ret['y']:.3f}, {ret['z']:.3f}) [Cartesian -X]"
                )
                if not dry:
                    ok_out = ctrl.move_to_traj(
                        ret["x"], ret["y"], ret["z"], ret["roll"], ret["pitch"], ret["yaw"], duration=t_out
                    )
                    if not ok_out:
                        raise RuntimeError(f"{fname}: Cartesian -X Retreat failed; halting safely.")
                    _wait_motion(ctrl, t_out, abort_event=self.abort_event)
                else:
                    if self.abort_event.wait(timeout=min(t_out, 0.15)):
                        raise ExecutionAborted("Emergency stop requested at Retreat.")

                # Step E: Unified Post-Retreat Waypoints (Joint transit + optional Cartesian tight-hole placing)
                for p_idx, pwp in enumerate(stage_pr):
                    if self.abort_event.is_set():
                        raise ExecutionAborted("Emergency stop requested before Post-Retreat Waypoint.")
                    q_pwp = np.asarray(pwp["joints"], dtype=np.float64)
                    pdur = float(pwp.get("duration", 2.0))
                    if not math.isfinite(pdur) or pdur <= 0.0:
                        pdur = 2.0
                    pmode = _normalize_waypoint_motion_mode(pwp.get("motion_mode"))
                    psettle = _clamp_finite_float(pwp.get("settle_s"), 0.0, 0.0, 5.0, 2)
                    pgrip = pwp.get("gripper")
                    pforce = pwp.get("gripper_force")
                    popen = pwp.get("gripper_open_m")
                    mode_tag = "Cartesian" if pmode == "cartesian" else "Joint"

                    if is_step:
                        self._wait_rack_step(
                            f"{spfx}: {fname} ({pr_step}/{n_steps}): Next Step -> Post-Retreat WP #{p_idx + 1}/{len(stage_pr)} [{mode_tag}] (Grip: {pgrip or 'None'})"
                        )
                    with self.state.lock:
                        self.state.status = "executing"
                        self.state.status_detail = f"{spfx}: {fname} -> Post-Retreat WP #{p_idx + 1}/{len(stage_pr)} [{mode_tag}]"
                    if not dry:
                        if pmode == "cartesian":
                            cart_pwp = _compute_joint_fk_info(q_pwp, ctrl=ctrl)["cartesian"]
                            self.state.log(
                                f"{ltag} {fname}: Post-Retreat WP #{p_idx + 1} [Cartesian] ({cart_pwp['x']:.3f}, {cart_pwp['y']:.3f}, {cart_pwp['z']:.3f})"
                            )
                            ok_pwp = ctrl.move_to_traj(
                                cart_pwp["x"],
                                cart_pwp["y"],
                                cart_pwp["z"],
                                cart_pwp["roll"],
                                cart_pwp["pitch"],
                                cart_pwp["yaw"],
                                duration=pdur,
                            )
                            if not ok_pwp:
                                raise RuntimeError(
                                    f"{fname}: Cartesian move failed at Post-Retreat WP #{p_idx + 1}; halting safely before gripper action."
                                )
                            _wait_motion(ctrl, pdur, abort_event=self.abort_event)
                        else:
                            eff_pdur = _move_joints_min_jerk(ctrl, q_pwp, duration=pdur, abort_event=self.abort_event)
                            _wait_motion(ctrl, eff_pdur, abort_event=self.abort_event)
                        if psettle > 0.0:
                            if self.abort_event.wait(timeout=psettle):
                                raise ExecutionAborted("Emergency stop requested during Post-Retreat Settle.")
                        _handle_waypoint_gripper(
                            driver,
                            pgrip,
                            dry_run=dry,
                            ready_open_m=self.state.gripper_ready_open_m,
                            gripper_force=pforce,
                            gripper_open_m=popen,
                        )
                    else:
                        if self.abort_event.wait(timeout=min(pdur, 0.12)):
                            raise ExecutionAborted("Emergency stop requested during Post-Retreat WP.")
                        if psettle > 0.0 and self.abort_event.wait(timeout=min(psettle, 0.08)):
                            raise ExecutionAborted("Emergency stop requested during Post-Retreat Settle.")
                        _handle_waypoint_gripper(
                            driver,
                            pgrip,
                            dry_run=dry,
                            ready_open_m=self.state.gripper_ready_open_m,
                            gripper_force=pforce,
                            gripper_open_m=popen,
                        )

            # Return cleanly to Scan Ready Pose after finishing selected floors
            if self.abort_event.is_set():
                raise ExecutionAborted("Emergency stop requested before returning to Scan Ready Pose.")
            scan_pose = rack_cfg.get(
                "scan_ready_pose",
                _default_rack_picking_config(cfg, default_marker_id=pmeta["default_marker_id"])["scan_ready_pose"],
            )
            with self.state.lock:
                self.state.status_detail = f"{spfx}: Returning to Scan Ready Pose..."
            self.state.log(f"{ltag} Returning to Scan Ready Pose...")
            _move_ready(ctrl, scan_pose, grasp_driver=None, open_at_ready=False, dry_run=dry, abort_event=self.abort_event)

            self.state.log_success(f"{ltag} Completed {len(selected_floors)} floor(s) cleanly!")
            with self.state.lock:
                self.state.status = "live"
                self.state.status_detail = f"{spfx}: Completed {len(selected_floors)} floor(s)"
        except ExecutionAborted as ea:
            self.state.log_warning(f"[STOP] {spfx} aborted: {ea}")
            raise
        except Exception as e:
            self.state.log_error(f"{spfx} failed: {e}", exc=e, source=pmeta["error_source"])
            with self.state.lock:
                self.state.status = "live"
                self.state.status_detail = f"{spfx} Error: {e}"

    def _execute_start_teach_mode(self) -> None:
        with self.state.lock:
            if self.state.teach_mode_active:
                return
            dry = self.state.dry_run or self.state.arm is None
            arm = self.state.arm
            ctrl = self.state.controller
            driver = self.state.grasp_driver
            gc_cfg = copy.deepcopy(self.state.cfg.get("robot", {}).get("gravity_compensation", {}))

        self.state.log("[TEACH] Activating Calibrated Gravity Compensation / Teach Mode...")
        if not dry and arm is not None:
            try:
                # 1. Stop any running station control loop before entering gravity compensation
                if hasattr(arm, "control_loop_active") and arm.control_loop_active:
                    arm.stop_control_loop()
                elif ctrl is not None and getattr(ctrl, "_running", False):
                    if hasattr(ctrl, "rebotarm") and hasattr(ctrl.rebotarm, "stop_control_loop"):
                        ctrl.rebotarm.stop_control_loop()

                if ctrl is not None:
                    ctrl._running = False

                ensure_arm_bus_lock(arm)

                # 2. Multiplex GraspDriver.gripper_tick(dt) on the same 500 Hz loop as SmoothGravityCompController
                def _teach_gripper_post_tick(_r: Any, dt: float) -> None:
                    if driver is not None and hasattr(driver, "gripper_tick"):
                        driver.gripper_tick(dt)

                gc = SmoothGravityCompController(
                    arm,
                    config=gc_cfg,
                    own_connection=False,
                    post_tick_fn=_teach_gripper_post_tick,
                )
                gc.start()
                if driver is not None and hasattr(driver, "_prime_gripper_state"):
                    driver._prime_gripper_state()
                with self.state.lock:
                    self.state.gravity_controller = gc
            except Exception as e:
                self.state.log_error(f"[TEACH] Failed to activate gravity compensation: {e}", exc=e, source="TeachMode")
                return

        with self.state.lock:
            self.state.teach_mode_active = True
            self.state.sim_teach_start_time = time.time()
            self.state.status_detail = "Teach Mode Active (Arm Floating)"
        self.state.log_success("[TEACH] Gravity compensation active. You can now move the arm by hand.")

    def _safe_home_teach(
        self,
        gc: Any,
        arm: Any,
        max_vel: float = 0.4,
        send_freq: float = 50.0,
        settle: float = 0.3,
        timeout: float = 15.0,
    ) -> None:
        """
        Executes smooth minimum-jerk homing trajectory in MIT mode with gravity feedforward,
        checking self.abort_event at every step for instantaneous Emergency Stop (<1ms).
        """
        if self.abort_event.is_set():
            raise ExecutionAborted("Emergency stop requested before teach homing.")

        robot = getattr(gc, "rebotarm", arm)
        if robot is None:
            return

        q_hold = robot.arm.get_positions().copy()
        n = getattr(robot.arm, "num_joints", len(q_hold))
        home = np.zeros(n)
        kp = getattr(gc, "_hold_kp", getattr(robot.arm, "_mit_kp", None))
        kd = getattr(gc, "_hold_kd", getattr(robot.arm, "_mit_kd", None))
        calc_tau = getattr(gc, "_gravity_comp_torque", None)

        if kp is not None and kd is not None:
            tau_hold = calc_tau(q_hold) if calc_tau is not None else np.zeros(n)
            robot.arm.send_mit(q_hold, vel=np.zeros(n), kp=kp, kd=kd, tau=tau_hold)
            if getattr(robot, "has_gripper", False):
                robot.gripper.send_mit(robot.gripper.get_positions())

        if self.abort_event.wait(timeout=settle):
            raise ExecutionAborted("Emergency stop requested during teach homing stabilization.")

        q_err = np.abs(home - q_hold)
        max_err = float(np.max(q_err)) if len(q_err) > 0 else 0.0
        if max_err < 0.01:
            return

        t_ramp = max_err / max_vel
        t_total = t_ramp * 2.0
        dt_send = 1.0 / send_freq
        num_steps = max(2, int(t_total / dt_send))
        interval = t_total / num_steps

        deadline = time.monotonic() + timeout
        for i in range(num_steps):
            if self.abort_event.is_set():
                raise ExecutionAborted("Emergency stop requested during teach homing.")
            if time.monotonic() > deadline:
                break

            t = (i + 1) * interval
            s = 10.0 * (t / t_total) ** 3 - 15.0 * (t / t_total) ** 4 + 6.0 * (t / t_total) ** 5
            s = min(max(s, 0.0), 1.0)
            q_target = q_hold + s * (home - q_hold)
            tau_g = calc_tau(q_target) if calc_tau is not None else np.zeros(n)
            if kp is not None and kd is not None:
                robot.arm.send_mit(q_target, vel=np.zeros(n), kp=kp, kd=kd, tau=tau_g)

            if self.abort_event.wait(timeout=interval):
                raise ExecutionAborted("Emergency stop requested during teach homing.")

    def _execute_stop_teach_mode(self) -> None:
        with self.state.lock:
            if not self.state.teach_mode_active:
                return
            self.state.status = "executing"
            self.state.status_detail = "Teach Mode: Safe Homing Arm"
            dry = self.state.dry_run or self.state.arm is None
            arm = self.state.arm
            gc = self.state.gravity_controller
            ctrl = self.state.controller
            driver = self.state.grasp_driver

        self.state.log("[TEACH] Deactivating Teach Mode. Returning arm safely to Home...")
        try:
            if not dry and arm is not None:
                # Step 1: Smoothly safe_home() using GravityCompensation directly in MIT mode
                if gc is not None:
                    if getattr(gc, "_running", False):
                        gc.end()
                    self.state.log("[TEACH] Executing smooth safe_home() trajectory from taught pose...")
                    self._safe_home_teach(gc, arm)
                    self.state.log_success("[TEACH] Safe Home reached. Arm is at joint zero configuration.")
                else:
                    # Fallback if compliant MIT was used without GravityCompensation
                    if ctrl is not None:
                        mode = getattr(ctrl, "_arm_control_mode", "posvel")
                        if mode == "mit":
                            arm.arm.mode_mit(kp=arm.arm._mit_kp, kd=arm.arm._mit_kd)
                        else:
                            arm.arm.mode_pos_vel()
                        arm.enable_all()
                        time.sleep(0.05)
                        if driver is not None and hasattr(driver, "_prime_arm_target"):
                            driver._prime_arm_target()
                        elif hasattr(ctrl, "_q_target"):
                            ctrl._q_target[:] = arm.get_state()[0][: getattr(ctrl, "_n", 6)]
                            ctrl._qd_target[:] = 0.0
                        if hasattr(arm, "control_loop_active") and not arm.control_loop_active:
                            loop_cb = driver._loop_cb if driver is not None else ctrl._loop_cb
                            arm.start_control_loop(loop_cb)
                        ctrl._running = True
                        if hasattr(ctrl, "safe_home"):
                            self.state.log("[TEACH] Executing controller safe_home()...")
                            ctrl.safe_home()

                with self.state.lock:
                    self.state.gravity_controller = None

                # Step 2: Cleanly restore station operational mode (posvel for arm, mit for gripper)
                mode = getattr(ctrl, "_arm_control_mode", "posvel") if ctrl is not None else "posvel"
                if mode == "mit":
                    arm.arm.mode_mit(kp=arm.arm._mit_kp, kd=arm.arm._mit_kd)
                else:
                    arm.arm.mode_pos_vel()
                if getattr(arm, "has_gripper", False):
                    arm.gripper.mode_mit()
                arm.enable_all()
                time.sleep(0.05)

                # Step 3: Restart station background control loop and re-prime setpoints at Home
                if driver is not None:
                    driver._prime_arm_target()
                    driver._prime_gripper_state()
                    if hasattr(arm, "control_loop_active") and not arm.control_loop_active:
                        arm.start_control_loop(driver._loop_cb)
                    if ctrl is not None:
                        ctrl._running = True
                elif ctrl is not None:
                    q_now = arm.get_state()[0][: getattr(ctrl, "_n", 6)]
                    ctrl._q_target[:] = q_now
                    ctrl._qd_target[:] = 0.0
                    if hasattr(arm, "control_loop_active") and not arm.control_loop_active:
                        arm.start_control_loop(ctrl._loop_cb)
                    ctrl._running = True

            else:
                for _ in range(10):
                    if self.abort_event.wait(timeout=0.03):
                        raise ExecutionAborted("Emergency stop requested during teach homing.")
                self.state.log_success("[TEACH] [Dry Run] Arm smoothly returned to Safe Home.")

            with self.state.lock:
                self.state.teach_mode_active = False
                self.state.status = "live"
                self.state.status_detail = "Live Camera Preview"
            self.state.log_success("[TEACH] Teach Mode deactivated. Arm safely homed.")

        except ExecutionAborted as ea:
            with self.state.lock:
                self.state.teach_mode_active = False
                self.state.gravity_controller = None
            if gc is not None and getattr(gc, "_running", False):
                try:
                    gc.end()
                except Exception:
                    pass
            self.state.log_warning(f"[STOP] Teach homing aborted by Emergency Stop: {ea}")
            raise
        except Exception as e:
            self.state.log_error(f"[TEACH] Error during teach mode deactivation/homing: {e}", exc=e, source="TeachMode")
            with self.state.lock:
                self.state.teach_mode_active = False
                self.state.status = "live"
                self.state.status_detail = "Live Camera Preview"

    def _execute_start_auto_handeye(self) -> None:
        with self.state.lock:
            if not self.state.robot_enabled:
                self.state.log_warning("[HAND-EYE] Robot is disabled. Enable robot first.", source="RobotWorker")
                return
            if self.state.handeye_auto_running:
                return
            self.state.handeye_auto_running = True
            self.state.handeye_auto_paused = False
            self.state.handeye_auto_current_pose = 0
            ctrl = self.state.controller
            driver = self.state.grasp_driver
            dry = self.state.dry_run or ctrl is None

        self.state.log("[HAND-EYE] Starting Automated Preset Sweep across 50 calibration poses...")

        try:
            for idx, pose in enumerate(CALIB_POSES_XYZ):
                if self.abort_event.is_set():
                    raise ExecutionAborted("Emergency stop requested during Hand-Eye calibration.")
                with self.state.lock:
                    if not self.state.handeye_auto_running:
                        self.state.log("[HAND-EYE] Automated sweep stopped by operator.")
                        break

                # Handle pause
                while True:
                    with self.state.lock:
                        if not self.state.handeye_auto_running:
                            break
                        paused = self.state.handeye_auto_paused
                    if not paused or self.abort_event.is_set():
                        break
                    time.sleep(0.1)

                with self.state.lock:
                    if not self.state.handeye_auto_running:
                        break
                    self.state.handeye_auto_current_pose = idx + 1

                x, y, z, roll, pitch, yaw = pose
                self.state.log(f"[HAND-EYE] Traversal pose {idx + 1}/50: (x={x:.2f}, y={y:.2f}, z={z:.2f}, pitch={pitch:.2f})")

                # Move to target pose (duration = 3.0s, settle = 0.6s)
                if not dry and ctrl is not None:
                    ctrl.move_to_traj(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, duration=3.0)
                    _wait_motion(ctrl, 3.0, settle_time=0.6, abort_event=self.abort_event)
                else:
                    if self.abort_event.wait(timeout=0.15):
                        raise ExecutionAborted("Emergency stop requested.")

                # Marker stability check
                t_end = time.time() + 2.5
                stable_pose = None
                while time.time() < t_end:
                    with self.state.lock:
                        if self.state.handeye_marker_detected and self.state.handeye_current_marker_pose is not None:
                            stable_pose = np.copy(self.state.handeye_current_marker_pose)
                            break
                    time.sleep(0.05)

                if stable_pose is not None:
                    # Query live FK
                    if not dry and driver is not None:
                        T_g2b = driver.get_tcp_pose()
                    else:
                        T_g2b = pose6d_to_mat4(x, y, z, roll, pitch, yaw)

                    with self.state.lock:
                        sample_id = len(self.state.handeye_samples) + 1
                        self.state.handeye_samples.append({
                            "id": sample_id,
                            "time": time.strftime("%H:%M:%S"),
                            "marker_id": 0,
                            "T_gripper2base": T_g2b.tolist(),
                            "T_marker2cam": stable_pose.tolist(),
                            "cartesian_pose": {
                                "x": round(float(x), 4),
                                "y": round(float(y), 4),
                                "z": round(float(z), 4),
                                "roll": round(float(roll), 4),
                                "pitch": round(float(pitch), 4),
                                "yaw": round(float(yaw), 4),
                            }
                        })
                    self.state.log_success(f"[HAND-EYE] Sample #{sample_id} recorded at pose {idx + 1}/50.")
                else:
                    self.state.log_warning(f"[HAND-EYE] Marker not detected at pose {idx + 1}/50. Skipping.")

            self.state.log_success(f"[HAND-EYE] Sweep complete. Total valid samples: {len(self.state.handeye_samples)}")
        except ExecutionAborted as ea:
            self.state.log_warning(f"[HAND-EYE] Motion aborted by Emergency Stop: {ea}")
            raise
        except Exception as e:
            self.state.log_error(f"[HAND-EYE] Error during automated sweep: {e}", exc=e, source="RobotWorker")
        finally:
            with self.state.lock:
                self.state.handeye_auto_running = False
                self.state.handeye_auto_paused = False
            # Safely return home after automated collection completes or is stopped
            self._execute_safe_home()

    def _execute_start_manual_handeye(self) -> None:
        self._execute_start_teach_mode()
        with self.state.lock:
            self.state.handeye_manual_running = True
            self.state.status_detail = "Hand-Eye Manual Mode (Arm Floating)"
        self.state.log_success("[HAND-EYE] Manual gravity compensation active. Hand-guide arm and capture marker poses.")

    def _execute_stop_manual_handeye(self) -> None:
        self._execute_stop_teach_mode()
        with self.state.lock:
            self.state.handeye_manual_running = False
        self.state.log_success("[HAND-EYE] Manual mode stopped. Arm returned to home.")


# ==============================================================================
# TORNADO HTTP & API HANDLERS
# ==============================================================================

class VideoStreamHandler(tornado.web.RequestHandler):
    """Streams live MJPEG frames with multipart boundaries."""

    async def get(self) -> None:
        self.set_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.set_header("Cache-Control", "no-store, no-cache, must-revalidate, pre-check=0, post-check=0, max-age=0")
        self.set_header("Pragma", "no-cache")
        self.set_header("Connection", "close")
        state: SystemState = self.application.settings["system_state"]

        while True:
            if not self.request.connection or self.request.connection.stream.closed():
                break

            with state.lock:
                # Keep live video feed active continuously - never freeze during grasping or return home
                jpeg = state.latest_jpeg if (state.status != "frozen" or state.frozen_jpeg is None) else state.frozen_jpeg

            if jpeg is not None:
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                )
                try:
                    self.write(header + jpeg + b"\r\n")
                    await self.flush()
                except tornado.iostream.StreamClosedError:
                    break
                except Exception:
                    break

            await tornado.gen.sleep(0.04)


class StatusApiHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        state.check_and_reload_if_modified()
        with state.lock:
            tubes_summary = [
                {
                    "id": t["id"],
                    "class_name": t["class_name"],
                    "conf": round(float(t["conf"]), 2),
                    "x": round(float(t["p_base"][0]), 3),
                    "y": round(float(t["p_base"][1]), 3),
                    "z": round(float(t["p_base"][2]), 3),
                    "is_queued": any(q["tube_id"] == t["id"] for q in state.queue),
                    "bbox_xyxy": [int(v) for v in t["bbox_xyxy"]] if "bbox_xyxy" in t and t["bbox_xyxy"] is not None else None,
                    "center_px": [int(v) for v in t["center_px"]] if "center_px" in t and t["center_px"] is not None else None,
                }
                for t in state.detected_tubes
            ]
            queue_summary = [
                {
                    "queue_uid": q["queue_uid"],
                    "tube_id": q["tube_id"],
                    "label": q["label"],
                    "x": round(float(q["p_base"][0]), 3),
                    "y": round(float(q["p_base"][1]), 3),
                    "z": round(float(q["p_base"][2]), 3),
                }
                for q in state.queue
            ]
            data = {
                "status": state.status,
                "status_detail": state.status_detail,
                "pause_prompt": state.pause_prompt,
                "robot_connected": state.robot_connected,
                "robot_enabled": state.robot_enabled,
                "dry_run": state.dry_run,
                "tubes": tubes_summary,
                "queue": queue_summary,
                "approach_count": len(state.approach_waypoints),
                "retreat_count": len(state.retreat_waypoints),
                "waypoints_file": state.waypoints_cfg_path.name,
                "logs": list(state.logs)[-150:],
                "error_count": state.error_count,
                "last_error": state.last_error,
                "benchmark": state.benchmark.get_status_summary(),
                "rack_marker_detected": state.rack_marker_detected,
                "rack_marker_xyz": state.rack_marker_xyz,
                "well_plate_marker_detected": state.well_plate_marker_detected,
                "well_plate_marker_xyz": state.well_plate_marker_xyz,
                "falcon_drop_rack": _drop_rack_summary(state.falcon_drop_rack),
            }
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps(data))


class QueueApiHandler(tornado.web.RequestHandler):
    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        body = json.loads(self.request.body or "{}")
        action = body.get("action")
        if action == "add":
            tube_id = int(body.get("tube_id", 0))
            ok = state.add_to_queue(tube_id)
            self.write(json.dumps({"success": ok}))
        elif action == "add_all":
            added = state.add_all_to_queue()
            self.write(json.dumps({"success": True, "added": added}))
        elif action == "remove":
            queue_uid = int(body.get("queue_uid", 0))
            state.remove_from_queue(queue_uid)
            self.write(json.dumps({"success": True}))
        elif action == "clear":
            state.clear_queue()
            self.write(json.dumps({"success": True}))
        else:
            self.set_status(400)
            self.write(json.dumps({"error": "Unknown action"}))


class ActionApiHandler(tornado.web.RequestHandler):
    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        robot_worker: RobotWorker = self.application.settings["robot_worker"]
        try:
            body = json.loads(self.request.body or "{}")
        except Exception as e:
            state.log_error(f"Malformed JSON in Action request: {e}", exc=e, source="ActionAPI")
            self.set_status(400)
            self.write(json.dumps({"error": f"Malformed JSON: {e}"}))
            return

        action = body.get("action")

        # Block motion executions if robot is disabled or in teach mode
        if action in ("grasp", "macro_center", "safe_home", "ready_pose", "test_gripper", "run_fixed_sequence", "step_fixed_sequence", "test_drop_slot"):
            with state.lock:
                if not state.robot_enabled:
                    state.log_warning("Robot disabled. Enable robot first.", source="RobotControl")
                    self.write(json.dumps({"success": False, "error": "Robot disabled. Enable robot first."}))
                    return
                if state.teach_mode_active:
                    state.log_warning("Teach Mode is active. Stop Teach Mode before executing automated motions.", source="RobotControl")
                    self.write(json.dumps({"success": False, "error": "Teach Mode is active. Stop Teach Mode first."}))
                    return

        if action in ("grasp", "grasp_queue"):
            with state.lock:
                if state.status == "executing":
                    self.write(json.dumps({"error": "Already executing"}))
                    return
                if not state.queue:
                    self.write(json.dumps({"error": "Queue is empty"}))
                    return
                state.status = "executing"
                state.status_detail = "Executing Picking Queue"
            robot_worker.submit("grasp_queue")
            self.write(json.dumps({"success": True}))

        elif action == "run_fixed_sequence":
            options = body.get("options", {})
            robot_worker.submit("run_fixed_sequence", options)
            self.write(json.dumps({"success": True}))

        elif action == "step_fixed_sequence":
            with state.lock:
                is_waiting = (state.status == "waiting_step")
            if is_waiting:
                robot_worker.step_fixed_motion()
            else:
                options = body.get("options", {})
                options["mode"] = "step"
                robot_worker.submit("run_fixed_sequence", options)
            self.write(json.dumps({"success": True}))

        elif action == "validate_fixed_sequence":
            wps = body.get("waypoints")
            res = robot_worker.validate_fixed_sequence_feasibility(wps)
            self.write(json.dumps({"success": True, "result": res}))

        elif action == "capture_current_pose":
            pose_data = _get_live_arm_pose(state)
            fk_info = _compute_joint_fk_info(pose_data.get("joints", [0.0] * 6), ctrl=state.controller)
            self.write(json.dumps({
                "success": True,
                "pose": pose_data.get("cartesian", {}),
                "joints": pose_data.get("joints", [0.0] * 6),
                "joints_deg": pose_data.get("joints_deg", [0.0] * 6),
                "fk": fk_info,
            }))

        elif action == "nudge_fixed_waypoint":
            try:
                joints_raw = body.get("joints")
                axis = body.get("axis", "")
                delta = float(body.get("delta", 0.0))
                nudged = _nudge_joints_seeded_ik(joints_raw, axis, delta, ctrl=state.controller)
                self.write(json.dumps({"success": True, **nudged}))
            except Exception as e:
                self.write(json.dumps({"success": False, "error": str(e)}))

        elif action == "joints_fk_preview":
            try:
                joints_raw = body.get("joints")
                q_wp, err = _extract_fixed_joints({"joints": joints_raw})
                if q_wp is None:
                    self.write(json.dumps({"success": False, "error": err}))
                else:
                    fk_info = _compute_joint_fk_info(q_wp, ctrl=state.controller)
                    self.write(json.dumps({"success": True, "fk": fk_info}))
            except Exception as e:
                self.write(json.dumps({"success": False, "error": str(e)}))

        elif action == "pose_to_fixed_joints":
            try:
                wp_in = body.get("waypoint", {})
                pose_data = _get_live_arm_pose(state)
                q_seed = np.asarray(pose_data.get("joints", [0.0] * 6), dtype=np.float64)
                joints_list = _pose_to_seeded_joints(wp_in, q_seed=q_seed, ctrl=state.controller)
                fk_info = _compute_joint_fk_info(joints_list, ctrl=state.controller)
                self.write(json.dumps({
                    "success": True,
                    "joints": joints_list,
                    "joints_deg": [round(float(np.degrees(v)), 2) for v in joints_list],
                    "fk": fk_info,
                }))
            except Exception as e:
                self.write(json.dumps({"success": False, "error": str(e)}))

        elif action == "macro_center":
            tube_id = body.get("tube_id")
            robot_worker.submit("macro_center", int(tube_id) if tube_id is not None else None)
            self.write(json.dumps({"success": True}))

        elif action in ("emergency_stop", "stop"):
            robot_worker.trigger_emergency_stop()
            self.write(json.dumps({"success": True}))

        elif action == "enable_robot":
            robot_worker.submit("enable_robot")
            self.write(json.dumps({"success": True}))

        elif action == "disable_robot":
            robot_worker.submit("disable_robot")
            self.write(json.dumps({"success": True}))

        elif action == "safe_home":
            robot_worker.submit("safe_home")
            self.write(json.dumps({"success": True}))

        elif action == "ready_pose":
            robot_worker.submit("ready_pose")
            self.write(json.dumps({"success": True}))

        elif action == "test_gripper":
            width_m = body.get("width_m")
            robot_worker.submit("test_gripper", width_m)
            self.write(json.dumps({"success": True}))

        elif action == "test_drop_slot":
            with state.lock:
                if state.status == "executing":
                    self.set_status(409)
                    self.write(json.dumps({"success": False, "error": "Robot is already executing a motion."}))
                    return
                idx = int(body.get("index", -1))
                step = str(body.get("step") or "pre_drop").strip().lower()
                slots = state.falcon_drop_rack.get("slots", [])
                if step not in ("pre_drop", "descend", "retract"):
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": f"Invalid test_drop_slot step: {step}"}))
                    return
                if not (0 <= idx < len(slots)):
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": f"Drop slot index {idx} out of range."}))
                    return
            robot_worker.submit("test_drop_slot", {"index": idx, "step": step})
            self.write(json.dumps({"success": True}))

        elif action == "unfreeze":
            with state.lock:
                state.status = "live"
                state.status_detail = "Live Camera Preview"
            self.write(json.dumps({"success": True}))

        elif action == "resume":
            robot_worker.resume_motion()
            self.write(json.dumps({"success": True}))

        elif action == "clear_logs":
            state.clear_logs()
            self.write(json.dumps({"success": True}))

        elif action == "dismiss_error":
            state.clear_last_error()
            self.write(json.dumps({"success": True}))

        elif action == "trigger_test_error":
            try:
                raise RuntimeError("Simulated Hardware/Communication Exception: timeout waiting for motor reply on Axis 2 (diagnostic test)")
            except Exception as e:
                state.log_error(f"Diagnostic Test Error: {e}", exc=e, source="TestDiagnostics")
            self.write(json.dumps({"success": True}))

        else:
            self.set_status(400)
            self.write(json.dumps({"error": "Unknown action"}))


def _compute_fixed_sequence_fk_list(
    fixed_wps: list[dict[str, Any]],
    ctrl: Any = None,
) -> list[Optional[dict[str, Any]]]:
    fk_list: list[Optional[dict[str, Any]]] = []
    for wp in fixed_wps:
        q_wp, _ = _extract_fixed_joints(wp)
        if q_wp is None:
            fk_list.append(None)
        else:
            try:
                fk_list.append(_compute_joint_fk_info(q_wp, ctrl=ctrl))
            except Exception:
                fk_list.append(None)
    return fk_list


def _sanitize_cartesian_waypoint_list(raw_list: list[Any]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        cleaned = copy.deepcopy(item)
        force = _sanitize_gripper_force(cleaned.get("gripper_force"), cleaned.get("gripper"))
        if force is not None:
            cleaned["gripper_force"] = force
        else:
            cleaned.pop("gripper_force", None)
        open_m = _sanitize_gripper_open_m(cleaned.get("gripper_open_m"), cleaned.get("gripper"))
        if open_m is not None:
            cleaned["gripper_open_m"] = open_m
        else:
            cleaned.pop("gripper_open_m", None)
        sanitized.append(cleaned)
    return sanitized


def _sanitize_fixed_sequence_items(raw_list: list[Any]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        cleaned = {k: copy.deepcopy(v) for k, v in item.items() if not str(k).startswith("_")}
        if isinstance(cleaned.get("joints"), (list, tuple)) and len(cleaned["joints"]) == 6:
            cleaned["joints"] = [round(float(v), 5) for v in cleaned["joints"]]
        cleaned["motion_mode"] = _normalize_waypoint_motion_mode(cleaned.get("motion_mode"))
        cleaned["settle_s"] = _clamp_finite_float(cleaned.get("settle_s"), 0.0, 0.0, 5.0, 2)
        if cleaned.get("gripper") == "close":
            cleaned["gripper_force"] = _sanitize_gripper_force(cleaned.get("gripper_force"), "close", default_force=1.2)
            cleaned["gripper_open_m"] = None
        elif cleaned.get("gripper") == "open":
            cleaned["gripper_force"] = None
            cleaned["gripper_open_m"] = _sanitize_gripper_open_m(cleaned.get("gripper_open_m"), "open")
        else:
            cleaned["gripper_force"] = None
            cleaned["gripper_open_m"] = None
        sanitized.append(cleaned)
    return sanitized


class WaypointsApiHandler(tornado.web.RequestHandler):
    """GET and POST endpoints to view, add, remove, and persist approaching and retreating waypoints."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        state.check_and_reload_if_modified()
        with state.lock:
            ctrl = state.controller
            fixed_copy = copy.deepcopy(state.fixed_waypoints)
            fixed_fk = _compute_fixed_sequence_fk_list(fixed_copy, ctrl=ctrl)
            data = {
                "approach": state.approach_waypoints,
                "retreat": state.retreat_waypoints,
                "fixed_sequence": fixed_copy,
                "fixed_sequence_fk": fixed_fk,
                "falcon_drop_rack": copy.deepcopy(state.falcon_drop_rack),
                "falcon_drop_summary": _drop_rack_summary(state.falcon_drop_rack),
                "waypoints_file": state.waypoints_cfg_path.name,
                "waypoints_file_path": str(state.waypoints_cfg_path),
            }
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps(data))

    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        try:
            body = json.loads(self.request.body or "{}")
            action = body.get("action", "update")
            with state.lock:
                if action == "save_disk":
                    ok = state.save_waypoints_to_disk()
                    self.write(json.dumps({"success": ok, "file": state.waypoints_cfg_path.name}))
                    return

                if action == "reload":
                    state.reload_waypoints_from_disk()
                    fixed_copy = copy.deepcopy(state.fixed_waypoints)
                    fixed_fk = _compute_fixed_sequence_fk_list(fixed_copy, ctrl=state.controller)
                    self.write(json.dumps({
                        "success": True,
                        "approach": state.approach_waypoints,
                        "retreat": state.retreat_waypoints,
                        "fixed_sequence": fixed_copy,
                        "fixed_sequence_fk": fixed_fk,
                        "falcon_drop_rack": copy.deepcopy(state.falcon_drop_rack),
                        "falcon_drop_summary": _drop_rack_summary(state.falcon_drop_rack),
                        "file": state.waypoints_cfg_path.name,
                    }))
                    return

                if action == "update_falcon_drop_rack":
                    raw_cfg = body.get("falcon_drop_rack", {})
                    san = _sanitize_falcon_drop_rack(raw_cfg)
                    hover_dz = float(san["hover_dz_m"])
                    prev_slots = state.falcon_drop_rack.get("slots", [])
                    hover_changed = abs(hover_dz - float(state.falcon_drop_rack.get("hover_dz_m", 0.06))) > 1e-6
                    resolve_all = bool(body.get("resolve_ik", False)) or hover_changed
                    for s_i, sl in enumerate(san["slots"]):
                        prev = prev_slots[s_i] if s_i < len(prev_slots) else None
                        pose_changed = prev is None or any(
                            abs(float(sl[k]) - float(prev.get(k, 0.0))) > 1e-6
                            for k in ("x", "y", "z", "roll", "pitch", "yaw")
                        )
                        needs_ik = resolve_all or pose_changed or ("joints_drop" not in sl) or ("joints_pre" not in sl)
                        if needs_ik and solve_ik is not None:
                            q_drop, q_pre = _resolve_drop_slot_ik(sl, hover_dz, q_seed=sl.get("joints_drop"), ctrl=state.controller)
                            sl["joints_drop"] = q_drop
                            sl["joints_pre"] = q_pre
                    state.falcon_drop_rack = san
                    if body.get("save_to_disk", True):
                        state.save_waypoints_to_disk()
                    self.write(json.dumps({
                        "success": True,
                        "falcon_drop_rack": copy.deepcopy(state.falcon_drop_rack),
                        "falcon_drop_summary": _drop_rack_summary(state.falcon_drop_rack),
                        "file": state.waypoints_cfg_path.name,
                    }))
                    return

                if action == "nudge_drop_slot":
                    idx = int(body.get("index", -1))
                    slots = state.falcon_drop_rack.get("slots", [])
                    if not (0 <= idx < len(slots)):
                        self.set_status(400)
                        self.write(json.dumps({"success": False, "error": f"Drop slot index {idx} out of range."}))
                        return
                    axis = str(body.get("axis", ""))
                    delta = float(body.get("delta", 0.0))
                    hover_dz = float(state.falcon_drop_rack.get("hover_dz_m", 0.06))
                    nudged_slot = _nudge_drop_slot_pose(slots[idx], axis, delta, hover_dz, ctrl=state.controller)
                    slots[idx] = nudged_slot
                    state.save_waypoints_to_disk()
                    self.write(json.dumps({
                        "success": True,
                        "index": idx,
                        "slot": copy.deepcopy(nudged_slot),
                        "falcon_drop_rack": copy.deepcopy(state.falcon_drop_rack),
                        "falcon_drop_summary": _drop_rack_summary(state.falcon_drop_rack),
                        "file": state.waypoints_cfg_path.name,
                    }))
                    return

                if action == "reset_drop_slots":
                    for sl in state.falcon_drop_rack.get("slots", []):
                        sl["occupied"] = False
                    state.save_waypoints_to_disk()
                    state.log("[DROP RACK] Reset all Falcon Drop Slots to Empty.")
                    self.write(json.dumps({
                        "success": True,
                        "falcon_drop_rack": copy.deepcopy(state.falcon_drop_rack),
                        "falcon_drop_summary": _drop_rack_summary(state.falcon_drop_rack),
                        "file": state.waypoints_cfg_path.name,
                    }))
                    return

                if action == "toggle_drop_slot_occupied":
                    idx = int(body.get("index", -1))
                    slots = state.falcon_drop_rack.get("slots", [])
                    if not (0 <= idx < len(slots)):
                        self.set_status(400)
                        self.write(json.dumps({"success": False, "error": f"Drop slot index {idx} out of range."}))
                        return
                    if "occupied" in body and body["occupied"] is not None:
                        slots[idx]["occupied"] = bool(body["occupied"])
                    else:
                        slots[idx]["occupied"] = not bool(slots[idx].get("occupied", False))
                    state.save_waypoints_to_disk()
                    self.write(json.dumps({
                        "success": True,
                        "index": idx,
                        "slot": copy.deepcopy(slots[idx]),
                        "falcon_drop_rack": copy.deepcopy(state.falcon_drop_rack),
                        "falcon_drop_summary": _drop_rack_summary(state.falcon_drop_rack),
                        "file": state.waypoints_cfg_path.name,
                    }))
                    return

                if "approach" in body and isinstance(body["approach"], list):
                    state.approach_waypoints = _sanitize_cartesian_waypoint_list(body["approach"])
                if "retreat" in body and isinstance(body["retreat"], list):
                    state.retreat_waypoints = _sanitize_cartesian_waypoint_list(body["retreat"])
                if "fixed_sequence" in body and isinstance(body["fixed_sequence"], list):
                    state.fixed_waypoints = _sanitize_fixed_sequence_items(body["fixed_sequence"])

                save_disk = body.get("save_to_disk", True)
                if save_disk:
                    state.save_waypoints_to_disk()
                else:
                    state.log("Waypoints updated in runtime memory.")

            self.write(json.dumps({"success": True, "message": "Waypoints updated successfully."}))
        except (ValueError, RuntimeError) as ve:
            state.log_warning(f"Waypoints validation/IK rejected: {ve}", source="WaypointsAPI")
            self.set_status(400)
            self.write(json.dumps({"success": False, "error": str(ve)}))
        except Exception as e:
            state.log_error(f"Waypoints API error: {e}", exc=e, source="WaypointsAPI")
            self.set_status(500)
            self.write(json.dumps({"success": False, "error": str(e)}))


class ConfigApiHandler(tornado.web.RequestHandler):
    """GET and POST endpoints to view and modify config/default.yaml."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        state.check_and_reload_if_modified()
        with state.lock:
            try:
                with open(state.cfg_path, "r", encoding="utf-8") as f:
                    content = yaml.safe_load(f) or {}
            except Exception:
                content = copy.deepcopy(state.cfg)
            rob = content.setdefault("robot", {})
            grp = rob.setdefault("gripper", {})
            grp["ready_open_m"] = state.gripper_ready_open_m
            grp["close_offset_m"] = state.gripper_close_offset_m
            grp["fixed_close_m"] = state.gripper_fixed_close_m
            gc = rob.setdefault("gravity_compensation", {})
            gc.setdefault("enabled_velocity_lock", True)
            gc.setdefault("payload_mass_kg", 0.05)
            gc.setdefault("tau_scale", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps(content))

    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        try:
            updates = json.loads(self.request.body or "{}")
            with state.lock:
                with open(state.cfg_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}

                # Safely merge nested updates
                if "camera" in updates:
                    cam_up = updates["camera"]
                    if "id" in cam_up:
                        val = cam_up["id"]
                        cam_up["id"] = int(val) if isinstance(val, str) and val.isdigit() else val
                    data.setdefault("camera", {}).update(cam_up)
                if "grasp_pipeline" in updates:
                    gp = data.setdefault("grasp_pipeline", {})
                    if "grasp" in updates["grasp_pipeline"]:
                        gp.setdefault("grasp", {}).update(updates["grasp_pipeline"]["grasp"])
                if "calibration" in updates:
                    cal = data.setdefault("calibration", {})
                    if "hand_eye_file" in updates["calibration"]:
                        cal["hand_eye_file"] = updates["calibration"]["hand_eye_file"]
                    if "hand_eye_compensation_m" in updates["calibration"]:
                        cal.setdefault("hand_eye_compensation_m", {}).update(updates["calibration"]["hand_eye_compensation_m"])
                if "robot" in updates:
                    rob = data.setdefault("robot", {})
                    if "ready_pose" in updates["robot"]:
                        rob.setdefault("ready_pose", {}).update(updates["robot"]["ready_pose"])
                    if "gripper" in updates["robot"]:
                        grp = rob.setdefault("gripper", {})
                        grp_up = updates["robot"]["gripper"]
                        grp.update(grp_up)
                        if "ready_open_m" in grp_up and grp_up["ready_open_m"] is not None:
                            state.gripper_ready_open_m = float(grp_up["ready_open_m"])
                        if "close_offset_m" in grp_up and grp_up["close_offset_m"] is not None:
                            state.gripper_close_offset_m = float(grp_up["close_offset_m"])
                        if "fixed_close_m" in grp_up:
                            val = grp_up["fixed_close_m"]
                            state.gripper_fixed_close_m = float(val) if val is not None and str(val).strip() != "" else None
                    if "gravity_compensation" in updates["robot"] and isinstance(updates["robot"]["gravity_compensation"], dict):
                        gc_up = updates["robot"]["gravity_compensation"]
                        gc_sec = rob.setdefault("gravity_compensation", {})
                        if "payload_mass_kg" in gc_up and gc_up["payload_mass_kg"] is not None:
                            gc_sec["payload_mass_kg"] = round(float(np.clip(float(gc_up["payload_mass_kg"]), 0.0, 2.0)), 4)
                        if "enabled_velocity_lock" in gc_up and gc_up["enabled_velocity_lock"] is not None:
                            gc_sec["enabled_velocity_lock"] = bool(gc_up["enabled_velocity_lock"])
                        if "tau_scale" in gc_up and isinstance(gc_up["tau_scale"], list) and len(gc_up["tau_scale"]) >= 6:
                            gc_sec["tau_scale"] = [
                                round(float(np.clip(float(v), 0.0, 2.5)), 3)
                                for v in gc_up["tau_scale"][:6]
                            ]
                        gc_ctrl = getattr(state, "gravity_controller", None)
                        if gc_ctrl is not None and hasattr(gc_ctrl, "update_tuning"):
                            gc_ctrl.update_tuning(
                                payload_mass_kg=gc_sec.get("payload_mass_kg"),
                                tau_scale=gc_sec.get("tau_scale"),
                                enabled_velocity_lock=gc_sec.get("enabled_velocity_lock"),
                            )

                # Write to disk
                with open(state.cfg_path, "w", encoding="utf-8") as f:
                    yaml.dump(data, f, default_flow_style=False, sort_keys=False)

                try:
                    state.cfg_mtime = state.cfg_path.stat().st_mtime
                except Exception:
                    pass

                state.reload_config()
                state.save_waypoints_to_disk()
                self.write(json.dumps({"success": True, "message": "Configuration saved successfully."}))
        except Exception as e:
            self.set_status(500)
            self.write(json.dumps({"error": str(e)}))


def list_v4l2_video_capture_devices() -> list[dict[str, Any]]:
    """
    Enumerate connected V4L2 video capture devices.
    Filters out metadata capture nodes (e.g. index 1 /dev/video5 or /dev/video10).
    Uses fast ioctl VIDIOC_QUERYCAP and falls back to sysfs and v4l2-ctl.
    """
    cameras: list[dict[str, Any]] = []
    VIDIOC_QUERYCAP = 0x80685600
    V4L2_CAP_VIDEO_CAPTURE = 0x00000001
    V4L2_CAP_DEVICE_CAPS = 0x80000000

    nodes = sorted(
        glob.glob("/dev/video*"),
        key=lambda p: int(re.search(r"\d+", p).group()) if re.search(r"\d+", p) else 999,
    )

    for node in nodes:
        idx_match = re.search(r"\d+", node)
        index = int(idx_match.group()) if idx_match else -1
        card_str = ""
        bus_info = ""
        is_capture = False

        # 1. Primary: Fast ioctl query
        try:
            fd = os.open(node, os.O_RDWR | os.O_NONBLOCK)
            try:
                buf = bytearray(104)
                fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf)
                driver, card, bus, version, caps, dev_caps = struct.unpack("<16s32s32sIII12x", buf)
                card_str = card.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                bus_info = bus.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                effective_caps = dev_caps if (caps & V4L2_CAP_DEVICE_CAPS) else caps
                is_capture = bool(effective_caps & V4L2_CAP_VIDEO_CAPTURE)
            finally:
                os.close(fd)
        except Exception:
            # 2. Secondary fallback: check sysfs
            base = os.path.basename(node)
            vname_path = f"/sys/class/video4linux/{base}/name"
            if os.path.exists(vname_path):
                try:
                    with open(vname_path, "r", encoding="utf-8") as vf:
                        card_str = vf.read().strip()
                except Exception:
                    pass
            vidx_path = f"/sys/class/video4linux/{base}/index"
            if os.path.exists(vidx_path):
                try:
                    with open(vidx_path, "r", encoding="utf-8") as vif:
                        if vif.read().strip() == "0":
                            is_capture = True
                except Exception:
                    pass

        if is_capture:
            display_name = f"{card_str} ({bus_info})" if bus_info else (card_str or node)
            cameras.append({
                "device": node,
                "index": index,
                "name": display_name,
                "card": card_str or os.path.basename(node),
                "bus_info": bus_info,
            })

    # 3. Tertiary fallback: If cameras is empty but v4l2-ctl exists, try v4l2-ctl
    if not cameras:
        try:
            out = subprocess.check_output(["v4l2-ctl", "--list-devices"], text=True)
            current_name = ""
            for line in out.splitlines():
                if not line:
                    continue
                if not line.startswith("\t") and not line.startswith(" "):
                    current_name = line.strip().rstrip(":")
                else:
                    dev = line.strip()
                    if dev.startswith("/dev/video"):
                        idx_m = re.search(r"\d+", dev)
                        idx_val = int(idx_m.group()) if idx_m else -1
                        cameras.append({
                            "device": dev,
                            "index": idx_val,
                            "name": current_name,
                            "card": current_name,
                            "bus_info": "",
                        })
        except Exception:
            pass

    return cameras


class SystemCamerasApiHandler(tornado.web.RequestHandler):
    """GET endpoint to list all available video capture devices."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        cameras = list_v4l2_video_capture_devices()
        active_cam = state.cfg.get("camera", {}).get("id", None)
        active_cam_str = str(active_cam).strip() if active_cam is not None else ""

        for cam in cameras:
            cam["is_active"] = (
                str(cam["index"]) == active_cam_str
                or cam["device"] == active_cam_str
                or cam["device"].endswith(f"/video{active_cam_str}")
            )

        self.set_header("Content-Type", "application/json")
        self.write(json.dumps({
            "cameras": cameras,
            "active_camera_id": active_cam,
        }))


class SystemCameraPreviewHandler(tornado.web.RequestHandler):
    """GET endpoint to capture a single preview snapshot from a designated camera."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        device_arg = self.get_argument("device", "").strip()

        if not device_arg:
            self.set_status(400)
            self.write(json.dumps({"error": "Missing device query argument"}))
            return

        active_cam = state.cfg.get("camera", {}).get("id", None)
        active_cam_str = str(active_cam).strip() if active_cam is not None else ""
        is_active = (
            device_arg == active_cam_str
            or device_arg.endswith(f"/video{active_cam_str}")
            or (device_arg.isdigit() and str(active_cam) == device_arg)
        )

        thumb = None

        # Case 1: Device is the currently active camera and streaming in GUI
        if is_active:
            with state.lock:
                if state.latest_raw_frame is not None:
                    thumb = state.latest_raw_frame.copy()

        # Case 2: Device is another camera or active camera frame not yet acquired
        if thumb is None and not is_active:
            try:
                dev_target: Any = int(device_arg) if device_arg.isdigit() else device_arg
                cap = cv2.VideoCapture(dev_target, cv2.CAP_V4L2)
                if not cap.isOpened() and isinstance(dev_target, int):
                    cap = cv2.VideoCapture(f"/dev/video{dev_target}", cv2.CAP_V4L2)

                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        thumb = frame
                cap.release()
            except Exception:
                pass

        # If still None, generate a clean placeholder
        if thumb is None:
            placeholder = np.full((240, 320, 3), (25, 26, 19), dtype=np.uint8)
            cv2.rectangle(placeholder, (2, 2), (317, 237), (45, 55, 72), 1)
            msg = "Active Stream (Live in Station)" if is_active else "Device Busy / No Signal"
            cv2.putText(placeholder, msg, (18, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 160, 160), 1, cv2.LINE_AA)
            thumb = placeholder
        else:
            h, w = thumb.shape[:2]
            if w > 400:
                scale = 400.0 / w
                thumb = cv2.resize(thumb, (400, int(h * scale)), interpolation=cv2.INTER_AREA)

        ok, jpeg_bytes = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            self.set_status(500)
            self.write(b"Failed to encode JPEG")
            return

        self.set_header("Content-Type", "image/jpeg")
        self.set_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.write(jpeg_bytes.tobytes())


class TeachApiHandler(tornado.web.RequestHandler):
    """Endpoints for live arm pose telemetry, gravity compensation mode toggle, and waypoint staging/committing."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        pose_info = _get_live_arm_pose(state)
        with state.lock:
            pose_info["staged_waypoints"] = copy.deepcopy(state.staged_waypoints)
            pose_info["staged_count"] = len(state.staged_waypoints)
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps(pose_info))

    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        robot_worker: RobotWorker = self.application.settings["robot_worker"]
        try:
            body = json.loads(self.request.body or "{}")
            action = body.get("action", "")

            if action == "start":
                robot_worker.submit("start_teach_mode")
                self.write(json.dumps({"success": True, "message": "Starting Teach Mode (Gravity Compensation)..."}))
                return

            if action == "stop":
                robot_worker.submit("stop_teach_mode")
                self.write(json.dumps({"success": True, "message": "Stopping Teach Mode and homing safely..."}))
                return

            if action == "set_gripper" or self.request.path.endswith("/api/teach/gripper"):
                with state.lock:
                    can_move = bool(state.robot_enabled or state.teach_mode_active)
                    dry = state.dry_run or state.arm is None or state.grasp_driver is None
                    driver = state.grasp_driver
                    default_m = state.gripper_ready_open_m
                if not can_move:
                    self.set_status(400)
                    self.write(json.dumps({
                        "success": False,
                        "error": "Robot motors disabled. Enable robot or start Teach Mode first.",
                    }))
                    return
                if "width_mm" in body and body["width_mm"] is not None:
                    width_m = float(body["width_mm"]) / 1000.0
                elif "width_m" in body and body["width_m"] is not None:
                    width_m = float(body["width_m"])
                else:
                    width_m = float(default_m)
                width_m = float(np.clip(width_m, 0.0, 0.096))
                width_mm = round(width_m * 1000.0, 1)

                with state.lock:
                    state.gripper_target_width_m = width_m

                if not dry and driver is not None:
                    driver.set_gripper_distance_nonblocking(width_m, auto_idle=True)

                self.write(json.dumps({
                    "success": True,
                    "width_m": round(width_m, 4),
                    "width_mm": width_mm,
                }))
                return

            if action == "stage_add":
                mode = body.get("mode", "cartesian")
                duration = float(body.get("duration", 2.0))
                gripper = body.get("gripper", "keep")
                gripper_force = _sanitize_gripper_force(body.get("gripper_force"), gripper, default_force=1.2)
                gripper_open_m = _sanitize_gripper_open_m(body.get("gripper_open_m"), gripper)
                live = _get_live_arm_pose(state)

                with state.lock:
                    if mode == "joints":
                        staged_item = {
                            "mode": "joints",
                            "joints": [float(v) for v in live["joints"]],
                            "joints_deg": [float(v) for v in live["joints_deg"]],
                            "duration": duration,
                            "gripper": gripper,
                            "gripper_force": gripper_force,
                            "gripper_open_m": gripper_open_m,
                            "cartesian_ref": dict(live["cartesian"]),
                        }
                    else:
                        staged_item = {
                            "mode": "cartesian",
                            "x": float(live["cartesian"]["x"]),
                            "y": float(live["cartesian"]["y"]),
                            "z": float(live["cartesian"]["z"]),
                            "roll": float(live["cartesian"]["roll"]),
                            "pitch": float(live["cartesian"]["pitch"]),
                            "yaw": float(live["cartesian"]["yaw"]),
                            "duration": duration,
                            "gripper": gripper,
                            "gripper_force": gripper_force,
                            "gripper_open_m": gripper_open_m,
                            "joints_ref": [float(v) for v in live["joints_deg"]],
                        }
                    state.staged_waypoints.append(staged_item)
                    count = len(state.staged_waypoints)
                state.log(f"[TEACH] Recorded waypoint #{count} in [{mode.upper()}] mode.")
                self.write(json.dumps({
                    "success": True,
                    "staged_waypoints": state.staged_waypoints,
                    "count": count,
                }))
                return

            if action == "stage_update":
                index = int(body.get("index", -1))
                with state.lock:
                    if not (0 <= index < len(state.staged_waypoints)):
                        self.set_status(400)
                        self.write(json.dumps({"success": False, "error": "Invalid staged waypoint index."}))
                        return
                    sw = state.staged_waypoints[index]
                    if "duration" in body and body["duration"] is not None:
                        sw["duration"] = max(0.1, round(float(body["duration"]), 2))
                    if "gripper" in body and body["gripper"] is not None:
                        sw["gripper"] = str(body["gripper"])
                    if "gripper_force" in body or "gripper" in body:
                        raw_gf = body.get("gripper_force", sw.get("gripper_force"))
                        sw["gripper_force"] = _sanitize_gripper_force(raw_gf, sw.get("gripper"), default_force=1.2)
                    if "gripper_open_m" in body or "gripper" in body:
                        raw_go = body.get("gripper_open_m", sw.get("gripper_open_m"))
                        sw["gripper_open_m"] = _sanitize_gripper_open_m(raw_go, sw.get("gripper"))
                    count = len(state.staged_waypoints)
                self.write(json.dumps({
                    "success": True,
                    "staged_waypoints": state.staged_waypoints,
                    "count": count,
                }))
                return

            if action == "stage_discard":
                index = int(body.get("index", -1))
                with state.lock:
                    if 0 <= index < len(state.staged_waypoints):
                        removed = state.staged_waypoints.pop(index)
                        state.log(f"[TEACH] Discarded staged waypoint #{index + 1} ({removed.get('mode', 'cartesian')}).")
                    count = len(state.staged_waypoints)
                self.write(json.dumps({
                    "success": True,
                    "staged_waypoints": state.staged_waypoints,
                    "count": count,
                }))
                return

            if action == "stage_clear":
                with state.lock:
                    state.staged_waypoints.clear()
                state.log("[TEACH] Cleared all staged waypoints.")
                self.write(json.dumps({
                    "success": True,
                    "staged_waypoints": [],
                    "count": 0,
                }))
                return

            if action == "commit":
                target = body.get("target", "retreat")
                with state.lock:
                    if not state.staged_waypoints:
                        self.set_status(400)
                        self.write(json.dumps({"success": False, "error": "No staged waypoints to commit."}))
                        return

                    items_to_commit = []
                    for sw in state.staged_waypoints:
                        wp_entry = {}
                        if sw.get("mode") == "joints":
                            wp_entry["joints"] = [round(float(v), 4) for v in sw["joints"]]
                        else:
                            wp_entry["x"] = round(float(sw["x"]), 4)
                            wp_entry["y"] = round(float(sw["y"]), 4)
                            wp_entry["z"] = round(float(sw["z"]), 4)
                            wp_entry["roll"] = round(float(sw.get("roll", 0.0)), 4)
                            wp_entry["pitch"] = round(float(sw.get("pitch", 0.0)), 4)
                            wp_entry["yaw"] = round(float(sw.get("yaw", 0.0)), 4)
                        wp_entry["duration"] = round(float(sw.get("duration", 2.0)), 2)
                        if sw.get("gripper") and sw["gripper"] != "keep":
                            wp_entry["gripper"] = sw["gripper"]
                            gf = _sanitize_gripper_force(sw.get("gripper_force"), sw["gripper"])
                            if gf is not None:
                                wp_entry["gripper_force"] = gf
                            go = _sanitize_gripper_open_m(sw.get("gripper_open_m"), sw["gripper"])
                            if go is not None:
                                wp_entry["gripper_open_m"] = go
                        items_to_commit.append(wp_entry)

                    if target == "approach":
                        state.approach_waypoints.extend(items_to_commit)
                        state.save_waypoints_to_disk()
                        state.log_success(f"[TEACH] Added {len(items_to_commit)} waypoint(s) to Approach sequence.")
                    elif target == "retreat":
                        state.retreat_waypoints.extend(items_to_commit)
                        state.save_waypoints_to_disk()
                        state.log_success(f"[TEACH] Added {len(items_to_commit)} waypoint(s) to Retreat sequence.")
                    elif target in ("fixed_sequence", "rack_post_retreat", "rack_lid_post_retreat", "well_plate_post_retreat"):
                        joint_items = []
                        for sw in state.staged_waypoints:
                            if sw.get("mode") == "joints" and isinstance(sw.get("joints"), (list, tuple)) and len(sw["joints"]) == 6:
                                q_exp = [round(float(v), 5) for v in sw["joints"]]
                            elif isinstance(sw.get("joints_ref"), (list, tuple)) and len(sw["joints_ref"]) == 6:
                                q_exp = [round(float(np.radians(v)), 5) for v in sw["joints_ref"]]
                            else:
                                q_exp = _pose_to_seeded_joints(sw, ctrl=state.controller)
                            grip_val = sw.get("gripper")
                            grip_norm = grip_val if grip_val in ("open", "close") else None
                            joint_items.append({
                                "joints": q_exp,
                                "duration": round(float(sw.get("duration", 2.0)), 2),
                                "gripper": grip_norm,
                                "gripper_force": _sanitize_gripper_force(sw.get("gripper_force"), grip_norm, default_force=1.2),
                                "gripper_open_m": _sanitize_gripper_open_m(sw.get("gripper_open_m"), grip_norm),
                            })
                        if target == "fixed_sequence":
                            state.fixed_waypoints.extend(joint_items)
                            state.save_waypoints_to_disk()
                            state.log_success(f"[TEACH] Added {len(joint_items)} Joint-Space waypoint(s) to Fixed Motion sequence.")
                        elif target == "well_plate_post_retreat":
                            state.well_plate_picking.setdefault("post_retreat_waypoints", []).extend(joint_items)
                            state.save_waypoints_to_disk()
                            state.log_success(f"[TEACH] Added {len(joint_items)} Joint-Space waypoint(s) to Well Plate Post-Retreat sequence.")
                        elif target == "rack_lid_post_retreat":
                            state.rack_picking.setdefault("lid_post_retreat_waypoints", []).extend(joint_items)
                            state.save_waypoints_to_disk()
                            state.log_success(f"[TEACH] Added {len(joint_items)} Joint-Space waypoint(s) to Rack Lid Post-Retreat sequence.")
                        else:
                            state.rack_picking.setdefault("post_retreat_waypoints", []).extend(joint_items)
                            state.save_waypoints_to_disk()
                            state.log_success(f"[TEACH] Added {len(joint_items)} Joint-Space waypoint(s) to Rack Post-Retreat sequence.")
                    elif target == "falcon_drop_slots":
                        existing_slots = state.falcon_drop_rack.setdefault("slots", [])
                        hover_dz = float(state.falcon_drop_rack.get("hover_dz_m", 0.06))
                        start_num = len(existing_slots) + 1
                        new_slots = []
                        for offset_i, sw in enumerate(state.staged_waypoints):
                            q_seed: Optional[Any] = None
                            if sw.get("mode") == "joints" and isinstance(sw.get("joints"), (list, tuple)) and len(sw["joints"]) == 6:
                                q_seed = [float(v) for v in sw["joints"]]
                                cref = sw.get("cartesian_ref") if isinstance(sw.get("cartesian_ref"), dict) else {}
                                sx, sy, sz = float(cref.get("x", 0.35)), float(cref.get("y", 0.25)), float(cref.get("z", 0.22))
                                sr, sp, syaw = float(cref.get("roll", 0.0)), float(cref.get("pitch", 0.0)), float(cref.get("yaw", 0.0))
                                if joint_to_pose is not None:
                                    try:
                                        fk_p, fk_rpy = joint_to_pose(np.asarray(q_seed, dtype=np.float64))
                                        sx, sy, sz = float(fk_p[0]), float(fk_p[1]), float(fk_p[2])
                                        sr, sp, syaw = float(fk_rpy[0]), float(fk_rpy[1]), float(fk_rpy[2])
                                    except Exception:
                                        pass
                            else:
                                sx = float(sw.get("x", 0.35))
                                sy = float(sw.get("y", 0.25))
                                sz = float(sw.get("z", 0.22))
                                sr = float(sw.get("roll", 0.0))
                                sp = float(sw.get("pitch", 0.0))
                                syaw = float(sw.get("yaw", 0.0))
                                if isinstance(sw.get("joints_ref"), (list, tuple)) and len(sw["joints_ref"]) == 6:
                                    q_seed = [float(np.radians(v)) for v in sw["joints_ref"]]

                            open_mm = 55
                            if sw.get("gripper") == "open" and sw.get("gripper_open_m") is not None:
                                open_mm = int(round(float(sw["gripper_open_m"]) * 1000.0))

                            cand_slot = _sanitize_drop_slot({
                                "name": f"Slot {start_num + offset_i}",
                                "x": sx,
                                "y": sy,
                                "z": sz,
                                "roll": sr,
                                "pitch": sp,
                                "yaw": syaw,
                                "duration": float(sw.get("duration", 2.0)),
                                "descend_duration": 1.5,
                                "open_mm": open_mm,
                                "enabled": True,
                                "occupied": False,
                                "joints_drop": q_seed,
                            }, index=start_num + offset_i - 1)
                            if solve_ik is not None:
                                q_drop, q_pre = _resolve_drop_slot_ik(cand_slot, hover_dz, q_seed=q_seed, ctrl=state.controller)
                                cand_slot["joints_drop"] = q_drop
                                cand_slot["joints_pre"] = q_pre
                            new_slots.append(cand_slot)
                        existing_slots.extend(new_slots)
                        state.save_waypoints_to_disk()
                        state.log_success(f"[TEACH] Added {len(new_slots)} Drop Slot(s) to Falcon Drop Rack (XYZ + RPY preserved).")
                    elif target == "ready_pose":
                        last_item = state.staged_waypoints[-1]
                        if last_item.get("mode") == "joints":
                            pos = np.array([0.35, 0.0, 0.28])
                            rpy = np.array([0.0, 0.60, 0.0])
                            if joint_to_pose is not None:
                                try:
                                    pos, rpy = joint_to_pose(np.array(last_item["joints"]))
                                except Exception:
                                    pass
                            rx, ry, rz = pos
                            rr, rp, ryaw = rpy
                        else:
                            rx, ry, rz = last_item["x"], last_item["y"], last_item["z"]
                            rr, rp, ryaw = last_item["roll"], last_item["pitch"], last_item["yaw"]

                        if "robot" not in state.cfg:
                            state.cfg["robot"] = {}
                        state.cfg["robot"]["ready_pose"] = {
                            "x": round(float(rx), 4),
                            "y": round(float(ry), 4),
                            "z": round(float(rz), 4),
                            "roll": round(float(rr), 4),
                            "pitch": round(float(rp), 4),
                            "yaw": round(float(ryaw), 4),
                        }
                        with open(state.cfg_path, "w", encoding="utf-8") as f:
                            yaml.dump(state.cfg, f, default_flow_style=False, sort_keys=False)
                        state.log_success(f"[TEACH] Ready Pose updated in {state.cfg_path.name}: ({rx:.3f}, {ry:.3f}, {rz:.3f})")

                self.write(json.dumps({"success": True, "message": f"Successfully exported to {target}."}))
                return

            self.set_status(400)
            self.write(json.dumps({"error": f"Unknown action: {action}"}))
        except Exception as e:
            state.log_error(f"Teach API error: {e}", exc=e, source="TeachAPI")
            self.set_status(500)
            self.write(json.dumps({"error": str(e)}))


class CalibOverlayApiHandler(tornado.web.RequestHandler):
    """GET and POST endpoints to query and switch the active live video stream overlay mode."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        with state.lock:
            mode = getattr(state, "active_overlay_mode", "station")
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps({"overlay_mode": mode}))

    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        try:
            body = json.loads(self.request.body or "{}")
            tab = str(body.get("tab") or body.get("mode") or "station").lower()
            if tab in ("camera-calib", "camera_calib"):
                mode = "camera_calib"
            elif tab in ("handeye-calib", "hand_eye_calib", "handeye"):
                mode = "hand_eye_calib"
            elif tab in ("rack-picking", "rack_picking", "rack"):
                mode = "rack_picking"
            elif tab in ("well-plate", "well_plate", "well_plate_picking", "well-plate-picking", "wellplate"):
                mode = "well_plate_picking"
            else:
                mode = "station"
            with state.lock:
                state.active_overlay_mode = mode
            self.set_header("Content-Type", "application/json")
            self.write(json.dumps({"success": True, "overlay_mode": mode}))
        except Exception as e:
            self.set_status(500)
            self.write(json.dumps({"error": str(e)}))


class CameraCalibApiHandler(tornado.web.RequestHandler):
    """GET and POST endpoints for camera checkerboard detection, sample capture, and intrinsics solving."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        with state.lock:
            samples_summary = [
                {"id": s["id"], "time": s["time"], "num_corners": s["num_corners"]}
                for s in state.camera_calib_samples
            ]
            data = {
                "rows": state.camera_calib_rows,
                "cols": state.camera_calib_cols,
                "square_size_m": state.camera_calib_square_size_m,
                "num_samples": len(state.camera_calib_samples),
                "samples": samples_summary,
                "calculated": state.camera_calib_K is not None,
                "K": state.camera_calib_K.tolist() if state.camera_calib_K is not None else None,
                "D": state.camera_calib_D.tolist() if state.camera_calib_D is not None else None,
                "rms": round(state.camera_calib_rms, 4) if state.camera_calib_rms is not None else None,
                "corners_found": getattr(state, "camera_calib_status", "idle") == "corners_found",
                "active_intrinsics_file": state.cfg.get("camera", {}).get("intrinsics_file", ""),
            }
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps(data))

    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        try:
            body = json.loads(self.request.body or "{}")
            action = body.get("action", "")

            if action == "capture":
                with state.lock:
                    corners = state.camera_calib_current_corners
                    cols = state.camera_calib_cols
                    rows = state.camera_calib_rows
                    sq_m = state.camera_calib_square_size_m
                    dry = state.dry_run

                if corners is None:
                    if dry:
                        w, h = 1280, 720
                        step_x = max(20, int(w * 0.05))
                        step_y = max(20, int(h * 0.06))
                        start_x = int(w * 0.5 - (cols - 1) * step_x / 2.0)
                        start_y = int(h * 0.5 - (rows - 1) * step_y / 2.0)
                        corners_list = []
                        for r in range(rows):
                            for c in range(cols):
                                corners_list.append([start_x + c * step_x, start_y + r * step_y])
                        corners = np.array(corners_list, dtype=np.float32).reshape(-1, 1, 2)
                    else:
                        self.set_status(400)
                        self.write(json.dumps({"success": False, "error": "No checkerboard corners detected in current camera view."}))
                        return

                # Build 3D object points
                objp = np.zeros((cols * rows, 3), np.float32)
                objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
                objp *= sq_m

                with state.lock:
                    sample_id = len(state.camera_calib_samples) + 1
                    state.camera_calib_objpoints.append(objp)
                    state.camera_calib_imgpoints.append(corners)
                    state.camera_calib_samples.append({
                        "id": sample_id,
                        "time": time.strftime("%H:%M:%S"),
                        "num_corners": len(corners),
                    })
                    count = len(state.camera_calib_samples)

                state.log_success(f"[CAMERA CALIB] Captured sample #{sample_id} ({cols*rows} corners). Total: {count}")
                self.write(json.dumps({"success": True, "count": count, "message": f"Sample #{sample_id} captured successfully."}))
                return

            if action == "delete_sample":
                index = int(body.get("index", -1))
                with state.lock:
                    if 0 <= index < len(state.camera_calib_samples):
                        state.camera_calib_samples.pop(index)
                        state.camera_calib_objpoints.pop(index)
                        state.camera_calib_imgpoints.pop(index)
                        for i, s in enumerate(state.camera_calib_samples, start=1):
                            s["id"] = i
                    count = len(state.camera_calib_samples)
                state.log(f"[CAMERA CALIB] Deleted sample index {index}. Remaining: {count}")
                self.write(json.dumps({"success": True, "count": count}))
                return

            if action == "clear":
                with state.lock:
                    state.camera_calib_samples.clear()
                    state.camera_calib_objpoints.clear()
                    state.camera_calib_imgpoints.clear()
                    state.camera_calib_K = None
                    state.camera_calib_D = None
                    state.camera_calib_rms = None
                state.log("[CAMERA CALIB] Cleared all collected samples.")
                self.write(json.dumps({"success": True, "count": 0}))
                return

            if action == "calculate":
                with state.lock:
                    objpoints = list(state.camera_calib_objpoints)
                    imgpoints = list(state.camera_calib_imgpoints)

                if len(imgpoints) < 3:
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": f"Minimum 3 samples required to calculate intrinsics (currently {len(imgpoints)})."}))
                    return

                try:
                    h, w = 720, 1280
                    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                        objpoints, imgpoints, (w, h), None, None
                    )
                    with state.lock:
                        state.camera_calib_K = mtx
                        state.camera_calib_D = dist
                        state.camera_calib_rms = float(ret)
                    state.log_success(f"[CAMERA CALIB] Intrinsics solved! RMS error: {ret:.4f} px across {len(imgpoints)} samples.")
                    self.write(json.dumps({
                        "success": True,
                        "rms": round(float(ret), 4),
                        "K": mtx.tolist(),
                        "D": dist.tolist(),
                    }))
                except Exception as calib_err:
                    state.log_error(f"[CAMERA CALIB] Calculation failed: {calib_err}", exc=calib_err, source="CameraCalib")
                    self.set_status(500)
                    self.write(json.dumps({"success": False, "error": str(calib_err)}))
                return

            if action == "save":
                with state.lock:
                    K = state.camera_calib_K
                    D = state.camera_calib_D
                    rms = state.camera_calib_rms
                    focus_val = float(state.cfg.get("camera", {}).get("focus", 0.0))

                if K is None or D is None or rms is None:
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": "No calculated calibration results to save. Run calculation first."}))
                    return

                filename = str(body.get("filename", "intrinsics_Nov08_Focus_0.npz")).strip()
                if not filename.endswith(".npz"):
                    filename += ".npz"

                out_dir = PROJECT_ROOT / "config" / "calibration" / "webcam"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / filename

                np.savez(
                    str(out_path),
                    camera_matrix=K,
                    distortion_coefficients=D,
                    rms_error=np.array([rms]),
                    image_width=np.array([1280]),
                    image_height=np.array([720]),
                    focus_absolute=np.array([focus_val]),
                )
                state.log_success(f"[CAMERA CALIB] Saved calibration to {out_path.name}.")
                self.write(json.dumps({"success": True, "filename": filename, "path": str(out_path)}))
                return

            if action == "apply":
                filename = str(body.get("filename", "")).strip()
                if not filename:
                    filename = "intrinsics_Nov08_Focus_0.npz"
                if not filename.endswith(".npz"):
                    filename += ".npz"

                rel_path = f"config/calibration/webcam/{filename}"
                with state.lock:
                    if "camera" not in state.cfg:
                        state.cfg["camera"] = {}
                    state.cfg["camera"]["intrinsics_file"] = rel_path
                    with open(state.cfg_path, "w", encoding="utf-8") as f:
                        yaml.dump(state.cfg, f, default_flow_style=False, sort_keys=False)

                state.log_success(f"[CAMERA CALIB] Set active intrinsics to {rel_path} in default.yaml.")
                self.write(json.dumps({"success": True, "active_intrinsics_file": rel_path}))
                return

            self.set_status(400)
            self.write(json.dumps({"error": f"Unknown action: {action}"}))
        except Exception as e:
            state.log_error(f"Camera Calib API error: {e}", exc=e, source="CameraCalibAPI")
            self.set_status(500)
            self.write(json.dumps({"error": str(e)}))


class HandEyeCalibApiHandler(tornado.web.RequestHandler):
    """GET and POST endpoints for automated and manual eye-in-hand calibration."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        with state.lock:
            samples_summary = [
                {
                    "id": s["id"],
                    "time": s["time"],
                    "marker_id": s["marker_id"],
                    "cartesian_pose": s.get("cartesian_pose", {}),
                }
                for s in state.handeye_samples
            ]
            T_res = state.handeye_calculated_T
            t_vec = None
            rpy_deg = None
            rpy_rad = None
            if T_res is not None:
                t_vec = [round(float(v), 4) for v in T_res[:3, 3]]
                euler = rotation_matrix_to_euler_zyx(T_res[:3, :3])
                rpy_rad = [round(float(v), 4) for v in euler]
                rpy_deg = [round(float(np.degrees(v)), 2) for v in euler]

            data = {
                "mode": getattr(state, "handeye_calib_mode", "auto"),
                "auto_running": getattr(state, "handeye_auto_running", False),
                "auto_paused": getattr(state, "handeye_auto_paused", False),
                "auto_current_pose": getattr(state, "handeye_auto_current_pose", 0),
                "auto_total_poses": getattr(state, "handeye_auto_total_poses", len(CALIB_POSES_XYZ)),
                "manual_running": getattr(state, "handeye_manual_running", False),
                "num_samples": len(state.handeye_samples),
                "samples": samples_summary,
                "calculated": T_res is not None,
                "T": T_res.tolist() if T_res is not None else None,
                "translation": t_vec,
                "rpy_deg": rpy_deg,
                "rpy_rad": rpy_rad,
                "method": getattr(state, "handeye_calculated_method", "TSAI"),
                "marker_detected": getattr(state, "handeye_marker_detected", False),
                "marker_tvec": getattr(state, "handeye_current_marker_tvec", None),
                "marker_rpy": getattr(state, "handeye_current_marker_rpy", None),
                "active_hand_eye_file": state.cfg.get("calibration", {}).get("hand_eye_file", "hand_eye.npz"),
            }
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps(data))

    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        robot_worker: RobotWorker = self.application.settings["robot_worker"]
        try:
            body = json.loads(self.request.body or "{}")
            action = body.get("action", "")

            if action == "set_mode":
                mode = str(body.get("mode", "auto")).lower()
                with state.lock:
                    state.handeye_calib_mode = "manual" if mode == "manual" else "auto"
                self.write(json.dumps({"success": True, "mode": state.handeye_calib_mode}))
                return

            if action == "start_auto":
                robot_worker.submit("start_auto_handeye")
                self.write(json.dumps({"success": True}))
                return

            if action == "pause_auto":
                with state.lock:
                    state.handeye_auto_paused = True
                state.log("[HAND-EYE] Automated calibration sweep paused.")
                self.write(json.dumps({"success": True, "paused": True}))
                return

            if action == "resume_auto":
                with state.lock:
                    state.handeye_auto_paused = False
                state.log("[HAND-EYE] Automated calibration sweep resumed.")
                self.write(json.dumps({"success": True, "paused": False}))
                return

            if action == "stop_auto":
                with state.lock:
                    state.handeye_auto_running = False
                    state.handeye_auto_paused = False
                state.log("[HAND-EYE] Stopping automated sweep and returning arm to safe home...")
                self.write(json.dumps({"success": True}))
                return

            if action == "start_manual":
                robot_worker.submit("start_manual_handeye")
                self.write(json.dumps({"success": True}))
                return

            if action == "stop_manual":
                robot_worker.submit("stop_manual_handeye")
                self.write(json.dumps({"success": True}))
                return

            if action == "capture_manual_sample":
                with state.lock:
                    dry = state.dry_run
                    arm = state.arm
                    driver = state.grasp_driver
                    marker_pose = state.handeye_current_marker_pose

                if marker_pose is None:
                    if dry:
                        marker_pose = np.eye(4, dtype=np.float64)
                        marker_pose[:3, 3] = [0.02, 0.01, 0.45]
                    else:
                        self.set_status(400)
                        self.write(json.dumps({"success": False, "error": "No ArUco marker currently detected. Point camera at AprilTag."}))
                        return

                live = _get_live_arm_pose(state)
                if not dry and driver is not None:
                    T_g2b = driver.get_tcp_pose()
                else:
                    cp = live["cartesian"]
                    T_g2b = pose6d_to_mat4(cp["x"], cp["y"], cp["z"], cp["roll"], cp["pitch"], cp["yaw"])

                with state.lock:
                    sample_id = len(state.handeye_samples) + 1
                    state.handeye_samples.append({
                        "id": sample_id,
                        "time": time.strftime("%H:%M:%S"),
                        "marker_id": 0,
                        "T_gripper2base": T_g2b.tolist(),
                        "T_marker2cam": marker_pose.tolist(),
                        "cartesian_pose": live["cartesian"],
                    })
                    count = len(state.handeye_samples)

                state.log_success(f"[HAND-EYE] Captured manual sample #{sample_id}. Total: {count}")
                self.write(json.dumps({"success": True, "count": count}))
                return

            if action == "delete_sample":
                index = int(body.get("index", -1))
                with state.lock:
                    if 0 <= index < len(state.handeye_samples):
                        state.handeye_samples.pop(index)
                        for i, s in enumerate(state.handeye_samples, start=1):
                            s["id"] = i
                    count = len(state.handeye_samples)
                self.write(json.dumps({"success": True, "count": count}))
                return

            if action == "clear":
                with state.lock:
                    state.handeye_samples.clear()
                    state.handeye_calculated_T = None
                state.log("[HAND-EYE] Cleared all collected samples.")
                self.write(json.dumps({"success": True, "count": 0}))
                return

            if action == "calculate":
                method = str(body.get("method", "TSAI")).upper()
                with state.lock:
                    samples = list(state.handeye_samples)

                if len(samples) < 3:
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": f"Minimum 3 samples required to solve hand-eye (currently {len(samples)}). 15+ recommended."}))
                    return

                try:
                    calibrator = HandEyeCalibrator(mode=CalibMode.EYE_IN_HAND, method=method)
                    for s in samples:
                        calibrator.add_sample(np.array(s["T_gripper2base"]), np.array(s["T_marker2cam"]))

                    res = calibrator.calibrate(min_samples=min(3, len(samples)))
                    with state.lock:
                        state.handeye_calculated_T = res.T_result
                        state.handeye_calculated_method = method

                    t_vec = [round(float(v), 4) for v in res.T_result[:3, 3]]
                    euler = rotation_matrix_to_euler_zyx(res.T_result[:3, :3])
                    rpy_deg = [round(float(np.degrees(v)), 2) for v in euler]
                    rpy_rad = [round(float(v), 4) for v in euler]

                    state.log_success(f"[HAND-EYE] Hand-Eye transformation solved ({method})! Translation: X={t_vec[0]:.3f}m, Y={t_vec[1]:.3f}m, Z={t_vec[2]:.3f}m")
                    self.write(json.dumps({
                        "success": True,
                        "T": res.T_result.tolist(),
                        "translation": t_vec,
                        "rpy_deg": rpy_deg,
                        "rpy_rad": rpy_rad,
                        "method": method,
                        "n_samples": res.n_samples,
                    }))
                except Exception as calc_err:
                    state.log_error(f"[HAND-EYE] Calculation failed: {calc_err}", exc=calc_err, source="HandEyeCalib")
                    self.set_status(500)
                    self.write(json.dumps({"success": False, "error": str(calc_err)}))
                return

            if action == "save":
                with state.lock:
                    T = state.handeye_calculated_T
                    method = getattr(state, "handeye_calculated_method", "TSAI")
                    n_samples = len(state.handeye_samples)

                if T is None:
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": "No calculated hand-eye matrix to save. Run calculation first."}))
                    return

                filename = str(body.get("filename", "hand_eye.npz")).strip()
                if not filename.endswith(".npz"):
                    filename += ".npz"

                out_dir = PROJECT_ROOT / "config" / "calibration" / "webcam"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / filename

                res_obj = CalibResult(T_result=T, mode=CalibMode.EYE_IN_HAND.value, n_samples=n_samples, method=method)
                HandEyeCalibrator.save(res_obj, out_path)
                state.log_success(f"[HAND-EYE] Saved hand-eye calibration matrix to {out_path.name}.")
                self.write(json.dumps({"success": True, "filename": filename, "path": str(out_path)}))
                return

            if action == "apply":
                filename = str(body.get("filename", "")).strip()
                if not filename:
                    filename = "hand_eye.npz"
                if not filename.endswith(".npz"):
                    filename += ".npz"

                with state.lock:
                    if "calibration" not in state.cfg:
                        state.cfg["calibration"] = {}
                    state.cfg["calibration"]["hand_eye_file"] = filename
                    with open(state.cfg_path, "w", encoding="utf-8") as f:
                        yaml.dump(state.cfg, f, default_flow_style=False, sort_keys=False)

                    if state.handeye_calculated_T is not None:
                        state.T_hand_eye = np.copy(state.handeye_calculated_T)

                state.log_success(f"[HAND-EYE] Set active hand-eye matrix to {filename} in default.yaml and hot-reloaded active runtime.")
                self.write(json.dumps({"success": True, "active_hand_eye_file": filename}))
                return

            self.set_status(400)
            self.write(json.dumps({"error": f"Unknown action: {action}"}))
        except Exception as e:
            state.log_error(f"Hand-Eye Calib API error: {e}", exc=e, source="HandEyeCalibAPI")
            self.set_status(500)
            self.write(json.dumps({"error": str(e)}))


class BenchmarkApiHandler(tornado.web.RequestHandler):
    """GET/POST endpoints for unified Batch Reliability & Cycle-Time Benchmark state."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps({"success": True, **state.benchmark.get_status_summary()}))

    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        try:
            body = json.loads(self.request.body or "{}")
            action = str(body.get("action", "configure")).strip()

            if action == "configure":
                summary = state.benchmark.configure(
                    armed=body.get("armed"),
                    area_id=body.get("area_id"),
                    expected_tubes=body.get("expected_tubes"),
                    target_batches=body.get("target_batches"),
                    session_id=body.get("session_id"),
                )
                self.write(json.dumps({"success": True, **summary}))
                return

            if action == "new_session":
                raw_name = body.get("session_id") or time.strftime("session_%Y%m%d_%H%M%S")
                sid = sanitize_identifier(raw_name, default=time.strftime("session_%Y%m%d_%H%M%S"))
                state.benchmark.set_session(sid)
                summary = state.benchmark.configure(
                    armed=body.get("armed"),
                    area_id=body.get("area_id"),
                    expected_tubes=body.get("expected_tubes"),
                    target_batches=body.get("target_batches"),
                )
                state.log(f"[BENCHMARK] Switched to session '{sid}'.")
                self.write(json.dumps({"success": True, **summary}))
                return

            if action == "update_outcomes":
                batch_id = str(body.get("batch_id", "")).strip()
                if not batch_id:
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": "Missing batch_id."}))
                    return
                summary = state.benchmark.update_batch_outcomes(
                    batch_id,
                    outcomes_by_tube=body.get("outcomes"),
                    expected_tubes=body.get("expected_tubes"),
                    miss_detect_delta=int(body.get("miss_detect_delta", 0) or 0),
                )
                self.write(json.dumps({"success": True, **summary}))
                return

            if action == "exclude_batch":
                batch_id = str(body.get("batch_id", "")).strip()
                excluded = bool(body.get("excluded", True))
                if not batch_id:
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": "Missing batch_id."}))
                    return
                summary = state.benchmark.set_batch_excluded(batch_id, excluded)
                verb = "excluded" if excluded else "restored"
                state.log(f"[BENCHMARK] Batch '{batch_id}' {verb} (area count updated).")
                self.write(json.dumps({"success": True, **summary}))
                return

            if action == "undo_last_batch":
                batch_id = body.get("batch_id")
                summary = state.benchmark.undo_last_batch(batch_id=str(batch_id) if batch_id else None)
                state.log("[BENCHMARK] Undid last batch and decremented area counter.")
                self.write(json.dumps({"success": True, **summary}))
                return

            self.set_status(400)
            self.write(json.dumps({"success": False, "error": f"Unknown benchmark action: {action}"}))
        except (KeyError, ValueError) as ue:
            self.set_status(400)
            self.write(json.dumps({"success": False, "error": str(ue)}))
        except Exception as e:
            state.log_error(f"Benchmark API error: {e}", exc=e, source="BenchmarkAPI")
            self.set_status(500)
            self.write(json.dumps({"success": False, "error": str(e)}))


class BenchmarkExportHandler(tornado.web.RequestHandler):
    """Download active benchmark trials.csv."""

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        trials_path = state.benchmark.trials_path
        if not trials_path.exists():
            content = ",".join(
                (
                    "timestamp_iso", "session_id", "dry_run", "area_id", "batch_id", "batch_seq",
                    "expected_tubes", "detected_tubes", "tube_pos_in_batch", "tube_id", "label",
                    "conf", "p_base_x", "p_base_y", "p_base_z", "yolo_ms", "rayplane_ms",
                    "t_pick_active_s", "t_batch_s", "grasp_stalled", "closed_width_mm", "outcome",
                )
            ) + "\n"
        else:
            content = trials_path.read_text(encoding="utf-8")
        self.set_header("Content-Type", "text/csv; charset=utf-8")
        self.set_header("Content-Disposition", f'attachment; filename="{state.benchmark.session_id}_trials.csv"')
        self.write(content)


# ==============================================================================
# HTML FRONTEND DASHBOARD
# ==============================================================================

INDEX_HTML = (Path(__file__).resolve().parent / "web_grasp_gui.html").read_text(encoding="utf-8")


class RackApiHandler(tornado.web.RequestHandler):
    """GET and POST endpoints for Option B AprilTag Rack / Well Plate Picking config, IK preview, and execution."""

    def initialize(self, default_profile: str = "rack") -> None:
        self._default_profile = _normalize_rack_profile(default_profile)

    def _resolve_profile(self, body: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        raw_p = (body or {}).get("profile") or self.get_query_argument("profile", self._default_profile)
        return _rack_profile_meta(raw_p)

    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        state.check_and_reload_if_modified()
        pmeta = self._resolve_profile()
        with state.lock:
            ctrl = state.controller
            rack_cfg = copy.deepcopy(getattr(state, pmeta["cfg_attr"]))
            post_fk = _compute_fixed_sequence_fk_list(rack_cfg.get("post_retreat_waypoints", []), ctrl=ctrl)
            lid_post_fk = _compute_fixed_sequence_fk_list(rack_cfg.get("lid_post_retreat_waypoints", []), ctrl=ctrl)
            raw_xyz = getattr(state, pmeta["xyz_attr"], None)
            marker_xyz = list(raw_xyz) if raw_xyz is not None else None
            marker_det = bool(getattr(state, pmeta["detected_attr"], False))
            plan = copy.deepcopy(getattr(state, pmeta["floors_attr"], None))
            if marker_xyz is not None and plan is None:
                try:
                    plan = _compute_rack_floor_plan(marker_xyz, rack_cfg, ctrl=ctrl)
                except Exception:
                    plan = None
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps({
            "profile": pmeta["profile"],
            pmeta["yaml_key"]: rack_cfg,
            "post_retreat_waypoints_fk": post_fk,
            "lid_post_retreat_waypoints_fk": lid_post_fk,
            "marker_detected": marker_det,
            "marker_xyz": marker_xyz,
            "computed_floors": plan,
            "waypoints_file": state.waypoints_cfg_path.name,
        }))

    def post(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        robot_worker: RobotWorker = self.application.settings["robot_worker"]
        self.set_header("Content-Type", "application/json")
        try:
            body = json.loads(self.request.body or "{}")
            pmeta = self._resolve_profile(body)
            cfg_key = pmeta["yaml_key"]
            action = str(body.get("action", "update")).strip().lower()

            if action == "update":
                with state.lock:
                    merged = copy.deepcopy(getattr(state, pmeta["cfg_attr"]))
                    if isinstance(body.get(cfg_key), dict):
                        incoming = body[cfg_key]
                    elif isinstance(body.get("rack_picking"), dict):
                        incoming = body["rack_picking"]
                    else:
                        incoming = body
                    for key in (
                        "two_stage_mode", "sequence_order", "lid_overrides",
                        "marker", "scan_ready_pose", "approach_rpy", "offsets", "gripper", "durations",
                        "seed_joints", "floors", "lid_post_retreat_waypoints", "post_retreat_waypoints",
                    ):
                        if key in incoming:
                            if isinstance(incoming[key], dict) and isinstance(merged.get(key), dict):
                                merged[key] = {**merged[key], **incoming[key]}
                            else:
                                merged[key] = incoming[key]
                    sanitized = _sanitize_rack_picking_config(
                        merged, cfg=state.cfg, default_marker_id=pmeta["default_marker_id"]
                    )
                    setattr(state, pmeta["cfg_attr"], sanitized)
                    post_fk = _compute_fixed_sequence_fk_list(sanitized.get("post_retreat_waypoints", []), ctrl=state.controller)
                    lid_post_fk = _compute_fixed_sequence_fk_list(sanitized.get("lid_post_retreat_waypoints", []), ctrl=state.controller)
                    raw_xyz = getattr(state, pmeta["xyz_attr"], None)
                    marker_xyz = list(raw_xyz) if raw_xyz is not None else None
                    plan = _compute_rack_floor_plan(marker_xyz, sanitized, ctrl=state.controller) if marker_xyz is not None else None
                    setattr(state, pmeta["floors_attr"], plan)
                    if body.get("save_to_disk", True):
                        state.save_waypoints_to_disk()
                self.write(json.dumps({
                    "success": True,
                    "profile": pmeta["profile"],
                    cfg_key: sanitized,
                    "post_retreat_waypoints_fk": post_fk,
                    "lid_post_retreat_waypoints_fk": lid_post_fk,
                    "computed_floors": plan,
                }))
                return

            if action == "preview_plan":
                with state.lock:
                    rack_cfg = copy.deepcopy(getattr(state, pmeta["cfg_attr"]))
                    raw_override = body.get(cfg_key) if isinstance(body.get(cfg_key), dict) else body.get("rack_picking")
                    if isinstance(raw_override, dict):
                        rack_cfg = _sanitize_rack_picking_config(
                            {**rack_cfg, **raw_override}, cfg=state.cfg, default_marker_id=pmeta["default_marker_id"]
                        )
                    raw_xyz = getattr(state, pmeta["xyz_attr"], None)
                    marker_xyz = body.get("marker_xyz") or (list(raw_xyz) if raw_xyz is not None else None)
                    ctrl = state.controller
                if marker_xyz is None:
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": "No AprilTag marker coordinates scanned yet."}))
                    return
                plan = _compute_rack_floor_plan(marker_xyz, rack_cfg, ctrl=ctrl, floor_indices=body.get("floor_indices"))
                with state.lock:
                    setattr(state, pmeta["floors_attr"], plan)
                self.write(json.dumps({"success": True, "profile": pmeta["profile"], "computed_floors": plan}))
                return

            if action == "compute_offsets_from_live_pose":
                live = _get_live_arm_pose(state)
                cart = live["cartesian"]
                with state.lock:
                    raw_xyz = getattr(state, pmeta["xyz_attr"], None)
                    marker_xyz = body.get("marker_xyz") or (list(raw_xyz) if raw_xyz is not None else None)
                    if marker_xyz is None:
                        self.set_status(400)
                        self.write(json.dumps({"success": False, "error": "Scan or place AprilTag marker in view before measuring live offsets."}))
                        return
                    xm, ym, zm = [float(v) for v in marker_xyz]
                    target_kind = str(body.get("target", "xy_pregrasp"))
                    rack_cfg = copy.deepcopy(getattr(state, pmeta["cfg_attr"]))
                    if target_kind in ("xy_pregrasp", "all_floor"):
                        rack_cfg["offsets"]["dx_pre_m"] = round(float(cart["x"]) - xm, 4)
                        rack_cfg["offsets"]["dy_m"] = round(float(cart["y"]) - ym, 4)
                    if target_kind in ("floor_z", "floor_lid_z", "all_floor"):
                        f_idx = int(body.get("floor_index", 0))
                        floors = rack_cfg.get("floors", [])
                        if not (0 <= f_idx < len(floors)):
                            self.set_status(400)
                            self.write(json.dumps({"success": False, "error": "Invalid floor_index."}))
                            return
                        if target_kind == "floor_lid_z":
                            floors[f_idx]["lid_dz_m"] = round(float(cart["z"]) - zm, 4)
                        else:
                            floors[f_idx]["dz_m"] = round(float(cart["z"]) - zm, 4)
                    sanitized = _sanitize_rack_picking_config(
                        rack_cfg, cfg=state.cfg, default_marker_id=pmeta["default_marker_id"]
                    )
                    setattr(state, pmeta["cfg_attr"], sanitized)
                    plan = _compute_rack_floor_plan([xm, ym, zm], sanitized, ctrl=state.controller)
                    setattr(state, pmeta["floors_attr"], plan)
                    if body.get("save_to_disk", True):
                        state.save_waypoints_to_disk()
                self.write(json.dumps({"success": True, "profile": pmeta["profile"], cfg_key: sanitized, "computed_floors": plan}))
                return

            if action == "generate_place_sequence":
                try:
                    with state.lock:
                        ctrl = state.controller
                        rack_cfg = copy.deepcopy(getattr(state, pmeta["cfg_attr"]))
                    joints_in = body.get("joints")
                    if joints_in is None and body.get("index") is not None:
                        pr_list = rack_cfg.get("post_retreat_waypoints", [])
                        p_idx = int(body["index"])
                        if not (0 <= p_idx < len(pr_list)):
                            raise ValueError(f"Post-retreat waypoint index {p_idx} out of range.")
                        joints_in = pr_list[p_idx].get("joints")
                    gen = _generate_cartesian_place_sequence(
                        joints_in,
                        lift_z_m=float(body.get("lift_z_m", 0.025)),
                        pre_duration_s=float(body.get("pre_duration_s", 2.0)),
                        insert_duration_s=float(body.get("insert_duration_s", 3.0)),
                        retract_duration_s=float(body.get("retract_duration_s", 1.5)),
                        settle_s=float(body.get("settle_s", 0.4)),
                        gripper_open_m=body.get("gripper_open_m", 0.072),
                        ctrl=ctrl,
                    )
                    self.write(json.dumps({
                        "success": True,
                        "profile": pmeta["profile"],
                        "waypoints": gen["waypoints"],
                        "fk_list": gen["fk_list"],
                    }))
                except (ValueError, RuntimeError, TypeError) as exc:
                    self.set_status(400)
                    self.write(json.dumps({"success": False, "error": str(exc)}))
                return

            if action == "scan":
                robot_worker.submit("rack_scan", {"move_to_ready": bool(body.get("move_to_ready", True)), "profile": pmeta["profile"]})
                self.write(json.dumps({"success": True, "profile": pmeta["profile"]}))
                return

            if action == "execute":
                robot_worker.submit("rack_execute", {
                    "profile": pmeta["profile"],
                    "mode": str(body.get("mode", "all")),
                    "scan_first": bool(body.get("scan_first", True)),
                    "floor_indices": body.get("floor_indices"),
                })
                self.write(json.dumps({"success": True, "profile": pmeta["profile"]}))
                return

            if action == "step":
                robot_worker.step_rack_picking()
                self.write(json.dumps({"success": True, "profile": pmeta["profile"]}))
                return

            self.set_status(400)
            self.write(json.dumps({"success": False, "error": f"Unknown {self.request.path} action: {action}"}))
        except Exception as e:
            state.log_error(f"{self.request.path} API error: {e}", exc=e, source="RackAPI")
            self.set_status(500)
            self.write(json.dumps({"success": False, "error": str(e)}))


class MainIndexHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        state: SystemState = self.application.settings["system_state"]
        state.check_and_reload_if_modified()
        self.set_header("Content-Type", "text/html")
        self.write(INDEX_HTML)


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================

def make_app(state: SystemState, robot_worker: RobotWorker) -> tornado.web.Application:
    return tornado.web.Application(
        [
            (r"/", MainIndexHandler),
            (r"/video_feed", VideoStreamHandler),
            (r"/api/status", StatusApiHandler),
            (r"/api/queue", QueueApiHandler),
            (r"/api/action", ActionApiHandler),
            (r"/api/waypoints", WaypointsApiHandler),
            (r"/api/config", ConfigApiHandler),
            (r"/api/system/cameras", SystemCamerasApiHandler),
            (r"/api/system/camera_preview", SystemCameraPreviewHandler),
            (r"/api/teach", TeachApiHandler),
            (r"/api/teach/pose", TeachApiHandler),
            (r"/api/teach/mode", TeachApiHandler),
            (r"/api/teach/gripper", TeachApiHandler),
            (r"/api/teach/stage", TeachApiHandler),
            (r"/api/teach/commit", TeachApiHandler),
            (r"/api/calib/overlay", CalibOverlayApiHandler),
            (r"/api/calib/camera", CameraCalibApiHandler),
            (r"/api/calib/handeye", HandEyeCalibApiHandler),
            (r"/api/rack", RackApiHandler, {"default_profile": "rack"}),
            (r"/api/well-plate", RackApiHandler, {"default_profile": "well_plate"}),
            (r"/api/benchmark", BenchmarkApiHandler),
            (r"/api/benchmark/export", BenchmarkExportHandler),
        ],
        system_state=state,
        robot_worker=robot_worker,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Web GUI for Fixed-Path Visual Grasping")
    parser.add_argument("--config", default="config/default.yaml", help="Path to default.yaml")
    parser.add_argument("--waypoints-config", default="config/waypoints.yaml", help="Path to waypoints.yaml (default: config/waypoints.yaml)")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve the Web UI on (default: 8000)")
    parser.add_argument("--dry-run", action="store_true", help="Simulate motion without commanding hardware")
    args = parser.parse_args()

    cfg_path = PROJECT_ROOT / args.config
    wp_cfg_path = PROJECT_ROOT / args.waypoints_config
    state = SystemState(cfg_path, waypoints_cfg_path=wp_cfg_path, dry_run=args.dry_run)

    # Bridge Python logging warnings and errors to GUI telemetry
    log_bridge = WebGuiLoggingHandler(state)
    logging.getLogger().addHandler(log_bridge)

    # Start Vision Worker
    vision_worker = VisionWorker(state)
    vision_worker.start()

    # Start Robot Worker
    robot_worker = RobotWorker(state)
    robot_worker.start()

    # Create & Start Tornado App
    app = make_app(state, robot_worker)
    app.listen(args.port)

    print("\n" + "=" * 60)
    print("  reBot Arm B601 — Web Visual Grasping Station")
    print("=" * 60)
    print(f"  -> Local Web UI:    http://localhost:{args.port}")
    print(f"  -> Config File:     {cfg_path}")
    print(f"  -> Dry Run Mode:    {args.dry_run}")
    print("=" * 60 + "\n")

    shutdown_done = False

    def _shutdown_handler(sig=None, frame=None) -> None:
        nonlocal shutdown_done
        if shutdown_done:
            return
        shutdown_done = True
        print("\n[Shutdown] Terminal interrupt received (Ctrl+C). Initiating clean shutdown...")
        print("[Shutdown] Disabling robot motors and stopping workers...")
        try:
            robot_worker.shutdown()
        except Exception as e:
            print(f"[Shutdown] Error during robot shutdown: {e}")
        vision_worker.running = False
        try:
            tornado.ioloop.IOLoop.current().add_callback_from_signal(tornado.ioloop.IOLoop.current().stop)
        except Exception:
            pass
        vision_worker.join(timeout=1.5)
        if robot_worker.is_alive():
            robot_worker.join(timeout=1.5)
        print("[Shutdown] Robot confirmed disabled. Server shutdown complete.\n")

    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)
    atexit.register(_shutdown_handler)

    try:
        tornado.ioloop.IOLoop.current().start()
    except KeyboardInterrupt:
        _shutdown_handler()
    finally:
        _shutdown_handler()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
