#!/usr/bin/env python3
"""
reBot Arm B601 — Vibration & Dynamic Tracking Analysis Tool.

Records real motor feedback (actual joint angles, velocities, torques) directly
from the Damiao/Robstride encoders during stationary holding and trajectory movement.
Performs offline analysis to calculate tracking errors, Cartesian XYZ deviations
via forward kinematics, windowed FFT vibration spectra, and statistical variations
(RMS, Peak-to-Peak, Max Deviation).

Usage:
    # 1. Stationary holding test at current physical pose (safest baseline, 5s)
    python scripts/vibration_analysis.py --mode stationary --duration 5.0

    # 2. Stationary holding test at verified Ready Pose
    python scripts/vibration_analysis.py --mode stationary --target-pose ready --duration 5.0

    # 3. Dynamic motion test between current pose and Ready Pose (3s)
    python scripts/vibration_analysis.py --mode motion --duration 3.0

    # 4. Combined test (motion -> stationary hold -> return)
    python scripts/vibration_analysis.py --mode both --duration 5.0

    # 5. Simulate Petri Dish / Well Plate trajectories (Pregrasp -> +X -> +Z Lift -> -X Retreat)
    python scripts/vibration_analysis.py --mode motion --target-pose petri --all-floors
    python scripts/vibration_analysis.py --mode both --target-pose well_plate --duration 3.0
    python scripts/vibration_analysis.py --mode motion --target-pose both_racks --all-floors

    # 6. Offline re-analysis on existing CSV data without robot hardware
    python scripts/vibration_analysis.py --analyze-only data/vibration_analysis/<timestamp>/vibration_data.csv

    # 7. Dry run verification (tests data pipeline and plotting without hardware)
    python scripts/vibration_analysis.py --dry-run --mode both
    python scripts/vibration_analysis.py --dry-run --mode motion --target-pose petri --all-floors
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_STR)

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath, selected_arm_config
from utils.camera_utils import load_config
from utils.vibration_utils import (
    VibrationDataset,
    calculate_metrics,
    compute_cartesian_trajectories,
    compute_fft,
    generate_summary_report,
    load_vibration_csv,
    plot_cartesian_tracking,
    plot_fft_spectra,
    plot_joint_tracking,
    plot_overview_dashboard,
    save_summary_report,
    save_vibration_csv,
)

# Ensure SDK is in sys.path
ensure_rebot_sdk_in_syspath()


# ---------------------------------------------------------------------------
# Synchronous Real-Time Data Recorder
# ---------------------------------------------------------------------------

class SynchronousVibrationRecorder:
    """Thread-safe recorder hooked directly into the robot control loop callback.
    
    Logs commanded and actual motor feedback synchronously on every control tick
    with high-resolution monotonic timestamps.
    """

    def __init__(self, num_joints: int = 6) -> None:
        self.num_joints = num_joints
        self._active = False
        self._phase = "idle"
        self._t_start: float = 0.0

        self.time_records: List[float] = []
        self.q_cmd_records: List[np.ndarray] = []
        self.q_act_records: List[np.ndarray] = []
        self.v_act_records: List[np.ndarray] = []
        self.tau_act_records: List[np.ndarray] = []
        self.phase_records: List[str] = []
        self._pending_q_cmd: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    def start_recording(self, initial_phase: str = "stationary") -> None:
        with self._lock:
            self._phase = initial_phase
            self._t_start = time.perf_counter()
            self._pending_q_cmd = None
            self._active = True

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def stop_recording(self) -> None:
        with self._lock:
            self._active = False
            self._pending_q_cmd = None

    def _read_arm_feedback(self, arm: Any) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Drain pending CAN RX frames (if supported) and read latest actuator state."""
        try:
            groups = getattr(arm, "groups", None)
            if isinstance(groups, dict):
                arm_grp = groups.get("arm")
                poll_fn = getattr(arm_grp, "_poll_feedback", None)
                if callable(poll_fn):
                    poll_fn()
            state = arm.get_state(request_feedback=False)
            q_act = np.asarray(state[0][:self.num_joints], dtype=np.float64).copy()
            v_act = (
                np.asarray(state[1][:self.num_joints], dtype=np.float64).copy()
                if len(state) > 1
                else np.zeros(self.num_joints, dtype=np.float64)
            )
            tau_act = (
                np.asarray(state[2][:self.num_joints], dtype=np.float64).copy()
                if len(state) > 2
                else np.zeros(self.num_joints, dtype=np.float64)
            )
            return q_act, v_act, tau_act
        except Exception:
            return None

    def on_control_step(self, arm: Any, controller: Any, original_loop_cb: Any, dt: float) -> None:
        """Execute one control tick with 1-tick TX/RX alignment.

        At tick k, CAN RX polled *before* ``original_loop_cb`` reflects the physical
        response to the command transmitted on tick k-1 (``_pending_q_cmd``). After
        ``original_loop_cb`` finishes transmitting tick k's setpoint, ``controller._q_target``
        is latched into ``_pending_q_cmd`` for pairing with tick k+1's RX feedback.
        """
        if not self._active:
            original_loop_cb(arm, dt)
            return

        now = time.perf_counter() - self._t_start
        fb = self._read_arm_feedback(arm)

        with self._lock:
            prev_cmd = self._pending_q_cmd
            phase_now = self._phase

        if fb is not None and prev_cmd is not None:
            q_act, v_act, tau_act = fb
            with self._lock:
                if self._active:
                    self.time_records.append(now)
                    self.q_cmd_records.append(prev_cmd)
                    self.q_act_records.append(q_act)
                    self.v_act_records.append(v_act)
                    self.tau_act_records.append(tau_act)
                    self.phase_records.append(phase_now)

        original_loop_cb(arm, dt)

        q_next = getattr(controller, "_q_target", None)
        if q_next is not None:
            with self._lock:
                if self._active:
                    self._pending_q_cmd = np.asarray(q_next[:self.num_joints], dtype=np.float64).copy()

    def on_control_tick(self, arm: Any, q_cmd: np.ndarray) -> None:
        """Backward-compatible single-point recorder tick."""
        if not self._active:
            return

        now = time.perf_counter() - self._t_start
        fb = self._read_arm_feedback(arm)
        if fb is None:
            return
        q_act, v_act, tau_act = fb
        cmd = np.asarray(q_cmd[:self.num_joints], dtype=np.float64).copy()

        with self._lock:
            self.time_records.append(now)
            self.q_cmd_records.append(cmd)
            self.q_act_records.append(q_act)
            self.v_act_records.append(v_act)
            self.tau_act_records.append(tau_act)
            self.phase_records.append(self._phase)

    def to_dataset(self) -> VibrationDataset:
        with self._lock:
            time_arr = np.array(self.time_records, dtype=np.float64)
            q_cmd_arr = np.array(self.q_cmd_records, dtype=np.float64)
            q_act_arr = np.array(self.q_act_records, dtype=np.float64)
            v_act_arr = np.array(self.v_act_records, dtype=np.float64)
            tau_act_arr = np.array(self.tau_act_records, dtype=np.float64)
            phases = list(self.phase_records)

        return VibrationDataset(
            time_s=time_arr,
            q_cmd=q_cmd_arr,
            q_act=q_act_arr,
            phases=phases,
            v_act=v_act_arr,
            tau_act=tau_act_arr,
        )


# ---------------------------------------------------------------------------
# Terminal Reporting
# ---------------------------------------------------------------------------

def print_terminal_summary(
    dataset: VibrationDataset,
    report: Optional[Dict[str, Any]] = None,
) -> None:
    """Print a clean, structured summary table directly in the terminal."""
    metrics = report if report is not None else generate_summary_report(dataset)
    dq = metrics.get("data_quality", {})
    hp_hz = metrics.get("highpass_cutoff_hz", 2.0)

    print("\n" + "=" * 100)
    print("  reBot Arm B601 — VIBRATION & TRACKING ANALYSIS SUMMARY")
    print("=" * 100)
    print(f"  Duration:      {metrics['duration_s']:.2f} s   |  Samples: {metrics['sample_count']}")
    print(
        f"  Sampling Rate: {dq.get('median_rate_hz', metrics['sampling_rate_hz']):.1f} Hz  "
        f"(median dt={dq.get('median_dt_ms', 0.0):.2f} ms, jitter CV={dq.get('dt_jitter_cv_pct', 0.0):.1f}%, "
        f"HP={hp_hz:.1f} Hz)"
    )
    print("-" * 100)
    print(
        f"  {'Joint':<8} | {'ErrRMS':<8} | {'Mean':<8} | {'ErrP2P':<8} | {'MaxDev':<8} | "
        f"{'>2HzRMS':<8} | {'>2HzP2P':<8} | {'Flat%':<6} | {'>2Hz Peaks':<16}"
    )
    print("-" * 100)

    for j_name, j_data in metrics["joints"].items():
        vib_freqs = j_data.get("vib_dominant_frequencies_hz") or j_data.get("dominant_frequencies_hz") or []
        freqs_str = ", ".join(f"{f:.1f}Hz" for f in vib_freqs[:3]) or "None"
        print(
            f"  {j_name:<8} | {j_data['rms_mrad']:<8.3f} | {j_data['mean_mrad']:<+8.3f} | "
            f"{j_data['p2p_mrad']:<8.3f} | {j_data['max_dev_mrad']:<8.3f} | "
            f"{j_data.get('vib_rms_mrad', 0.0):<8.3f} | {j_data.get('vib_p2p_mrad', 0.0):<8.3f} | "
            f"{j_data.get('flat_while_moving_pct', 0.0):<6.1f} | {freqs_str:<16}"
        )

    if "cartesian" in metrics:
        print("-" * 100)
        print("  Cartesian Tool-Tip Deviations (Forward Kinematics, zero-referenced):")
        print("-" * 100)
        print(
            f"  {'Axis':<8} | {'ErrRMS(mm)':<11} | {'Mean(mm)':<10} | {'ErrP2P(mm)':<11} | "
            f"{'MaxDev(mm)':<11} | {'>2HzRMS':<9} | {'>2HzP2P':<9}"
        )
        print("-" * 100)
        for ax_name, ax_data in metrics["cartesian"].items():
            print(
                f"  {ax_name:<8} | {ax_data['rms_mm']:<11.3f} | {ax_data['mean_mm']:<+10.3f} | "
                f"{ax_data['p2p_mm']:<11.3f} | {ax_data['max_dev_mm']:<11.3f} | "
                f"{ax_data.get('vib_rms_mm', 0.0):<9.3f} | {ax_data.get('vib_p2p_mm', 0.0):<9.3f}"
            )

    regimes = metrics.get("regime_summary", {})
    if regimes:
        print("-" * 100)
        print("  Motion Regime Summary (Moving vs Holding):")
        for r_name in ("moving", "holding"):
            if r_name in regimes:
                r = regimes[r_name]
                z_str = f", Z>2HzP2P={r['cart_z_vib_p2p_mm']:.3f}mm" if "cart_z_vib_p2p_mm" in r else ""
                print(
                    f"    {r_name:<8}: dur={r['approx_duration_s']:.2f}s | J4 ErrRMS={r['j4_rms_mrad']:.3f}mrad, "
                    f">2HzRMS={r['j4_vib_rms_mrad']:.3f}mrad, >2HzP2P={r['j4_vib_p2p_mrad']:.3f}mrad{z_str}"
                )

    phases = metrics.get("phases", [])
    if phases:
        print("-" * 100)
        print("  Per-Phase Joint 4 & Z Summary:")
        print(
            f"  {'Phase':<24} | {'State':<8} | {'Dur(s)':<7} | {'J4ErrRMS':<9} | "
            f"{'J4>2HzP2P':<10} | {'J4Flat%':<8} | {'Z>2HzP2P(mm)':<12}"
        )
        print("-" * 100)
        for p in phases:
            z_p2p = f"{p['cart_z_vib_p2p_mm']:.3f}" if "cart_z_vib_p2p_mm" in p else "N/A"
            print(
                f"  {p['phase'][:24]:<24} | {p['state']:<8} | {p['duration_s']:<7.2f} | "
                f"{p['j4_rms_mrad']:<9.3f} | {p['j4_vib_p2p_mrad']:<10.3f} | "
                f"{p['j4_flat_pct']:<8.1f} | {z_p2p:<12}"
            )

    warnings = dq.get("warnings", [])
    if warnings:
        print("-" * 100)
        print("  [DATA QUALITY WARNINGS]")
        for w in warnings:
            print(f"    ! {w}")

    print("=" * 100 + "\n")


# ---------------------------------------------------------------------------
# Offline Post-Processing Pipeline
# ---------------------------------------------------------------------------

def process_and_save_dataset(
    dataset: VibrationDataset,
    output_dir: Path,
) -> None:
    """Run forward kinematics, generate CSV, summary reports, and plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Analysis] Processing {dataset.num_samples} samples collected over {dataset.duration_s:.2f}s...")

    # 1. Compute Forward Kinematics if not already populated
    if dataset.cart_cmd is None or dataset.cart_act is None:
        print("[Analysis] Calculating Cartesian forward kinematics via Pinocchio...")
        cart_cmd, cart_act = compute_cartesian_trajectories(dataset.q_cmd, dataset.q_act)
        dataset.cart_cmd = cart_cmd
        dataset.cart_act = cart_act

    # 2. Save CSV
    csv_path = output_dir / "vibration_data.csv"
    print(f"[Analysis] Saving full time-series data to: {csv_path}")
    save_vibration_csv(dataset, csv_path)

    # 3. Compute canonical summary report once and save (Text and JSON)
    txt_path = output_dir / "vibration_summary.txt"
    json_path = output_dir / "vibration_metrics.json"
    print(f"[Analysis] Saving summary report to: {txt_path}")
    report = save_summary_report(dataset, txt_path, json_path)

    # 4. Generate Visualizations (sharing the exact same report metrics)
    plot1 = output_dir / "joint_tracking_errors.png"
    print(f"[Analysis] Generating joint tracking plot: {plot1.name}")
    plot_joint_tracking(dataset, plot1, report=report)

    if dataset.cart_cmd is not None:
        plot2 = output_dir / "cartesian_xyz_tracking.png"
        print(f"[Analysis] Generating Cartesian tracking plot: {plot2.name}")
        plot_cartesian_tracking(dataset, plot2, report=report)

    plot3 = output_dir / "joint_vibration_fft.png"
    print(f"[Analysis] Generating FFT spectral analysis plot: {plot3.name}")
    plot_fft_spectra(dataset, plot3, report=report)

    plot4 = output_dir / "vibration_dashboard.png"
    print(f"[Analysis] Generating consolidated dashboard: {plot4.name}")
    plot_overview_dashboard(dataset, plot4, report=report)

    # 5. Display terminal summary
    print_terminal_summary(dataset, report=report)
    print(f"[Analysis] All analysis artifacts successfully saved to:\n  -> {output_dir.resolve()}\n")


# ---------------------------------------------------------------------------
# Rack / Well-Plate Profile Resolution (Reuses web_grasp_gui.py IK Planner)
# ---------------------------------------------------------------------------

def _infer_marker_xyz_from_seed(rack_cfg: Dict[str, Any], ctrl: Any = None) -> List[float]:
    """Reconstruct AprilTag base XYZ from calibrated seed_joints FK and Floor 1 offsets."""
    from reBotArm_control_py.kinematics import compute_fk, load_robot_model, pad_q_for_model

    model = getattr(ctrl, "_model", None) if ctrl is not None else None
    if model is None:
        model = load_robot_model()
    seed_raw = rack_cfg.get("seed_joints", [0.8482, -1.2741, -0.4555, -0.8186, 0.8482, 0.0])
    q_seed = pad_q_for_model(model, np.asarray(seed_raw, dtype=np.float64).reshape(-1)[:6], 6)
    pos = compute_fk(model, q_seed)[0]
    off = rack_cfg.get("offsets", {})
    floors = rack_cfg.get("floors", [])
    dz0 = float(floors[0].get("dz_m", -0.04)) if floors else -0.04
    return [
        round(float(pos[0]) - float(off.get("dx_pre_m", -0.080)), 4),
        round(float(pos[1]) - float(off.get("dy_m", 0.0)), 4),
        round(float(pos[2]) - dz0, 4),
    ]


def _prepare_rack_vibration_profiles(
    target_pose_mode: str,
    waypoints_path: Path,
    marker_xyz_override: Optional[List[float]] = None,
    all_floors: bool = False,
    ctrl: Any = None,
) -> List[Tuple[str, Dict[str, Any], List[float], List[Dict[str, Any]]]]:
    """Load Petri Dish / Well Plate configs and validate all Pregrasp/Grasp/Lift/Retreat poses via Option B IK."""
    from scripts.web_grasp_gui import _compute_rack_floor_plan, _sanitize_rack_picking_config

    if not waypoints_path.is_file():
        raise FileNotFoundError(f"Waypoints config not found: {waypoints_path}")
    with waypoints_path.open("r", encoding="utf-8") as f:
        wps_doc = yaml.safe_load(f) or {}

    cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
    requested = (
        [("petri", "rack_picking", 0), ("well_plate", "well_plate_picking", 2)]
        if target_pose_mode == "both_racks"
        else [("petri", "rack_picking", 0)] if target_pose_mode == "petri"
        else [("well_plate", "well_plate_picking", 2)]
    )

    prepared: List[Tuple[str, Dict[str, Any], List[float], List[Dict[str, Any]]]] = []
    for tag, yaml_key, def_mid in requested:
        raw_cfg = wps_doc.get(yaml_key)
        rack_cfg = _sanitize_rack_picking_config(raw_cfg, cfg=cfg, default_marker_id=def_mid)
        floors = rack_cfg.get("floors", [])
        if not floors:
            raise ValueError(f"No floors defined under '{yaml_key}' in {waypoints_path}.")

        if all_floors:
            indices = list(range(len(floors)))
        else:
            indices = [i for i, fl in enumerate(floors) if fl.get("enabled", True)]
            if not indices:
                indices = [0]

        marker_xyz = (
            [round(float(v), 4) for v in marker_xyz_override]
            if marker_xyz_override is not None
            else _infer_marker_xyz_from_seed(rack_cfg, ctrl=ctrl)
        )
        plan = _compute_rack_floor_plan(marker_xyz, rack_cfg, ctrl=ctrl, floor_indices=indices)
        selected = [fl for fl in plan["floors"] if fl.get("selected")]
        if not selected or not plan.get("all_selected_valid", False):
            bad = next((fl for fl in selected if not fl.get("valid")), None)
            err = bad.get("error") if bad else "Floor IK pre-flight failed."
            raise ValueError(f"[{tag}] Pre-flight IK failed on {bad['name'] if bad else 'floor'}: {err}")

        prepared.append((tag, rack_cfg, marker_xyz, selected))
    return prepared


def _extract_rack_durations(rack_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Read synchronized rack execution timings matching web_grasp_gui.py and waypoints.yaml."""
    dur = rack_cfg.get("durations", {}) or {}
    scan_pose = rack_cfg.get("scan_ready_pose", {}) or {}
    post_retreat = rack_cfg.get("post_retreat_waypoints", []) or []
    lid_post_retreat = rack_cfg.get("lid_post_retreat_waypoints", []) or []

    def _pos_float(raw: Any, default: float) -> float:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return default
        return val if (np.isfinite(val) and val > 0.0) else default

    post_durations = [_pos_float(pwp.get("duration", 2.0), 2.0) for pwp in post_retreat if isinstance(pwp, dict)]
    lid_post_durations = [_pos_float(pwp.get("duration", 2.0), 2.0) for pwp in lid_post_retreat if isinstance(pwp, dict)]
    return {
        "scan_ready_s": _pos_float(scan_pose.get("duration", 3.0), 3.0),
        "scan_settle_s": 0.25,
        "move_to_pregrasp_s": _pos_float(dur.get("move_to_pregrasp_s", 2.5), 2.5),
        "slide_in_s": _pos_float(dur.get("slide_in_s", 1.8), 1.8),
        "lift_z_s": _pos_float(dur.get("lift_z_s", 0.8), 0.8),
        "slide_out_s": _pos_float(dur.get("slide_out_s", 1.8), 1.8),
        "settle_s": 0.4,
        "lid_post_retreat_durations_s": lid_post_durations,
        "post_retreat_durations_s": post_durations,
    }


def _log_rack_profile_timings(
    profiles: List[Tuple[str, Dict[str, Any], List[float], List[Dict[str, Any]]]],
    full_cycle: bool,
) -> None:
    """Print loaded execution timings so air-run matches waypoints.yaml + web_grasp_gui.py."""
    for tag, rack_cfg, _, selected_floors in profiles:
        t = _extract_rack_durations(rack_cfg)
        floor_names = ", ".join(fl["name"] for fl in selected_floors)
        pr_str = f"[{', '.join(f'{d:.1f}s' for d in t['post_retreat_durations_s'])}]" if t["post_retreat_durations_s"] else "none"
        print(
            f"[Timings:{tag}] floors=[{floor_names}] | scan={t['scan_ready_s']:.2f}s (+{t['scan_settle_s']:.2f}s), "
            f"pre={t['move_to_pregrasp_s']:.2f}s, +X={t['slide_in_s']:.2f}s, +Z={t['lift_z_s']:.2f}s, "
            f"-X={t['slide_out_s']:.2f}s, settle={t['settle_s']:.2f}s/seg, post_retreat={pr_str} "
            f"(full_cycle={full_cycle})"
        )


def _run_rack_motion_sequence(
    controller: Any,
    recorder: SynchronousVibrationRecorder,
    profiles: List[Tuple[str, Dict[str, Any], List[float], List[Dict[str, Any]]]],
    full_cycle: bool = False,
) -> None:
    """Execute Pregrasp -> +X Grasp -> +Z Lift -> -X Retreat (plus optional full-cycle scan/post-retreat) mirroring web_grasp_gui.py."""
    from scripts.web_grasp_gui import (
        _build_rack_stage_sequence,
        _clamp_finite_float,
        _compute_joint_fk_info,
        _move_joints_min_jerk,
        _move_ready,
        _normalize_waypoint_motion_mode,
        _resolve_rack_stage_params,
        _wait_motion,
    )

    for tag, rack_cfg, marker_xyz, selected_floors in profiles:
        two_stage = bool(rack_cfg.get("two_stage_mode", False))
        seq_order = str(rack_cfg.get("sequence_order", "per_floor") or "per_floor").strip().lower()
        stages = _build_rack_stage_sequence(selected_floors, two_stage=two_stage, sequence_order=seq_order)
        timings = _extract_rack_durations(rack_cfg)
        t_to_pre = timings["move_to_pregrasp_s"]
        t_in = timings["slide_in_s"]
        t_lift = timings["lift_z_s"]
        t_out = timings["slide_out_s"]
        scan_pose = rack_cfg.get("scan_ready_pose", {}) or {}
        lid_post_retreat = rack_cfg.get("lid_post_retreat_waypoints", []) or []
        post_retreat = rack_cfg.get("post_retreat_waypoints", []) or []

        print(f"[{tag}] Marker Ref XYZ={marker_xyz} | Running {len(selected_floors)} floor(s), {len(stages)} stage(s)...")
        if full_cycle and scan_pose:
            recorder.set_phase(f"{tag}_scan_ready")
            print(
                f"  [{tag}] Moving -> Scan Ready ({float(scan_pose.get('x', 0.0)):.3f}, "
                f"{float(scan_pose.get('y', 0.0)):.3f}, {float(scan_pose.get('z', 0.0)):.3f}) [{timings['scan_ready_s']:.1f}s]"
            )
            _move_ready(controller, scan_pose, open_at_ready=False, dry_run=False)
            time.sleep(timings["scan_settle_s"])

        for fl, stage_kind in stages:
            is_lid = (stage_kind == "lid")
            pose_src = fl["lid_plan"] if (is_lid and isinstance(fl.get("lid_plan"), dict)) else fl
            stage_suffix = "_lid" if (two_stage and is_lid) else ("_dish" if two_stage else "")
            f_tag = f"{tag}_f{int(fl['index']) + 1}{stage_suffix}"
            fname = f"{fl['name']} [LID]" if (two_stage and is_lid) else (f"{fl['name']} [DISH]" if two_stage else fl["name"])
            lift_z = _resolve_rack_stage_params(rack_cfg, stage_kind)["lift_z_m"]
            stage_pr = lid_post_retreat if is_lid else post_retreat
            stage_pr_durs = timings["lid_post_retreat_durations_s"] if is_lid else timings["post_retreat_durations_s"]

            pre = pose_src["pregrasp_pose"]
            gr = pose_src["grasp_pose"]
            lift = pose_src.get("lift_pose") or gr
            ret = pose_src["retreat_pose"]
            q_pre = np.asarray(pose_src["q_pre"], dtype=np.float64)

            recorder.set_phase(f"{f_tag}_to_pregrasp")
            print(f"  [{f_tag}] {fname}: Joint -> Pregrasp ({pre['x']:.3f}, {pre['y']:.3f}, {pre['z']:.3f}) [{t_to_pre:.1f}s]")
            eff_dur = _move_joints_min_jerk(controller, q_pre, duration=t_to_pre)
            _wait_motion(controller, eff_dur)

            recorder.set_phase(f"{f_tag}_slide_in_x")
            print(f"  [{f_tag}] {fname}: Cartesian +X -> Grasp ({gr['x']:.3f}, {gr['y']:.3f}, {gr['z']:.3f}) [{t_in:.1f}s]")
            if not controller.move_to_traj(gr["x"], gr["y"], gr["z"], gr["roll"], gr["pitch"], gr["yaw"], duration=t_in):
                raise RuntimeError(f"[{f_tag}] Cartesian +X trajectory planning failed.")
            _wait_motion(controller, t_in)

            if lift_z > 1e-6:
                recorder.set_phase(f"{f_tag}_lift_z")
                print(f"  [{f_tag}] {fname}: Cartesian +Z -> Lift ({lift['x']:.3f}, {lift['y']:.3f}, {lift['z']:.3f}) [{t_lift:.1f}s]")
                if not controller.move_to_traj(lift["x"], lift["y"], lift["z"], lift["roll"], lift["pitch"], lift["yaw"], duration=t_lift):
                    raise RuntimeError(f"[{f_tag}] Cartesian +Z Lift planning failed.")
                _wait_motion(controller, t_lift)

            recorder.set_phase(f"{f_tag}_retreat_out_x")
            print(f"  [{f_tag}] {fname}: Cartesian -X -> Retreat ({ret['x']:.3f}, {ret['y']:.3f}, {ret['z']:.3f}) [{t_out:.1f}s]")
            if not controller.move_to_traj(ret["x"], ret["y"], ret["z"], ret["roll"], ret["pitch"], ret["yaw"], duration=t_out):
                raise RuntimeError(f"[{f_tag}] Cartesian -X Retreat planning failed.")
            _wait_motion(controller, t_out)

            if full_cycle:
                for p_idx, (pwp, pdur) in enumerate(zip(stage_pr, stage_pr_durs)):
                    q_pwp = np.asarray(pwp["joints"], dtype=np.float64)
                    pmode = _normalize_waypoint_motion_mode(pwp.get("motion_mode"))
                    psettle = _clamp_finite_float(pwp.get("settle_s"), 0.0, 0.0, 5.0, 2)
                    recorder.set_phase(f"{f_tag}_post_retreat_{p_idx + 1}")
                    if pmode == "cartesian":
                        cart_pwp = _compute_joint_fk_info(q_pwp, ctrl=controller)["cartesian"]
                        print(
                            f"  [{f_tag}] {fname}: Cartesian -> Post-Retreat WP #{p_idx + 1}/{len(stage_pr)} "
                            f"({cart_pwp['x']:.3f}, {cart_pwp['y']:.3f}, {cart_pwp['z']:.3f}) [{pdur:.1f}s]"
                        )
                        if not controller.move_to_traj(
                            cart_pwp["x"],
                            cart_pwp["y"],
                            cart_pwp["z"],
                            cart_pwp["roll"],
                            cart_pwp["pitch"],
                            cart_pwp["yaw"],
                            duration=pdur,
                        ):
                            raise RuntimeError(f"[{f_tag}] Cartesian Post-Retreat WP #{p_idx + 1} planning failed.")
                        _wait_motion(controller, pdur)
                    else:
                        print(f"  [{f_tag}] {fname}: Joint -> Post-Retreat WP #{p_idx + 1}/{len(stage_pr)} [{pdur:.1f}s]")
                        eff_pwp = _move_joints_min_jerk(controller, q_pwp, duration=pdur)
                        _wait_motion(controller, eff_pwp)
                    if psettle > 0.0:
                        recorder.set_phase(f"{f_tag}_post_retreat_{p_idx + 1}_settle")
                        time.sleep(psettle)

        if full_cycle and scan_pose:
            recorder.set_phase(f"{tag}_return_scan_ready")
            print(f"  [{tag}] Returning -> Scan Ready [{timings['scan_ready_s']:.1f}s]")
            _move_ready(controller, scan_pose, open_at_ready=False, dry_run=False)


# ---------------------------------------------------------------------------
# Dry-Run Simulation (Testing Pipeline Without Hardware)
# ---------------------------------------------------------------------------

def execute_dry_run(
    mode: str,
    duration: float,
    output_dir: Path,
    target_pose_mode: str = "current",
    waypoints_path: Optional[Path] = None,
    marker_xyz_override: Optional[List[float]] = None,
    all_floors: bool = False,
    full_cycle: bool = False,
) -> None:
    """Run deterministic dry-run verification without robot hardware."""
    print(
        f"\n[Dry-Run] Simulating '{mode}' test (target={target_pose_mode}, "
        f"duration={duration:.1f}s, full_cycle={full_cycle}) without physical hardware..."
    )

    if target_pose_mode in ("petri", "well_plate", "both_racks"):
        from reBotArm_control_py.kinematics import compute_fk, load_robot_model, pad_q_for_model
        from scripts.web_grasp_gui import (
            _build_rack_stage_sequence,
            _pose_to_seeded_joints,
            _resolve_rack_stage_params,
        )

        wp_path = waypoints_path or (PROJECT_ROOT / "config" / "waypoints.yaml")
        profiles = _prepare_rack_vibration_profiles(
            target_pose_mode, wp_path, marker_xyz_override=marker_xyz_override, all_floors=all_floors
        )
        _log_rack_profile_timings(profiles, full_cycle=full_cycle)
        pin_model = load_robot_model()
        fs = 200.0
        dt = 1.0 / fs
        t_list: List[float] = []
        q_cmd_list: List[np.ndarray] = []
        q_act_list: List[np.ndarray] = []
        cart_cmd_list: List[np.ndarray] = []
        cart_act_list: List[np.ndarray] = []
        phases: List[str] = []
        t_cur = 0.0

        def _append_seg(q0: np.ndarray, q1: np.ndarray, p0: np.ndarray, p1: np.ndarray, dur_s: float, ph: str, dyn: bool) -> None:
            nonlocal t_cur
            steps = max(2, int(round(max(0.1, dur_s) * fs)))
            for i in range(steps):
                s = i / float(steps - 1) if dyn else 0.0
                poly = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5 if dyn else 0.0
                qc = q0 + (q1 - q0) * poly
                pc = p0 + (p1 - p0) * poly
                jitter = (0.0020 * np.sin(2.0 * np.pi * 14.0 * t_cur)) if dyn else (0.0005 * np.sin(2.0 * np.pi * 5.0 * t_cur))
                qa = qc.copy()
                qa[3] += jitter
                pa = pc + (0.0006 * np.sin(2.0 * np.pi * 14.0 * t_cur) if dyn else 0.0002 * np.sin(2.0 * np.pi * 5.0 * t_cur)) * np.array([0.5, 0.2, 1.0])
                t_list.append(t_cur)
                q_cmd_list.append(qc)
                q_act_list.append(qa)
                cart_cmd_list.append(pc)
                cart_act_list.append(pa)
                phases.append(ph)
                t_cur += dt

        def _append_motion_with_settle(q0: np.ndarray, q1: np.ndarray, p0: np.ndarray, p1: np.ndarray, dur_s: float, ph: str, settle_s: float) -> None:
            _append_seg(q0, q1, p0, p1, dur_s, ph, True)
            if settle_s > 0.0:
                _append_seg(q1, q1, p1, p1, settle_s, f"{ph}_settle", False)

        first_fl = profiles[0][3][0]
        q_cur = np.asarray(first_fl["q_pre"], dtype=np.float64)
        p_cur = np.array([first_fl["pregrasp_pose"]["x"], first_fl["pregrasp_pose"]["y"], first_fl["pregrasp_pose"]["z"]], dtype=np.float64)

        if mode == "stationary":
            _append_seg(q_cur, q_cur, p_cur, p_cur, duration, "stationary", False)
        else:
            for tag, rack_cfg, _, selected_floors in profiles:
                timings = _extract_rack_durations(rack_cfg)
                t_pre = timings["move_to_pregrasp_s"]
                t_in = timings["slide_in_s"]
                t_lift = timings["lift_z_s"]
                t_out = timings["slide_out_s"]
                settle_s = timings["settle_s"]
                two_stage = bool(rack_cfg.get("two_stage_mode", False))
                seq_order = str(rack_cfg.get("sequence_order", "per_floor") or "per_floor").strip().lower()
                stages = _build_rack_stage_sequence(selected_floors, two_stage=two_stage, sequence_order=seq_order)
                scan_pose = rack_cfg.get("scan_ready_pose", {}) or {}
                lid_post_retreat = rack_cfg.get("lid_post_retreat_waypoints", []) or []
                post_retreat = rack_cfg.get("post_retreat_waypoints", []) or []

                if full_cycle and scan_pose:
                    q_scan = np.asarray(
                        _pose_to_seeded_joints(scan_pose, q_seed=np.asarray(selected_floors[0]["q_pre"], dtype=np.float64)),
                        dtype=np.float64,
                    )
                    p_scan = np.array(
                        [float(scan_pose.get("x", 0.0)), float(scan_pose.get("y", 0.0)), float(scan_pose.get("z", 0.0))],
                        dtype=np.float64,
                    )
                    _append_motion_with_settle(
                        q_cur, q_scan, p_cur, p_scan, timings["scan_ready_s"], f"{tag}_scan_ready", settle_s + timings["scan_settle_s"]
                    )
                    q_cur, p_cur = q_scan, p_scan

                for fl, stage_kind in stages:
                    is_lid = (stage_kind == "lid")
                    pose_src = fl["lid_plan"] if (is_lid and isinstance(fl.get("lid_plan"), dict)) else fl
                    stage_suffix = "_lid" if (two_stage and is_lid) else ("_dish" if two_stage else "")
                    f_tag = f"{tag}_f{int(fl['index']) + 1}{stage_suffix}"
                    lift_z = _resolve_rack_stage_params(rack_cfg, stage_kind)["lift_z_m"]
                    stage_pr = lid_post_retreat if is_lid else post_retreat
                    stage_pr_durs = timings["lid_post_retreat_durations_s"] if is_lid else timings["post_retreat_durations_s"]

                    qp = np.asarray(pose_src["q_pre"], dtype=np.float64)
                    qg = np.asarray(pose_src["q_grasp"], dtype=np.float64)
                    ql = np.asarray(pose_src["q_lift"], dtype=np.float64)
                    qr = np.asarray(pose_src["q_retreat"], dtype=np.float64)
                    pp = np.array([pose_src["pregrasp_pose"]["x"], pose_src["pregrasp_pose"]["y"], pose_src["pregrasp_pose"]["z"]], dtype=np.float64)
                    pg = np.array([pose_src["grasp_pose"]["x"], pose_src["grasp_pose"]["y"], pose_src["grasp_pose"]["z"]], dtype=np.float64)
                    pl = np.array([pose_src["lift_pose"]["x"], pose_src["lift_pose"]["y"], pose_src["lift_pose"]["z"]], dtype=np.float64)
                    pr = np.array([pose_src["retreat_pose"]["x"], pose_src["retreat_pose"]["y"], pose_src["retreat_pose"]["z"]], dtype=np.float64)
                    _append_motion_with_settle(q_cur, qp, p_cur, pp, t_pre, f"{f_tag}_to_pregrasp", settle_s)
                    _append_motion_with_settle(qp, qg, pp, pg, t_in, f"{f_tag}_slide_in_x", settle_s)
                    if lift_z > 1e-6:
                        _append_motion_with_settle(qg, ql, pg, pl, t_lift, f"{f_tag}_lift_z", settle_s)
                        _append_motion_with_settle(ql, qr, pl, pr, t_out, f"{f_tag}_retreat_out_x", settle_s)
                    else:
                        _append_motion_with_settle(qg, qr, pg, pr, t_out, f"{f_tag}_retreat_out_x", settle_s)
                    q_cur, p_cur = qr, pr

                    if full_cycle:
                        for p_idx, (pwp, pdur) in enumerate(zip(stage_pr, stage_pr_durs)):
                            q_pwp = np.asarray(pwp["joints"], dtype=np.float64)
                            p_pwp = np.asarray(compute_fk(pin_model, pad_q_for_model(pin_model, q_pwp, 6))[0], dtype=np.float64)
                            extra_settle = max(0.0, float(pwp.get("settle_s") or 0.0))
                            _append_motion_with_settle(
                                q_cur,
                                q_pwp,
                                p_cur,
                                p_pwp,
                                pdur,
                                f"{f_tag}_post_retreat_{p_idx + 1}",
                                settle_s + extra_settle,
                            )
                            q_cur, p_cur = q_pwp, p_pwp

                if full_cycle and scan_pose:
                    q_scan = np.asarray(
                        _pose_to_seeded_joints(scan_pose, q_seed=q_cur),
                        dtype=np.float64,
                    )
                    p_scan = np.array(
                        [float(scan_pose.get("x", 0.0)), float(scan_pose.get("y", 0.0)), float(scan_pose.get("z", 0.0))],
                        dtype=np.float64,
                    )
                    _append_motion_with_settle(q_cur, q_scan, p_cur, p_scan, timings["scan_ready_s"], f"{tag}_return_scan_ready", settle_s)
                    q_cur, p_cur = q_scan, p_scan

            if mode == "both":
                ret_timings = _extract_rack_durations(profiles[0][1])
                _append_seg(q_cur, q_cur, p_cur, p_cur, duration, "stationary_hold", False)
                _append_motion_with_settle(
                    q_cur,
                    np.asarray(first_fl["q_pre"], dtype=np.float64),
                    p_cur,
                    np.array([first_fl["pregrasp_pose"]["x"], first_fl["pregrasp_pose"]["y"], first_fl["pregrasp_pose"]["z"]], dtype=np.float64),
                    ret_timings["move_to_pregrasp_s"],
                    "returning_home",
                    ret_timings["settle_s"],
                )

        dataset = VibrationDataset(
            time_s=np.asarray(t_list, dtype=np.float64),
            q_cmd=np.vstack(q_cmd_list),
            q_act=np.vstack(q_act_list),
            phases=phases,
            v_act=np.zeros((len(t_list), 6), dtype=np.float64),
            tau_act=np.zeros((len(t_list), 6), dtype=np.float64),
            cart_cmd=np.vstack(cart_cmd_list),
            cart_act=np.vstack(cart_act_list),
        )
        process_and_save_dataset(dataset, output_dir)
        return
    
    fs = 200.0
    n = int(fs * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    n_joints = 6

    # Nominal safe pose
    q_nominal = np.array([0.0, -0.4, 0.8, 0.0, 0.6, 0.0], dtype=np.float64)

    q_cmd = np.zeros((n, n_joints), dtype=np.float64)
    q_act = np.zeros((n, n_joints), dtype=np.float64)
    phases: List[str] = []

    if mode == "stationary":
        for i in range(n):
            q_cmd[i] = q_nominal
            # Add small deterministic multi-tone vibration to actual encoder (5 Hz and 18 Hz jitter)
            jitter = (
                0.0015 * np.sin(2.0 * np.pi * 5.0 * t[i]) +
                0.0008 * np.sin(2.0 * np.pi * 18.0 * t[i])
            )
            q_act[i] = q_nominal + jitter
            phases.append("stationary")

    elif mode == "motion":
        # Smooth minimum-jerk motion from q_nominal to target
        q_target = q_nominal + np.array([0.15, 0.10, -0.15, 0.05, -0.10, 0.05])
        for i in range(n):
            s = t[i] / duration
            # Minimum-jerk polynomial: 10s^3 - 15s^4 + 6s^5
            poly = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
            q_c = q_nominal + (q_target - q_nominal) * poly
            q_cmd[i] = q_c
            # Add dynamic tracking error with 12 Hz vibration
            dyn_err = 0.0020 * np.sin(2.0 * np.pi * 12.0 * t[i])
            q_act[i] = q_c + dyn_err
            phases.append("moving")

    else:  # both
        n_half = n // 2
        q_target = q_nominal + np.array([0.15, 0.10, -0.15, 0.05, -0.10, 0.05])
        for i in range(n):
            if i < n_half:
                s = t[i] / (duration / 2.0)
                poly = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
                q_c = q_nominal + (q_target - q_nominal) * poly
                q_cmd[i] = q_c
                q_act[i] = q_c + 0.0020 * np.sin(2.0 * np.pi * 12.0 * t[i])
                phases.append("moving")
            else:
                q_cmd[i] = q_target
                jitter = 0.0012 * np.sin(2.0 * np.pi * 5.0 * t[i])
                q_act[i] = q_target + jitter
                phases.append("stationary")

    # Generate synthetic Cartesian coordinates for dry-run
    cart_cmd = np.zeros((n, 3), dtype=np.float64)
    cart_act = np.zeros((n, 3), dtype=np.float64)
    p_base_nom = np.array([0.25, 0.0, 0.35], dtype=np.float64)

    for i in range(n):
        if mode == "stationary":
            cart_cmd[i] = p_base_nom
            cart_act[i] = p_base_nom + 0.0004 * np.array([
                np.sin(2.0 * np.pi * 5.0 * t[i]),
                np.cos(2.0 * np.pi * 5.0 * t[i]),
                np.sin(2.0 * np.pi * 18.0 * t[i]),
            ])
        else:
            s = t[i] / duration
            poly = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
            p_target = p_base_nom + np.array([0.05, 0.04, -0.06])
            p_c = p_base_nom + (p_target - p_base_nom) * poly
            cart_cmd[i] = p_c
            cart_act[i] = p_c + 0.0006 * np.array([
                np.sin(2.0 * np.pi * 12.0 * t[i]),
                np.cos(2.0 * np.pi * 12.0 * t[i]),
                np.sin(2.0 * np.pi * 12.0 * t[i]),
            ])

    dataset = VibrationDataset(
        time_s=t,
        q_cmd=q_cmd,
        q_act=q_act,
        phases=phases,
        v_act=np.zeros_like(q_act),
        tau_act=np.zeros_like(q_act),
        cart_cmd=cart_cmd,
        cart_act=cart_act,
    )

    process_and_save_dataset(dataset, output_dir)


# ---------------------------------------------------------------------------
# Physical Robot Hardware Execution
# ---------------------------------------------------------------------------

def execute_robot_test(
    mode: str,
    duration: float,
    target_pose_mode: str,
    arm_mode: Optional[str],
    output_dir: Path,
    waypoints_path: Optional[Path] = None,
    marker_xyz_override: Optional[List[float]] = None,
    all_floors: bool = False,
    full_cycle: bool = False,
) -> int:
    """Connect to reBot Arm B601, execute safe test, record data, and analyze."""
    from reBotArm_control_py.actuator import RebotArm
    from reBotArm_control_py.controllers import RebotArmEndPose

    cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
    robot_cfg = cfg.get("robot", {})
    ready_cfg = robot_cfg.get("ready_pose", {})
    wp_path = waypoints_path or (PROJECT_ROOT / "config" / "waypoints.yaml")

    rack_profiles = None
    if target_pose_mode in ("petri", "well_plate", "both_racks"):
        rack_profiles = _prepare_rack_vibration_profiles(
            target_pose_mode, wp_path, marker_xyz_override=marker_xyz_override, all_floors=all_floors
        )

    selected = selected_arm_config(robot_cfg.get("repo_root"))
    effective_arm_mode = arm_mode or selected.controller_mode

    print("\n" + "=" * 60)
    print("  reBot Arm B601 — VIBRATION RECORDING SESSION")
    print("=" * 60)
    print(f"  Mode:            {mode}")
    print(f"  Duration:        {duration:.1f} s")
    print(f"  Target Pose:     {target_pose_mode}")
    print(f"  Full Cycle:      {full_cycle}")
    print(f"  Arm Type:        {selected.arm_type} ({effective_arm_mode})")
    print("=" * 60 + "\n")
    if rack_profiles is not None:
        _log_rack_profile_timings(rack_profiles, full_cycle=full_cycle)

    rebotarm: Optional[RebotArm] = None
    controller: Optional[RebotArmEndPose] = None
    recorder = SynchronousVibrationRecorder(num_joints=6)

    try:
        print("[Robot] Connecting to arm...")
        rebotarm = RebotArm()
        controller = RebotArmEndPose(rebotarm, dt=0.005, arm_control_mode=effective_arm_mode)

        # Hook the control loop callback with 1-tick TX/RX alignment
        original_loop_cb = controller._loop_cb

        def instrumented_loop_cb(arm_obj: RebotArm, dt: float) -> None:
            recorder.on_control_step(arm_obj, controller, original_loop_cb, dt)

        controller._loop_cb = instrumented_loop_cb

        # Start controller and control loop
        controller.start()
        time.sleep(0.5)

        # ----------------------------------------------------------------------
        # SAFETY: Read Initial Encoder Pose — NO Random Values
        # ----------------------------------------------------------------------
        q_init, _, _ = rebotarm.get_state(request_feedback=True)
        q_current = q_init[:6].copy()
        print(f"[Robot] Initial Encoder Angles (rad): {[f'{v:+.3f}' for v in q_current]}")

        # Set initial controller target to current position (prevents jumps)
        controller._q_target[:6] = q_current

        # ----------------------------------------------------------------------
        # Execute Selected Test Routine
        # ----------------------------------------------------------------------
        if rack_profiles is not None:
            from scripts.web_grasp_gui import _move_joints_min_jerk, _wait_motion

            first_timings = _extract_rack_durations(rack_profiles[0][1])
            if mode == "stationary":
                first_fl = rack_profiles[0][3][0]
                q_hold = np.asarray(first_fl["q_pre"], dtype=np.float64)
                t_hold_move = first_timings["move_to_pregrasp_s"]
                print(
                    f"[Robot] Moving to {rack_profiles[0][0]} Pregrasp [{t_hold_move:.1f}s] "
                    "before stationary recording..."
                )
                eff_dur = _move_joints_min_jerk(controller, q_hold, duration=t_hold_move)
                _wait_motion(controller, eff_dur)
                print(f"\n>>> RECORDING STARTED: Stationary holding for {duration:.1f}s... <<<")
                recorder.start_recording(initial_phase="stationary")
                t_end = time.monotonic() + duration
                while time.monotonic() < t_end:
                    time.sleep(0.05)
                recorder.stop_recording()
                print(">>> RECORDING COMPLETE <<<\n")

            elif mode == "motion":
                print(f"[Robot] Starting {target_pose_mode} trajectory recording (air-run)...")
                recorder.start_recording(initial_phase=f"{rack_profiles[0][0]}_start")
                _run_rack_motion_sequence(controller, recorder, rack_profiles, full_cycle=full_cycle)
                recorder.stop_recording()
                print(">>> RECORDING COMPLETE <<<\n")

            else:  # both
                print(f"[Robot] Starting combined {target_pose_mode} + hold + return recording...")
                recorder.start_recording(initial_phase=f"{rack_profiles[0][0]}_start")
                _run_rack_motion_sequence(controller, recorder, rack_profiles, full_cycle=full_cycle)
                recorder.set_phase("stationary_hold")
                print(f">>> Stationary holding for {duration:.1f}s... <<<")
                time.sleep(duration)
                recorder.set_phase("returning_home")
                t_ret = first_timings["scan_ready_s"] if full_cycle else first_timings["move_to_pregrasp_s"]
                print(f">>> Returning smoothly to initial pose [{t_ret:.1f}s]... <<<")
                eff_ret = _move_joints_min_jerk(controller, q_current, duration=t_ret)
                _wait_motion(controller, eff_ret)
                recorder.stop_recording()
                print(">>> RECORDING COMPLETE <<<\n")

        elif mode == "stationary":
            if target_pose_mode == "ready":
                print("[Robot] Moving to Ready Pose before stationary recording...")
                controller.move_to_traj(
                    x=float(ready_cfg.get("x", 0.25)),
                    y=float(ready_cfg.get("y", 0.0)),
                    z=float(ready_cfg.get("z", 0.35)),
                    roll=float(ready_cfg.get("roll", 0.0)),
                    pitch=float(ready_cfg.get("pitch", 1.2)),
                    yaw=float(ready_cfg.get("yaw", 0.0)),
                    duration=3.0,
                )
                time.sleep(3.5)

            print(f"\n>>> RECORDING STARTED: Stationary holding for {duration:.1f}s... <<<")
            recorder.start_recording(initial_phase="stationary")
            
            t_end = time.monotonic() + duration
            while time.monotonic() < t_end:
                time.sleep(0.05)
                
            recorder.stop_recording()
            print(">>> RECORDING COMPLETE <<<\n")

        elif mode == "motion":
            print("[Robot] Preparing smooth motion test...")
            # Move between current pose and Ready Pose
            recorder.start_recording(initial_phase="moving")
            print(f"\n>>> RECORDING STARTED: Motion execution for {duration:.1f}s... <<<")
            
            controller.move_to_traj(
                x=float(ready_cfg.get("x", 0.25)),
                y=float(ready_cfg.get("y", 0.0)),
                z=float(ready_cfg.get("z", 0.35)),
                roll=float(ready_cfg.get("roll", 0.0)),
                pitch=float(ready_cfg.get("pitch", 1.2)),
                yaw=float(ready_cfg.get("yaw", 0.0)),
                duration=duration,
            )
            time.sleep(duration + 0.5)
            recorder.stop_recording()
            print(">>> RECORDING COMPLETE <<<\n")

        elif mode == "both":
            print("[Robot] Preparing combined motion & hold test...")
            recorder.start_recording(initial_phase="moving_to_target")
            print(f"\n>>> RECORDING STARTED: Moving to Ready Pose... <<<")
            
            controller.move_to_traj(
                x=float(ready_cfg.get("x", 0.25)),
                y=float(ready_cfg.get("y", 0.0)),
                z=float(ready_cfg.get("z", 0.35)),
                roll=float(ready_cfg.get("roll", 0.0)),
                pitch=float(ready_cfg.get("pitch", 1.2)),
                yaw=float(ready_cfg.get("yaw", 0.0)),
                duration=3.0,
            )
            time.sleep(3.5)

            recorder.set_phase("stationary_hold")
            print(f">>> Stationary holding for {duration:.1f}s... <<<")
            time.sleep(duration)

            recorder.set_phase("returning_home")
            print(">>> Returning smoothly to initial pose... <<<")
            # Smoothly ramp back to initial joint target
            t_ramp = 3.0
            dt_step = 0.02
            steps = int(t_ramp / dt_step)
            q_target_now = controller._q_target[:6].copy()
            for s in range(steps):
                alpha = (s + 1) / steps
                controller._q_target[:6] = q_target_now + (q_current - q_target_now) * alpha
                time.sleep(dt_step)

            recorder.stop_recording()
            print(">>> RECORDING COMPLETE <<<\n")

    except KeyboardInterrupt:
        print("\n[Robot] Interrupted by user.")
        recorder.stop_recording()
    finally:
        print("[Robot] Safely disengaging control loop...")
        try:
            if controller is not None and getattr(controller, "_running", False):
                controller.end()
            elif rebotarm is not None and getattr(rebotarm, "_connected", False):
                rebotarm.disconnect()
        except Exception as exc:
            print(f"[Robot/Exit] Clean shutdown note: {exc}")

    # Process and save collected data offline
    dataset = recorder.to_dataset()
    if dataset.num_samples < 10:
        print(f"[Warn] Insufficient samples collected ({dataset.num_samples}). Aborting analysis.")
        return 1

    process_and_save_dataset(dataset, output_dir)
    return 0


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="reBot Arm B601 Vibration & Dynamic Tracking Analysis Tool",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["stationary", "motion", "both"],
        default="stationary",
        help="Test mode: 'stationary' (safest holding test), 'motion' (trajectory tracking), or 'both'",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Recording duration in seconds",
    )
    parser.add_argument(
        "--target-pose",
        choices=["current", "ready", "petri", "well_plate", "both_racks"],
        default="current",
        help="Target pose or motion profile ('current'/'ready' keep baseline behavior; 'petri', 'well_plate', or 'both_racks' run Pregrasp->+X->+Z->-X from waypoints.yaml)",
    )
    parser.add_argument(
        "--waypoints-config",
        type=str,
        default="config/waypoints.yaml",
        help="Path to waypoints.yaml containing rack_picking and well_plate_picking presets",
    )
    parser.add_argument(
        "--marker-xyz",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Optional AprilTag base coordinates (m). Defaults to inferring from calibrated seed_joints FK.",
    )
    parser.add_argument(
        "--all-floors",
        action="store_true",
        help="Include all configured floors (even disabled ones) when running petri / well_plate / both_racks",
    )
    parser.add_argument(
        "--full-cycle",
        action="store_true",
        help="Mirror full web_grasp_gui cycle (scan_ready_pose -> Pregrasp/+X/+Z/-X -> post_retreat_waypoints -> scan_ready_pose) without gripper actuation",
    )
    parser.add_argument(
        "--arm-mode",
        choices=["posvel", "mit"],
        default=None,
        help="Arm control mode (defaults to configured hardware mode)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory to save CSV and generated plots (defaults to data/vibration_analysis/<timestamp>)",
    )
    parser.add_argument(
        "--analyze-only",
        type=str,
        default=None,
        help="Path to an existing CSV file to re-run analysis and plot generation without robot hardware",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run simulated test pipeline and generate plots without connecting to robot hardware",
    )

    args = parser.parse_args()

    # Mode 1: Offline re-analysis on existing CSV
    if args.analyze_only:
        raw_target = str(args.analyze_only).strip()
        vib_root = PROJECT_ROOT / "data" / "vibration_analysis"

        if raw_target.lower() in ("latest", "last"):
            # Find the most recently created session directory containing vibration_data.csv
            candidates = sorted(
                [d for d in vib_root.iterdir() if d.is_dir() and (d / "vibration_data.csv").is_file()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                print(f"[Error] No previous vibration recording sessions found in: {vib_root}")
                return 1
            csv_file = candidates[0] / "vibration_data.csv"
            print(f"[Offline] Auto-resolved latest session: {candidates[0].name}")
        else:
            target_path = Path(raw_target)
            if target_path.is_dir() and (target_path / "vibration_data.csv").is_file():
                csv_file = target_path / "vibration_data.csv"
            else:
                csv_file = target_path

        if not csv_file.is_file():
            print(f"[Error] Specified CSV file does not exist: {csv_file}")
            print("\nAvailable recorded sessions in data/vibration_analysis/:")
            if vib_root.is_dir():
                for d in sorted(vib_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                    if d.is_dir() and (d / "vibration_data.csv").is_file():
                        print(f"  - {d.name} -> python scripts/vibration_analysis.py --analyze-only {d / 'vibration_data.csv'}")
            print("\nTip: You can also simply run: python scripts/vibration_analysis.py --analyze-only latest")
            return 1

        print(f"[Offline] Loading dataset from: {csv_file}")
        dataset = load_vibration_csv(csv_file)
        out_dir = Path(args.out_dir) if args.out_dir else csv_file.parent / "reanalysis"
        process_and_save_dataset(dataset, out_dir)
        return 0

    # Prepare timestamped output directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else PROJECT_ROOT / "data" / "vibration_analysis" / timestamp

    wp_path = Path(args.waypoints_config)
    if not wp_path.is_absolute():
        wp_path = PROJECT_ROOT / wp_path

    # Mode 2: Dry Run (verification without hardware)
    if args.dry_run:
        execute_dry_run(
            args.mode,
            args.duration,
            out_dir,
            target_pose_mode=args.target_pose,
            waypoints_path=wp_path,
            marker_xyz_override=args.marker_xyz,
            all_floors=args.all_floors,
            full_cycle=args.full_cycle,
        )
        return 0

    # Mode 3: Physical Robot Hardware Test
    return execute_robot_test(
        mode=args.mode,
        duration=args.duration,
        target_pose_mode=args.target_pose,
        arm_mode=args.arm_mode,
        output_dir=out_dir,
        waypoints_path=wp_path,
        marker_xyz_override=args.marker_xyz,
        all_floors=args.all_floors,
        full_cycle=args.full_cycle,
    )


if __name__ == "__main__":
    sys.exit(main())
