"""Smooth, calibrated gravity compensation controller shared across Pick-Place-B601DM.

Addresses the four issues seen when calling SDK GravityCompensation directly on B601-DM:
  1. Calibrates Pinocchio link inertias in-memory (matching B601-DM CAD masses + wrist
     camera payload) without touching any files inside ``sdk/``.
  2. Replaces pure ``q_target = q`` float tracking with a two-state hysteresis
     velocity lock (``STARTUP -> LOCKED <-> FOLLOW``) plus real-dt anti-windup integral.
  3. Enters MIT mode one motor at a time while holding the current measured pose
     (no ``disable_all()`` torque drop or zero-target window).
  4. Hardens against multi-turn angle wraps, soft joint limits, serial bus contention,
     and stale / non-finite motor feedback.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .grasp_driver import ensure_arm_bus_lock, resolve_dm_serial_channel

# Calibrated B601-DM CAD link inertias expressed in each URDF joint's frame
# (matching ReBot_Arm_DM.urdf joint frames + end-effector gripper total).
# Values verified against reBot_B601_DM_with_gripper.urdf.
_B601_CAD_LINK_INERTIA: dict[str, tuple[float, tuple[float, float, float], np.ndarray]] = {
    "joint1": (
        0.084074,
        (0.000012, -0.000522, 0.019772),
        np.array([
            [8.539e-05, 0.0, 8.190e-06],
            [0.0, 5.089e-05, 0.0],
            [8.190e-06, 0.0, 8.039e-05],
        ], dtype=np.float64),
    ),
    "joint2": (
        0.710394,
        (-0.132245, -0.003050, -0.030930),
        np.array([
            [2.5003e-04, 1.610e-06, 0.0],
            [1.610e-06, 1.86322e-03, 4.400e-07],
            [0.0, 4.400e-07, 1.86008e-03],
        ], dtype=np.float64),
    ),
    "joint3": (
        0.524942,
        (0.121508, -0.053757, -0.031086),
        np.array([
            [1.6016e-04, -1.616e-05, -3.330e-06],
            [-1.616e-05, 1.24906e-03, 3.000e-07],
            [-3.330e-06, 3.000e-07, 1.25568e-03],
        ], dtype=np.float64),
    ),
    "joint4": (
        0.191139,
        (0.061238, -0.051523, -0.030334),
        np.array([
            [7.182e-05, -1.123e-05, -5.000e-08],
            [-1.123e-05, 1.1290e-04, 2.200e-07],
            [-5.000e-08, 2.200e-07, 1.0114e-04],
        ], dtype=np.float64),
    ),
    "joint5": (
        0.150004,
        (-0.005049, 0.000002, 0.038787),
        np.array([
            [6.792e-05, 0.0, -2.830e-06],
            [0.0, 5.172e-05, 1.000e-08],
            [-2.830e-06, 1.000e-08, 5.437e-05],
        ], dtype=np.float64),
    ),
    "joint6": (
        0.285183,
        (-0.000001, 0.000047, 0.058887),
        np.array([
            [2.582e-04, 0.0, 0.0],
            [0.0, 1.114e-04, -3.3e-07],
            [0.0, -3.3e-07, 2.605e-04],
        ], dtype=np.float64),
    ),
}


@dataclass(frozen=True)
class GravityCompConfig:
    enabled_velocity_lock: bool = True
    dynamics_profile: str = "b601_dm_cad"
    payload_mass_kg: float = 0.05
    payload_com_m: tuple[float, float, float] = (-0.04, 0.0, 0.04)
    tau_scale: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    joint_direction: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    tau_limits_nm: tuple[float, ...] = (15.0, 15.0, 15.0, 3.5, 3.5, 3.5)
    hold_kp: tuple[float, ...] = (60.0, 60.0, 60.0, 18.0, 18.0, 18.0)
    hold_kd: tuple[float, ...] = (4.0, 4.0, 4.0, 2.0, 2.0, 2.0)
    lock_kp: tuple[float, ...] = (7.0, 7.0, 7.0, 5.0, 4.0, 4.0)
    lock_kd: tuple[float, ...] = (1.0, 1.0, 1.0, 0.8, 0.6, 0.6)
    follow_kp: tuple[float, ...] = (0.5, 0.5, 0.5, 0.2, 0.2, 0.2)
    follow_kd: tuple[float, ...] = (0.8, 0.8, 0.8, 0.5, 0.4, 0.4)
    ki: tuple[float, ...] = (0.8, 0.8, 0.8, 0.6, 0.5, 0.5)
    integral_limit_nm: float = 0.40
    transition_duration_s: float = 0.50
    mode_blend_duration_s: float = 0.12
    vel_filter_tau_s: float = 0.03
    linear_release_thresh_mps: float = 0.04
    angular_release_thresh_rps: float = 0.08
    joint_release_thresh_rps: float = 0.15
    linear_lock_thresh_mps: float = 0.015
    angular_lock_thresh_rps: float = 0.03
    joint_lock_thresh_rps: float = 0.06
    lock_settle_duration_s: float = 0.15
    soft_limit_margin_rad: float = 0.05
    soft_wall_kp: float = 20.0
    max_consecutive_faults: int = 5
    max_valid_dt_s: float = 0.05

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]]) -> "GravityCompConfig":
        if not raw:
            return cls()
        defaults = cls()

        def _seq3(val: Any, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
            if val is None:
                return fallback
            arr = [float(x) for x in val]
            if len(arr) != 3:
                return fallback
            return (arr[0], arr[1], arr[2])

        def _seq6(val: Any, fallback: tuple[float, ...]) -> tuple[float, ...]:
            if val is None:
                return fallback
            if isinstance(val, (int, float)):
                return tuple([float(val)] * 6)
            arr = [float(x) for x in val]
            if len(arr) == 1:
                return tuple(arr * 6)
            return tuple(arr[:6]) if len(arr) >= 6 else fallback

        return cls(
            enabled_velocity_lock=bool(raw.get("enabled_velocity_lock", defaults.enabled_velocity_lock)),
            dynamics_profile=str(raw.get("dynamics_profile", defaults.dynamics_profile)),
            payload_mass_kg=float(np.clip(float(raw.get("payload_mass_kg", defaults.payload_mass_kg)), 0.0, 2.0)),
            payload_com_m=_seq3(raw.get("payload_com_m"), defaults.payload_com_m),
            tau_scale=_seq6(raw.get("tau_scale"), defaults.tau_scale),
            joint_direction=_seq6(raw.get("joint_direction"), defaults.joint_direction),
            tau_limits_nm=_seq6(raw.get("tau_limits_nm"), defaults.tau_limits_nm),
            hold_kp=_seq6(raw.get("hold_kp"), defaults.hold_kp),
            hold_kd=_seq6(raw.get("hold_kd"), defaults.hold_kd),
            lock_kp=_seq6(raw.get("lock_kp"), defaults.lock_kp),
            lock_kd=_seq6(raw.get("lock_kd"), defaults.lock_kd),
            follow_kp=_seq6(raw.get("follow_kp"), defaults.follow_kp),
            follow_kd=_seq6(raw.get("follow_kd"), defaults.follow_kd),
            ki=_seq6(raw.get("ki"), defaults.ki),
            integral_limit_nm=max(0.0, float(raw.get("integral_limit_nm", defaults.integral_limit_nm))),
            transition_duration_s=max(0.05, float(raw.get("transition_duration_s", defaults.transition_duration_s))),
            mode_blend_duration_s=max(0.01, float(raw.get("mode_blend_duration_s", defaults.mode_blend_duration_s))),
            vel_filter_tau_s=max(0.002, float(raw.get("vel_filter_tau_s", defaults.vel_filter_tau_s))),
            linear_release_thresh_mps=max(0.005, float(raw.get("linear_release_thresh_mps", defaults.linear_release_thresh_mps))),
            angular_release_thresh_rps=max(0.01, float(raw.get("angular_release_thresh_rps", defaults.angular_release_thresh_rps))),
            joint_release_thresh_rps=max(0.01, float(raw.get("joint_release_thresh_rps", defaults.joint_release_thresh_rps))),
            linear_lock_thresh_mps=max(0.002, float(raw.get("linear_lock_thresh_mps", defaults.linear_lock_thresh_mps))),
            angular_lock_thresh_rps=max(0.005, float(raw.get("angular_lock_thresh_rps", defaults.angular_lock_thresh_rps))),
            joint_lock_thresh_rps=max(0.005, float(raw.get("joint_lock_thresh_rps", defaults.joint_lock_thresh_rps))),
            lock_settle_duration_s=max(0.01, float(raw.get("lock_settle_duration_s", defaults.lock_settle_duration_s))),
            soft_limit_margin_rad=max(0.0, float(raw.get("soft_limit_margin_rad", defaults.soft_limit_margin_rad))),
            soft_wall_kp=max(0.0, float(raw.get("soft_wall_kp", defaults.soft_wall_kp))),
            max_consecutive_faults=max(1, int(raw.get("max_consecutive_faults", defaults.max_consecutive_faults))),
            max_valid_dt_s=max(0.005, float(raw.get("max_valid_dt_s", defaults.max_valid_dt_s))),
        )


def _resolve_vector(value: float | Sequence[float], n: int, label: str = "param") -> np.ndarray:
    if isinstance(value, (int, float)):
        return np.full(n, float(value), dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if len(arr) == 1:
        return np.full(n, float(arr[0]), dtype=np.float64)
    if len(arr) >= n:
        return arr[:n].copy()
    raise ValueError(f"{label} must be a scalar or at least {n} values, got {len(arr)}")


class SmoothGravityCompController:
    """Shared calibrated gravity-compensation controller with hysteresis velocity lock."""

    def __init__(
        self,
        rebotarm: Any,
        *,
        config: Optional[GravityCompConfig | Mapping[str, Any]] = None,
        own_connection: bool = False,
        post_tick_fn: Optional[Callable[[Any, float], None]] = None,
        enabled_joints: Optional[Sequence[str]] = None,
        control_gripper: bool = False,
        pin_model: Optional[Any] = None,
    ) -> None:
        self.rebotarm = rebotarm
        self._arm = rebotarm
        self._cfg = (
            config
            if isinstance(config, GravityCompConfig)
            else GravityCompConfig.from_mapping(config)
        )
        self._own_connection = bool(own_connection)
        self._post_tick_fn = post_tick_fn
        self._enabled_joints = list(enabled_joints) if enabled_joints else []
        self._control_gripper = bool(control_gripper)

        self._lock = threading.RLock()
        self._io_lock = threading.RLock()
        self._gc_running = threading.Event()
        self._running = False

        self._n = 6
        self._model = pin_model
        self._base_inertias: list[Any] = []
        self._data: Any = None
        self._ee_frame_id: int = 0
        self._pin: Any = None
        self._pad_q_for_model: Any = None
        self._compute_gravity: Any = None

        self._q_min = np.full(6, -np.pi, dtype=np.float64)
        self._q_max = np.full(6, np.pi, dtype=np.float64)

        self._tau_scale = np.ones(6, dtype=np.float64)
        self._joint_direction = np.ones(6, dtype=np.float64)
        self._tau_limits = np.full(6, 15.0, dtype=np.float64)
        self._hold_kp = np.full(6, 60.0, dtype=np.float64)
        self._hold_kd = np.full(6, 4.0, dtype=np.float64)
        self._lock_kp = np.full(6, 7.0, dtype=np.float64)
        self._lock_kd = np.full(6, 1.0, dtype=np.float64)
        self._follow_kp = np.full(6, 0.5, dtype=np.float64)
        self._follow_kd = np.full(6, 0.8, dtype=np.float64)
        self._ki = np.full(6, 0.8, dtype=np.float64)

        self._q_target: Optional[np.ndarray] = None
        self._q_last: Optional[np.ndarray] = None
        self._transition_q_hold: Optional[np.ndarray] = None
        self._transition_started_at: Optional[float] = None
        self._last_tick_at: Optional[float] = None
        self._qd_filtered: Optional[np.ndarray] = None
        self._integral = np.zeros(6, dtype=np.float64)
        self._following = False
        self._follow_blend = 0.0
        self._quiet_since: Optional[float] = None
        self._last_tau_g = np.zeros(6, dtype=np.float64)
        self._state_status = "IDLE"
        self._fault_count = 0
        self._fault_error: Optional[str] = None
        self._counter = 0

    @property
    def state_status(self) -> str:
        return self._state_status

    @property
    def fault_error(self) -> Optional[str]:
        return self._fault_error

    @property
    def last_tau_g(self) -> np.ndarray:
        return self._last_tau_g.copy()

    def get_diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": bool(self._running),
                "state": self._state_status,
                "following": bool(self._following),
                "follow_blend": round(float(self._follow_blend), 3),
                "payload_mass_kg": round(float(self._cfg.payload_mass_kg), 4),
                "tau_scale": [round(float(x), 3) for x in self._tau_scale],
                "enabled_velocity_lock": bool(self._cfg.enabled_velocity_lock),
                "last_tau_g": [round(float(x), 4) for x in self._last_tau_g],
                "fault_count": int(self._fault_count),
                "fault_error": self._fault_error,
            }

    def _init_dynamics(self, n: int) -> None:
        self._n = int(n)
        self._tau_scale = _resolve_vector(self._cfg.tau_scale, n, "tau_scale")
        self._joint_direction = _resolve_vector(self._cfg.joint_direction, n, "joint_direction")
        self._tau_limits = np.abs(_resolve_vector(self._cfg.tau_limits_nm, n, "tau_limits_nm"))

        arm_group = getattr(self.rebotarm, "arm", None)
        fallback_kp = np.asarray(
            getattr(arm_group, "_mit_kp", self._cfg.hold_kp),
            dtype=np.float64,
        )
        fallback_kd = np.asarray(
            getattr(arm_group, "_mit_kd", self._cfg.hold_kd),
            dtype=np.float64,
        )
        self._hold_kp = (
            _resolve_vector(self._cfg.hold_kp, n, "hold_kp")
            if self._cfg.hold_kp
            else _resolve_vector(fallback_kp, n, "hold_kp")
        )
        self._hold_kd = (
            _resolve_vector(self._cfg.hold_kd, n, "hold_kd")
            if self._cfg.hold_kd
            else _resolve_vector(fallback_kd, n, "hold_kd")
        )
        self._lock_kp = _resolve_vector(self._cfg.lock_kp, n, "lock_kp")
        self._lock_kd = _resolve_vector(self._cfg.lock_kd, n, "lock_kd")
        self._follow_kp = _resolve_vector(self._cfg.follow_kp, n, "follow_kp")
        self._follow_kd = _resolve_vector(self._cfg.follow_kd, n, "follow_kd")
        self._ki = _resolve_vector(self._cfg.ki, n, "ki")

        import pinocchio as pin
        from reBotArm_control_py.dynamics import compute_generalized_gravity
        from reBotArm_control_py.kinematics import (
            get_end_effector_frame_id,
            load_robot_model,
            pad_q_for_model,
        )

        self._pin = pin
        self._compute_gravity = compute_generalized_gravity
        self._pad_q_for_model = pad_q_for_model

        if self._model is None:
            self._model = load_robot_model()
        self._data = self._model.createData()
        self._ee_frame_id = get_end_effector_frame_id(self._model)
        if not self._base_inertias:
            self._base_inertias = [iner.copy() for iner in self._model.inertias]

        self._apply_dynamics_calibration()
        self._load_joint_limits(n)

    def _load_joint_limits(self, n: int) -> None:
        model = self._model
        lo = np.asarray(model.lowerPositionLimit[:n], dtype=np.float64)
        hi = np.asarray(model.upperPositionLimit[:n], dtype=np.float64)
        self._q_min = np.where(np.isfinite(lo), lo, -np.pi)
        self._q_max = np.where(np.isfinite(hi), hi, np.pi)

    def _apply_dynamics_calibration(self) -> None:
        if self._model is None or not self._base_inertias:
            return
        pin = self._pin
        for idx, base_iner in enumerate(self._base_inertias):
            self._model.inertias[idx] = base_iner.copy()

        if str(self._cfg.dynamics_profile).strip().lower() == "b601_dm_cad":
            for jname, (mass, com, mat) in _B601_CAD_LINK_INERTIA.items():
                if self._model.existJointName(jname):
                    jid = self._model.getJointId(jname)
                    if 0 < jid < len(self._model.inertias):
                        self._model.inertias[jid] = pin.Inertia(
                            float(mass),
                            np.asarray(com, dtype=np.float64),
                            np.asarray(mat, dtype=np.float64),
                        )

        payload_mass = float(self._cfg.payload_mass_kg)
        if payload_mass > 0.0 and 0 <= self._ee_frame_id < self._model.nframes:
            ee_frame = self._model.frames[self._ee_frame_id]
            parent_jid = int(ee_frame.parentJoint)
            if 0 < parent_jid < len(self._model.inertias):
                com_ee = np.asarray(self._cfg.payload_com_m, dtype=np.float64)
                # Point/compact camera+mount inertia in end_link frame mapped to parent joint
                I_payload_ee = pin.Inertia(
                    payload_mass,
                    com_ee,
                    np.eye(3, dtype=np.float64) * (payload_mass * 1e-4),
                )
                I_parent_added = ee_frame.placement.act(I_payload_ee)
                self._model.inertias[parent_jid] = self._model.inertias[parent_jid] + I_parent_added

        self._data = self._model.createData()

    def update_tuning(
        self,
        *,
        payload_mass_kg: Optional[float] = None,
        tau_scale: Optional[Sequence[float]] = None,
        enabled_velocity_lock: Optional[bool] = None,
    ) -> None:
        """Hot-reload wrist payload mass, torque scaling, or lock mode while active."""
        with self._lock:
            new_mass = (
                float(np.clip(float(payload_mass_kg), 0.0, 2.0))
                if payload_mass_kg is not None
                else self._cfg.payload_mass_kg
            )
            new_scale = (
                tuple(float(x) for x in _resolve_vector(tau_scale, 6, "tau_scale"))
                if tau_scale is not None
                else self._cfg.tau_scale
            )
            new_vlock = (
                bool(enabled_velocity_lock)
                if enabled_velocity_lock is not None
                else self._cfg.enabled_velocity_lock
            )
            self._cfg = GravityCompConfig(
                **{
                    **self._cfg.__dict__,
                    "payload_mass_kg": new_mass,
                    "tau_scale": new_scale,
                    "enabled_velocity_lock": new_vlock,
                }
            )
            self._tau_scale = _resolve_vector(self._cfg.tau_scale, self._n, "tau_scale")
            if self._model is not None:
                self._apply_dynamics_calibration()
            if not new_vlock:
                self._following = True
                self._follow_blend = 1.0
                self._integral.fill(0.0)

    def _gravity_comp_torque(self, q: np.ndarray) -> np.ndarray:
        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        n = min(len(q_arr), self._n)
        q_for_model = q_arr[:n] * self._joint_direction[:n]
        q_model = self._pad_q_for_model(self._model, q_for_model, n)
        tau_model = self._compute_gravity(self._model, q_model, self._data)[:n]
        tau = tau_model * self._joint_direction[:n] * self._tau_scale[:n]
        return np.clip(tau, -self._tau_limits[:n], self._tau_limits[:n])

    @staticmethod
    def _angles_near_reference(values: np.ndarray, reference: Optional[np.ndarray]) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64).copy()
        if reference is None:
            return arr
        delta = arr - reference
        delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
        return reference + delta

    @staticmethod
    def _smoothstep(ratio: float) -> float:
        r = float(np.clip(ratio, 0.0, 1.0))
        return r * r * (3.0 - 2.0 * r)

    def _wait_state_valid(self, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        motor_map = getattr(self.rebotarm, "_motor_map", None)
        all_joints = getattr(self.rebotarm, "_all_joints", None)
        expected_count = len(all_joints) if isinstance(all_joints, list) and all_joints else None

        while time.monotonic() < deadline:
            with self._io_lock:
                self.rebotarm.get_state()
                if isinstance(motor_map, dict) and motor_map:
                    states = [m.get_state() for m in motor_map.values()]
                    count_ok = (expected_count is None) or (len(states) == expected_count)
                    ok = bool(states) and count_ok and all(
                        st is not None and np.all(np.isfinite([st.pos, st.vel, st.torq]))
                        for st in states
                    )
                else:
                    q, qd, torq = self.rebotarm.get_state()[:3]
                    ok = (
                        np.all(np.isfinite(q))
                        and np.all(np.isfinite(qd))
                        and np.all(np.isfinite(torq))
                    )
            if ok:
                return
            time.sleep(0.02)
        raise RuntimeError("[GravityComp] Arm feedback is not ready or contains non-finite values")

    def _enter_mit_bumpless(self, q_hold: np.ndarray, tau_hold: np.ndarray) -> None:
        """Switch arm motors to MIT mode safely without a disable_all() torque drop."""
        group = self.rebotarm.arm
        n = group.num_joints
        motor_map = getattr(self.rebotarm, "_motor_map", None)
        jnames_raw = getattr(group, "joint_names", None)
        jnames = list(jnames_raw) if isinstance(jnames_raw, (list, tuple)) else []

        if isinstance(motor_map, dict) and jnames and all(name in motor_map for name in jnames):
            try:
                from motorbridge import Mode
            except ImportError:
                Mode = None

            if Mode is not None:
                for idx, jname in enumerate(jnames):
                    mot = motor_map[jname]
                    acked = False
                    for attempt in range(3):
                        try:
                            mot.ensure_mode(Mode.MIT, 1000)
                            acked = True
                            break
                        except Exception:
                            if attempt == 2:
                                raise RuntimeError(
                                    f"[GravityComp] {jname} MIT mode was not acknowledged"
                                )
                            time.sleep(0.05)
                    if acked and hasattr(mot, "send_mit"):
                        mot.send_mit(
                            float(q_hold[idx]),
                            0.0,
                            float(self._hold_kp[idx]),
                            float(self._hold_kd[idx]),
                            float(tau_hold[idx]),
                        )
                group._mode = "mit"
                group._mit_kp = self._hold_kp.copy()
                group._mit_kd = self._hold_kd.copy()
                if getattr(self.rebotarm, "has_gripper", False) and hasattr(self.rebotarm, "gripper"):
                    for attempt in range(3):
                        if self.rebotarm.gripper.mode_mit():
                            break
                        if attempt == 2:
                            raise RuntimeError("[GravityComp] gripper MIT mode was not acknowledged")
                        time.sleep(0.05)
                return

        # Fallback for mock or simplified group objects
        for name, grp, kwargs in (
            ("arm", group, {"kp": self._hold_kp.copy(), "kd": self._hold_kd.copy()}),
            *(
                [("gripper", self.rebotarm.gripper, {})]
                if getattr(self.rebotarm, "has_gripper", False)
                else []
            ),
        ):
            for attempt in range(3):
                if grp.mode_mit(**kwargs):
                    break
                if attempt == 2:
                    raise RuntimeError(f"[GravityComp] {name} MIT mode was not acknowledged")
                time.sleep(0.1)

    def _cleanup_failed_start(self) -> None:
        self._gc_running.clear()
        self._running = False
        motors = list(getattr(self.rebotarm, "_motor_map", {}).values())
        controllers = list(getattr(self.rebotarm, "_ctrl_map", {}).values())
        try:
            self.rebotarm.disconnect()
        except Exception:
            pass
        for handle in motors + controllers:
            try:
                handle.close()
            except Exception:
                pass
        if isinstance(getattr(self.rebotarm, "_motor_map", None), dict):
            self.rebotarm._motor_map.clear()
        if isinstance(getattr(self.rebotarm, "_ctrl_map", None), dict):
            self.rebotarm._ctrl_map.clear()
        self.rebotarm._connected = False

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            robot = self.rebotarm
            n = robot.arm.num_joints
            self._init_dynamics(n)

            if self._own_connection:
                resolve_dm_serial_channel(robot)
            try:
                if self._own_connection or not getattr(robot, "_connected", False):
                    robot.connect()
                ensure_arm_bus_lock(robot)

                self._wait_state_valid()
                with self._io_lock:
                    q_hold = np.asarray(robot.get_state()[0][:n], dtype=np.float64).copy()
                tau_hold = self._gravity_comp_torque(q_hold)

                self._enter_mit_bumpless(q_hold, tau_hold)

                if self._own_connection or not getattr(robot, "_enabled", True):
                    if self._enabled_joints and isinstance(getattr(robot, "_motor_map", None), dict):
                        for name in self._enabled_joints:
                            if name in robot._motor_map:
                                robot._motor_map[name].enable()
                    else:
                        robot.enable_all()

                if not self._own_connection:
                    # Ensure all joints remain enabled when attached to an active station session
                    robot.enable_all()

                # Prime immediate stiff hold target before launching 500 Hz loop
                q_hold = np.clip(q_hold, self._q_min[:n], self._q_max[:n])
                self._q_target = q_hold.copy()
                self._q_last = q_hold.copy()
                self._transition_q_hold = q_hold.copy()
                self._qd_filtered = np.zeros(n, dtype=np.float64)
                self._integral = np.zeros(n, dtype=np.float64)
                self._following = not self._cfg.enabled_velocity_lock
                self._follow_blend = 1.0 if self._following else 0.0
                self._quiet_since = None
                self._fault_count = 0
                self._fault_error = None
                self._counter = 0
                self._state_status = "STARTUP"

                robot.arm.send_mit(
                    pos=self._q_target,
                    vel=np.zeros(n, dtype=np.float64),
                    kp=self._hold_kp.copy(),
                    kd=self._hold_kd.copy(),
                    tau=tau_hold,
                )

                self._gc_running.set()
                self._running = True
                self._transition_started_at = time.perf_counter()
                self._last_tick_at = self._transition_started_at
                robot.start_control_loop(self._loop_cb, rate=getattr(robot, "rate", 500.0))
            except BaseException:
                self._gc_running.clear()
                self._running = False
                if self._own_connection:
                    self._cleanup_failed_start()
                raise

    def end(self) -> None:
        with self._lock:
            if not self._running and not self._gc_running.is_set():
                return
            self._gc_running.clear()
            self._running = False
            self._state_status = "IDLE"
        robot = self.rebotarm
        try:
            robot.stop_control_loop()
        except Exception:
            pass
        try:
            q_raw = np.asarray(robot.get_state()[0][: self._n], dtype=np.float64)
            if np.all(np.isfinite(q_raw)):
                q_hold = self._angles_near_reference(q_raw, self._q_last)
                q_hold = np.clip(q_hold, self._q_min[: self._n], self._q_max[: self._n])
                tau_hold = self._gravity_comp_torque(q_hold)
                robot.arm.send_mit(
                    q_hold,
                    vel=np.zeros(self._n, dtype=np.float64),
                    kp=self._hold_kp,
                    kd=self._hold_kd,
                    tau=tau_hold,
                )
        except Exception:
            pass

    def stop(self) -> None:
        self.end()

    def __enter__(self) -> "SmoothGravityCompController":
        return self

    def __exit__(self, *args: Any) -> None:
        self.end()

    def _compute_ee_speed(self, q: np.ndarray, qd: np.ndarray) -> tuple[float, float]:
        pin = self._pin
        model, data, ee_id = self._model, self._data, self._ee_frame_id
        n = len(q)
        q_dir = q * self._joint_direction[:n]
        qd_dir = qd * self._joint_direction[:n]
        q_model = self._pad_q_for_model(model, q_dir, n)
        qd_model = np.zeros(model.nv, dtype=np.float64)
        qd_model[: min(model.nv, n)] = qd_dir[: min(model.nv, n)]
        pin.computeJointJacobians(model, data, q_model)
        pin.updateFramePlacements(model, data)
        J = pin.getFrameJacobian(model, data, ee_id, pin.ReferenceFrame.WORLD)
        spatial_vel = J @ qd_model
        return float(np.linalg.norm(spatial_vel[:3])), float(np.linalg.norm(spatial_vel[3:]))

    def _apply_soft_joint_wall(
        self,
        q: np.ndarray,
        kp: np.ndarray,
        tau: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        margin = self._cfg.soft_limit_margin_rad
        n = len(q)
        lo = self._q_min[:n]
        hi = self._q_max[:n]
        q_clamped = np.clip(q, lo, hi)
        kp_out = kp.copy()
        tau_out = tau.copy()
        if margin <= 0.0:
            return q_clamped, kp_out, tau_out

        for i in range(n):
            if q[i] <= lo[i] + margin:
                pen = min(1.0, max(0.0, (lo[i] + margin - q[i]) / margin))
                kp_out[i] = max(kp_out[i], pen * self._cfg.soft_wall_kp)
                q_clamped[i] = max(q_clamped[i], lo[i] + margin)
                if tau_out[i] < 0.0:
                    tau_out[i] *= (1.0 - pen)
            elif q[i] >= hi[i] - margin:
                pen = min(1.0, max(0.0, (q[i] - (hi[i] - margin)) / margin))
                kp_out[i] = max(kp_out[i], pen * self._cfg.soft_wall_kp)
                q_clamped[i] = min(q_clamped[i], hi[i] - margin)
                if tau_out[i] > 0.0:
                    tau_out[i] *= (1.0 - pen)
        return q_clamped, kp_out, tau_out

    def _loop_cb(self, robot: Any, dt: float) -> None:
        if not self._gc_running.is_set():
            return

        now = time.perf_counter()
        n = self._n

        with self._lock:
            raw_dt = dt if self._last_tick_at is None else (now - self._last_tick_at)
            self._last_tick_at = now
            actual_dt = float(np.clip(raw_dt if np.isfinite(raw_dt) and raw_dt > 0.0 else dt, 1e-4, self._cfg.max_valid_dt_s))

            try:
                with self._io_lock:
                    q_all, qd_all, _ = robot.get_state()
                q_raw = np.asarray(q_all[:n], dtype=np.float64)
                qd_raw = np.asarray(qd_all[:n], dtype=np.float64)
            except Exception as exc:
                q_raw = np.full(n, np.nan)
                qd_raw = np.full(n, np.nan)
                self._fault_error = str(exc)

            if not (np.all(np.isfinite(q_raw)) and np.all(np.isfinite(qd_raw))):
                self._fault_count += 1
                if self._fault_error is None:
                    self._fault_error = "Non-finite motor feedback during gravity compensation"
                if self._fault_count >= self._cfg.max_consecutive_faults:
                    self._state_status = "FAULT"
                q_safe = self._q_target if self._q_target is not None else np.zeros(n, dtype=np.float64)
                tau_safe = np.zeros(n, dtype=np.float64) if self._state_status == "FAULT" else self._last_tau_g[:n]
                try:
                    robot.arm.send_mit(
                        pos=q_safe,
                        vel=np.zeros(n, dtype=np.float64),
                        kp=self._hold_kp[:n],
                        kd=self._hold_kd[:n],
                        tau=tau_safe,
                    )
                except Exception:
                    pass
                return

            self._fault_count = 0
            self._fault_error = None

            q = self._angles_near_reference(q_raw, self._q_last)
            self._q_last = q.copy()

            if self._qd_filtered is None:
                self._qd_filtered = qd_raw.copy()
            else:
                alpha = 1.0 - math.exp(-actual_dt / max(self._cfg.vel_filter_tau_s, 1e-4))
                self._qd_filtered += alpha * (qd_raw - self._qd_filtered)
            qd_filt = self._qd_filtered

            tau_g = self._gravity_comp_torque(q)
            self._last_tau_g = tau_g.copy()

            elapsed_start = (
                self._cfg.transition_duration_s
                if self._transition_started_at is None
                else max(0.0, now - self._transition_started_at)
            )
            startup_blend = self._smoothstep(elapsed_start / self._cfg.transition_duration_s)

            if startup_blend < 1.0:
                self._state_status = "STARTUP"
                q_hold = self._transition_q_hold if self._transition_q_hold is not None else q
                base_kp = self._lock_kp if self._cfg.enabled_velocity_lock else self._follow_kp
                base_kd = self._lock_kd if self._cfg.enabled_velocity_lock else self._follow_kd
                kp_eff = self._hold_kp + startup_blend * (base_kp - self._hold_kp)
                kd_eff = self._hold_kd + startup_blend * (base_kd - self._hold_kd)
                if self._cfg.enabled_velocity_lock:
                    q_target = q_hold.copy()
                else:
                    q_target = q_hold + startup_blend * (q - q_hold)
                self._q_target = q_target.copy()
                self._integral.fill(0.0)
                self._following = not self._cfg.enabled_velocity_lock
                self._follow_blend = 1.0 if self._following else 0.0
                self._quiet_since = None
                tau_cmd = tau_g
            else:
                self._transition_q_hold = None
                if not self._cfg.enabled_velocity_lock:
                    self._state_status = "FOLLOW"
                    self._following = True
                    self._follow_blend = 1.0
                    self._q_target = q.copy()
                    self._integral.fill(0.0)
                    kp_eff = self._follow_kp.copy()
                    kd_eff = self._follow_kd.copy()
                    tau_cmd = tau_g
                else:
                    lin_spd, ang_spd = self._compute_ee_speed(q, qd_filt)
                    max_q_spd = float(np.max(np.abs(qd_filt)))
                    should_release = (
                        lin_spd > self._cfg.linear_release_thresh_mps
                        or ang_spd > self._cfg.angular_release_thresh_rps
                        or max_q_spd > self._cfg.joint_release_thresh_rps
                    )
                    is_quiet = (
                        lin_spd < self._cfg.linear_lock_thresh_mps
                        and ang_spd < self._cfg.angular_lock_thresh_rps
                        and max_q_spd < self._cfg.joint_lock_thresh_rps
                    )

                    if not self._following and should_release:
                        self._following = True
                        self._quiet_since = None
                    elif self._following:
                        if is_quiet:
                            if self._quiet_since is None:
                                self._quiet_since = now
                            elif (now - self._quiet_since) >= self._cfg.lock_settle_duration_s:
                                self._following = False
                                self._quiet_since = None
                                self._q_target = q.copy()
                        else:
                            self._quiet_since = None

                    step_blend = actual_dt / self._cfg.mode_blend_duration_s
                    if self._following:
                        self._state_status = "FOLLOW"
                        self._follow_blend = min(1.0, self._follow_blend + step_blend)
                        self._q_target = q.copy()
                        decay = math.exp(-actual_dt / 0.08)
                        self._integral *= decay
                    else:
                        self._state_status = "LOCKED"
                        self._follow_blend = max(0.0, self._follow_blend - step_blend)
                        if self._q_target is None:
                            self._q_target = q.copy()
                        q_err = self._q_target - q
                        int_dt = min(actual_dt, 0.02)
                        self._integral += self._ki[:n] * q_err * int_dt
                        np.clip(
                            self._integral,
                            -self._cfg.integral_limit_nm,
                            self._cfg.integral_limit_nm,
                            out=self._integral,
                        )

                    s_mode = self._smoothstep(self._follow_blend)
                    kp_eff = self._lock_kp + s_mode * (self._follow_kp - self._lock_kp)
                    kd_eff = self._lock_kd + s_mode * (self._follow_kd - self._lock_kd)
                    q_target = self._q_target.copy()
                    tau_cmd = tau_g + self._integral

            q_cmd, kp_cmd, tau_cmd = self._apply_soft_joint_wall(q_target, kp_eff, tau_cmd)
            tau_cmd = np.clip(tau_cmd, -self._tau_limits[:n], self._tau_limits[:n])

            robot.arm.send_mit(
                pos=q_cmd,
                vel=np.zeros(n, dtype=np.float64),
                kp=kp_cmd,
                kd=kd_eff,
                tau=tau_cmd,
            )

        if self._post_tick_fn is not None:
            self._post_tick_fn(robot, actual_dt)
        elif self._control_gripper and getattr(robot, "has_gripper", False):
            try:
                robot.gripper.send_mit(robot.gripper.get_positions())
            except Exception:
                pass

        self._counter += 1

    def safe_home(
        self,
        max_vel: float = 0.5,
        send_freq: float = 50.0,
        settle: float = 0.5,
        timeout: float = 15.0,
    ) -> None:
        if self._running:
            self.end()
        if self._own_connection:
            try:
                from reBotArm_control_py.controllers import RebotArmEndPose

                q_now = np.asarray(self.rebotarm.get_state()[0][: self._n], dtype=np.float64)
                g_now = (
                    self.rebotarm.gripper.get_positions()
                    if getattr(self.rebotarm, "has_gripper", False)
                    else np.zeros(0)
                )
                ctrl = RebotArmEndPose(
                    self.rebotarm,
                    arm_control_mode="mit",
                    use_gravity_ff=True,
                )
                if getattr(self.rebotarm, "has_gripper", False) and g_now.size:
                    ctrl.set_gripper_target(float(g_now[0]))
                ctrl._q_target[:] = q_now
                ctrl.start()
                ctrl.safe_home(max_vel=max_vel, send_freq=send_freq, timeout=timeout)
                self.rebotarm.stop_control_loop()
            finally:
                try:
                    self.rebotarm.disconnect()
                except Exception:
                    pass
            return

        # Standalone smooth minimum-jerk return to zero in MIT mode
        q_hold = np.asarray(self.rebotarm.get_state()[0][: self._n], dtype=np.float64)
        home = np.zeros(self._n, dtype=np.float64)
        max_err = float(np.max(np.abs(home - q_hold)))
        if max_err < 0.01:
            return
        t_total = (max_err / max(max_vel, 0.05)) * 2.0
        steps = max(2, int(t_total * send_freq))
        interval = t_total / steps
        deadline = time.monotonic() + timeout
        for i in range(steps):
            if time.monotonic() > deadline:
                break
            s = (i + 1) / steps
            q_traj = q_hold + (home - q_hold) * (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5)
            tau_traj = self._gravity_comp_torque(q_traj)
            self.rebotarm.arm.send_mit(
                q_traj,
                vel=np.zeros(self._n, dtype=np.float64),
                kp=self._hold_kp,
                kd=self._hold_kd,
                tau=tau_traj,
            )
            time.sleep(interval)
        time.sleep(settle)
