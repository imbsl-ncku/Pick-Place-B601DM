import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from drivers.robot import (
    GravityCompConfig,
    SmoothGravityCompController,
    ensure_arm_bus_lock,
    ensure_rebot_sdk_in_syspath,
    read_arm_state_cached,
)

ensure_rebot_sdk_in_syspath()
from reBotArm_control_py.kinematics import compute_fk, load_robot_model


def _make_fake_arm(q0: np.ndarray | None = None):
    q_cur = np.zeros(6, dtype=np.float64) if q0 is None else np.asarray(q0, dtype=np.float64).copy()
    qd_cur = np.zeros(6, dtype=np.float64)
    torq_cur = np.zeros(6, dtype=np.float64)
    sent_mit: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    motor_calls: list[tuple[str, str]] = []

    arm = MagicMock()
    arm.rate = 500.0
    arm.has_gripper = True
    arm._connected = True
    arm._enabled = True

    jnames = [f"joint{i+1}" for i in range(6)]
    arm.arm.num_joints = 6
    arm.arm.joint_names = jnames
    arm.arm._mit_kp = np.array([120.0, 120.0, 120.0, 18.0, 18.0, 18.0])
    arm.arm._mit_kd = np.array([8.0, 8.0, 8.0, 2.0, 2.0, 2.0])

    def _make_motor(idx: int, name: str):
        m = MagicMock()
        m.get_state.side_effect = lambda: SimpleNamespace(
            pos=float(q_cur[idx]),
            vel=float(qd_cur[idx]),
            torq=float(torq_cur[idx]),
        )
        m.send_mit.side_effect = lambda *args, **kwargs: motor_calls.append((name, "send_mit"))
        m.ensure_mode.side_effect = lambda *args, **kwargs: motor_calls.append((name, "ensure_mode"))
        return m

    arm._all_joints = [SimpleNamespace(name=n, vendor="damiao") for n in jnames]
    arm._motor_map = {n: _make_motor(i, n) for i, n in enumerate(jnames)}
    arm._ctrl_map = {"damiao": MagicMock()}
    arm.arm._jcfgs = arm._all_joints
    arm.arm._mm = arm._motor_map

    def _get_state(request_feedback=True):
        return q_cur.copy(), qd_cur.copy(), torq_cur.copy()

    def _send_mit(pos, vel=None, kp=None, kd=None, tau=None):
        sent_mit.append((
            np.asarray(pos, dtype=np.float64).copy(),
            np.asarray(vel if vel is not None else np.zeros(6), dtype=np.float64).copy(),
            np.asarray(kp if kp is not None else np.zeros(6), dtype=np.float64).copy(),
            np.asarray(kd if kd is not None else np.zeros(6), dtype=np.float64).copy(),
            np.asarray(tau if tau is not None else np.zeros(6), dtype=np.float64).copy(),
        ))

    arm.get_state.side_effect = _get_state
    arm.arm.get_positions.side_effect = lambda request_feedback=True: q_cur.copy()
    arm.arm.send_mit.side_effect = _send_mit
    arm.gripper.mode_mit.return_value = True
    arm.gripper.get_positions.return_value = np.array([-2.0], dtype=np.float64)
    arm._state_arrays = (q_cur, qd_cur, torq_cur)
    arm._sent_mit = sent_mit
    arm._motor_calls = motor_calls
    return arm


class TestSmoothGravityCompController(unittest.TestCase):
    def test_cad_dynamics_calibration_eliminates_joint4_overcompensation_and_preserves_fk(self) -> None:
        """b601_dm_cad profile reduces g[3] from ~-1.98 Nm to ~-0.75 Nm (50g payload) without changing FK."""
        arm = _make_fake_arm()
        gc_cad = SmoothGravityCompController(
            arm,
            config={"dynamics_profile": "b601_dm_cad", "payload_mass_kg": 0.05},
        )
        gc_sdk = SmoothGravityCompController(
            arm,
            config={"dynamics_profile": "sdk_urdf", "payload_mass_kg": 0.0},
        )
        gc_cad._init_dynamics(6)
        gc_sdk._init_dynamics(6)

        q_zero = np.zeros(6, dtype=np.float64)
        tau_cad = gc_cad._gravity_comp_torque(q_zero)
        tau_sdk = gc_sdk._gravity_comp_torque(q_zero)

        # Raw ReBot_Arm_DM.urdf severely overcompensates joint4 (~-1.98 Nm); CAD + 50g camera is ~-0.75 Nm
        self.assertLess(tau_sdk[3], -1.8)
        self.assertGreater(tau_cad[3], -1.0)
        self.assertLess(tau_cad[3], -0.5)

        # Verify FK kinematics of gc_cad._model match unmodified SDK URDF identically
        m_ref = load_robot_model()
        q_test = np.array([0.3, -0.6, -0.9, 0.5, 0.2, -0.4, 0.0, 0.0])
        pos_ref, rot_ref, _ = compute_fk(m_ref, q_test)
        pos_cal, rot_cal, _ = compute_fk(gc_cad._model, q_test)
        np.testing.assert_allclose(pos_cal, pos_ref, atol=1e-12)
        np.testing.assert_allclose(rot_cal, rot_ref, atol=1e-12)

    def test_bumpless_mit_startup_avoids_disable_drop_and_uses_per_motor_hold(self) -> None:
        """Startup switches each joint to MIT and immediately sends q_hold without calling disable_all()."""
        q_start = np.array([0.1, -0.5, -0.8, 0.4, 0.0, 0.0])
        arm = _make_fake_arm(q_start)
        gc = SmoothGravityCompController(arm, own_connection=False)
        gc.start()
        try:
            arm.disable_all.assert_not_called()
            # Each motor should receive ensure_mode followed immediately by send_mit before moving on
            for jname in [f"joint{i+1}" for i in range(6)]:
                m_idx = arm._motor_calls.index((jname, "ensure_mode"))
                self.assertEqual(arm._motor_calls[m_idx + 1], (jname, "send_mit"))
            arm.arm.send_mit.assert_called_once()
            np.testing.assert_allclose(arm._sent_mit[0][0], q_start)
        finally:
            gc.end()

    def test_hysteresis_velocity_lock_transitions_and_dt_scaled_integral(self) -> None:
        """Controller stays LOCKED against small drift, transitions FOLLOW <-> LOCKED cleanly, and scales integral by dt."""
        q_start = np.array([0.0, -0.6, -0.9, 0.5, 0.0, 0.0])
        arm = _make_fake_arm(q_start)
        q_cur, qd_cur, _ = arm._state_arrays
        ticks = []
        gc = SmoothGravityCompController(
            arm,
            config={
                "transition_duration_s": 0.05,
                "mode_blend_duration_s": 0.05,
                "lock_settle_duration_s": 0.04,
                "vel_filter_tau_s": 0.005,
                "ki": 2.0,
                "integral_limit_nm": 0.35,
            },
            own_connection=False,
            post_tick_fn=lambda r, dt: ticks.append(dt),
        )
        gc.start()
        try:
            # Advance beyond startup transition
            gc._transition_started_at = time.perf_counter() - 1.0
            gc._loop_cb(arm, 0.002)
            self.assertEqual(gc.state_status, "LOCKED")
            self.assertEqual(len(ticks), 1)

            # Simulate tiny joint4 upward creep below release threshold -> must stay LOCKED and build restoring integral
            q_cur[3] = 0.45  # drifted -0.05 rad from q_target=0.5
            qd_cur[:] = 0.0
            for _ in range(10):
                time.sleep(0.005)
                gc._loop_cb(arm, 0.005)
            self.assertEqual(gc.state_status, "LOCKED")
            self.assertGreater(gc._integral[3], 0.0)
            self.assertLessEqual(gc._integral[3], 0.35 + 1e-9)

            # Push arm intentionally above velocity release threshold -> switches to FOLLOW and decays integral
            qd_cur[3] = 0.5
            for _ in range(5):
                time.sleep(0.005)
                gc._loop_cb(arm, 0.005)
            self.assertEqual(gc.state_status, "FOLLOW")
            prev_int = abs(gc._integral[3])
            for _ in range(5):
                time.sleep(0.01)
                gc._loop_cb(arm, 0.01)
            self.assertLess(abs(gc._integral[3]), prev_int)

            # Stop moving and wait > lock_settle_duration_s -> locks smoothly at new pose
            qd_cur[:] = 0.0
            for _ in range(12):
                time.sleep(0.01)
                gc._loop_cb(arm, 0.01)
            self.assertEqual(gc.state_status, "LOCKED")
            np.testing.assert_allclose(gc._q_target, q_cur)
        finally:
            gc.end()

    def test_edge_cases_unwrap_soft_limit_and_nan_watchdog(self) -> None:
        """Handles +/-2pi wraps, soft joint-limit clamping, tau clamp, and NaN feedback fault freeze."""
        q_start = np.array([0.0, -0.5, -0.8, 0.2, 0.0, 0.0])
        arm = _make_fake_arm(q_start)
        q_cur, qd_cur, _ = arm._state_arrays
        gc = SmoothGravityCompController(
            arm,
            config={
                "transition_duration_s": 0.05,
                "soft_limit_margin_rad": 0.05,
                "max_consecutive_faults": 3,
                "tau_limits_nm": [15.0, 15.0, 15.0, 2.5, 2.5, 2.5],
            },
            own_connection=False,
        )
        gc.start()
        try:
            gc._transition_started_at = time.perf_counter() - 1.0
            gc._loop_cb(arm, 0.002)

            # 1. Multi-turn 2*pi wrap on joint1 should unwrap cleanly near 0.0 instead of jumping by 2*pi
            q_cur[0] = 2.0 * np.pi + 0.02
            gc._loop_cb(arm, 0.002)
            self.assertAlmostEqual(gc._q_last[0], 0.02, places=4)

            # 2. Soft limit wall clamps joint4 command inside [q_min + margin, q_max - margin]
            q_cur[3] = float(gc._q_max[3]) - 0.01
            qd_cur[3] = 0.5  # push into follow mode past soft limit
            gc._loop_cb(arm, 0.002)
            last_cmd_pos, _, _, _, last_cmd_tau = arm._sent_mit[-1]
            self.assertLessEqual(last_cmd_pos[3], float(gc._q_max[3]) - 0.05 + 1e-6)
            self.assertLessEqual(abs(last_cmd_tau[3]), 2.5 + 1e-6)

            # 3. Non-finite feedback watchdog freezes safely at last q_target and never passes NaN to send_mit
            q_cur[2] = float("nan")
            for _ in range(3):
                gc._loop_cb(arm, 0.002)
                last_cmd = arm._sent_mit[-1]
                self.assertTrue(np.all(np.isfinite(last_cmd[0])))
                self.assertTrue(np.all(np.isfinite(last_cmd[4])))
            self.assertEqual(gc.state_status, "FAULT")
            np.testing.assert_allclose(arm._sent_mit[-1][4], np.zeros(6))
        finally:
            gc.end()

    def test_update_tuning_hot_reloads_payload_and_tau_scale(self) -> None:
        arm = _make_fake_arm()
        gc = SmoothGravityCompController(arm, config={"payload_mass_kg": 0.0})
        gc._init_dynamics(6)

        q_zero = np.zeros(6, dtype=np.float64)
        tau_no_payload = gc._gravity_comp_torque(q_zero)[3]

        gc.update_tuning(payload_mass_kg=0.20, tau_scale=[1.0, 1.0, 1.0, 0.5, 1.0, 1.0])
        tau_scaled = gc._gravity_comp_torque(q_zero)[3]
        self.assertEqual(gc.get_diagnostics()["payload_mass_kg"], 0.2)
        self.assertAlmostEqual(gc.get_diagnostics()["tau_scale"][3], 0.5, places=3)
        self.assertLess(abs(tau_scaled), abs(tau_no_payload))

    def test_bus_lock_and_cached_state_read(self) -> None:
        arm = _make_fake_arm(np.array([0.1, -0.2, -0.3, 0.4, 0.5, -0.6]))
        ensure_arm_bus_lock(arm)
        ensure_arm_bus_lock(arm)  # idempotent
        self.assertTrue(arm._bus_lock_patched)

        active_threads = 0
        max_concurrent = 0
        orig_send = arm._motor_map["joint1"].send_mit

        def _slow_send(*args, **kwargs):
            nonlocal active_threads, max_concurrent
            active_threads += 1
            max_concurrent = max(max_concurrent, active_threads)
            time.sleep(0.01)
            active_threads -= 1

        # Re-wrap a fresh controller with a plain callable to confirm strict mutual exclusion across threads
        ctrl = SimpleNamespace(enable_all=_slow_send, poll_feedback_once=lambda: None, disable_all=lambda: None)
        arm._ctrl_map["damiao"] = ctrl
        arm._bus_lock_patched = False
        ensure_arm_bus_lock(arm)

        t1 = threading.Thread(target=ctrl.enable_all)
        t2 = threading.Thread(target=ctrl.enable_all)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(max_concurrent, 1)

        # Cached state read must never invoke arm.arm.get_positions (which writes CAN requests)
        arm.arm.get_positions.reset_mock()
        q_cached = read_arm_state_cached(arm, 6)
        self.assertIsNotNone(q_cached)
        np.testing.assert_allclose(q_cached, [0.1, -0.2, -0.3, 0.4, 0.5, -0.6])
        arm.arm.get_positions.assert_not_called()


if __name__ == "__main__":
    unittest.main()
