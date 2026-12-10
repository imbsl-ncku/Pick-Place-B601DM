#!/usr/bin/env python3
"""
Unit and integration tests for web_grasp_gui.py.
Tests state management, REST endpoints, left-to-right sorting, and retreat waypoints.
"""

import copy
import json
import logging
import math
import os
import re
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import tornado.testing
import yaml

from scripts.web_grasp_gui import (
    ExecutionAborted,
    FIXED_GRASP_RPY,
    LOCAL_READY_POSE,
    RETREAT_WAYPOINTS,
    RobotWorker,
    SystemState,
    WebGuiLoggingHandler,
    _compute_joint_fk_info,
    _generate_synthetic_bench_frame,
    _generate_synthetic_tubes,
    _move_joints_min_jerk,
    _nudge_joints_seeded_ik,
    make_app,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestWebGraspGuiLogic(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg_path = PROJECT_ROOT / "config" / "default.yaml"
        self.waypoints_cfg_path = PROJECT_ROOT / "config" / "waypoints.yaml"
        self.state = SystemState(self.cfg_path, waypoints_cfg_path=self.waypoints_cfg_path, dry_run=True)

    def test_synthetic_tubes_left_to_right_sorting(self) -> None:
        """Synthetic tubes must be strictly sorted left-to-right by X-pixel coordinate."""
        tubes = _generate_synthetic_tubes(0.17)
        self.assertEqual(len(tubes), 4)

        # Check sorting by horizontal coordinate
        for i in range(len(tubes) - 1):
            self.assertLess(tubes[i]["center_px"][0], tubes[i + 1]["center_px"][0])

        # Assign IDs and verify 1, 2, 3, 4
        for idx, t in enumerate(tubes, 1):
            t["id"] = idx
        self.assertEqual([t["id"] for t in tubes], [1, 2, 3, 4])

    def test_synthetic_bench_frame_generation(self) -> None:
        """Synthetic frame must generate a valid 3-channel BGR numpy array."""
        frame = _generate_synthetic_bench_frame(640, 480)
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)

    def test_picking_queue_operations(self) -> None:
        """Enqueuing, dequeuing, and clearing must be thread-safe and maintain order."""
        tubes = _generate_synthetic_tubes(0.17)
        for idx, t in enumerate(tubes, 1):
            t["id"] = idx
        self.state.detected_tubes = tubes

        # Add tube #3, then tube #1 (custom order)
        ok1 = self.state.add_to_queue(3)
        ok2 = self.state.add_to_queue(1)
        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertEqual(len(self.state.queue), 2)
        self.assertEqual(self.state.queue[0]["tube_id"], 3)
        self.assertEqual(self.state.queue[1]["tube_id"], 1)

        # Remove first item
        uid_to_remove = self.state.queue[0]["queue_uid"]
        self.state.remove_from_queue(uid_to_remove)
        self.assertEqual(len(self.state.queue), 1)
        self.assertEqual(self.state.queue[0]["tube_id"], 1)

        # Clear queue
        self.state.clear_queue()
        self.assertEqual(len(self.state.queue), 0)

    def test_exact_retreat_waypoints(self) -> None:
        """Verify strict adherence to RETREAT_WAYPOINTS without injected open_gripper calls."""
        self.assertGreaterEqual(len(self.state.retreat_waypoints), 2)
        # Waypoint 1: lift dz=0.10 or 0.15
        self.assertIn(self.state.retreat_waypoints[0].get("dz"), (0.10, 0.15))
        self.assertNotIn("gripper", self.state.retreat_waypoints[0])
        # Waypoint 2: tilt away with orientation
        self.assertEqual(self.state.retreat_waypoints[1].get("x"), 0.35)
        self.assertEqual(self.state.retreat_waypoints[1].get("y"), 0.30)
        self.assertEqual(self.state.retreat_waypoints[1].get("z"), 0.18)
        self.assertEqual(self.state.retreat_waypoints[1].get("roll"), -0.8)
        self.assertEqual(self.state.retreat_waypoints[1].get("pitch"), 0.0)
        self.assertEqual(self.state.retreat_waypoints[1].get("yaw"), 1.2)
        self.assertNotIn("gripper", self.state.retreat_waypoints[1])

    def test_waypoints_yaml_loading_and_saving(self) -> None:
        """Verify waypoints.yaml loading, modification, and persistence."""
        self.assertTrue(self.waypoints_cfg_path.exists())
        initial_app = len(self.state.approach_waypoints)
        self.assertGreaterEqual(len(self.state.retreat_waypoints), 2)

        # Test adding a temporary waypoint and saving to disk (with backup)
        orig_content = self.waypoints_cfg_path.read_text(encoding="utf-8")
        try:
            self.state.approach_waypoints.append({"x": 0.28, "y": 0.0, "z": 0.25, "duration": 2.0})
            ok = self.state.save_waypoints_to_disk()
            self.assertTrue(ok)

            # Reload from disk
            self.state.reload_waypoints_from_disk()
            self.assertEqual(len(self.state.approach_waypoints), initial_app + 1)
            self.assertEqual(self.state.approach_waypoints[-1]["z"], 0.25)
        finally:
            self.waypoints_cfg_path.write_text(orig_content, encoding="utf-8")
            self.state.reload_waypoints_from_disk()

    def test_log_levels_and_error_tracking(self) -> None:
        """Verify log recording with levels, error count tracking, and traceback capture."""
        self.state.clear_logs()
        self.assertEqual(len(self.state.logs), 1)  # "Telemetry logs cleared."
        self.assertEqual(self.state.error_count, 0)
        self.assertIsNone(self.state.last_error)
        # Log info, warning, success
        self.state.log("Information message", level="info")
        self.state.log_warning("Warning: Camera FPS drop")
        self.state.log_success("Motion completed")

        self.assertEqual(self.state.logs[-3]["level"], "info")
        self.assertEqual(self.state.logs[-2]["level"], "warning")
        self.assertEqual(self.state.logs[-1]["level"], "success")
        self.assertEqual(self.state.error_count, 0)

        # Log an error with exception
        try:
            raise ValueError("Test calibration matrix singular")
        except Exception as e:
            self.state.log_error(f"Computation failed: {e}", exc=e, source="Calibration")

        self.assertEqual(self.state.error_count, 1)
        self.assertIsNotNone(self.state.last_error)
        self.assertIn("Test calibration matrix singular", self.state.last_error["text"])
        self.assertIn("ValueError", self.state.last_error["traceback"])
        self.assertEqual(self.state.last_error["source"], "Calibration")

        # Clear last error
        self.state.clear_last_error()
        self.assertIsNone(self.state.last_error)
        self.assertEqual(self.state.error_count, 1)  # count remains for audit

        # Clear all logs
        self.state.clear_logs()
        self.assertEqual(self.state.error_count, 0)
        self.assertIsNone(self.state.last_error)

    def test_logging_handler_bridge(self) -> None:
        """Verify WebGuiLoggingHandler intercepts standard library warning and error logs."""
        bridge = WebGuiLoggingHandler(self.state)
        test_logger = logging.getLogger("TestDriverBridge")
        test_logger.addHandler(bridge)
        test_logger.setLevel(logging.DEBUG)

        try:
            initial_count = len(self.state.logs)
            test_logger.warning("Low battery detected on end effector")
            self.assertEqual(len(self.state.logs), initial_count + 1)
            self.assertEqual(self.state.logs[-1]["level"], "warning")
            self.assertIn("Low battery", self.state.logs[-1]["text"])

            test_logger.error("Motor bus communication lost")
            self.assertEqual(self.state.logs[-1]["level"], "error")
            self.assertEqual(self.state.error_count, 1)
            self.assertIn("Motor bus", self.state.last_error["text"])
        finally:
            test_logger.removeHandler(bridge)

    def test_robot_driver_feedback_enable_and_disable(self) -> None:
        """Robot enablement must depend on real hardware driver feedback, not just button press."""
        worker = RobotWorker(self.state)

        # 1. Hardware mock that succeeds
        mock_joint = SimpleNamespace(name="joint1")
        mock_motor = Mock(get_state=Mock(return_value=SimpleNamespace(pos=0.0, vel=0.0, torq=0.1)))
        mock_group = SimpleNamespace(_request_feedback=Mock(), _jcfgs=[mock_joint], _mm={"joint1": mock_motor})
        mock_arm_success = SimpleNamespace(
            enable_all=Mock(),
            disable_all=Mock(),
            groups={"arm": mock_group},
            joint_names=["joint1"],
            num_joints=1,
        )

        self.state.dry_run = False
        self.state.arm = mock_arm_success
        self.state.robot_enabled = False

        # Execute enable: hardware replies with valid state -> robot_enabled becomes True
        worker._execute_enable()
        self.assertTrue(self.state.robot_enabled)
        mock_arm_success.enable_all.assert_called_once()

        # Execute disable: -> robot_enabled becomes False
        worker._execute_disable()
        self.assertFalse(self.state.robot_enabled)
        mock_arm_success.disable_all.assert_called_once()

        # 2. Hardware mock that fails (motor unresponsive / returns None)
        mock_motor_dead = Mock(get_state=Mock(return_value=None))
        mock_group_dead = SimpleNamespace(_request_feedback=Mock(), _jcfgs=[mock_joint], _mm={"joint1": mock_motor_dead})
        mock_arm_dead = SimpleNamespace(
            enable_all=Mock(),
            disable_all=Mock(),
            groups={"arm": mock_group_dead},
            joint_names=["joint1"],
            num_joints=1,
        )

        self.state.arm = mock_arm_dead
        self.state.robot_enabled = False

        # Attempt to enable dead hardware: must NOT set robot_enabled = True!
        worker._execute_enable()
        self.assertFalse(self.state.robot_enabled)
        self.assertIsNotNone(self.state.last_error)
        self.assertIn("Motor feedback verification failed", self.state.last_error["text"])

    def test_disable_robot_performs_safe_home_first(self) -> None:
        """When disable is commanded on an enabled arm, it executes safe home first, then disables."""
        worker = RobotWorker(self.state)
        mock_ctrl = Mock(safe_home=Mock(), _running=True)
        mock_arm = Mock(disable_all=Mock())
        self.state.controller = mock_ctrl
        self.state.arm = mock_arm
        self.state.dry_run = False
        self.state.robot_enabled = True

        call_order = []
        mock_ctrl.safe_home.side_effect = lambda: call_order.append("safe_home")
        mock_arm.disable_all.side_effect = lambda: call_order.append("disable_all")

        worker._execute_disable()

        self.assertFalse(self.state.robot_enabled)
        self.assertEqual(call_order, ["safe_home", "disable_all"])
        self.assertTrue(any("Safe homing arm before disabling motors for safety" in log["text"] for log in self.state.logs))

    def test_emergency_stop_strict_order_execution(self) -> None:
        """Emergency stop must execute strictly in order: Stop -> Return Home (open gripper) -> Disable."""
        worker = RobotWorker(self.state)
        mock_ctrl = Mock(safe_home=Mock(), _running=True)
        mock_driver = Mock(open_gripper=Mock())
        mock_arm = Mock(disable_all=Mock())
        self.state.controller = mock_ctrl
        self.state.grasp_driver = mock_driver
        self.state.arm = mock_arm
        self.state.dry_run = False
        self.state.robot_enabled = True
        self.state.gripper_ready_open_m = 0.055

        call_order = []
        mock_driver.open_gripper.side_effect = lambda **kwargs: call_order.append(f"open_gripper({kwargs.get('distance_m', 0.055)})")
        mock_ctrl.safe_home.side_effect = lambda: call_order.append("safe_home")
        mock_arm.disable_all.side_effect = lambda: call_order.append("disable_all")

        # Set abort event to simulate execution being interrupted
        worker.abort_event.set()
        worker._execute_emergency_stop()

        self.assertFalse(self.state.robot_enabled)
        self.assertFalse(worker.abort_event.is_set())
        self.assertEqual(call_order, ["open_gripper(0.055)", "safe_home", "disable_all"])
        self.assertTrue(any("Step 1/4: Execution stopped immediately" in log["text"] for log in self.state.logs))
        self.assertTrue(any("Step 2/4: Freezing at current position for 3 seconds" in log["text"] for log in self.state.logs))
        self.assertTrue(any("Step 3/4: Opening gripper to Ready Open Width" in log["text"] for log in self.state.logs))
        self.assertTrue(any("Step 4/4: Disabling robot motors" in log["text"] for log in self.state.logs))

    def test_trigger_emergency_stop_aborts_active_execution(self) -> None:
        """trigger_emergency_stop sets abort_event, clears queues, signals controller and enqueues emergency_stop."""
        worker = RobotWorker(self.state)
        mock_ctrl = Mock(_stop_send=threading.Event())
        mock_driver = Mock(_state_lock=threading.Lock(), _grasp_result=None, _position_reached=False)
        self.state.controller = mock_ctrl
        self.state.grasp_driver = mock_driver
        self.state.queue = [{"queue_uid": 1, "tube_id": 1}]
        worker.command_queue.append(("grasp_queue", None))

        worker.trigger_emergency_stop()

        self.assertTrue(worker.abort_event.is_set())
        self.assertTrue(worker.state.pause_event.is_set())
        self.assertTrue(mock_ctrl._stop_send.is_set())
        self.assertEqual(len(self.state.queue), 0)
        self.assertEqual(list(worker.command_queue), [("emergency_stop", None)])

    def test_robot_worker_shutdown_disables_motors(self) -> None:
        """When terminal shutdown is invoked (Ctrl+C / interrupt), robot motors must be disabled and disconnected."""
        worker = RobotWorker(self.state)
        mock_ctrl = Mock(_running=True)
        mock_driver = Mock(stop=Mock())
        mock_arm = Mock(disable_all=Mock(), disconnect=Mock())
        self.state.controller = mock_ctrl
        self.state.grasp_driver = mock_driver
        self.state.arm = mock_arm
        self.state.dry_run = False
        self.state.robot_enabled = True
        self.state.robot_connected = True

        worker.shutdown()

        self.assertFalse(self.state.robot_enabled)
        self.assertFalse(self.state.robot_connected)
        mock_arm.disable_all.assert_called_once()
        mock_arm.disconnect.assert_called_once()
        self.assertTrue(any("Robot hardware confirmed DISABLED on shutdown" in log["text"] for log in self.state.logs))

    def test_robot_worker_blocks_execution_when_disabled(self) -> None:
        """RobotWorker must block motion execution and log short warning if robot_enabled is False."""
        worker = RobotWorker(self.state)
        self.state.robot_enabled = False
        self.state.queue = [{"queue_uid": 1, "label": "Tube #1", "p_base": np.zeros(3), "jaw_width_m": 0.03}]

        # Test _execute_queue
        worker._execute_queue()
        self.assertTrue(any("Robot disabled. Enable robot first." in log["text"] for log in self.state.logs))

        # Test _execute_macro_center
        worker._execute_macro_center(1)
        self.assertTrue(any("Robot disabled. Enable robot first." in log["text"] for log in self.state.logs))

        # Test _execute_safe_home
        worker._execute_safe_home()
        self.assertTrue(any("Robot disabled. Enable robot first." in log["text"] for log in self.state.logs))

        # Test _execute_ready_pose
        worker._execute_ready_pose()
        self.assertTrue(any("Robot disabled. Enable robot first." in log["text"] for log in self.state.logs))

    def test_robot_worker_execute_queue_applies_grasp_z_offset(self) -> None:
        """RobotWorker._execute_queue applies grasp_z_offset_m to the target Z coordinate."""
        worker = RobotWorker(self.state)
        self.state.robot_enabled = True
        self.state.dry_run = True
        self.state.retreat_waypoints = [{"dx": 0.0, "dy": 0.0, "dz": 0.10}]
        self.state.cfg.setdefault("grasp_pipeline", {}).setdefault("grasp", {})["grasp_z_offset_m"] = -0.035
        p_base = np.array([0.35, 0.05, 0.17], dtype=np.float64)
        self.state.queue = [{"queue_uid": 1, "label": "Falcon Tube #1", "p_base": p_base, "jaw_width_m": 0.03}]

        worker._execute_queue()
        expected_log = "target=(0.350, 0.050, 0.135) [z_offset=-3.5cm]"
        self.assertTrue(any(expected_log in log["text"] for log in self.state.logs))

    def test_emergency_stop_freeze_and_safe_home_without_config_lookup(self) -> None:
        """Emergency Stop freezes at current position for 3s, then returns to Safe Home (ctrl.safe_home()), not ready_pose."""
        worker = RobotWorker(self.state)
        mock_ctrl = Mock(safe_home=Mock(), move_to_traj=Mock(), _running=True)
        mock_driver = Mock(open_gripper=Mock())
        mock_arm = Mock(disable_all=Mock())
        self.state.controller = mock_ctrl
        self.state.grasp_driver = mock_driver
        self.state.arm = mock_arm
        self.state.dry_run = False
        self.state.robot_enabled = True

        worker._execute_emergency_stop()

        # Must call ctrl.safe_home(), and must NEVER call move_to_traj for ready_pose
        mock_ctrl.safe_home.assert_called_once()
        mock_ctrl.move_to_traj.assert_not_called()
        mock_arm.disable_all.assert_called_once()
        self.assertFalse(self.state.robot_enabled)
        self.assertTrue(any("Arm returned to Safe Home" in log["text"] for log in self.state.logs))

    def test_fixed_sequence_force_controlled_gripper(self) -> None:
        """Joint-space Fixed sequence drives ctrl._q_target, invokes grasp/open, and always finishes with safe_home."""
        worker = RobotWorker(self.state)
        q_buf = np.zeros(6, dtype=np.float64)
        recorded_targets: list[np.ndarray] = []

        def _fake_safe_home() -> None:
            recorded_targets.append(q_buf.copy())
            q_buf[:] = 0.0

        mock_ctrl = SimpleNamespace(
            _n=6,
            _dt=0.01,
            _running=True,
            _q_target=q_buf,
            _traj=[],
            _moving=False,
            _send_thread=None,
            _stop_send=threading.Event(),
            rebotarm=SimpleNamespace(get_state=lambda: (q_buf.copy(), np.zeros(6), np.zeros(6))),
            move_to_traj=Mock(return_value=True),
            safe_home=Mock(side_effect=_fake_safe_home),
        )
        mock_driver = Mock(grasp=Mock(), open_gripper=Mock())
        self.state.controller = mock_ctrl
        self.state.grasp_driver = mock_driver
        self.state.dry_run = False
        self.state.robot_enabled = True

        q1 = [0.0, -0.5, -0.7, 0.2, 0.5, 0.0]
        q2 = [0.0, -0.8, -0.9, 0.2, 0.7, 0.0]
        self.state.fixed_waypoints = [
            {"joints": q1, "duration": 0.1, "gripper": "close", "gripper_force": 1.5},
            {"joints": q2, "duration": 0.1, "gripper": "open", "gripper_force": None},
        ]

        with patch("scripts.web_grasp_gui._wait_motion", wraps=lambda c, d, abort_event=None: c._send_thread.join(timeout=2.0)):
            worker._execute_fixed_sequence({"mode": "single"})

        mock_driver.grasp.assert_called_once_with(force=1.5)
        mock_driver.open_gripper.assert_called_once()
        mock_ctrl.move_to_traj.assert_not_called()
        mock_ctrl.safe_home.assert_called_once()
        self.assertEqual(len(recorded_targets), 1)
        np.testing.assert_allclose(recorded_targets[0], np.array(q2, dtype=np.float64), atol=1e-4)
        np.testing.assert_allclose(mock_ctrl._q_target, np.zeros(6, dtype=np.float64), atol=1e-4)
        self.assertIn("Completed successfully", self.state.status_detail)
        self.assertIn("Safe Home", self.state.status_detail)

    def test_fixed_sequence_safe_home_fallback_without_ctrl_safe_home(self) -> None:
        """If controller lacks safe_home(), Fixed Motion smoothly homes joints to zero via min-jerk fallback."""
        worker = RobotWorker(self.state)
        q_buf = np.zeros(6, dtype=np.float64)
        mock_ctrl = SimpleNamespace(
            _n=6,
            _dt=0.01,
            _running=True,
            _q_target=q_buf,
            _traj=[],
            _moving=False,
            _send_thread=None,
            _stop_send=threading.Event(),
            rebotarm=SimpleNamespace(get_state=lambda: (q_buf.copy(), np.zeros(6), np.zeros(6))),
        )
        self.state.controller = mock_ctrl
        self.state.grasp_driver = Mock(grasp=Mock(), open_gripper=Mock())
        self.state.dry_run = False
        self.state.robot_enabled = True
        self.state.fixed_waypoints = [
            {"joints": [0.0, -0.3, -0.4, 0.1, 0.2, 0.0], "duration": 0.05, "gripper": None},
        ]

        with patch("scripts.web_grasp_gui._wait_motion", wraps=lambda c, d, abort_event=None: c._send_thread.join(timeout=3.0)):
            worker._execute_fixed_sequence({"mode": "single"})

        np.testing.assert_allclose(mock_ctrl._q_target, np.zeros(6, dtype=np.float64), atol=1e-4)
        self.assertIn("Safe Home", self.state.status_detail)

    def test_fixed_sequence_step_mode_telemetry(self) -> None:
        """Step mode correctly updates status_detail and waits for fixed_step_event."""
        worker = RobotWorker(self.state)
        mock_ctrl = Mock(_n=6, _dt=0.01, _q_target=np.zeros(6), _stop_send=threading.Event(), _send_thread=None, _running=True)
        mock_driver = Mock(grasp=Mock(), open_gripper=Mock())
        self.state.controller = mock_ctrl
        self.state.grasp_driver = mock_driver
        self.state.dry_run = False
        self.state.robot_enabled = True

        self.state.fixed_waypoints = [
            {"joints": [0.0, -0.5, -0.7, 0.2, 0.5, 0.0], "duration": 0.05, "gripper": None},
        ]

        # Trigger step event in separate thread after a short delay
        def trigger_step():
            time.sleep(0.05)
            self.state.fixed_step_event.set()

        threading.Thread(target=trigger_step, daemon=True).start()
        worker._execute_fixed_sequence({"mode": "step"})

        self.assertIn("Completed successfully", self.state.status_detail)

    def test_fixed_sequence_abort_during_inter_cycle_delay(self) -> None:
        """Emergency Stop interrupts multi-cycle repeat immediately during inter-cycle delay."""
        worker = RobotWorker(self.state)
        mock_ctrl = Mock(_n=6, _dt=0.01, _q_target=np.zeros(6), _stop_send=threading.Event(), _send_thread=None, _running=True)
        self.state.controller = mock_ctrl
        self.state.dry_run = False
        self.state.robot_enabled = True

        self.state.fixed_waypoints = [
            {"joints": [0.0, -0.5, -0.7, 0.2, 0.5, 0.0], "duration": 0.02, "gripper": None},
        ]

        # Set abort event during the inter-cycle delay
        def abort_soon():
            time.sleep(0.06)
            worker.abort_event.set()

        threading.Thread(target=abort_soon, daemon=True).start()
        with self.assertRaises(ExecutionAborted):
            worker._execute_fixed_sequence({"mode": "repeat", "repeat_count": 5, "inter_cycle_delay_s": 5.0})

    def test_fixed_sequence_table_z_limit_guard_and_legacy_rejection(self) -> None:
        """Waypoints violating FK Z < 0.01m or lacking 'joints' are halted safely."""
        worker = RobotWorker(self.state)
        self.state.dry_run = True
        self.state.robot_enabled = True

        # 1. Pose whose FK points straight down below Z=0.010m (pitch down from neutral elbow)
        self.state.fixed_waypoints = [
            {"joints": [0.0, 1.80, -2.50, -0.50, 0.0, 0.0], "duration": 0.1},
        ]
        fk = _compute_joint_fk_info(self.state.fixed_waypoints[0]["joints"])
        if fk["z_safe"]:
            # Guarantee below-floor FK pose for test stability regardless of model tweaks
            with patch("scripts.web_grasp_gui._compute_joint_fk_info", return_value={
                "cartesian": {"x": 0.2, "y": 0.0, "z": -0.02, "roll": 0.0, "pitch": 1.0, "yaw": 0.0, "roll_deg": 0.0, "pitch_deg": 57.3, "yaw_deg": 0.0},
                "limits_ok": True, "limit_errors": [], "near_limit_warnings": [], "z_safe": False, "sigma_min": 0.1, "near_singularity": False,
            }):
                worker._execute_fixed_sequence({"mode": "single"})
        else:
            worker._execute_fixed_sequence({"mode": "single"})
        self.assertIn("failed WP #1", self.state.status_detail)

        # 2. Legacy Cartesian-only waypoint must be refused
        self.state.fixed_waypoints = [
            {"x": 0.35, "y": 0.0, "z": 0.25, "roll": 0.0, "pitch": 0.70, "yaw": 0.0, "duration": 0.1},
        ]
        worker._execute_fixed_sequence({"mode": "single"})
        self.assertIn("failed WP #1", self.state.status_detail)
        self.assertTrue(any("requires a 6-element 'joints' vector" in log["text"] for log in self.state.logs))

    def test_fixed_sequence_feasibility_validation_and_singularity_warning(self) -> None:
        """validate_fixed_sequence_feasibility checks limits, FK floor, arc collision, and near-singularity."""
        worker = RobotWorker(self.state)
        # Safe joint pose with J5=0.01 (near wrist singularity -> warning only, still all_valid=True)
        wps_valid = [
            {"joints": [0.0, -0.5, -0.7, 0.2, 0.01, 0.0]},
        ]
        res_ok = worker.validate_fixed_sequence_feasibility(wps_valid)
        self.assertTrue(res_ok["all_valid"])
        self.assertTrue(res_ok["details"][0]["z_safe"])
        self.assertTrue(res_ok["details"][0]["arc_z_safe"])
        self.assertTrue(res_ok["details"][0]["near_singularity"])
        self.assertTrue(len(res_ok["warnings"]) >= 1)

        # Out-of-URDF-limit joint must fail validation (J5 URDF range is [-1.57, 1.57])
        wps_bad_lim = [
            {"joints": [0.0, -0.5, -0.7, 0.2, 2.0, 0.0]},
        ]
        res_bad = worker.validate_fixed_sequence_feasibility(wps_bad_lim)
        self.assertFalse(res_bad["all_valid"])
        self.assertFalse(res_bad["details"][0]["limits_ok"])
        self.assertIn("URDF limit", res_bad["details"][0]["error"])

    def test_seeded_cartesian_nudge_accuracy_and_guards(self) -> None:
        """Seeded Cartesian Nudge moves exactly -Z 2mm cleanly and rejects branch flips or floor drops."""
        q_start = [0.0, -0.8, -1.1, 0.3, 0.8, 0.2]
        fk_before = _compute_joint_fk_info(q_start)["cartesian"]
        nudged = _nudge_joints_seeded_ik(q_start, "z", -0.002)
        fk_after = nudged["fk"]["cartesian"]

        self.assertAlmostEqual(fk_after["x"], fk_before["x"], places=3)
        self.assertAlmostEqual(fk_after["y"], fk_before["y"], places=3)
        self.assertAlmostEqual(fk_after["z"], fk_before["z"] - 0.002, places=3)
        self.assertLess(float(np.max(np.abs(np.array(nudged["joints"]) - np.array(q_start)))), 0.1)

        # Oversized nudge step must be rejected
        with self.assertRaises(ValueError):
            _nudge_joints_seeded_ik(q_start, "z", -0.20)

    def test_fixed_sequence_arc_collision_guard(self) -> None:
        """Intermediate joint-space transition arc dipping below Z=0.010m fails pre-flight validation."""
        worker = RobotWorker(self.state)
        wp1 = {"joints": [0.0, -0.5, -0.7, 0.2, 0.5, 0.0]}
        wp2 = {"joints": [0.5, -0.5, -0.7, 0.2, 0.5, 0.0]}
        real_fk = _compute_joint_fk_info

        def _fake_fk(q, ctrl=None):
            res = real_fk(q, ctrl=ctrl)
            # Simulate midpoint of WP1->WP2 transition arc dipping below 0.010m
            if 0.1 < float(q[0]) < 0.4:
                res["cartesian"]["z"] = 0.004
                res["z_safe"] = False
            return res

        with patch("scripts.web_grasp_gui._compute_joint_fk_info", side_effect=_fake_fk):
            val = worker.validate_fixed_sequence_feasibility([wp1, wp2])
        self.assertFalse(val["all_valid"])
        self.assertFalse(val["details"][1]["arc_z_safe"])
        self.assertIn("arc dips to Z=0.004m", val["details"][1]["error"])


class TestWebGraspGuiApi(tornado.testing.AsyncHTTPTestCase):
    def get_app(self) -> tornado.web.Application:
        self.cfg_path = PROJECT_ROOT / "config" / "default.yaml"
        self.state = SystemState(self.cfg_path, dry_run=True)
        # Populate tubes
        tubes = _generate_synthetic_tubes(0.17)
        for idx, t in enumerate(tubes, 1):
            t["id"] = idx
        self.state.detected_tubes = tubes

        self.robot_worker = RobotWorker(self.state)
        # We don't start robot_worker thread to avoid background hardware commands during unit tests
        return make_app(self.state, self.robot_worker)

    def test_get_index_html(self) -> None:
        """GET / must return 200 with HTML containing key UI elements."""
        response = self.fetch("/")
        self.assertEqual(response.code, 200)
        body = response.body.decode("utf-8")
        self.assertIn("reBot Arm B601", body)
        self.assertIn("Visual Grasping", body)
        self.assertIn("Robot & Camera Config", body)
        self.assertIn("User Guide", body)
        self.assertIn("HOW TO PICK TUBES IN 3 STEPS", body)
        self.assertIn("GRASP QUEUE", body)
        self.assertIn("Macro Center", body)
        self.assertIn("Safe Home", body)
        self.assertIn("docs/WEB_GUI_USER_GUIDE.md", body)
        self.assertIn("led-indicator-bulb", body)
        self.assertIn("badge-enabled-container", body)
        self.assertIn("card-led-bulb", body)
        self.assertIn("Motor Driver Feedback", body)
        self.assertIn("cfg-grasp-z-offset", body)
        self.assertIn("tubes-bar", body)
        self.assertIn("lastTubesBarHtml", body)
        self.assertIn("btn-stop", body)
        self.assertIn("EMERGENCY STOP", body)
        self.assertIn("emergencyStop()", body)

    def test_get_status_api(self) -> None:
        """GET /api/status must return operational status, tube list, and queue."""
        response = self.fetch("/api/status")
        self.assertEqual(response.code, 200)
        data = json.loads(response.body.decode("utf-8"))
        self.assertEqual(data["status"], "live")
        self.assertTrue(data["dry_run"])
        self.assertIn("robot_enabled", data)
        self.assertEqual(len(data["tubes"]), 4)
        self.assertEqual(data["tubes"][0]["id"], 1)
        self.assertEqual(data["tubes"][1]["id"], 2)

    def test_queue_api_workflow(self) -> None:
        """POST /api/queue add, remove, and clear endpoints."""
        # Add tube #2
        res_add = self.fetch(
            "/api/queue",
            method="POST",
            body=json.dumps({"action": "add", "tube_id": 2}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_add.code, 200)
        self.assertTrue(json.loads(res_add.body.decode("utf-8"))["success"])
        self.assertEqual(len(self.state.queue), 1)
        self.assertEqual(self.state.queue[0]["tube_id"], 2)

        # Remove tube #2
        queue_uid = self.state.queue[0]["queue_uid"]
        res_rem = self.fetch(
            "/api/queue",
            method="POST",
            body=json.dumps({"action": "remove", "queue_uid": queue_uid}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_rem.code, 200)
        self.assertEqual(len(self.state.queue), 0)

    def test_action_api_endpoints(self) -> None:
        """POST /api/action handles unfreeze, macro_center, and grasp."""
        # Unfreeze
        res = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "unfreeze"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res.code, 200)
        self.assertEqual(self.state.status, "live")

        # Resume
        res = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "resume"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res.code, 200)

        # Enable state so motion actions are permitted
        self.state.robot_enabled = True

        # Safe Home
        res_sh = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "safe_home"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_sh.code, 200)
        self.assertTrue(json.loads(res_sh.body.decode("utf-8"))["success"])

        # Ready Pose
        res_rp = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "ready_pose"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_rp.code, 200)
        self.assertTrue(json.loads(res_rp.body.decode("utf-8"))["success"])

        # Enable Robot API endpoint
        res_en = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "enable_robot"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_en.code, 200)
        self.assertTrue(json.loads(res_en.body.decode("utf-8"))["success"])

        # Disable Robot API endpoint
        res_dis = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "disable_robot"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_dis.code, 200)
        self.assertTrue(json.loads(res_dis.body.decode("utf-8"))["success"])

        # Emergency Stop API endpoint
        res_stop = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "emergency_stop"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_stop.code, 200)
        self.assertTrue(json.loads(res_stop.body.decode("utf-8"))["success"])

    def test_fixed_sequence_api_endpoints(self) -> None:
        """POST /api/action run_fixed_sequence, validate_fixed_sequence, capture_current_pose, nudge & FK preview."""
        # 1. Capture pose (returns both Cartesian reference and joints / joints_deg)
        res_cap = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "capture_current_pose"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_cap.code, 200)
        cap_data = json.loads(res_cap.body.decode("utf-8"))
        self.assertTrue(cap_data["success"])
        self.assertIn("x", cap_data["pose"])
        self.assertEqual(len(cap_data["joints"]), 6)
        self.assertEqual(len(cap_data["joints_deg"]), 6)

        # 2. Validate fixed sequence (joint format)
        res_val = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({
                "action": "validate_fixed_sequence",
                "waypoints": [{"joints": [0.0, -0.5, -0.7, 0.2, 0.5, 0.0], "duration": 2.0}],
            }),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_val.code, 200)
        val_data = json.loads(res_val.body.decode("utf-8"))
        self.assertTrue(val_data["success"])
        self.assertTrue(val_data["result"]["all_valid"])

        # 3. Seeded Cartesian Nudge API
        res_nudge = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({
                "action": "nudge_fixed_waypoint",
                "joints": [0.0, -0.8, -1.1, 0.3, 0.8, 0.2],
                "axis": "z",
                "delta": -0.002,
            }),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_nudge.code, 200)
        nudge_data = json.loads(res_nudge.body.decode("utf-8"))
        self.assertTrue(nudge_data["success"])
        self.assertEqual(len(nudge_data["joints"]), 6)
        self.assertIn("cartesian", nudge_data["fk"])

        # 4. FK preview API
        res_fk = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({
                "action": "joints_fk_preview",
                "joints": [0.0, -0.5, -0.7, 0.2, 0.5, 0.0],
            }),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_fk.code, 200)
        self.assertTrue(json.loads(res_fk.body.decode("utf-8"))["success"])

        # 5. Export from Teach Mode -> fixed_sequence (both joints and cartesian joints_ref)
        orig_fixed = copy.deepcopy(self.state.fixed_waypoints)
        try:
            self.fetch(
                "/api/teach/stage",
                method="POST",
                body=json.dumps({"action": "stage_add", "mode": "joints", "duration": 2.5, "gripper": "close"}),
                headers={"Content-Type": "application/json"},
            )
            res_commit = self.fetch(
                "/api/teach/commit",
                method="POST",
                body=json.dumps({"action": "commit", "target": "fixed_sequence"}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(res_commit.code, 200)
            self.assertTrue(json.loads(res_commit.body.decode("utf-8"))["success"])
            self.assertTrue(any("joints" in w and len(w["joints"]) == 6 for w in self.state.fixed_waypoints))
        finally:
            self.state.fixed_waypoints = orig_fixed
            self.state.staged_waypoints.clear()
            self.state.save_waypoints_to_disk()

        # 6. Run fixed sequence
        self.state.robot_enabled = True
        res_run = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "run_fixed_sequence", "options": {"mode": "single"}}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_run.code, 200)
        self.assertTrue(json.loads(res_run.body.decode("utf-8"))["success"])

    def test_action_api_blocked_when_robot_disabled(self) -> None:
        """When robot is disabled, motion executions (grasp, macro_center, safe_home, ready_pose) must be blocked."""
        self.state.robot_enabled = False

        for action in ("grasp", "macro_center", "safe_home", "ready_pose"):
            res = self.fetch(
                "/api/action",
                method="POST",
                body=json.dumps({"action": action}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(res.code, 200)
            data = json.loads(res.body.decode("utf-8"))
            self.assertFalse(data.get("success", True))
            self.assertIn("Robot disabled. Enable robot first.", data.get("error", ""))

        # Verify a warning was logged
        self.assertTrue(any("Robot disabled. Enable robot first." in log["text"] for log in self.state.logs))

        # But enable_robot is NOT blocked:
        res_en = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "enable_robot"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_en.code, 200)
        self.assertTrue(json.loads(res_en.body.decode("utf-8"))["success"])

    def test_waypoints_api_read_and_write(self) -> None:
        """GET and POST /api/waypoints can read, update, and manage waypoints."""
        res_get = self.fetch("/api/waypoints")
        self.assertEqual(res_get.code, 200)
        data = json.loads(res_get.body.decode("utf-8"))
        self.assertIn("approach", data)
        self.assertIn("retreat", data)
        self.assertIn("fixed_sequence", data)
        self.assertGreaterEqual(len(data["retreat"]), 2)
        self.assertIn("waypoints_file", data)
        self.assertEqual(data["waypoints_file"], "waypoints.yaml")

        # Update approach waypoints with backup
        orig_content = (self.state.waypoints_cfg_path).read_text(encoding="utf-8")
        try:
            new_approach = [{"dx": 0.0, "dy": 0.0, "dz": 0.15, "duration": 2.5}]
            res_post = self.fetch(
                "/api/waypoints",
                method="POST",
                body=json.dumps({"approach": new_approach, "save_to_disk": True}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(res_post.code, 200)
            self.assertTrue(json.loads(res_post.body.decode("utf-8"))["success"])
            self.assertEqual(len(self.state.approach_waypoints), 1)
            self.assertEqual(self.state.approach_waypoints[0]["dz"], 0.15)

            # Test save_disk action
            res_save = self.fetch(
                "/api/waypoints",
                method="POST",
                body=json.dumps({"action": "save_disk"}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(res_save.code, 200)
            self.assertTrue(json.loads(res_save.body.decode("utf-8"))["success"])
        finally:
            (self.state.waypoints_cfg_path).write_text(orig_content, encoding="utf-8")
            self.state.reload_waypoints_from_disk()

    def test_waypoint_inline_quick_edit_html_elements(self) -> None:
        """HTML includes inline waypoint quick-edit functions, close button, and enlarged card styling."""
        res = self.fetch("/")
        self.assertEqual(res.code, 200)
        body = res.body.decode("utf-8")
        self.assertIn("openEditWaypoint", body)
        self.assertIn("closeEditWaypoint", body)
        self.assertIn("applyWaypointEdits", body)
        self.assertIn("saveEditWaypoint", body)
        self.assertIn("wp-item-editing", body)
        self.assertIn("wp-edit-close-btn", body)
        self.assertIn("Quick Modify", body)

    def test_waypoints_drag_and_drop_reorder_elements(self) -> None:
        """HTML includes pointer hold-and-drag reordering logic matching 9bab24b without row clutter."""
        res = self.fetch("/")
        self.assertEqual(res.code, 200)
        body = res.body.decode("utf-8")
        self.assertIn("_startListPointerDrag", body)
        self.assertIn("startWpPointerDrag", body)
        self.assertIn("wp-drag-ghost", body)
        self.assertIn("moveWaypoint", body)
        self.assertIn("wp-drag-handle", body)
        self.assertNotIn("wp-move-btn", body)
        self.assertIn("drag-over-top", body)
        self.assertIn("drag-over-bottom", body)
        self.assertIn("Hold and drag to reorder", body)
        self.assertIn("Move Up", body)
        self.assertIn("Move Down", body)

    def test_fixed_motion_inline_quick_edit_and_drag_reorder_elements(self) -> None:
        """Fixed Motion tab includes Joint-Space Quick Modify, Cartesian Nudge Pad, Teach export, and drag reorder."""
        res = self.fetch("/")
        self.assertEqual(res.code, 200)
        body = res.body.decode("utf-8")
        # Add form J1-J6 degrees & FK preview
        for i in range(1, 7):
            self.assertIn(f"fixed-wp-j{i}", body)
            self.assertIn(f"edit-fixed-wp-j{i}", body)
        self.assertIn("fixed-add-fk-preview", body)
        self.assertIn("edit-fixed-fk-preview", body)
        # Quick Modify hooks & Seeded Cartesian Nudge Pad
        self.assertIn("openEditFixedWaypoint", body)
        self.assertIn("closeEditFixedWaypoint", body)
        self.assertIn("applyFixedWaypointEdits", body)
        self.assertIn("saveEditFixedWaypoint", body)
        self.assertIn("nudgeFixedWaypoint", body)
        self.assertIn("setFixedNudgeStep", body)
        self.assertIn("edit-fixed-wp-dur", body)
        self.assertIn("edit-fixed-wp-grip", body)
        self.assertIn("edit-fixed-wp-force", body)
        # Teach -> Fixed Motion export button
        self.assertIn("btn-export-teach-fixed", body)
        self.assertIn("commitTeachWaypoints('fixed_sequence')", body)
        # Hold-and-drag & quick-edit move hooks
        self.assertIn("startFixedWpPointerDrag", body)
        self.assertIn("moveFixedWaypoint", body)
        self.assertNotIn("wp-move-btn", body)
        # Rack / Well Plate Post-Retreat Cartesian Nudge Pad & Neighbor XY Sync hooks
        self.assertIn("nudgeRackPostRetreatWp", body)
        self.assertIn("setRackPrNudgeStep", body)
        self.assertIn("toggleRackPrSyncNeighborXy", body)
        self.assertIn("edit-${m.qId}-fk-preview", body)

    def test_config_api_read_and_write(self) -> None:
        """GET and POST /api/config can read and save configuration parameters safely."""
        res_get = self.fetch("/api/config")
        self.assertEqual(res_get.code, 200)
        cfg = json.loads(res_get.body.decode("utf-8"))
        self.assertIn("camera", cfg)
        self.assertIn("robot", cfg)
        self.assertIn("grasp_pipeline", cfg)
        self.assertIn("grasp", cfg["grasp_pipeline"])
        self.assertEqual(cfg["grasp_pipeline"]["grasp"].get("grasp_z_offset_m"), -0.02)
        self.assertIn("gripper", cfg["robot"])
        self.assertEqual(cfg["robot"]["gripper"]["ready_open_m"], 0.055)
        self.assertEqual(cfg["robot"]["gripper"]["close_offset_m"], 0.01)
        self.assertEqual(cfg["robot"]["gripper"]["fixed_close_m"], 0.03)

        # Test POST config with temporary backup to avoid dirtying git
        orig_content = (self.cfg_path).read_text(encoding="utf-8")
        orig_wps = (self.state.waypoints_cfg_path).read_text(encoding="utf-8")
        try:
            update_payload = {
                "grasp_pipeline": {
                    "grasp": {
                        "table_z_m": 0.175,
                        "grasp_z_offset_m": -0.035,
                    }
                },
                "camera": {"focus": 10},
                "robot": {
                    "gripper": {
                        "ready_open_m": 0.065,
                        "close_offset_m": 0.015,
                        "fixed_close_m": 0.028,
                    }
                },
            }
            res_post = self.fetch(
                "/api/config",
                method="POST",
                body=json.dumps(update_payload),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(res_post.code, 200)
            res_data = json.loads(res_post.body.decode("utf-8"))
            self.assertTrue(res_data["success"])

            # Verify on-disk file has updated values
            updated_cfg = yaml.safe_load((self.cfg_path).read_text(encoding="utf-8"))
            self.assertEqual(updated_cfg["grasp_pipeline"]["grasp"]["table_z_m"], 0.175)
            self.assertEqual(updated_cfg["grasp_pipeline"]["grasp"]["grasp_z_offset_m"], -0.035)
            self.assertEqual(updated_cfg["camera"]["focus"], 10)
            self.assertEqual(updated_cfg["robot"]["gripper"]["ready_open_m"], 0.065)
            self.assertEqual(updated_cfg["robot"]["gripper"]["close_offset_m"], 0.015)
            self.assertEqual(updated_cfg["robot"]["gripper"]["fixed_close_m"], 0.028)

            # Verify state updated
            self.assertEqual(self.state.gripper_ready_open_m, 0.065)
            self.assertEqual(self.state.gripper_close_offset_m, 0.015)
            self.assertEqual(self.state.gripper_fixed_close_m, 0.028)
        finally:
            # Restore original configuration
            (self.cfg_path).write_text(orig_content, encoding="utf-8")
            (self.state.waypoints_cfg_path).write_text(orig_wps, encoding="utf-8")
            self.state.reload_config()

    def test_system_cameras_api(self) -> None:
        """GET /api/system/cameras returns detected video capture nodes and active camera id."""
        res = self.fetch("/api/system/cameras")
        self.assertEqual(res.code, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertIn("cameras", data)
        self.assertIn("active_camera_id", data)
        self.assertIsInstance(data["cameras"], list)
        for cam in data["cameras"]:
            self.assertIn("device", cam)
            self.assertIn("index", cam)
            self.assertIn("name", cam)
            self.assertIn("is_active", cam)

    def test_system_camera_preview_api(self) -> None:
        """GET /api/system/camera_preview serves JPEG snapshots and graceful placeholders."""
        # 1. Missing device query parameter returns 400
        res_missing = self.fetch("/api/system/camera_preview")
        self.assertEqual(res_missing.code, 400)

        # 2. Non-existent device returns placeholder JPEG with 200
        res_nonexistent = self.fetch("/api/system/camera_preview?device=999")
        self.assertEqual(res_nonexistent.code, 200)
        self.assertEqual(res_nonexistent.headers.get("Content-Type"), "image/jpeg")
        # Check JPEG magic header
        self.assertTrue(res_nonexistent.body.startswith(b"\xff\xd8"))

        # 3. Active camera returns live frame snapshot
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_frame[:, :] = (120, 180, 240)
        with self.state.lock:
            self.state.latest_raw_frame = dummy_frame
            active_id = self.state.cfg.get("camera", {}).get("id", 0)

        res_active = self.fetch(f"/api/system/camera_preview?device={active_id}")
        self.assertEqual(res_active.code, 200)
        self.assertEqual(res_active.headers.get("Content-Type"), "image/jpeg")
        self.assertTrue(res_active.body.startswith(b"\xff\xd8"))

    def test_camera_scanner_html_and_javascript_elements(self) -> None:
        """INDEX_HTML contains camera scanning trigger buttons, modal container, and handlers."""
        res = self.fetch("/")
        self.assertEqual(res.code, 200)
        body = res.body.decode("utf-8")
        self.assertIn("btn-scan-cameras", body)
        self.assertIn("btn-open-cam-modal", body)
        self.assertIn("LOOKUP & TEST CAMERAS", body)
        self.assertIn("cam-scanner-modal", body)
        self.assertIn("cam-scanner-body", body)
        self.assertIn("openCameraScannerModal", body)
        self.assertIn("closeCameraScannerModal", body)
        self.assertIn("refreshCameraScannerList", body)
        self.assertIn("selectCameraForConfig", body)

    def test_gripper_control_and_test_action(self) -> None:
        """test_gripper action is guarded by robot_enabled and commands gripper appropriately."""
        # 1. When robot is disabled, test_gripper must be blocked
        self.state.robot_enabled = False
        res_dis = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "test_gripper", "width_m": 0.055}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_dis.code, 200)
        data_dis = json.loads(res_dis.body.decode("utf-8"))
        self.assertFalse(data_dis.get("success", True))
        self.assertIn("Robot disabled. Enable robot first.", data_dis.get("error", ""))

        # 2. When robot is enabled, test_gripper succeeds
        self.state.robot_enabled = True
        res_en = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "test_gripper", "width_m": 0.055}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_en.code, 200)
        data_en = json.loads(res_en.body.decode("utf-8"))
        self.assertTrue(data_en.get("success", False))

        # 3. Test worker direct execution
        worker = RobotWorker(self.state)
        worker._execute_test_gripper(0.045)
        self.assertTrue(any("Gripper width set to 4.5 cm" in log["text"] for log in self.state.logs))

    def test_status_api_error_payload(self) -> None:
        """GET /api/status returns error_count, last_error, and up to 150 log entries."""
        try:
            raise RuntimeError("API status error diagnostic test")
        except Exception as e:
            self.state.log_error(f"Test failure: {e}", exc=e, source="DiagnosticTest")

        res = self.fetch("/api/status")
        self.assertEqual(res.code, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertIn("error_count", data)
        self.assertGreaterEqual(data["error_count"], 1)
        self.assertIsNotNone(data["last_error"])
        self.assertIn("API status error diagnostic test", data["last_error"]["text"])
        self.assertIn("traceback", data["last_error"])
        self.assertIn("RuntimeError", data["last_error"]["traceback"])
        self.assertIsInstance(data["logs"], list)

    def test_action_api_log_and_error_endpoints(self) -> None:
        """POST /api/action handles trigger_test_error, dismiss_error, and clear_logs."""
        # 1. Trigger test error
        res_trigger = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "trigger_test_error"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_trigger.code, 200)
        self.assertTrue(json.loads(res_trigger.body.decode("utf-8"))["success"])
        self.assertIsNotNone(self.state.last_error)
        self.assertIn("Diagnostic Test Error", self.state.last_error["text"])

        # 2. Dismiss error
        res_dismiss = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "dismiss_error"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_dismiss.code, 200)
        self.assertIsNone(self.state.last_error)

        # 3. Clear logs
        res_clear = self.fetch(
            "/api/action",
            method="POST",
            body=json.dumps({"action": "clear_logs"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_clear.code, 200)
        self.assertEqual(self.state.error_count, 0)
        self.assertIsNone(self.state.last_error)

    def test_auto_sync_external_config_and_ready_pose(self) -> None:
        """Modifying default.yaml on disk auto-syncs into GUI API and robot worker motions immediately."""
        orig_content = (self.cfg_path).read_text(encoding="utf-8")
        orig_wps = (self.state.waypoints_cfg_path).read_text(encoding="utf-8")
        try:
            # Modify default.yaml externally
            cfg_data = yaml.safe_load(orig_content)
            cfg_data["robot"]["ready_pose"] = {
                "x": 0.42,
                "y": 0.05,
                "z": 0.33,
                "pitch": 0.85,
                "duration": 2.5,
            }
            cfg_data["robot"]["gripper"]["ready_open_m"] = 0.062
            (self.cfg_path).write_text(yaml.dump(cfg_data), encoding="utf-8")
            # Advance mtime slightly so stat() detects modification
            new_mtime = time.time() + 2.0
            os.utime(str(self.cfg_path), (new_mtime, new_mtime))

            # 1. Fetching GET / (MainIndexHandler) triggers check_and_reload_if_modified
            res_index = self.fetch("/")
            self.assertEqual(res_index.code, 200)
            self.assertEqual(self.state.cfg["robot"]["ready_pose"]["x"], 0.42)
            self.assertEqual(self.state.cfg["robot"]["ready_pose"]["pitch"], 0.85)
            self.assertEqual(self.state.gripper_ready_open_m, 0.062)

            # 2. Fetching /api/config returns the newly loaded configuration
            res_cfg = self.fetch("/api/config")
            self.assertEqual(res_cfg.code, 200)
            cfg_resp = json.loads(res_cfg.body.decode("utf-8"))
            self.assertEqual(cfg_resp["robot"]["ready_pose"]["x"], 0.42)
            self.assertEqual(cfg_resp["robot"]["gripper"]["ready_open_m"], 0.062)

            # 3. Executing ready pose logs the exact new coordinates
            self.state.robot_enabled = True
            self.robot_worker._execute_ready_pose()
            latest_logs = [log["text"] for log in self.state.logs]
            matching_log = any("Moving arm to Ready Pose: (x=0.420, y=0.050, z=0.330, pitch=0.85, gripper=6.2cm)" in log for log in latest_logs)
            self.assertTrue(matching_log, f"Expected ready pose log not found in: {latest_logs[-5:]}")
        finally:
            (self.cfg_path).write_text(orig_content, encoding="utf-8")
            (self.state.waypoints_cfg_path).write_text(orig_wps, encoding="utf-8")
            self.state.reload_config()

    def test_teach_mode_api_get_pose(self) -> None:
        """GET /api/teach/pose returns live arm pose, joint angles, and staged waypoints."""
        response = self.fetch("/api/teach/pose")
        self.assertEqual(response.code, 200)
        data = json.loads(response.body.decode("utf-8"))
        self.assertIn("active", data)
        self.assertIn("joints", data)
        self.assertIn("joints_deg", data)
        self.assertIn("cartesian", data)
        self.assertEqual(len(data["joints"]), 6)
        self.assertEqual(len(data["joints_deg"]), 6)
        for k in ("x", "y", "z", "roll", "pitch", "yaw"):
            self.assertIn(k, data["cartesian"])
        self.assertIn("gripper_width_m", data)
        self.assertIn("staged_waypoints", data)
        self.assertIn("staged_count", data)

    def test_teach_mode_lifecycle_and_safe_home(self) -> None:
        """Teach mode can be started and stopped, auto-homing the arm on deactivation."""
        # 1. Start teach mode
        res_start = self.fetch(
            "/api/teach/mode",
            method="POST",
            body=json.dumps({"action": "start"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_start.code, 200)
        self.robot_worker._execute_start_teach_mode()
        self.assertTrue(self.state.teach_mode_active)

        # 2. Stop teach mode (deactivates and runs safe home)
        res_stop = self.fetch(
            "/api/teach/mode",
            method="POST",
            body=json.dumps({"action": "stop"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_stop.code, 200)
        self.robot_worker._execute_stop_teach_mode()
        self.assertFalse(self.state.teach_mode_active)
        latest_logs = [log["text"] for log in self.state.logs]
        self.assertTrue(any("Teach Mode deactivated. Arm safely homed." in log for log in latest_logs))

    def test_teach_mode_hardware_stop_calls_gc_safe_home_and_restores_station(self) -> None:
        """When stopping teach mode on hardware, gc.safe_home() is called, arm mode is restored to posvel, and loop restarted."""
        arm_mock = unittest.mock.MagicMock()
        arm_mock.control_loop_active = False
        arm_mock.has_gripper = True
        arm_mock.arm.mode_pos_vel.return_value = True
        arm_mock.gripper.mode_mit.return_value = True

        gc_mock = unittest.mock.MagicMock()
        gc_mock._running = True

        ctrl_mock = unittest.mock.MagicMock()
        ctrl_mock._arm_control_mode = "posvel"
        ctrl_mock._running = False
        ctrl_mock._n = 6

        driver_mock = unittest.mock.MagicMock()

        self.state.dry_run = False
        self.state.arm = arm_mock
        self.state.controller = ctrl_mock
        self.state.grasp_driver = driver_mock
        self.state.teach_mode_active = True
        self.state.gravity_controller = gc_mock

        with unittest.mock.patch.object(self.robot_worker, "_safe_home_teach") as mock_safe_home_teach:
            self.robot_worker._execute_stop_teach_mode()
            mock_safe_home_teach.assert_called_once_with(gc_mock, arm_mock)

        # 1. gc.end() must be called, controller and state cleared
        gc_mock.end.assert_called_once()
        self.assertIsNone(self.state.gravity_controller)
        self.assertFalse(self.state.teach_mode_active)

        # 2. Arm group must be restored to mode_pos_vel, gripper to mode_mit, enable_all
        arm_mock.arm.mode_pos_vel.assert_called_once()
        arm_mock.gripper.mode_mit.assert_called_once()
        arm_mock.enable_all.assert_called_once()

        # 3. Grasp driver targets primed and control loop restarted
        driver_mock._prime_arm_target.assert_called_once()
        driver_mock._prime_gripper_state.assert_called_once()
        arm_mock.start_control_loop.assert_called_once_with(driver_mock._loop_cb)
        self.assertTrue(ctrl_mock._running)

    def test_emergency_stop_aborts_active_teach_mode(self) -> None:
        """Emergency Stop while in Teach Mode safely ends gravity compensation."""
        gc_mock = unittest.mock.MagicMock()
        gc_mock._running = True
        self.state.teach_mode_active = True
        self.state.gravity_controller = gc_mock

        self.robot_worker._execute_emergency_stop()

        gc_mock.end.assert_called_once()
        self.assertFalse(self.state.teach_mode_active)
        self.assertIsNone(self.state.gravity_controller)

    def test_teach_mode_stage_and_discard_and_clear(self) -> None:
        """Staging board supports adding Cartesian or Joint poses, discarding individual items, and clearing."""
        with self.state.lock:
            self.state.staged_waypoints.clear()

        # 1. Stage in Cartesian mode
        res_cart = self.fetch(
            "/api/teach/stage",
            method="POST",
            body=json.dumps({
                "action": "stage_add",
                "mode": "cartesian",
                "duration": 2.5,
                "gripper": "open",
            }),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_cart.code, 200)
        data_cart = json.loads(res_cart.body.decode("utf-8"))
        self.assertTrue(data_cart["success"])
        self.assertEqual(data_cart["count"], 1)
        self.assertEqual(self.state.staged_waypoints[0]["mode"], "cartesian")
        self.assertIn("x", self.state.staged_waypoints[0])
        self.assertEqual(self.state.staged_waypoints[0]["duration"], 2.5)
        self.assertEqual(self.state.staged_waypoints[0]["gripper"], "open")

        # 2. Stage in Joint Angles mode
        res_joints = self.fetch(
            "/api/teach/stage",
            method="POST",
            body=json.dumps({
                "action": "stage_add",
                "mode": "joints",
                "duration": 3.0,
                "gripper": "keep",
            }),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_joints.code, 200)
        data_joints = json.loads(res_joints.body.decode("utf-8"))
        self.assertEqual(data_joints["count"], 2)
        self.assertEqual(self.state.staged_waypoints[1]["mode"], "joints")
        self.assertIn("joints", self.state.staged_waypoints[1])
        self.assertEqual(len(self.state.staged_waypoints[1]["joints"]), 6)

        # 3. Discard individual pose #0
        res_discard = self.fetch(
            "/api/teach/stage",
            method="POST",
            body=json.dumps({
                "action": "stage_discard",
                "index": 0,
            }),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_discard.code, 200)
        self.assertEqual(len(self.state.staged_waypoints), 1)
        self.assertEqual(self.state.staged_waypoints[0]["mode"], "joints")

        # 4. Clear all staged poses
        res_clear = self.fetch(
            "/api/teach/stage",
            method="POST",
            body=json.dumps({"action": "stage_clear"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_clear.code, 200)
        self.assertEqual(len(self.state.staged_waypoints), 0)

    def test_teach_mode_commit_and_waypoint_resolution(self) -> None:
        """Exporting staged points persists Cartesian and Joint waypoints and resolves them via kinematics."""
        orig_wps = (self.state.waypoints_cfg_path).read_text(encoding="utf-8")
        try:
            with self.state.lock:
                self.state.staged_waypoints = [
                    {
                        "mode": "cartesian",
                        "x": 0.360, "y": 0.050, "z": 0.220,
                        "roll": 0.0, "pitch": 0.65, "yaw": 0.0,
                        "duration": 2.2, "gripper": "keep",
                    },
                    {
                        "mode": "joints",
                        "joints": [0.0, -0.65, -0.85, 0.0, 0.45, 0.0],
                        "duration": 2.8, "gripper": "open",
                    },
                ]

            init_retreat_count = len(self.state.retreat_waypoints)

            # Commit to retreat
            res_commit = self.fetch(
                "/api/teach/commit",
                method="POST",
                body=json.dumps({"action": "commit", "target": "retreat"}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(res_commit.code, 200)
            self.assertEqual(len(self.state.retreat_waypoints), init_retreat_count + 2)

            # Test that _resolve_waypoint_pose resolves both the Cartesian and Joint waypoints
            from scripts.web_grasp_gui import _resolve_waypoint_pose
            cart_wp = self.state.retreat_waypoints[-2]
            joint_wp = self.state.retreat_waypoints[-1]

            cx, cy, cz, cr, cp, cyaw, cdur = _resolve_waypoint_pose(cart_wp, (0.35, 0, 0.15), {"roll": 0, "pitch": 0, "yaw": 0})
            self.assertAlmostEqual(cx, 0.360, places=3)
            self.assertAlmostEqual(cdur, 2.2, places=1)

            jx, jy, jz, jr, jp, jyaw, jdur = _resolve_waypoint_pose(joint_wp, (0.35, 0, 0.15), {"roll": 0, "pitch": 0, "yaw": 0})
            self.assertAlmostEqual(jdur, 2.8, places=1)
            self.assertIsInstance(jx, float)
            self.assertIsInstance(jz, float)
        finally:
            (self.state.waypoints_cfg_path).write_text(orig_wps, encoding="utf-8")
            self.state.reload_waypoints_from_disk()

    def test_teach_mode_html_elements(self) -> None:
        """HTML must contain Tab 5 elements: side-by-side boards, slide selector, and zero emoji icons."""
        response = self.fetch("/")
        self.assertEqual(response.code, 200)
        body = response.body.decode("utf-8")
        self.assertIn("Teach &amp; Record", body)
        self.assertIn("tab-teach", body)
        self.assertIn("btn-teach-toggle", body)
        self.assertIn("teach-status-badge", body)
        self.assertIn("btn-mode-cartesian", body)
        self.assertIn("btn-mode-joints", body)
        self.assertIn("teach-hud-cartesian", body)
        self.assertIn("teach-hud-joints", body)
        self.assertIn("RECORDED WAYPOINTS BOARD", body)
        self.assertIn("btn-record-pose", body)
        self.assertIn("teach-staged-container", body)
        self.assertIn("commitTeachWaypoints", body)
        self.assertIn("discardTeachPose", body)
        self.assertIn("clearTeachStaging", body)
        self.assertIn("teach-gripper-panel", body)
        self.assertIn("teach-j7-slider", body)
        self.assertIn("teach-j7-readout", body)
        self.assertIn("J7 Gripper", body)
        self.assertIn("onJ7GripperInput", body)
        self.assertIn("onJ7GripperCommit", body)
        self.assertIn("setJ7GripperPreset", body)

    def test_teach_j7_gripper_api_and_teach_coexistence(self) -> None:
        """POST /api/teach/gripper commands J7 in both Teach Mode and Robot Enabled mode, clamping to 0-96mm."""
        with self.state.lock:
            self.state.robot_enabled = False
            self.state.teach_mode_active = False

        # 1. Blocked when motors disabled and Teach Mode inactive
        res_blocked = self.fetch(
            "/api/teach/gripper",
            method="POST",
            body=json.dumps({"action": "set_gripper", "width_mm": 40}),
            headers={"Content-Type": "application/json"},
            raise_error=False,
        )
        self.assertEqual(res_blocked.code, 400)
        self.assertFalse(json.loads(res_blocked.body.decode("utf-8"))["success"])

        # 2. Allowed in Teach Mode (dry run) + clamping check
        with self.state.lock:
            self.state.teach_mode_active = True

        res_teach = self.fetch(
            "/api/teach/gripper",
            method="POST",
            body=json.dumps({"action": "set_gripper", "width_mm": 32}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(res_teach.code, 200)
        data_teach = json.loads(res_teach.body.decode("utf-8"))
        self.assertTrue(data_teach["success"])
        self.assertEqual(data_teach["width_mm"], 32.0)
        self.assertAlmostEqual(self.state.gripper_target_width_m, 0.032, places=4)

        res_pose = self.fetch("/api/teach/pose")
        pose_data = json.loads(res_pose.body.decode("utf-8"))
        self.assertEqual(pose_data["gripper_width_mm"], 32.0)
        self.assertAlmostEqual(pose_data["gripper_width_m"], 0.032, places=4)

        res_clamp = self.fetch(
            "/api/teach/gripper",
            method="POST",
            body=json.dumps({"action": "set_gripper", "width_mm": 150}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(json.loads(res_clamp.body.decode("utf-8"))["width_mm"], 96.0)

        # 3. Allowed on hardware mock when robot_enabled=True, calls set_gripper_distance_nonblocking
        arm_mock = unittest.mock.MagicMock()
        driver_mock = unittest.mock.MagicMock()
        driver_mock.get_gripper_distance_m.return_value = 0.045
        orig_dry = self.state.dry_run
        orig_arm = self.state.arm
        orig_drv = self.state.grasp_driver
        try:
            with self.state.lock:
                self.state.teach_mode_active = False
                self.state.robot_enabled = True
                self.state.dry_run = False
                self.state.arm = arm_mock
                self.state.grasp_driver = driver_mock

            res_hw = self.fetch(
                "/api/teach/gripper",
                method="POST",
                body=json.dumps({"action": "set_gripper", "width_mm": 45}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(res_hw.code, 200)
            driver_mock.set_gripper_distance_nonblocking.assert_called_once_with(0.045, auto_idle=True)

            pose_hw = json.loads(self.fetch("/api/teach/pose").body.decode("utf-8"))
            self.assertEqual(pose_hw["gripper_width_mm"], 45.0)
        finally:
            with self.state.lock:
                self.state.dry_run = orig_dry
                self.state.arm = orig_arm
                self.state.grasp_driver = orig_drv
                self.state.robot_enabled = False
                self.state.teach_mode_active = False

    def test_grasp_driver_nonblocking_distance_and_auto_idle(self) -> None:
        """GraspDriver maps 0..0.096m <-> motor angle accurately and auto-idles after arrival."""
        import threading
        from drivers.robot.grasp_driver import GraspDriver

        drv = GraspDriver.__new__(GraspDriver)
        drv.MAX_DISTANCE_M = 0.096
        drv._angle_open = -5.4
        drv._open_sign = -1.0
        drv._close_sign = 1.0
        drv._open_lo = -5.292
        drv._open_hi = 0.0
        drv._tau_max = 1.5
        drv._kp_move = 5.0
        drv._kd_move = 1.0
        drv._arrive_tol = 0.12
        drv._manual_arrive_tol = 0.035
        drv._manual_settle_hold_s = 0.01
        drv._state_lock = threading.Lock()
        drv._state = GraspDriver._STATE_IDLE
        drv._target_pos = 0.0
        drv._auto_idle = False
        drv._pos_arrived_at = None
        drv._pos_idle_deadline = None
        drv._position_reached = True
        drv._grasp_result = None
        drv._controller = unittest.mock.MagicMock(_running=False)
        drv._gripper_group = unittest.mock.MagicMock()

        # Simulate motor at 0.048m (-2.7 rad)
        mock_motor = unittest.mock.MagicMock()
        mock_motor.get_state.return_value = unittest.mock.MagicMock(pos=-2.7, vel=0.0, torq=0.0)
        drv._gripper_motor = mock_motor
        drv._last_gripper_state = (-2.7, 0.0, 0.0)

        self.assertAlmostEqual(drv.get_gripper_distance_m(), 0.048, places=4)
        self.assertAlmostEqual(drv.distance_to_angle(0.048), -2.7, places=4)
        self.assertAlmostEqual(drv.distance_to_angle(0.0), 0.0, places=4)

        drv.set_gripper_distance_nonblocking(0.048, auto_idle=True, settle_timeout_s=1.0)
        self.assertEqual(drv._state, GraspDriver._STATE_POSITION)

        # First tick detects arrival and starts hold timer; after hold duration transitions to IDLE
        drv.gripper_tick(0.002)
        self.assertTrue(drv._position_done())
        time.sleep(0.02)
        drv.gripper_tick(0.002)
        self.assertEqual(drv._state, GraspDriver._STATE_IDLE)

    def test_direct_click_to_pick_html_and_status_api(self) -> None:
        """HTML must contain direct click-to-pick feedback layer and API status returns bbox and presence."""
        response = self.fetch("/")
        self.assertEqual(response.code, 200)
        body = response.body.decode("utf-8")
        self.assertIn("video-feedback-layer", body)
        self.assertIn("handleVideoClick", body)
        self.assertIn("handleVideoMouseMove", body)
        self.assertIn("showVideoClickFeedback", body)
        self.assertIn("video-click-ripple", body)
        self.assertIn("video-click-pill", body)

        status_res = self.fetch("/api/status")
        self.assertEqual(status_res.code, 200)
        status_data = json.loads(status_res.body.decode("utf-8"))
        self.assertIn("tubes", status_data)
        if status_data["tubes"]:
            tube0 = status_data["tubes"][0]
            self.assertIn("bbox_xyxy", tube0)
            self.assertIn("center_px", tube0)


    def test_continuous_live_camera_feed_during_grasp(self) -> None:
        """When action 'grasp' is requested, state is 'executing' (not 'frozen'), keeping live stream active."""
        self.state.add_to_queue(1)
        self.state.robot_enabled = True

        res = self.fetch("/api/action", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "grasp"}))
        self.assertEqual(res.code, 200)

        # Status must be 'executing', never 'frozen'
        self.assertEqual(self.state.status, "executing")
        self.assertEqual(self.state.status_detail, "Executing Picking Queue")


class TestLeftToRightNumberingAndContinuousFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg_path = PROJECT_ROOT / "config" / "default.yaml"
        self.state = SystemState(self.cfg_path, dry_run=True)

    def test_simple_left_to_right_numbering(self) -> None:
        raw_tubes = _generate_synthetic_tubes(0.17)
        # Reverse order to verify sorting
        raw_tubes.reverse()
        raw_tubes.sort(key=lambda t: t["center_px"][0])
        for idx, t in enumerate(raw_tubes, start=1):
            t["id"] = idx
        self.assertEqual([t["id"] for t in raw_tubes], [1, 2, 3, 4])

    def test_snapshot_on_enqueue_behavior(self) -> None:
        raw_tubes = _generate_synthetic_tubes(0.17)
        for idx, t in enumerate(raw_tubes, start=1):
            t["id"] = idx
        self.state.detected_tubes = raw_tubes
        self.state.add_to_queue(2)
        snap_y = self.state.queue[0]["p_base"][1]
        # Mutate detected_tubes to simulate tube movement after enqueuing
        self.state.detected_tubes[1]["p_base"][1] = 0.120
        # Queued item must retain its snapshotted coordinate
        self.assertEqual(self.state.queue[0]["p_base"][1], snap_y)

    def test_robot_worker_executes_snapshotted_coordinates(self) -> None:
        raw_tubes = _generate_synthetic_tubes(0.17)
        for idx, t in enumerate(raw_tubes, start=1):
            t["id"] = idx
        self.state.detected_tubes = raw_tubes
        self.state.robot_enabled = True
        self.state.dry_run = True
        self.state.retreat_waypoints = [{"dx": 0.0, "dy": 0.0, "dz": 0.10}]
        self.state.add_to_queue(1)
        worker = RobotWorker(self.state)
        worker._execute_queue()
        self.assertTrue(any("target=(0.350, -0.090, 0.150)" in l["text"] for l in self.state.logs))
        self.assertEqual(len(self.state.queue), 0)
        self.assertEqual(self.state.status, "live")

    def test_waypoint_pause_at_reached_pose_and_resume(self) -> None:
        """Verify that arm moves TO the waypoint pose FIRST before pausing, holds pose, and resumes smoothly upon action 'resume'."""
        raw_tubes = _generate_synthetic_tubes(0.17)
        for idx, t in enumerate(raw_tubes, start=1):
            t["id"] = idx
        self.state.detected_tubes = raw_tubes
        self.state.robot_enabled = True
        self.state.dry_run = True

        # WP 1: Lift 10cm, WP 2: Move to inspection station & pause, WP 3: Finish retreat
        self.state.retreat_waypoints = [
            {"dx": 0.0, "dy": 0.0, "dz": 0.10},
            {"x": 0.35, "y": 0.30, "z": 0.18, "pause": True, "prompt": "Inspection Pause Point"},
            {"dx": 0.0, "dy": 0.0, "dz": -0.05, "gripper": "open"},
        ]
        self.state.add_to_queue(1)
        worker = RobotWorker(self.state)

        # Run worker execution in a separate thread
        exec_thread = threading.Thread(target=worker._execute_queue, daemon=True)
        exec_thread.start()

        # Wait for worker to enter paused status at Retreat WP #2
        start_t = time.time()
        while time.time() - start_t < 5.0:
            if self.state.status == "paused":
                break
            time.sleep(0.05)

        self.assertEqual(self.state.status, "paused")
        self.assertEqual(self.state.pause_prompt, "Inspection Pause Point")

        # Crucial invariant: Retreat WP #2 must have been reached BEFORE entering pause!
        log_texts = [l["text"] for l in self.state.logs]
        self.assertTrue(any("Retreat WP #1" in t for t in log_texts))
        self.assertTrue(any("Retreat WP #2" in t for t in log_texts))
        # Retreat WP #3 must NOT have executed yet
        self.assertFalse(any("Retreat WP #3" in t for t in log_texts))

        # Now resume motion
        worker.resume_motion()
        exec_thread.join(timeout=5.0)
        self.assertFalse(exec_thread.is_alive(), "Worker thread should complete after resuming")

        # After resume, Retreat WP #3 must have executed and arm returned safely to ready pose
        final_log_texts = [l["text"] for l in self.state.logs]
        self.assertTrue(any("Retreat WP #3" in t for t in final_log_texts))
        self.assertTrue(any("Resumed motion" in t for t in final_log_texts))
        self.assertTrue(any("Returning to Ready Pose" in t for t in final_log_texts))
        self.assertEqual(len(self.state.queue), 0)
        self.assertEqual(self.state.status, "live")


class TestTeachModeEdgeCases(tornado.testing.AsyncHTTPTestCase):
    def get_app(self) -> tornado.web.Application:
        self.cfg_path = PROJECT_ROOT / "config" / "default.yaml"
        self.state = SystemState(self.cfg_path, dry_run=True)
        self.state.robot_enabled = True
        self.robot_worker = RobotWorker(self.state)
        return make_app(self.state, self.robot_worker)

    def test_resume_action_endpoint_unblocks_paused_worker(self) -> None:
        """Verify that POST /api/action with {'action': 'resume'} immediately unblocks paused state."""
        self.state.status = "paused"
        self.state.pause_prompt = "Paused at WP #2"
        self.state.pause_event.clear()

        res = self.fetch("/api/action", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "resume"}))
        self.assertEqual(res.code, 200)
        self.assertTrue(self.state.pause_event.is_set(), "pause_event must be set immediately via resume action endpoint")

    def test_end_to_end_web_gui_waypoint_pause_and_resume_cycle(self) -> None:
        """Full end-to-end integration test: HTML button hidden by default, pause at reached WP pose, and web resume."""
        # 1. Verify HTML: #btn-resume is hidden by default
        index_res = self.fetch("/")
        self.assertEqual(index_res.code, 200)
        html = index_res.body.decode("utf-8")
        self.assertIn('id="btn-resume"', html)
        self.assertIn('style="display: none;"', html)
        self.assertIn('RESUME MOTION', html)

        # 2. Setup waypoints with pause at WP 2
        self.state.retreat_waypoints = [
            {"dx": 0.0, "dy": 0.0, "dz": 0.10},
            {"x": 0.35, "y": 0.30, "z": 0.18, "pause": True, "prompt": "Inspection Hold"},
            {"dx": 0.0, "dy": 0.0, "dz": -0.05, "gripper": "open"},
        ]
        raw_tubes = _generate_synthetic_tubes(0.17)
        for idx, t in enumerate(raw_tubes, start=1):
            t["id"] = idx
        self.state.detected_tubes = raw_tubes
        self.state.add_to_queue(1)

        # 3. Start worker thread
        self.robot_worker.start()

        try:
            # 4. Trigger grasp_queue via HTTP API
            action_res = self.fetch("/api/action", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "grasp_queue"}))
            self.assertEqual(action_res.code, 200)

            # 5. Poll status until paused at Retreat WP #2
            start_t = time.time()
            paused_reached = False
            while time.time() - start_t < 6.0:
                st_res = self.fetch("/api/status")
                st = json.loads(st_res.body.decode("utf-8"))
                if st["status"] == "paused":
                    paused_reached = True
                    self.assertEqual(st["pause_prompt"], "Inspection Hold")
                    self.assertEqual(st["status_detail"], "Inspection Hold")
                    break
                time.sleep(0.05)

            self.assertTrue(paused_reached, "Robot must reach paused status at Retreat WP #2")

            # 6. Verify Retreat WP #1 and #2 were executed before pausing, and WP #3 was not
            log_texts = [l["text"] for l in self.state.logs]
            self.assertTrue(any("Retreat WP #1" in t for t in log_texts))
            self.assertTrue(any("Retreat WP #2" in t for t in log_texts))
            self.assertFalse(any("Retreat WP #3" in t for t in log_texts))

            # 7. Resume motion via HTTP API (simulating user clicking RESUME MOTION button)
            resume_res = self.fetch("/api/action", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "resume"}))
            self.assertEqual(resume_res.code, 200)

            # 8. Poll status until execution completes and returns to live
            resumed_completed = False
            start_t = time.time()
            while time.time() - start_t < 6.0:
                st_res = self.fetch("/api/status")
                st = json.loads(st_res.body.decode("utf-8"))
                if st["status"] == "live":
                    resumed_completed = True
                    self.assertEqual(len(st["queue"]), 0)
                    break
                time.sleep(0.05)

            self.assertTrue(resumed_completed, "Robot must complete remaining waypoints and return to live")

            # 9. Verify Retreat WP #3 executed and homed
            final_logs = [l["text"] for l in self.state.logs]
            self.assertTrue(any("Retreat WP #3" in t for t in final_logs))
            self.assertTrue(any("Returning to Ready Pose" in t for t in final_logs))
            self.assertTrue(any("All queued grasps completed successfully!" in t for t in final_logs))

        finally:
            self.robot_worker.shutdown()

    def test_automated_motions_blocked_during_teach_mode(self) -> None:
        """Automated motions (grasp, macro_center, safe_home, ready_pose, test_gripper) are blocked with warning when Teach Mode is active."""
        self.state.teach_mode_active = True

        for act in ("grasp", "macro_center", "safe_home", "ready_pose", "test_gripper"):
            res = self.fetch("/api/action", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": act}))
            self.assertEqual(res.code, 200)
            data = json.loads(res.body.decode("utf-8"))
            self.assertFalse(data.get("success", True))
            self.assertIn("Teach Mode is active", data.get("error", ""))

        # Check warning log in state
        log_texts = [l["text"] for l in self.state.logs]
        self.assertTrue(any("Teach Mode is active. Stop Teach Mode before executing automated motions." in text for text in log_texts))

    def test_disable_robot_during_teach_mode_homes_before_disabling(self) -> None:
        """Clicking Disable Robot during Teach Mode cleanly exits gravity compensation and safe-homes before cutting motor torque."""
        self.state.teach_mode_active = True
        self.state.robot_enabled = True

        self.robot_worker._execute_disable()

        # Both teach_mode_active and robot_enabled must now be False
        self.assertFalse(self.state.teach_mode_active)
        self.assertFalse(self.state.robot_enabled)

        # Verify logs show exiting teach mode and homing before disable
        log_texts = [l["text"] for l in self.state.logs]
        self.assertTrue(any("Exiting Teach Mode and safe-homing arm before disabling motors" in text for text in log_texts))
        self.assertTrue(any("Arm smoothly returned to Safe Home" in text or "Teach Mode deactivated. Arm safely homed." in text for text in log_texts))
        self.assertTrue(any("Robot motors disabled" in text for text in log_texts))

    def test_instant_emergency_stop_during_teach_homing(self) -> None:
        """Clicking EMERGENCY STOP immediately interrupts Teach Mode homing motion without waiting."""
        self.state.teach_mode_active = True
        self.robot_worker.abort_event.set()

        # _execute_stop_teach_mode must immediately raise ExecutionAborted when abort_event is set
        with self.assertRaises(ExecutionAborted):
            self.robot_worker._execute_stop_teach_mode()

        self.assertFalse(self.state.teach_mode_active)

    def test_safe_home_teach_aborts_immediately_on_abort_event(self) -> None:
        """_safe_home_teach raises ExecutionAborted immediately when abort_event is set."""
        mock_gc = unittest.mock.MagicMock()
        mock_gc._hold_kp = np.array([2.0] * 6)
        mock_gc._hold_kd = np.array([1.0] * 6)
        mock_gc._gravity_comp_torque.return_value = np.zeros(6)
        mock_robot = unittest.mock.MagicMock()
        mock_robot.arm.get_positions.return_value = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        mock_robot.arm.num_joints = 6
        mock_robot.has_gripper = False
        mock_gc.rebotarm = mock_robot

        self.robot_worker.abort_event.set()
        with self.assertRaises(ExecutionAborted):
            self.robot_worker._safe_home_teach(mock_gc, mock_robot)


class TestCalibrationTabsAndApis(tornado.testing.AsyncHTTPTestCase):
    def get_app(self) -> tornado.web.Application:
        self.cfg_path = PROJECT_ROOT / "config" / "default.yaml"
        self.state = SystemState(self.cfg_path, dry_run=True)
        self.state.robot_enabled = True
        self.robot_worker = RobotWorker(self.state)
        return make_app(self.state, self.robot_worker)

    def test_calib_overlay_api(self) -> None:
        """Querying and toggling video feed overlay between tabs."""
        res = self.fetch("/api/calib/overlay")
        self.assertEqual(res.code, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertEqual(data.get("overlay_mode"), "station")

        # Switch to camera calib
        res = self.fetch("/api/calib/overlay", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"tab": "camera-calib"}))
        self.assertEqual(res.code, 200)
        self.assertEqual(self.state.active_overlay_mode, "camera_calib")

        # Switch to hand-eye calib
        res = self.fetch("/api/calib/overlay", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"tab": "handeye-calib"}))
        self.assertEqual(res.code, 200)
        self.assertEqual(self.state.active_overlay_mode, "hand_eye_calib")

        # Switch back to station
        res = self.fetch("/api/calib/overlay", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"tab": "station"}))
        self.assertEqual(res.code, 200)
        self.assertEqual(self.state.active_overlay_mode, "station")

    def test_camera_calib_api_lifecycle(self) -> None:
        """Full lifecycle of camera intrinsics calibration: capture, delete, calculate, save, apply, clear."""
        # Initial status
        res = self.fetch("/api/calib/camera")
        self.assertEqual(res.code, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertEqual(data["num_samples"], 0)
        self.assertFalse(data["calculated"])

        # Capture 3 samples (dry-run generates synthetic corners)
        for i in range(3):
            res = self.fetch("/api/calib/camera", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "capture"}))
            self.assertEqual(res.code, 200)
            cdata = json.loads(res.body.decode("utf-8"))
            self.assertTrue(cdata["success"])
            self.assertEqual(cdata["count"], i + 1)

        self.assertEqual(len(self.state.camera_calib_samples), 3)

        # Delete sample at index 0
        res = self.fetch("/api/calib/camera", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "delete_sample", "index": 0}))
        self.assertEqual(res.code, 200)
        self.assertEqual(len(self.state.camera_calib_samples), 2)

        # Capture another sample so we have >= 3 for calibration
        res = self.fetch("/api/calib/camera", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "capture"}))
        self.assertEqual(res.code, 200)

        # Calculate intrinsics
        res = self.fetch("/api/calib/camera", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "calculate"}))
        self.assertEqual(res.code, 200)
        calc_data = json.loads(res.body.decode("utf-8"))
        self.assertTrue(calc_data["success"])
        self.assertIn("rms", calc_data)
        self.assertIn("K", calc_data)
        self.assertIn("D", calc_data)

        # Save to .npz
        test_filename = "test_intrinsics_calib.npz"
        res = self.fetch("/api/calib/camera", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "save", "filename": test_filename}))
        self.assertEqual(res.code, 200)
        saved_data = json.loads(res.body.decode("utf-8"))
        self.assertTrue(saved_data["success"])
        saved_file = Path(saved_data["path"])
        self.assertTrue(saved_file.exists())
        saved_file.unlink(missing_ok=True)  # Clean up

        # Apply to configuration
        res = self.fetch("/api/calib/camera", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "apply", "filename": test_filename}))
        self.assertEqual(res.code, 200)
        self.assertIn("test_intrinsics_calib.npz", self.state.cfg["camera"]["intrinsics_file"])

        # Clear samples
        res = self.fetch("/api/calib/camera", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "clear"}))
        self.assertEqual(res.code, 200)
        self.assertEqual(len(self.state.camera_calib_samples), 0)
        self.assertIsNone(self.state.camera_calib_K)

        # Revert config to original
        self.fetch("/api/calib/camera", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "apply", "filename": "intrinsics_Nov08_Focus_0.npz"}))

    def test_handeye_calib_api_lifecycle(self) -> None:
        """Full lifecycle of hand-eye calibration: set_mode, manual capture, calculate, save, apply, clear."""
        # Initial status
        res = self.fetch("/api/calib/handeye")
        self.assertEqual(res.code, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertEqual(data["mode"], "auto")
        self.assertEqual(data["num_samples"], 0)

        # Switch mode to manual
        res = self.fetch("/api/calib/handeye", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "set_mode", "mode": "manual"}))
        self.assertEqual(res.code, 200)
        self.assertEqual(self.state.handeye_calib_mode, "manual")

        # Capture 3 manual samples (dry-run generates synthetic marker and arm poses)
        for i in range(3):
            # Give slightly varied TCP and marker poses
            self.state.handeye_current_marker_pose = np.eye(4, dtype=np.float64)
            self.state.handeye_current_marker_pose[:3, 3] = [0.01 * i, 0.02 * i, 0.40 + 0.05 * i]
            res = self.fetch("/api/calib/handeye", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "capture_manual_sample"}))
            self.assertEqual(res.code, 200)
            cdata = json.loads(res.body.decode("utf-8"))
            self.assertTrue(cdata["success"])
            self.assertEqual(cdata["count"], i + 1)

        self.assertEqual(len(self.state.handeye_samples), 3)

        # Delete sample at index 0
        res = self.fetch("/api/calib/handeye", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "delete_sample", "index": 0}))
        self.assertEqual(res.code, 200)
        self.assertEqual(len(self.state.handeye_samples), 2)

        # Capture another sample so we have >= 3 for calibration
        self.state.handeye_current_marker_pose = np.eye(4, dtype=np.float64)
        self.state.handeye_current_marker_pose[:3, 3] = [0.05, -0.02, 0.50]
        res = self.fetch("/api/calib/handeye", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "capture_manual_sample"}))
        self.assertEqual(res.code, 200)

        # Calculate hand-eye matrix
        res = self.fetch("/api/calib/handeye", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "calculate", "method": "TSAI"}))
        self.assertEqual(res.code, 200)
        calc_data = json.loads(res.body.decode("utf-8"))
        self.assertTrue(calc_data["success"])
        self.assertIn("T", calc_data)
        self.assertIn("translation", calc_data)
        self.assertIn("rpy_deg", calc_data)
        self.assertEqual(calc_data["method"], "TSAI")

        # Save to .npz
        test_filename = "test_hand_eye_calib.npz"
        res = self.fetch("/api/calib/handeye", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "save", "filename": test_filename}))
        self.assertEqual(res.code, 200)
        saved_data = json.loads(res.body.decode("utf-8"))
        self.assertTrue(saved_data["success"])
        saved_file = Path(saved_data["path"])
        self.assertTrue(saved_file.exists())
        saved_file.unlink(missing_ok=True)  # Clean up

        # Apply to configuration
        res = self.fetch("/api/calib/handeye", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "apply", "filename": test_filename}))
        self.assertEqual(res.code, 200)
        self.assertIn("test_hand_eye_calib.npz", self.state.cfg["calibration"]["hand_eye_file"])

        # Clear samples
        res = self.fetch("/api/calib/handeye", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "clear"}))
        self.assertEqual(res.code, 200)
        self.assertEqual(len(self.state.handeye_samples), 0)
        self.assertIsNone(self.state.handeye_calculated_T)

        # Revert config to original
        self.fetch("/api/calib/handeye", method="POST", headers={"Content-Type": "application/json"}, body=json.dumps({"action": "apply", "filename": "hand_eye_test_manually_focus0_nov08.npz"}))

    def test_calibration_html_tabs_elements(self) -> None:
        """Verify UI elements for both calibration tabs exist in INDEX_HTML."""
        res = self.fetch("/")
        self.assertEqual(res.code, 200)
        body = res.body.decode("utf-8")

        # Settings Navigation & Subtabs
        self.assertIn("Settings", body)
        self.assertIn("switchTab('settings')", body)
        # Main nav bar must not have separate standalone tab buttons for the consolidated tasks
        nav_tabs_html = body[body.find('<div class="nav-tabs">'):body.find('</div>', body.find('<div class="nav-tabs">'))]
        self.assertNotIn("switchTab('camera-calib')", nav_tabs_html)
        self.assertNotIn("switchTab('handeye-calib')", nav_tabs_html)
        self.assertNotIn("switchTab('config')", nav_tabs_html)

        self.assertIn('class="settings-subtabs-bar"', body)
        self.assertIn('id="subtab-btn-config"', body)
        self.assertIn('id="subtab-btn-camera-calib"', body)
        self.assertIn('id="subtab-btn-handeye-calib"', body)
        self.assertIn("switchSettingsSubtab", body)

        # Subtasks order must be: 1) config, 2) camera-calib, 3) handeye-calib
        idx_btn_cfg = body.find('id="subtab-btn-config"')
        idx_btn_cam = body.find('id="subtab-btn-camera-calib"')
        idx_btn_he = body.find('id="subtab-btn-handeye-calib"')
        self.assertTrue(idx_btn_cfg < idx_btn_cam < idx_btn_he)

        # No duplicate DOM IDs
        self.assertEqual(body.count('id="tab-config"'), 1)
        self.assertEqual(body.count('id="tab-camera-calib"'), 1)
        self.assertEqual(body.count('id="tab-handeye-calib"'), 1)

        # Subpanel order must also be: 1) tab-config (active), 2) tab-camera-calib, 3) tab-handeye-calib
        idx_panel_cfg = body.find('id="tab-config"')
        idx_panel_cam = body.find('id="tab-camera-calib"')
        idx_panel_he = body.find('id="tab-handeye-calib"')
        self.assertTrue(idx_panel_cfg < idx_panel_cam < idx_panel_he)

        # Subtab labels
        self.assertIn("Configuration File", body)
        self.assertIn("Camera Calibration", body)
        self.assertIn("Hand-Eye Calibration", body)

        # Camera Calib Tab elements
        self.assertIn('id="tab-camera-calib"', body)
        self.assertIn('id="cam-calib-stream-card"', body)
        self.assertIn('id="cam-calib-corners-badge"', body)
        self.assertIn('id="btn-cam-calib-capture"', body)
        self.assertIn('id="cam-calib-samples-container"', body)
        self.assertIn('id="btn-cam-calib-calculate"', body)
        self.assertIn('id="cam-calib-results-panel"', body)
        self.assertIn('id="cam-calib-k-matrix"', body)
        self.assertIn("captureCameraSample", body)
        self.assertIn("calculateCameraIntrinsics", body)
        self.assertIn("saveCameraCalibToDisk", body)
        self.assertIn("applyCameraCalibToActive", body)

        # Hand-Eye Calib Tab elements
        self.assertIn('id="tab-handeye-calib"', body)
        self.assertIn('id="handeye-mode-selector"', body)
        self.assertIn('id="btn-handeye-mode-auto"', body)
        self.assertIn('id="btn-handeye-mode-manual"', body)
        self.assertIn('id="handeye-marker-badge"', body)
        self.assertIn('id="handeye-samples-count-badge"', body)
        self.assertIn('id="handeye-stream-card"', body)
        self.assertIn('id="handeye-panel-auto"', body)
        self.assertIn('id="btn-handeye-auto-start"', body)
        self.assertIn('id="handeye-panel-manual"', body)
        self.assertIn('id="btn-handeye-manual-toggle"', body)
        self.assertIn('id="btn-handeye-manual-capture"', body)
        self.assertIn('id="handeye-solver-method"', body)
        self.assertIn('id="btn-handeye-calculate"', body)
        self.assertIn('id="handeye-results-panel"', body)
        self.assertIn('id="handeye-t-matrix"', body)
        self.assertIn("startHandEyeAuto", body)
        self.assertIn("toggleHandEyeAutoPause", body)
        self.assertIn("stopHandEyeAuto", body)
        self.assertIn("calculateHandEyeTransformation", body)
        self.assertIn("saveHandEyeToDisk", body)
        self.assertIn("applyHandEyeToActive", body)

        # Settings UI Gravity Compensation fields
        self.assertIn('id="cfg-gc-payload-kg"', body)
        self.assertIn('id="cfg-gc-vel-lock"', body)
        for j in range(1, 7):
            self.assertIn(f'id="cfg-gc-tau-scale-{j}"', body)

    def test_gravity_comp_settings_api_and_live_hot_reload(self) -> None:
        """GET/POST /api/config persists payload_mass_kg & tau_scale and hot-updates active GC controller."""
        orig_cfg = self.state.cfg_path.read_text(encoding="utf-8")
        orig_wps = self.state.waypoints_cfg_path.read_text(encoding="utf-8")
        orig_gc = self.state.gravity_controller
        try:
            mock_gc = unittest.mock.MagicMock()
            self.state.gravity_controller = mock_gc

            res_get = self.fetch("/api/config")
            self.assertEqual(res_get.code, 200)
            cfg_data = json.loads(res_get.body.decode("utf-8"))
            gc_sec = cfg_data.get("robot", {}).get("gravity_compensation", {})
            self.assertAlmostEqual(gc_sec.get("payload_mass_kg"), 0.05, places=3)
            self.assertTrue(gc_sec.get("enabled_velocity_lock"))
            self.assertEqual(len(gc_sec.get("tau_scale", [])), 6)

            res_post = self.fetch(
                "/api/config",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({
                    "robot": {
                        "gravity_compensation": {
                            "payload_mass_kg": 0.085,
                            "enabled_velocity_lock": False,
                            "tau_scale": [1.0, 1.0, 0.95, 0.9, 1.0, 1.0],
                        }
                    }
                }),
            )
            self.assertEqual(res_post.code, 200)
            mock_gc.update_tuning.assert_called_once_with(
                payload_mass_kg=0.085,
                tau_scale=[1.0, 1.0, 0.95, 0.9, 1.0, 1.0],
                enabled_velocity_lock=False,
            )

            res_get2 = self.fetch("/api/config")
            cfg_data2 = json.loads(res_get2.body.decode("utf-8"))
            gc_sec2 = cfg_data2["robot"]["gravity_compensation"]
            self.assertAlmostEqual(gc_sec2["payload_mass_kg"], 0.085, places=4)
            self.assertFalse(gc_sec2["enabled_velocity_lock"])
            self.assertEqual(gc_sec2["tau_scale"], [1.0, 1.0, 0.95, 0.9, 1.0, 1.0])
        finally:
            self.state.gravity_controller = orig_gc
            self.state.cfg_path.write_text(orig_cfg, encoding="utf-8")
            self.state.waypoints_cfg_path.write_text(orig_wps, encoding="utf-8")
            self.state.reload_config()

    def test_index_html_javascript_syntax_validity(self) -> None:
        """Verify embedded JavaScript and inline handlers in INDEX_HTML are valid without syntax errors."""
        import glob
        import shutil
        import subprocess
        import tempfile

        res = self.fetch("/")
        self.assertEqual(res.code, 200)
        body = res.body.decode("utf-8")
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", body, re.DOTALL)
        self.assertGreaterEqual(len(scripts), 1)
        js_code = "\n".join(scripts)

        node_bin = shutil.which("node")
        if not node_bin:
            candidates = sorted(glob.glob(str(Path.home() / ".nvm/versions/node/*/bin/node")))
            if candidates:
                node_bin = candidates[-1]
        self.assertIsNotNone(node_bin, "Node.js binary is required to validate embedded JavaScript syntax")

        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(js_code)
            tf_path = tf.name
        try:
            proc = subprocess.run([node_bin, "-c", tf_path], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"JavaScript syntax error in INDEX_HTML: {proc.stderr}")
        finally:
            Path(tf_path).unlink(missing_ok=True)

        # Verify critical UI handler functions exist in script and HTML div tags balance cleanly
        html_before_script = body.split("<script")[0]
        self.assertEqual(
            len(re.findall(r"<div\b", html_before_script)),
            len(re.findall(r"</div>", html_before_script)),
            "Unbalanced <div> tags in INDEX_HTML markup",
        )
        for fn_name in (
            "switchTab",
            "switchSettingsSubtab",
            "toggleWpForceField",
            "toggleFixedWpForceField",
            "toggleTeachForceField",
            "useTeachJ7OpenWidth",
            "updateTeachStagedOpenWidth",
            "loadRackPicking",
            "scanRackMarker",
            "startRackExecution",
            "stepRackExecution",
        ):
            self.assertRegex(js_code, rf"\bfunction\s+{re.escape(fn_name)}\s*\(")

        # Keep template and script comfortably below 500 KiB diff-preview truncation limit
        self.assertLess((PROJECT_ROOT / "scripts" / "web_grasp_gui.py").stat().st_size, 512000)
        self.assertLess((PROJECT_ROOT / "scripts" / "web_grasp_gui.html").stat().st_size, 512000)

    def test_benchmark_recorder_api_queue_all_and_execution_logging_isolation(self) -> None:
        """Verify Queue All, custom Area ID, /api/benchmark exclude/undo, CSV export, and non-crashing log errors."""
        import tempfile
        from utils.benchmark_utils import BenchmarkRecorder, TRIAL_COLUMNS, _read_csv_rows

        with tempfile.TemporaryDirectory() as tmpdir:
            orig_bench = self.state.benchmark
            try:
                self.state.benchmark = BenchmarkRecorder(Path(tmpdir), dry_run=True)

                # 1. HTML contains free-text area input and exclude/undo controls
                html = self.fetch("/").body.decode("utf-8")
                self.assertIn('id="bench-area-id"', html)
                self.assertIn('id="btn-queue-all"', html)
                self.assertIn('id="btn-bench-exclude-batch"', html)
                self.assertIn('id="btn-bench-undo-batch"', html)

                # 2. Configure custom Area ID & arm
                res_cfg = self.fetch(
                    "/api/benchmark",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({
                        "action": "configure",
                        "armed": True,
                        "area_id": "custom_rack_nw",
                        "expected_tubes": 3,
                        "target_batches": 30,
                    }),
                )
                self.assertEqual(res_cfg.code, 200)
                cfg_json = json.loads(res_cfg.body.decode("utf-8"))
                self.assertTrue(cfg_json["armed"])
                self.assertEqual(cfg_json["area_id"], "custom_rack_nw")

                # 3. Populate 2 synthetic detected tubes & click Queue All (#1..N)
                self.state.detected_tubes = [
                    {
                        "id": 1, "class_name": "tube", "conf": 0.92,
                        "bbox_xyxy": [10, 20, 40, 80], "center_px": [25, 50],
                        "position_cam": [0.0, 0.0, 0.3], "jaw_width_m": 0.018,
                        "p_base": np.array([0.35, -0.04, 0.17]),
                    },
                    {
                        "id": 2, "class_name": "tube", "conf": 0.88,
                        "bbox_xyxy": [80, 20, 110, 80], "center_px": [95, 50],
                        "position_cam": [0.0, 0.05, 0.3], "jaw_width_m": 0.018,
                        "p_base": np.array([0.35, 0.04, 0.17]),
                    },
                ]
                self.state.last_yolo_ms = 11.2
                self.state.last_rayplane_ms = 0.35

                res_q = self.fetch(
                    "/api/queue",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"action": "add_all"}),
                )
                self.assertEqual(res_q.code, 200)
                self.assertEqual(json.loads(res_q.body.decode("utf-8"))["added"], 2)

                # 4. Run simulated queue -> should log 2 tube rows + 1 MISS_DETECT (detected=2 < expected=3)
                self.state.dry_run = True
                self.state.robot_enabled = True
                worker = RobotWorker(self.state)
                with patch("scripts.web_grasp_gui._move_ready", return_value=None):
                    worker._execute_queue()

                rows = _read_csv_rows(self.state.benchmark.trials_path, TRIAL_COLUMNS)
                self.assertEqual(len(rows), 3)
                self.assertEqual([r["outcome"] for r in rows], ["SUCCESS", "SUCCESS", "MISS_DETECT"])
                self.assertEqual(self.state.benchmark.get_status_summary()["area_counts"]["custom_rack_nw"], 1)
                batch_id = rows[0]["batch_id"]

                # 5. Exclude batch via API -> counter decrements 1 -> 0; restore -> returns to 1; undo -> deleted
                res_ex = self.fetch(
                    "/api/benchmark",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"action": "exclude_batch", "batch_id": batch_id, "excluded": True}),
                )
                self.assertEqual(json.loads(res_ex.body.decode("utf-8"))["area_counts"]["custom_rack_nw"], 0)

                res_re = self.fetch(
                    "/api/benchmark",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"action": "exclude_batch", "batch_id": batch_id, "excluded": False}),
                )
                self.assertEqual(json.loads(res_re.body.decode("utf-8"))["area_counts"]["custom_rack_nw"], 1)

                res_csv = self.fetch("/api/benchmark/export")
                self.assertEqual(res_csv.code, 200)
                self.assertIn("custom_rack_nw", res_csv.body.decode("utf-8"))

                res_undo = self.fetch(
                    "/api/benchmark",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"action": "undo_last_batch", "batch_id": batch_id}),
                )
                self.assertEqual(json.loads(res_undo.body.decode("utf-8"))["total_valid_batches"], 0)

                # 6. Fault isolation: disk write failure in record_trial MUST NOT crash _execute_queue
                self.state.add_all_to_queue()
                with patch.object(self.state.benchmark, "record_trial", side_effect=OSError("disk full")), \
                     patch("scripts.web_grasp_gui._move_ready", return_value=None):
                    worker._execute_queue()
                self.assertEqual(len(self.state.queue), 0)
                self.assertTrue(any("Failed to log tube trial" in l["text"] for l in self.state.logs))
            finally:
                self.state.benchmark = orig_bench
                self.state.queue.clear()
                self.state.detected_tubes.clear()

    def test_teach_and_waypoint_editor_custom_gripper_force(self) -> None:
        """Teach & Record and Waypoint Editor support custom gripper_force, commit cleanly, and pass it in CV queue execution."""
        html = self.fetch("/").body.decode("utf-8")
        for marker in (
            'id="teach-record-force"',
            'id="app-force"',
            'id="ret-force"',
            'id="edit-wp-force"',
            "toggleTeachForceField",
            "updateTeachStagedForce",
            "toggleWpForceField",
        ):
            self.assertIn(marker, html)

        orig_wps_text = self.state.waypoints_cfg_path.read_text(encoding="utf-8")
        orig_app = copy.deepcopy(self.state.approach_waypoints)
        orig_ret = copy.deepcopy(self.state.retreat_waypoints)
        orig_fix = copy.deepcopy(self.state.fixed_waypoints)
        orig_staged = copy.deepcopy(self.state.staged_waypoints)
        orig_ctrl = self.state.controller
        orig_driver = self.state.grasp_driver
        orig_dry = self.state.dry_run
        try:
            with self.state.lock:
                self.state.staged_waypoints.clear()

            # 1. Stage in Teach with custom closing force 0.75 Nm
            res_add = self.fetch(
                "/api/teach/stage",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "stage_add", "mode": "joints", "duration": 2.0, "gripper": "close", "gripper_force": 0.75}),
            )
            self.assertEqual(res_add.code, 200)
            staged = json.loads(res_add.body.decode("utf-8"))["staged_waypoints"]
            self.assertEqual(staged[0]["gripper_force"], 0.75)

            # 2. Inline stage_update updates and clamps force cleanly
            res_upd = self.fetch(
                "/api/teach/stage",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "stage_update", "index": 0, "gripper_force": 0.65}),
            )
            self.assertEqual(res_upd.code, 200)
            self.assertEqual(json.loads(res_upd.body.decode("utf-8"))["staged_waypoints"][0]["gripper_force"], 0.65)

            # 3. Commit to retreat, approach, and fixed_sequence preserves 0.65 (not fixed 1.2)
            for target in ("retreat", "fixed_sequence"):
                res_commit = self.fetch(
                    "/api/teach/commit",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"action": "commit", "target": target}),
                )
                self.assertEqual(res_commit.code, 200)
                self.assertTrue(json.loads(res_commit.body.decode("utf-8"))["success"])
            self.assertEqual(self.state.retreat_waypoints[-1]["gripper_force"], 0.65)
            self.assertEqual(self.state.fixed_waypoints[-1]["gripper_force"], 0.65)

            # 4. WaypointsApiHandler preserves force for 'close' and strips for 'open'
            res_wp = self.fetch(
                "/api/waypoints",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({
                    "approach": [{"dx": 0.0, "dy": 0.0, "dz": 0.05, "duration": 1.0, "gripper": "close", "gripper_force": 0.55}],
                    "retreat": [{"dx": 0.0, "dy": 0.0, "dz": 0.1, "duration": 1.0, "gripper": "open", "gripper_force": 0.9}],
                    "save_to_disk": False,
                }),
            )
            self.assertEqual(res_wp.code, 200)
            self.assertEqual(self.state.approach_waypoints[0]["gripper_force"], 0.55)
            self.assertNotIn("gripper_force", self.state.retreat_waypoints[0])

            # 5. CV _execute_queue passes custom Approach gripper_force=0.55 to GraspDriver.grasp
            mock_ctrl = Mock()
            mock_ctrl.move_to_traj.return_value = True
            mock_driver = Mock()
            mock_driver.grasp.return_value = True
            mock_driver.get_gripper_distance_m.return_value = 0.028
            self.state.dry_run = False
            self.state.robot_enabled = True
            self.state.controller = mock_ctrl
            self.state.grasp_driver = mock_driver
            self.state.detected_tubes = [{
                "id": 1, "class_name": "falcon tube", "conf": 0.9, "bbox_xyxy": [100, 100, 140, 180],
                "p_base": np.array([0.35, 0.0, 0.17]), "position_cam": np.array([0.0, 0.0, 0.3]),
                "jaw_width_m": 0.03, "center_px": (120, 140),
            }]
            self.state.queue.clear()
            self.state.add_to_queue(1)
            worker = RobotWorker(self.state)
            with patch("scripts.web_grasp_gui._wait_motion", return_value=None), \
                 patch("scripts.web_grasp_gui._move_ready", return_value=None):
                worker._execute_queue()
            force_calls = [c.kwargs.get("force") for c in mock_driver.grasp.call_args_list]
            self.assertIn(0.55, force_calls)
        finally:
            self.state.waypoints_cfg_path.write_text(orig_wps_text, encoding="utf-8")
            self.state.approach_waypoints = orig_app
            self.state.retreat_waypoints = orig_ret
            self.state.fixed_waypoints = orig_fix
            self.state.staged_waypoints = orig_staged
            self.state.controller = orig_ctrl
            self.state.grasp_driver = orig_driver
            self.state.dry_run = orig_dry
            self.state.queue.clear()
            self.state.detected_tubes.clear()

    def test_custom_gripper_open_width_across_teach_fixed_and_waypoints(self) -> None:
        """Teach & Record, Fixed Motion, and CV Approach/Retreat support custom open width while CV Ready stays 0.055m."""
        from types import SimpleNamespace
        from scripts.fixed_path_grasp import (
            GRIPPER_READY_OPEN_M as cli_ready_open_m,
            _handle_waypoint_gripper as cli_handle_waypoint_gripper,
        )

        # 0. HTML/JS markers rendered
        res_html = self.fetch("/")
        self.assertEqual(res_html.code, 200)
        html = res_html.body.decode("utf-8")
        for marker in (
            'id="teach-record-open-mm"',
            'id="fixed-wp-open-mm"',
            'id="app-open-mm"',
            'id="ret-open-mm"',
            'id="edit-wp-open-mm"',
            'id="edit-fixed-wp-open-mm"',
            "updateTeachStagedOpenWidth",
            "useTeachJ7OpenWidth",
        ):
            self.assertIn(marker, html)

        orig_wps_text = self.state.waypoints_cfg_path.read_text(encoding="utf-8")
        orig_app = list(self.state.approach_waypoints)
        orig_ret = list(self.state.retreat_waypoints)
        orig_fix = list(self.state.fixed_waypoints)
        orig_staged = list(self.state.staged_waypoints)
        orig_ctrl = self.state.controller
        orig_driver = self.state.grasp_driver
        orig_dry = self.state.dry_run
        orig_enabled = self.state.robot_enabled
        orig_ready_open_m = self.state.gripper_ready_open_m

        try:
            self.state.gripper_ready_open_m = 0.055
            self.state.staged_waypoints.clear()

            # 1. Teach stage_add with custom open width (88 mm -> 0.088 m)
            res_add = self.fetch(
                "/api/teach/stage",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({
                    "action": "stage_add",
                    "mode": "joints",
                    "duration": 2.0,
                    "gripper": "open",
                    "gripper_open_m": 0.088,
                }),
            )
            self.assertEqual(res_add.code, 200)
            staged = json.loads(res_add.body.decode("utf-8"))["staged_waypoints"]
            self.assertAlmostEqual(staged[0]["gripper_open_m"], 0.088, places=4)

            # 2. Inline stage_update clamps >0.096 and updates cleanly to 0.072 m
            res_clamp = self.fetch(
                "/api/teach/stage",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "stage_update", "index": 0, "gripper_open_m": 0.25}),
            )
            self.assertEqual(res_clamp.code, 200)
            self.assertAlmostEqual(
                json.loads(res_clamp.body.decode("utf-8"))["staged_waypoints"][0]["gripper_open_m"],
                0.096,
                places=4,
            )
            res_upd = self.fetch(
                "/api/teach/stage",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "stage_update", "index": 0, "gripper_open_m": 0.072}),
            )
            self.assertEqual(res_upd.code, 200)
            self.assertAlmostEqual(
                json.loads(res_upd.body.decode("utf-8"))["staged_waypoints"][0]["gripper_open_m"],
                0.072,
                places=4,
            )

            # 3. Commit from Teach -> CV retreat (and fixed_sequence) preserves gripper_open_m=0.072
            for target in ("retreat", "fixed_sequence"):
                res_commit = self.fetch(
                    "/api/teach/commit",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"action": "commit", "target": target}),
                )
                self.assertEqual(res_commit.code, 200)
                self.assertTrue(json.loads(res_commit.body.decode("utf-8"))["success"])
            self.assertAlmostEqual(self.state.retreat_waypoints[-1]["gripper_open_m"], 0.072, places=4)
            self.assertAlmostEqual(self.state.fixed_waypoints[-1]["gripper_open_m"], 0.072, places=4)

            # 4. WaypointsApiHandler preserves gripper_open_m on 'open', strips on 'close'
            teach_retreat_wp = dict(self.state.retreat_waypoints[-1])
            res_wp = self.fetch(
                "/api/waypoints",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({
                    "approach": [{"dx": 0.0, "dy": 0.0, "dz": 0.05, "duration": 1.0, "gripper": "open", "gripper_open_m": 0.082}],
                    "retreat": [
                        teach_retreat_wp,
                        {"dx": 0.0, "dy": 0.0, "dz": 0.1, "duration": 1.0, "gripper": "close", "gripper_force": 0.9, "gripper_open_m": 0.04},
                    ],
                    "fixed_sequence": [
                        {"joints": [0.0, -0.5, -0.7, 0.2, 0.5, 0.0], "duration": 0.1, "gripper": "open", "gripper_open_m": 0.091},
                        {"joints": [0.0, -0.6, -0.8, 0.2, 0.6, 0.0], "duration": 0.1, "gripper": "open"},
                    ],
                    "save_to_disk": False,
                }),
            )
            self.assertEqual(res_wp.code, 200)
            self.assertAlmostEqual(self.state.approach_waypoints[0]["gripper_open_m"], 0.082, places=4)
            self.assertAlmostEqual(self.state.retreat_waypoints[0]["gripper_open_m"], 0.072, places=4)
            self.assertNotIn("gripper_open_m", self.state.retreat_waypoints[1])
            self.assertAlmostEqual(self.state.fixed_waypoints[0]["gripper_open_m"], 0.091, places=4)
            self.assertIsNone(self.state.fixed_waypoints[1]["gripper_open_m"])

            # 5. CV _execute_queue executes custom Approach (0.082m) + Teach-committed Retreat (0.072m)
            #    while Ready Pose still opens to gripper_ready_open_m=0.055m
            mock_ctrl = Mock()
            mock_ctrl.move_to_traj.return_value = True
            mock_driver = Mock()
            mock_driver.grasp.return_value = True
            mock_driver.get_gripper_distance_m.return_value = 0.028
            self.state.dry_run = False
            self.state.robot_enabled = True
            self.state.controller = mock_ctrl
            self.state.grasp_driver = mock_driver
            self.state.detected_tubes = [{
                "id": 1, "class_name": "falcon tube", "conf": 0.9, "bbox_xyxy": [100, 100, 140, 180],
                "p_base": np.array([0.35, 0.0, 0.17]), "position_cam": np.array([0.0, 0.0, 0.3]),
                "jaw_width_m": 0.03, "center_px": (120, 140),
            }]
            self.state.queue.clear()
            self.state.add_to_queue(1)
            worker = RobotWorker(self.state)
            with patch("scripts.web_grasp_gui._wait_motion", return_value=None):
                worker._execute_queue()

            cv_open_widths = [c.kwargs.get("distance_m") for c in mock_driver.open_gripper.call_args_list]
            self.assertEqual(cv_open_widths, [0.082, 0.072, 0.055])

            # 6. Fixed Motion _execute_fixed_sequence uses 0.091m for WP #1 and falls back to 0.055m for WP #2
            q_buf = np.zeros(6, dtype=np.float64)
            fixed_ctrl = SimpleNamespace(
                _n=6, _dt=0.01, _running=True, _q_target=q_buf, _traj=[], _moving=False,
                _send_thread=None, _stop_send=threading.Event(),
                safe_home=Mock(return_value=True),
                rebotarm=SimpleNamespace(get_state=lambda: (q_buf.copy(), np.zeros(6), np.zeros(6))),
            )
            fixed_driver = Mock()
            self.state.controller = fixed_ctrl
            self.state.grasp_driver = fixed_driver
            with patch("scripts.web_grasp_gui._wait_motion", wraps=lambda c, d, abort_event=None: c._send_thread.join(timeout=2.0)):
                worker._execute_fixed_sequence({"mode": "single"})
            fixed_open_widths = [c.kwargs.get("distance_m") for c in fixed_driver.open_gripper.call_args_list]
            self.assertEqual(fixed_open_widths, [0.091, 0.055])

            # 7. CLI helper in fixed_path_grasp.py also honors gripper_open_m
            cli_driver = Mock()
            cli_handle_waypoint_gripper(cli_driver, "open", gripper_open_m=0.078)
            cli_handle_waypoint_gripper(cli_driver, "open")
            cli_widths = [c.kwargs.get("distance_m") for c in cli_driver.open_gripper.call_args_list]
            self.assertEqual(cli_widths[0], 0.078)
            self.assertAlmostEqual(cli_widths[1], cli_ready_open_m, places=4)
        finally:
            self.state.waypoints_cfg_path.write_text(orig_wps_text, encoding="utf-8")
            self.state.approach_waypoints = orig_app
            self.state.retreat_waypoints = orig_ret
            self.state.fixed_waypoints = orig_fix
            self.state.staged_waypoints = orig_staged
            self.state.controller = orig_ctrl
            self.state.grasp_driver = orig_driver
            self.state.dry_run = orig_dry
            self.state.robot_enabled = orig_enabled
            self.state.gripper_ready_open_m = orig_ready_open_m
            self.state.queue.clear()
            self.state.detected_tubes.clear()

    def test_rack_picking_option_b_apis_execution_and_edge_cases(self) -> None:
        """Full end-to-end tests and edge cases for AprilTag 36h11 Option B Rack Picking."""
        from types import SimpleNamespace
        from calibration.aruco_pose import MarkerPose
        from scripts.web_grasp_gui import (
            _default_rack_picking_config,
            _sanitize_rack_picking_config,
            _compute_rack_floor_plan,
        )

        # 0. HTML markers and overlay switching
        res_html = self.fetch("/")
        self.assertEqual(res_html.code, 200)
        html = res_html.body.decode("utf-8")
        for marker in (
            'id="tab-rack-picking"',
            'id="rack-dx-pre"',
            'id="rack-slide-x"',
            'id="rack-lift-z"',
            'id="rack-dur-lift"',
            'id="rack-floors-list"',
            'id="rack-post-retreat-list"',
            'id="btn-export-teach-rack"',
            'id="btn-rack-safe-home"',
            'id="btn-rack-safe-home" class="btn-main btn-home" style="padding:10px 14px; font-weight:700;" onclick="safeHome()"',
        ):
            self.assertIn(marker, html)

        res_ov = self.fetch(
            "/api/calib/overlay",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"tab": "rack-picking"}),
        )
        self.assertEqual(res_ov.code, 200)
        self.assertEqual(json.loads(res_ov.body.decode("utf-8"))["overlay_mode"], "rack_picking")

        orig_wps_text = self.state.waypoints_cfg_path.read_text(encoding="utf-8")
        orig_rack = copy.deepcopy(self.state.rack_picking)
        orig_ctrl = self.state.controller
        orig_driver = self.state.grasp_driver
        orig_dry = self.state.dry_run
        orig_enabled = self.state.robot_enabled
        orig_he = self.state.T_hand_eye
        orig_marker_det = self.state.rack_marker_detected
        orig_marker_xyz = self.state.rack_marker_xyz
        orig_floors_plan = self.state.rack_computed_floors
        orig_staged = list(self.state.staged_waypoints)
        orig_ready_open_m = self.state.gripper_ready_open_m

        try:
            # 1. Defaults & sanitization edge cases (NaN/clamping/legacy YAML without rack_picking)
            defs = _default_rack_picking_config(self.state.cfg)
            self.assertEqual(defs["marker"]["dict_id"], 20)
            self.assertEqual(defs["marker"]["marker_id"], 0)
            self.assertEqual(defs["marker"]["size_m"], 0.020)
            self.assertEqual(defs["offsets"]["lift_z_m"], 0.005)
            self.assertEqual(defs["durations"]["lift_z_s"], 0.8)
            self.assertEqual(defs["approach_rpy"], {"roll": 0.0, "pitch": 0.0, "yaw": 0.0})

            san = _sanitize_rack_picking_config({
                "marker": {"dict_id": "bad", "marker_id": -5, "size_m": 9.9, "avg_frames": 999},
                "gripper": {"open_m": 0.5, "close_force_nm": 99.0},
                "offsets": {"dx_pre_m": float("nan"), "dy_m": 0.01, "slide_x_m": 0.9, "lift_z_m": -0.02},
                "durations": {"lift_z_s": 0.05},
                "floors": [{"name": "F1", "dz_m": float("nan"), "enabled": True}],
            }, cfg=self.state.cfg)
            self.assertEqual(san["marker"]["marker_id"], 0)
            self.assertEqual(san["marker"]["size_m"], 0.30)
            self.assertEqual(san["marker"]["avg_frames"], 30)
            self.assertEqual(san["gripper"]["open_m"], 0.096)
            self.assertEqual(san["gripper"]["close_force_nm"], 2.0)
            self.assertEqual(san["offsets"]["slide_x_m"], 0.25)
            self.assertEqual(san["offsets"]["lift_z_m"], 0.0)
            self.assertEqual(san["durations"]["lift_z_s"], 0.2)
            san_max = _sanitize_rack_picking_config({
                "offsets": {"lift_z_m": 0.25},
                "durations": {"lift_z_s": float("nan")},
            }, cfg=self.state.cfg)
            self.assertEqual(san_max["offsets"]["lift_z_m"], 0.080)
            self.assertEqual(san_max["durations"]["lift_z_s"], 0.8)
            self.assertTrue(math.isfinite(san["offsets"]["dx_pre_m"]))
            self.assertTrue(math.isfinite(san["floors"][0]["dz_m"]))

            # Legacy waypoints.yaml without rack_picking loads cleanly and keeps Visual Grasping ready_open_m
            wps_doc = yaml.safe_load(orig_wps_text) or {}
            # Verify legacy rack_picking without lift_z_m keeps existing calibrated keys intact
            if isinstance(wps_doc.get("rack_picking"), dict):
                legacy_rack = copy.deepcopy(wps_doc["rack_picking"])
                legacy_rack.get("offsets", {}).pop("lift_z_m", None)
                legacy_rack.get("durations", {}).pop("lift_z_s", None)
                migrated_rack = _sanitize_rack_picking_config(legacy_rack, cfg=self.state.cfg)
                self.assertEqual(migrated_rack["offsets"]["lift_z_m"], 0.005)
                self.assertEqual(migrated_rack["durations"]["lift_z_s"], 0.8)
                self.assertEqual(migrated_rack["scan_ready_pose"], legacy_rack["scan_ready_pose"])
                self.assertEqual(migrated_rack["floors"], legacy_rack["floors"])
                self.assertEqual(migrated_rack["seed_joints"], legacy_rack["seed_joints"])
            wps_doc.pop("rack_picking", None)
            self.state.waypoints_cfg_path.write_text(yaml.safe_dump(wps_doc, sort_keys=False), encoding="utf-8")
            self.state.reload_waypoints_from_disk()
            self.assertEqual(self.state.rack_picking["marker"]["size_m"], 0.020)
            self.assertAlmostEqual(self.state.gripper_ready_open_m, orig_ready_open_m, places=4)

            # 2. Pre-flight IK & geometry checks (Grasp == Pregrasp + slide_x; Lift == Grasp + lift_z_m; Retreat == Pregrasp + lift_z_m)
            good_cfg = _sanitize_rack_picking_config({
                "offsets": {"dx_pre_m": -0.076, "dy_m": 0.0, "slide_x_m": 0.076, "lift_z_m": 0.008},
                "approach_rpy": {"roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                "seed_joints": [round(float(np.radians(v)), 5) for v in (48.6, -73.0, -26.1, -46.9, 48.6, 0.0)],
                "floors": [
                    {"name": "Floor 1", "dz_m": -0.04, "enabled": True},
                    {"name": "Floor 2", "dz_m": -0.07, "enabled": True},
                    {"name": "Floor 3", "dz_m": -0.35, "enabled": False},  # disabled unreachable floor
                ],
            }, cfg=self.state.cfg)
            plan_ok = _compute_rack_floor_plan([0.333, 0.170, 0.270], good_cfg)
            self.assertTrue(plan_ok["all_selected_valid"])
            self.assertEqual(plan_ok["selected_count"], 2)
            self.assertEqual(plan_ok["lift_z_m"], 0.008)
            for fl in plan_ok["floors"][:2]:
                self.assertTrue(fl["valid"], fl.get("error"))
                self.assertAlmostEqual(fl["grasp_pose"]["x"], fl["pregrasp_pose"]["x"] + 0.076, places=4)
                self.assertEqual(fl["grasp_pose"]["y"], fl["pregrasp_pose"]["y"])
                self.assertEqual(fl["grasp_pose"]["z"], fl["pregrasp_pose"]["z"])
                self.assertEqual(fl["lift_pose"]["x"], fl["grasp_pose"]["x"])
                self.assertEqual(fl["lift_pose"]["y"], fl["grasp_pose"]["y"])
                self.assertAlmostEqual(fl["lift_pose"]["z"], fl["pregrasp_pose"]["z"] + 0.008, places=4)
                self.assertEqual(fl["retreat_pose"]["x"], fl["pregrasp_pose"]["x"])
                self.assertEqual(fl["retreat_pose"]["y"], fl["pregrasp_pose"]["y"])
                self.assertEqual(fl["retreat_pose"]["z"], fl["lift_pose"]["z"])
                self.assertEqual(len(fl["q_lift"]), 6)
                self.assertEqual(len(fl["q_retreat"]), 6)
                for pkey in ("grasp_pose", "lift_pose", "retreat_pose"):
                    self.assertEqual(fl[pkey]["roll"], 0.0)
                    self.assertEqual(fl[pkey]["pitch"], 0.0)
                    self.assertEqual(fl[pkey]["yaw"], 0.0)
            self.assertFalse(plan_ok["floors"][2]["valid"])  # Z < 0.010 flagged cleanly even though unchecked

            zero_lift_cfg = copy.deepcopy(good_cfg)
            zero_lift_cfg["offsets"]["lift_z_m"] = 0.0
            plan_zero = _compute_rack_floor_plan([0.333, 0.170, 0.270], zero_lift_cfg)
            self.assertTrue(plan_zero["all_selected_valid"])
            self.assertEqual(plan_zero["floors"][0]["lift_pose"], plan_zero["floors"][0]["grasp_pose"])
            self.assertEqual(plan_zero["floors"][0]["retreat_pose"], plan_zero["floors"][0]["pregrasp_pose"])

            # 3. API GET, POST update, preview_plan, compute_offsets_from_live_pose, and Teach export
            self.state.rack_marker_xyz = [0.333, 0.170, 0.270]
            self.state.rack_marker_detected = True
            res_get = self.fetch("/api/rack")
            self.assertEqual(res_get.code, 200)
            self.assertIn("rack_picking", json.loads(res_get.body.decode("utf-8")))

            res_upd = self.fetch(
                "/api/rack",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "update", "rack_picking": good_cfg, "save_to_disk": True}),
            )
            self.assertEqual(res_upd.code, 200)
            self.assertTrue(json.loads(res_upd.body.decode("utf-8"))["computed_floors"]["all_selected_valid"])

            with patch("scripts.web_grasp_gui._get_live_arm_pose", return_value={
                "joints": [0.0] * 6, "joints_deg": [0.0] * 6,
                "cartesian": {"x": 0.250, "y": 0.165, "z": 0.232, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            }):
                res_off = self.fetch(
                    "/api/rack",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"action": "compute_offsets_from_live_pose", "target": "all_floor", "floor_index": 0, "save_to_disk": False}),
                )
            self.assertEqual(res_off.code, 200)
            off_data = json.loads(res_off.body.decode("utf-8"))["rack_picking"]
            self.assertAlmostEqual(off_data["offsets"]["dx_pre_m"], 0.250 - 0.333, places=4)
            self.assertAlmostEqual(off_data["offsets"]["dy_m"], 0.165 - 0.170, places=4)
            self.assertAlmostEqual(off_data["floors"][0]["dz_m"], 0.232 - 0.270, places=4)

            # Restore clean offsets + export Post-Retreat Waypoints via TeachApiHandler
            self.state.rack_picking = copy.deepcopy(good_cfg)
            self.state.staged_waypoints.clear()
            for cmd, kw in (("close", {"gripper_force": 0.55}), ("open", {"gripper_open_m": 0.085})):
                self.fetch(
                    "/api/teach/stage",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"action": "stage_add", "mode": "joints", "duration": 1.0, "gripper": cmd, **kw}),
                )
            res_commit = self.fetch(
                "/api/teach/commit",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "commit", "target": "rack_post_retreat"}),
            )
            self.assertEqual(res_commit.code, 200)
            self.assertEqual(len(self.state.rack_picking["post_retreat_waypoints"]), 2)
            self.assertAlmostEqual(self.state.rack_picking["post_retreat_waypoints"][0]["gripper_force"], 0.55, places=2)
            self.assertAlmostEqual(self.state.rack_picking["post_retreat_waypoints"][1]["gripper_open_m"], 0.085, places=4)

            # 4. Worker scan & Option B edge cases + execution verification
            worker = RobotWorker(self.state)
            self.state.T_hand_eye = np.eye(4, dtype=np.float64)
            self.state.robot_enabled = True

            # Edge Case A: missing marker aborts cleanly without moving into rack
            self.state.dry_run = True
            self.state._rack_force_real_detect = True
            self.state.latest_raw_frame = None
            with self.assertRaises(RuntimeError):
                worker._execute_rack_scan(move_to_ready=False)
            self.state._rack_force_real_detect = False

            # Edge Case B: multi-frame median filters 1 extreme outlier
            q_live = np.zeros(6, dtype=np.float64)
            mock_ctrl = SimpleNamespace(
                _n=6, _dt=0.01, _running=True, _q_target=q_live.copy(), _traj=[], _moving=False,
                _send_thread=None, _stop_send=threading.Event(),
                move_to_traj=Mock(return_value=True),
                rebotarm=SimpleNamespace(get_state=lambda: (q_live.copy(), np.zeros(6), np.zeros(6))),
            )
            mock_driver = Mock()
            mock_driver.grasp.return_value = True
            mock_driver.get_tcp_pose.return_value = np.eye(4, dtype=np.float64)
            self.state.controller = mock_ctrl
            self.state.grasp_driver = mock_driver
            self.state.dry_run = False

            det_seq = [
                MarkerPose(id=0, T_marker2cam=np.array([[1,0,0, 9.9],[0,1,0, 9.9],[0,0,1, 9.9],[0,0,0,1]], dtype=float)),  # outlier
            ] + [
                MarkerPose(id=0, T_marker2cam=np.array([[0,-1,0, 0.333],[1,0,0, 0.170],[0,0,1, 0.270],[0,0,0,1]], dtype=float))
                for _ in range(7)
            ]
            self.state.latest_raw_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            self.state.live_camera_K = np.eye(3, dtype=np.float64)
            self.state.live_camera_D = np.zeros((1, 5), dtype=np.float64)
            with patch("scripts.web_grasp_gui._wait_motion", return_value=None), \
                 patch("scripts.web_grasp_gui._cam_to_base", return_value=np.eye(4, dtype=np.float64)), \
                 patch("scripts.web_grasp_gui.ArUcoDetector.detect", side_effect=det_seq):
                scanned_xyz = worker._execute_rack_scan(move_to_ready=True)
            self.assertEqual(scanned_xyz, [0.333, 0.17, 0.27])

            # Edge Case C: Empty post_retreat_waypoints aborts before any floor motion
            mock_ctrl.move_to_traj.reset_mock()
            saved_pr = list(self.state.rack_picking["post_retreat_waypoints"])
            self.state.rack_picking["post_retreat_waypoints"] = []
            worker._execute_rack_picking({"mode": "all", "scan_first": False})
            self.assertIn("empty", self.state.status_detail.lower())
            mock_ctrl.move_to_traj.assert_not_called()
            self.state.rack_picking["post_retreat_waypoints"] = saved_pr

            # Edge Case D: Unreachable enabled floor rejected in pre-flight before moving
            self.state.rack_picking["floors"][2]["enabled"] = True
            worker._execute_rack_picking({"mode": "all", "scan_first": False})
            self.assertIn("pre-flight", self.state.status_detail.lower())
            mock_ctrl.move_to_traj.assert_not_called()
            self.state.rack_picking["floors"][2]["enabled"] = False

            # Edge Case E: Mid-slide Cartesian move_to_traj failure halts BEFORE grasping
            mock_ctrl.move_to_traj.side_effect = [False]
            with patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05), \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None):
                worker._execute_rack_picking({"mode": "all", "scan_first": False})
            mock_driver.grasp.assert_not_called()
            self.assertIn("failed", self.state.status_detail.lower())

            # Full nominal Option B execution across 2 enabled floors (lift_z_m=0.008) + 2 Post-Retreat WPs
            mock_ctrl.move_to_traj.side_effect = None
            mock_ctrl.move_to_traj.return_value = True
            mock_ctrl.move_to_traj.reset_mock()
            mock_driver.open_gripper.reset_mock()
            mock_driver.grasp.reset_mock()
            joint_targets: list[list[float]] = []

            def _fake_mj(ctrl_arg, q_tgt, duration=2.0, abort_event=None, max_joint_vel_rps=3.0):
                joint_targets.append([round(float(v), 5) for v in q_tgt])
                return 0.05

            with patch("scripts.web_grasp_gui._move_joints_min_jerk", side_effect=_fake_mj), \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None):
                worker._execute_rack_picking({"mode": "all", "scan_first": False})

            # 2 floors * (Grasp + Lift + Retreat) + 1 final return to Scan Ready Pose = 7 move_to_traj calls
            self.assertEqual(mock_ctrl.move_to_traj.call_count, 7)
            calls = mock_ctrl.move_to_traj.call_args_list
            # Floor 1 Grasp (+X), Lift (+Z +8mm), Retreat (-X at lifted Z)
            self.assertEqual(calls[0].args[:6], (0.333, 0.17, 0.23, 0.0, 0.0, 0.0))
            self.assertEqual(calls[1].args[:6], (0.333, 0.17, 0.238, 0.0, 0.0, 0.0))
            self.assertEqual(calls[2].args[:6], (0.257, 0.17, 0.238, 0.0, 0.0, 0.0))
            # Floor 2 Grasp (+X), Lift (+Z +8mm), Retreat (-X at lifted Z)
            self.assertEqual(calls[3].args[:6], (0.333, 0.17, 0.20, 0.0, 0.0, 0.0))
            self.assertEqual(calls[4].args[:6], (0.333, 0.17, 0.208, 0.0, 0.0, 0.0))
            self.assertEqual(calls[5].args[:6], (0.257, 0.17, 0.208, 0.0, 0.0, 0.0))
            # Joint-space calls: per floor 1 Pregrasp + 2 Post-Retreat WPs = 6 joint moves
            self.assertEqual(len(joint_targets), 6)
            # Verify custom gripper open width (0.080m rack, 0.085m post-retreat) & close force (0.40Nm, 0.55Nm)
            open_calls = [c.kwargs.get("distance_m") for c in mock_driver.open_gripper.call_args_list]
            self.assertEqual(open_calls, [0.08, 0.085, 0.08, 0.085])
            force_calls = [c.kwargs.get("force") for c in mock_driver.grasp.call_args_list]
            self.assertEqual(force_calls, [0.4, 0.55, 0.4, 0.55])

            # Zero lift_z_m == 0.0 skips Lift move cleanly (2 * (Grasp + Retreat) + Scan Ready = 5 calls)
            mock_ctrl.move_to_traj.reset_mock()
            self.state.rack_picking["offsets"]["lift_z_m"] = 0.0
            with patch("scripts.web_grasp_gui._move_joints_min_jerk", side_effect=_fake_mj), \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None):
                worker._execute_rack_picking({"mode": "all", "scan_first": False})
            self.assertEqual(mock_ctrl.move_to_traj.call_count, 5)
            zcalls = mock_ctrl.move_to_traj.call_args_list
            self.assertEqual(zcalls[0].args[:6], (0.333, 0.17, 0.23, 0.0, 0.0, 0.0))
            self.assertEqual(zcalls[1].args[:6], (0.257, 0.17, 0.23, 0.0, 0.0, 0.0))
            self.state.rack_picking["offsets"]["lift_z_m"] = 0.008

            # Edge Case E2: Failed move_to_traj during Lift halts safely BEFORE Retreat
            mock_ctrl.move_to_traj.reset_mock()
            mock_ctrl.move_to_traj.side_effect = [True, False]
            with patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05), \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None):
                worker._execute_rack_picking({"mode": "all", "scan_first": False, "floor_indices": [0]})
            self.assertEqual(mock_ctrl.move_to_traj.call_count, 2)  # Grasp ok, Lift failed, Retreat never called
            self.assertIn("failed", self.state.status_detail.lower())
            mock_ctrl.move_to_traj.side_effect = None
            mock_ctrl.move_to_traj.return_value = True

            # Edge Case E3: Step Mode with lift_z_m > 0 visits all 5 sub-phases (1/5..5/5)
            step_prompts: list[str] = []
            def _capture_step(prompt_msg):
                step_prompts.append(prompt_msg)
            with patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05), \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None), \
                 patch.object(worker, "_wait_rack_step", side_effect=_capture_step):
                worker._execute_rack_picking({"mode": "step", "scan_first": False, "floor_indices": [0]})
            self.assertEqual(len(step_prompts), 6)  # 1/5 Pre, 2/5 Grasp, 3/5 Lift, 4/5 Retreat, 5/5 PrWP#1, 5/5 PrWP#2
            self.assertIn("(1/5)", step_prompts[0])
            self.assertIn("(2/5)", step_prompts[1])
            self.assertIn("(3/5)", step_prompts[2])
            self.assertIn("(4/5)", step_prompts[3])
            self.assertIn("(5/5)", step_prompts[4])

            # Edge Case F: Step Mode + Emergency Stop immediate abort
            worker.abort_event.clear()
            self.state.rack_step_event.clear()
            def _abort_soon():
                time.sleep(0.08)
                worker.abort_event.set()
            t_ab = threading.Thread(target=_abort_soon, daemon=True)
            t_ab.start()
            with self.assertRaises(ExecutionAborted):
                worker._wait_rack_step("Waiting for test E-Stop")
            t_ab.join(timeout=1.0)
        finally:
            self.state.waypoints_cfg_path.write_text(orig_wps_text, encoding="utf-8")
            self.state.rack_picking = orig_rack
            self.state.controller = orig_ctrl
            self.state.grasp_driver = orig_driver
            self.state.dry_run = orig_dry
            self.state.robot_enabled = orig_enabled
            self.state.T_hand_eye = orig_he
            self.state.rack_marker_detected = orig_marker_det
            self.state.rack_marker_xyz = orig_marker_xyz
            self.state.rack_computed_floors = orig_floors_plan
            self.state.staged_waypoints = orig_staged
            self.state.gripper_ready_open_m = orig_ready_open_m
            self.state._rack_force_real_detect = False
            self.state.active_overlay_mode = "station"

    def test_well_plate_picking_isolated_config_id2_and_apis(self) -> None:
        """Verify Well Plate Picking tab, Marker ID 2 defaults, isolated API/state, Teach export, and execution."""
        from types import SimpleNamespace
        from calibration.aruco_pose import MarkerPose
        from scripts.web_grasp_gui import _sanitize_rack_picking_config

        res_html = self.fetch("/")
        self.assertEqual(res_html.code, 200)
        html = res_html.body.decode("utf-8")
        for marker in (
            "switchTab('well-plate')",
            "Well Plate Picking",
            'id="tab-well-plate"',
            'id="wp-rack-marker-id"',
            'id="wp-rack-dx-pre"',
            'id="wp-rack-lift-z"',
            'id="wp-rack-floors-list"',
            'id="wp-rack-post-retreat-list"',
            'id="btn-well-plate-safe-home"',
            'id="btn-export-teach-well-plate"',
        ):
            self.assertIn(marker, html)

        res_ov = self.fetch(
            "/api/calib/overlay",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"tab": "well-plate"}),
        )
        self.assertEqual(res_ov.code, 200)
        self.assertEqual(json.loads(res_ov.body.decode("utf-8"))["overlay_mode"], "well_plate_picking")

        orig_wps_text = self.state.waypoints_cfg_path.read_text(encoding="utf-8")
        orig_rack = copy.deepcopy(self.state.rack_picking)
        orig_wp = copy.deepcopy(self.state.well_plate_picking)
        orig_ctrl = self.state.controller
        orig_driver = self.state.grasp_driver
        orig_dry = self.state.dry_run
        orig_enabled = self.state.robot_enabled
        orig_he = self.state.T_hand_eye
        orig_wp_det = self.state.well_plate_marker_detected
        orig_wp_xyz = self.state.well_plate_marker_xyz
        orig_wp_floors = self.state.well_plate_computed_floors
        orig_staged = list(self.state.staged_waypoints)

        try:
            # 1. Missing well_plate_picking in legacy YAML initializes ID=2, dict=20, size=20mm without altering rack_picking
            wps_doc = yaml.safe_load(orig_wps_text) or {}
            wps_doc.pop("well_plate_picking", None)
            self.state.waypoints_cfg_path.write_text(yaml.safe_dump(wps_doc, sort_keys=False), encoding="utf-8")
            self.state.reload_waypoints_from_disk()
            self.assertEqual(self.state.well_plate_picking["marker"]["dict_id"], 20)
            self.assertEqual(self.state.well_plate_picking["marker"]["marker_id"], 2)
            self.assertEqual(self.state.well_plate_picking["marker"]["size_m"], 0.020)
            self.assertEqual(self.state.rack_picking, orig_rack)

            # 2. /api/well-plate GET, POST update, and /api/status isolation
            res_get = self.fetch("/api/well-plate")
            self.assertEqual(res_get.code, 200)
            get_body = json.loads(res_get.body.decode("utf-8"))
            self.assertEqual(get_body["profile"], "well_plate")
            self.assertEqual(get_body["well_plate_picking"]["marker"]["marker_id"], 2)

            custom_wp = _sanitize_rack_picking_config({
                "marker": {"dict_id": 20, "marker_id": 2, "size_m": 0.020, "avg_frames": 4},
                "offsets": {"dx_pre_m": -0.076, "dy_m": 0.0, "slide_x_m": 0.076, "lift_z_m": 0.008},
                "approach_rpy": {"roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                "seed_joints": [round(float(np.radians(v)), 5) for v in (48.6, -73.0, -26.1, -46.9, 48.6, 0.0)],
                "floors": [{"name": "Plate Floor 1", "dz_m": -0.04, "enabled": True}],
            }, cfg=self.state.cfg, default_marker_id=2)
            self.state.well_plate_marker_detected = True
            self.state.well_plate_marker_xyz = [0.333, 0.170, 0.270]
            res_upd = self.fetch(
                "/api/well-plate",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "update", "well_plate_picking": custom_wp, "save_to_disk": True}),
            )
            self.assertEqual(res_upd.code, 200)
            upd_body = json.loads(res_upd.body.decode("utf-8"))
            self.assertTrue(upd_body["computed_floors"]["all_selected_valid"])
            self.assertEqual(upd_body["well_plate_picking"]["marker"]["marker_id"], 2)
            # Confirm rack_picking remained completely unaffected
            self.assertEqual(self.state.rack_picking, orig_rack)

            # Check /api/status exposes well_plate marker state independently
            res_st = self.fetch("/api/status")
            self.assertEqual(res_st.code, 200)
            st_body = json.loads(res_st.body.decode("utf-8"))
            self.assertTrue(st_body["well_plate_marker_detected"])
            self.assertEqual(st_body["well_plate_marker_xyz"], [0.333, 0.170, 0.270])

            # 3. Teach export target="well_plate_post_retreat" writes only to well_plate_picking
            self.state.staged_waypoints.clear()
            self.fetch(
                "/api/teach/stage",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "stage_add", "mode": "joints", "duration": 1.2, "gripper": "open", "gripper_open_m": 0.088}),
            )
            res_commit = self.fetch(
                "/api/teach/commit",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "commit", "target": "well_plate_post_retreat"}),
            )
            self.assertEqual(res_commit.code, 200)
            self.assertEqual(len(self.state.well_plate_picking["post_retreat_waypoints"]), 1)
            self.assertEqual(self.state.rack_picking["post_retreat_waypoints"], orig_rack["post_retreat_waypoints"])

            # 4. Execution uses Marker ID 2 detector & executes Grasp -> Lift -> Retreat cleanly
            q_live = np.zeros(6, dtype=np.float64)
            mock_ctrl = SimpleNamespace(
                _n=6, _dt=0.01, _running=True, _q_target=q_live.copy(), _traj=[], _moving=False,
                _send_thread=None, _stop_send=threading.Event(),
                move_to_traj=Mock(return_value=True),
                rebotarm=SimpleNamespace(get_state=lambda: (q_live.copy(), np.zeros(6), np.zeros(6))),
            )
            mock_driver = Mock()
            mock_driver.grasp.return_value = True
            mock_driver.get_tcp_pose.return_value = np.eye(4, dtype=np.float64)
            self.state.controller = mock_ctrl
            self.state.grasp_driver = mock_driver
            self.state.dry_run = False
            self.state.robot_enabled = True
            self.state.T_hand_eye = np.eye(4, dtype=np.float64)
            self.state.latest_raw_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            self.state.live_camera_K = np.eye(3, dtype=np.float64)
            self.state.live_camera_D = np.zeros((1, 5), dtype=np.float64)

            seen_marker_ids: list[int] = []
            def _fake_detect(det_self, bgr, K, D):
                seen_marker_ids.append(int(getattr(det_self, "_tid", -1)))
                return MarkerPose(id=2, T_marker2cam=np.array([[0, -1, 0, 0.333], [1, 0, 0, 0.170], [0, 0, 1, 0.270], [0, 0, 0, 1]], dtype=float))

            worker = RobotWorker(self.state)
            with patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05), \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None), \
                 patch("scripts.web_grasp_gui._cam_to_base", return_value=np.eye(4, dtype=np.float64)), \
                 patch("scripts.web_grasp_gui.ArUcoDetector.detect", autospec=True, side_effect=_fake_detect):
                worker._execute_rack_picking({"profile": "well_plate", "mode": "all", "scan_first": True})

            self.assertTrue(all(mid == 2 for mid in seen_marker_ids) and len(seen_marker_ids) == 4)
            # Scan Ready Pose (1) + Floor 1 (Grasp + Lift + Retreat = 3) + Return Scan Ready Pose (1) = 5 calls
            self.assertEqual(mock_ctrl.move_to_traj.call_count, 5)
            calls = mock_ctrl.move_to_traj.call_args_list
            self.assertEqual(calls[1].args[:6], (0.333, 0.17, 0.23, 0.0, 0.0, 0.0))
            self.assertEqual(calls[2].args[:6], (0.333, 0.17, 0.238, 0.0, 0.0, 0.0))
            self.assertEqual(calls[3].args[:6], (0.257, 0.17, 0.238, 0.0, 0.0, 0.0))
            self.assertEqual(self.state.rack_picking, orig_rack)
        finally:
            self.state.waypoints_cfg_path.write_text(orig_wps_text, encoding="utf-8")
            self.state.rack_picking = orig_rack
            self.state.well_plate_picking = orig_wp
            self.state.controller = orig_ctrl
            self.state.grasp_driver = orig_driver
            self.state.dry_run = orig_dry
            self.state.robot_enabled = orig_enabled
            self.state.T_hand_eye = orig_he
            self.state.well_plate_marker_detected = orig_wp_det
            self.state.well_plate_marker_xyz = orig_wp_xyz
            self.state.well_plate_computed_floors = orig_wp_floors
            self.state.staged_waypoints = orig_staged
            self.state.active_overlay_mode = "station"

    def test_precision_dock_place_unified_queue_and_api(self) -> None:
        from scripts.web_grasp_gui import (
            _compute_joint_fk_info,
            _generate_cartesian_place_sequence,
            _sanitize_fixed_sequence_items,
        )

        # 1. Sanitization preserves motion_mode & settle_s and defaults legacy items
        sanitized = _sanitize_fixed_sequence_items([
            {"joints": [0.0, -0.5, -0.5, 0.0, 0.5, 0.0], "duration": 2.0, "gripper": None},
            {"joints": [0.1, -0.5, -0.5, 0.0, 0.5, 0.0], "duration": 3.0, "motion_mode": "CARTESIAN", "settle_s": 0.4, "gripper": "open", "gripper_open_m": 0.072},
        ])
        self.assertEqual(sanitized[0]["motion_mode"], "joint")
        self.assertEqual(sanitized[0]["settle_s"], 0.0)
        self.assertEqual(sanitized[1]["motion_mode"], "cartesian")
        self.assertEqual(sanitized[1]["settle_s"], 0.4)
        self.assertEqual(sanitized[1]["gripper_open_m"], 0.072)

        # 2. HTTP /api/rack action="generate_place_sequence" generates exact 3-step sequence around Place
        orig_wps_text = self.state.waypoints_cfg_path.read_text(encoding="utf-8")
        orig_rack = copy.deepcopy(self.state.rack_picking)
        orig_ctrl = self.state.controller
        orig_driver = self.state.grasp_driver
        orig_dry = self.state.dry_run
        orig_enabled = self.state.robot_enabled
        orig_det = self.state.rack_marker_detected
        orig_xyz = self.state.rack_marker_xyz
        orig_floors = self.state.rack_computed_floors
        try:
            q_place = [0.97389, -0.8203, -0.51662, -0.35779, 0.96691, 0.06807]
            res_gen = self.fetch(
                "/api/rack",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({
                    "action": "generate_place_sequence",
                    "joints": q_place,
                    "lift_z_m": 0.025,
                    "pre_duration_s": 2.0,
                    "insert_duration_s": 3.2,
                    "retract_duration_s": 1.4,
                    "settle_s": 0.45,
                    "gripper_open_m": 0.072,
                }),
            )
            self.assertEqual(res_gen.code, 200)
            gen_body = json.loads(res_gen.body)
            self.assertTrue(gen_body["success"])
            gen_wps = gen_body["waypoints"]
            gen_fks = gen_body["fk_list"]
            self.assertEqual(len(gen_wps), 3)
            self.assertEqual([w["motion_mode"] for w in gen_wps], ["joint", "cartesian", "cartesian"])
            self.assertEqual(gen_wps[1]["gripper"], "open")
            self.assertEqual(gen_wps[1]["gripper_open_m"], 0.072)
            self.assertEqual(gen_wps[1]["settle_s"], 0.45)
            self.assertIsNone(gen_wps[0]["gripper"])
            self.assertIsNone(gen_wps[2]["gripper"])
            self.assertAlmostEqual(
                gen_fks[0]["cartesian"]["z"] - gen_fks[1]["cartesian"]["z"],
                0.025,
                places=3,
            )
            self.assertAlmostEqual(gen_fks[0]["cartesian"]["x"], gen_fks[1]["cartesian"]["x"], places=3)
            self.assertAlmostEqual(gen_fks[0]["cartesian"]["y"], gen_fks[1]["cartesian"]["y"], places=3)
            self.assertEqual(gen_wps[0]["joints"], gen_wps[2]["joints"])

            # Invalid empty joints rejects cleanly with 400
            res_bad = self.fetch(
                "/api/rack",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "generate_place_sequence", "joints": [0.0]}),
            )
            self.assertEqual(res_bad.code, 400)

            # 3. Pre-flight validation + mixed Joint transit + Cartesian Place execution in _execute_rack_picking
            normal_transit = {
                "joints": [0.97389, -0.8203, -0.51662, -0.35779, 0.96691, 0.06807],
                "duration": 1.6,
                "motion_mode": "joint",
                "settle_s": 0.0,
                "gripper": None,
                "gripper_force": None,
                "gripper_open_m": None,
            }
            mixed_pr = [normal_transit] + gen_wps
            worker = RobotWorker(self.state)
            preflight = worker.validate_fixed_sequence_feasibility(mixed_pr)
            self.assertTrue(preflight["all_valid"])
            self.assertEqual([d["motion_mode"] for d in preflight["details"]], ["joint", "joint", "cartesian", "cartesian"])

            q_live = np.zeros(6, dtype=np.float64)
            mock_ctrl = SimpleNamespace(
                _n=6, _dt=0.01, _running=True, _q_target=q_live.copy(), _traj=[], _moving=False,
                _send_thread=None, _stop_send=threading.Event(),
                move_to_traj=Mock(return_value=True),
                rebotarm=SimpleNamespace(get_state=lambda: (q_live.copy(), np.zeros(6), np.zeros(6))),
            )
            mock_driver = Mock()
            mock_driver.grasp.return_value = True
            self.state.controller = mock_ctrl
            self.state.grasp_driver = mock_driver
            self.state.dry_run = False
            self.state.robot_enabled = True
            from scripts.vibration_analysis import _infer_marker_xyz_from_seed
            self.state.rack_picking["two_stage_mode"] = False
            self.state.rack_picking["post_retreat_waypoints"] = mixed_pr
            self.state.rack_picking["floors"] = [{"name": "Floor 1", "dz_m": -0.04, "enabled": True}]
            self.state.rack_picking["offsets"]["lift_z_m"] = 0.01
            self.state.rack_marker_detected = True
            self.state.rack_marker_xyz = _infer_marker_xyz_from_seed(self.state.rack_picking)
            self.state.rack_computed_floors = None

            fk_insert = _compute_joint_fk_info(np.asarray(gen_wps[1]["joints"], dtype=np.float64))["cartesian"]
            fk_retract = _compute_joint_fk_info(np.asarray(gen_wps[2]["joints"], dtype=np.float64))["cartesian"]

            with patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05) as mock_mj, \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None), \
                 patch.object(worker.abort_event, "wait", return_value=False) as mock_wait:
                worker._execute_rack_picking({"profile": "rack", "mode": "all", "scan_first": False})

            # Joint moves: Pregrasp (1) + normal_transit (1) + Pre-Place (1) = 3
            self.assertEqual(mock_mj.call_count, 3)
            # Cartesian moves: Grasp + Lift + Retreat (3) + Insert + Retract (2) + Return Scan Ready (1) = 6
            self.assertEqual(mock_ctrl.move_to_traj.call_count, 6)
            cart_calls = mock_ctrl.move_to_traj.call_args_list
            self.assertEqual(
                cart_calls[3].args[:6],
                (fk_insert["x"], fk_insert["y"], fk_insert["z"], fk_insert["roll"], fk_insert["pitch"], fk_insert["yaw"]),
            )
            self.assertEqual(cart_calls[3].kwargs["duration"], 3.2)
            self.assertEqual(
                cart_calls[4].args[:6],
                (fk_retract["x"], fk_retract["y"], fk_retract["z"], fk_retract["roll"], fk_retract["pitch"], fk_retract["yaw"]),
            )
            self.assertEqual(cart_calls[4].kwargs["duration"], 1.4)
            # Verify settle_s pause (0.45s) fired before opening gripper to 72 mm
            settle_timeouts = [c.kwargs.get("timeout") for c in mock_wait.call_args_list if c.kwargs.get("timeout") == 0.45]
            self.assertEqual(len(settle_timeouts), 2)
            self.assertTrue(any(c.kwargs.get("distance_m") == 0.072 for c in mock_driver.open_gripper.call_args_list))
        finally:
            self.state.waypoints_cfg_path.write_text(orig_wps_text, encoding="utf-8")
            self.state.rack_picking = orig_rack
            self.state.controller = orig_ctrl
            self.state.grasp_driver = orig_driver
            self.state.dry_run = orig_dry
            self.state.robot_enabled = orig_enabled
            self.state.rack_marker_detected = orig_det
            self.state.rack_marker_xyz = orig_xyz
            self.state.rack_computed_floors = orig_floors
            self.state.active_overlay_mode = "station"

    def test_two_stage_lid_and_dish_picking_queues_and_apis(self) -> None:
        """Verify unified Lid + Dish floors, dual queues, per_floor vs lids_first ordering, lid_overrides, Teach export, and live Z capture."""
        from scripts.vibration_analysis import _infer_marker_xyz_from_seed
        from scripts.web_grasp_gui import _compute_rack_floor_plan, _sanitize_rack_picking_config

        orig_wps_text = self.state.waypoints_cfg_path.read_text(encoding="utf-8")
        orig_rack = copy.deepcopy(self.state.rack_picking)
        orig_ctrl = self.state.controller
        orig_driver = self.state.grasp_driver
        orig_dry = self.state.dry_run
        orig_enabled = self.state.robot_enabled
        orig_det = self.state.rack_marker_detected
        orig_xyz = self.state.rack_marker_xyz
        orig_floors = self.state.rack_computed_floors
        orig_staged = copy.deepcopy(self.state.staged_waypoints)
        try:
            # 1. Verify migrated waypoints.yaml on disk loads cleanly in two-stage mode
            loaded_cfg = copy.deepcopy(self.state.rack_picking)
            self.assertTrue(loaded_cfg["two_stage_mode"])
            self.assertEqual(loaded_cfg["sequence_order"], "per_floor")
            self.assertEqual(len(loaded_cfg["floors"]), 3)
            self.assertEqual(loaded_cfg["floors"][0]["lid_dz_m"], -0.009)
            self.assertEqual(loaded_cfg["floors"][0]["dz_m"], -0.01)

            # 2. Verify sanitizer handles lid_overrides, lid_post_retreat_waypoints, and IK plan builds both lid_plan + dish
            cfg_two = _sanitize_rack_picking_config({
                **loaded_cfg,
                "two_stage_mode": True,
                "sequence_order": "per_floor",
                "lid_overrides": {"close_force_nm": 0.22, "lift_z_m": 0.012, "open_m": 0.088},
                "floors": [
                    {"name": "Floor 1", "lid_dz_m": -0.008, "lid_enabled": True, "dz_m": -0.010, "enabled": True},
                    {"name": "Floor 2", "lid_dz_m": -0.047, "lid_enabled": False, "dz_m": -0.049, "enabled": True},
                ],
                "lid_post_retreat_waypoints": [
                    {"joints": loaded_cfg["seed_joints"], "duration": 1.2, "gripper": "open", "gripper_open_m": 0.085}
                ],
                "post_retreat_waypoints": [
                    {"joints": loaded_cfg["seed_joints"], "duration": 1.5, "gripper": "open", "gripper_open_m": 0.068}
                ],
            })
            marker_xyz = _infer_marker_xyz_from_seed(cfg_two)
            plan = _compute_rack_floor_plan(marker_xyz, cfg_two)
            self.assertTrue(plan["all_selected_valid"])
            self.assertTrue(plan["floors"][0]["lid_plan"]["valid"])
            self.assertAlmostEqual(
                plan["floors"][0]["lid_plan"]["grasp_pose"]["z"] - plan["floors"][0]["grasp_pose"]["z"],
                0.002,
                places=4,
            )
            self.assertAlmostEqual(plan["floors"][0]["lid_plan"]["lift_z_m"], 0.012, places=4)
            self.assertNotIn("lid_plan", plan["floors"][1])

            # 3. API: compute_offsets_from_live_pose with target='floor_lid_z' & Teach export to 'rack_lid_post_retreat'
            self.state.rack_picking = copy.deepcopy(cfg_two)
            self.state.rack_marker_detected = True
            self.state.rack_marker_xyz = list(marker_xyz)
            with patch("scripts.web_grasp_gui._get_live_arm_pose", return_value={
                "joints": [0.0] * 6, "joints_deg": [0.0] * 6,
                "cartesian": {"x": 0.25, "y": 0.14, "z": round(marker_xyz[2] - 0.015, 4), "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            }):
                res_lz = self.fetch(
                    "/api/rack",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    body=json.dumps({"action": "compute_offsets_from_live_pose", "target": "floor_lid_z", "floor_index": 0, "save_to_disk": False}),
                )
            self.assertEqual(res_lz.code, 200)
            self.assertAlmostEqual(json.loads(res_lz.body)["rack_picking"]["floors"][0]["lid_dz_m"], -0.015, places=4)

            self.state.staged_waypoints.clear()
            self.fetch(
                "/api/teach/stage",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "stage_add", "mode": "joints", "duration": 1.1, "gripper": "open", "gripper_open_m": 0.086}),
            )
            res_commit = self.fetch(
                "/api/teach/commit",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "commit", "target": "rack_lid_post_retreat"}),
            )
            self.assertEqual(res_commit.code, 200)
            self.assertEqual(len(self.state.rack_picking["lid_post_retreat_waypoints"]), 2)

            # 4. Pre-flight rejects empty lid_post_retreat_waypoints when lid_enabled=True
            self.state.rack_picking = copy.deepcopy(cfg_two)
            self.state.rack_picking["lid_post_retreat_waypoints"] = []
            self.state.robot_enabled = True
            self.state.dry_run = False
            q_live = np.zeros(6, dtype=np.float64)
            mock_ctrl = SimpleNamespace(
                _n=6, _dt=0.01, _running=True, _q_target=q_live.copy(), _traj=[], _moving=False,
                _send_thread=None, _stop_send=threading.Event(),
                move_to_traj=Mock(return_value=True),
                rebotarm=SimpleNamespace(get_state=lambda: (q_live.copy(), np.zeros(6), np.zeros(6))),
            )
            mock_driver = Mock()
            self.state.controller = mock_ctrl
            self.state.grasp_driver = mock_driver
            worker = RobotWorker(self.state)
            worker._execute_rack_picking({"profile": "rack", "mode": "all", "scan_first": False})
            self.assertTrue(any("Lid Post-Retreat Waypoints list is empty" in l["text"] for l in self.state.logs))

            # 5. Execution in 'per_floor' runs F1 Lid (force 0.22Nm, open 88mm) -> F1 Dish (force 0.30Nm, open 68mm) -> F2 Dish (lid_enabled=False)
            self.state.rack_picking = copy.deepcopy(cfg_two)
            self.state.rack_computed_floors = None
            with patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05), \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None):
                worker._execute_rack_picking({"profile": "rack", "mode": "all", "scan_first": False})

            # Forces passed to grasp(): F1 Lid (0.22), F1 Dish (0.30), F2 Dish (0.30)
            close_forces = [c.kwargs.get("force") for c in mock_driver.grasp.call_args_list]
            self.assertEqual(close_forces, [0.22, cfg_two["gripper"]["close_force_nm"], cfg_two["gripper"]["close_force_nm"]])
            # Post-retreat open widths: F1 Lid -> 0.085, F1 Dish -> 0.068, F2 Dish -> 0.068
            open_widths = [c.kwargs.get("distance_m") for c in mock_driver.open_gripper.call_args_list]
            self.assertIn(0.085, open_widths)
            self.assertIn(0.068, open_widths)

            # 6. Execution in 'lids_first' runs F1 Lid -> F2 Lid (if enabled) -> F1 Dish -> F2 Dish
            self.state.rack_picking["floors"][1]["lid_enabled"] = True
            self.state.rack_picking["sequence_order"] = "lids_first"
            self.state.rack_computed_floors = None
            mock_driver.reset_mock()
            with patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05), \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None):
                worker._execute_rack_picking({"profile": "rack", "mode": "all", "scan_first": False})

            close_forces_lf = [c.kwargs.get("force") for c in mock_driver.grasp.call_args_list]
            df = cfg_two["gripper"]["close_force_nm"]
            self.assertEqual(close_forces_lf, [0.22, 0.22, df, df])

            # 7. Check Teach export button HTML presence
            res_html = self.fetch("/")
            self.assertIn("btn-export-teach-rack-lid", res_html.body.decode("utf-8"))
        finally:
            self.state.waypoints_cfg_path.write_text(orig_wps_text, encoding="utf-8")
            self.state.rack_picking = orig_rack
            self.state.controller = orig_ctrl
            self.state.grasp_driver = orig_driver
            self.state.dry_run = orig_dry
            self.state.robot_enabled = orig_enabled
            self.state.rack_marker_detected = orig_det
            self.state.rack_marker_xyz = orig_xyz
            self.state.rack_computed_floors = orig_floors
            self.state.staged_waypoints = orig_staged
            self.state.active_overlay_mode = "station"

    def test_falcon_drop_slots_end_to_end(self) -> None:
        """Verify Drop Slots subtab UI, Teach export (XYZ+RPY), 6-axis nudge IK, test slot, & batch queue."""
        orig_wps_text = self.state.waypoints_cfg_path.read_text(encoding="utf-8")
        orig_drop = copy.deepcopy(self.state.falcon_drop_rack)
        orig_app = copy.deepcopy(self.state.approach_waypoints)
        orig_ret = copy.deepcopy(self.state.retreat_waypoints)
        orig_queue = copy.deepcopy(self.state.queue)
        orig_ctrl = self.state.controller
        orig_driver = self.state.grasp_driver
        orig_dry = self.state.dry_run
        orig_enabled = self.state.robot_enabled
        orig_staged = copy.deepcopy(self.state.staged_waypoints)

        try:
            # 1. Verify HTML subtab order (Approach < Retreat < Drop Slots) & Teach export button
            html = self.fetch("/").body.decode("utf-8")
            idx_app = html.find('id="wp-subtab-btn-approach"')
            idx_ret = html.find('id="wp-subtab-btn-retreat"')
            idx_drop = html.find('id="wp-subtab-btn-drop-slots"')
            self.assertTrue(0 < idx_app < idx_ret < idx_drop)
            self.assertIn('id="wp-subpanel-drop-slots"', html)
            self.assertIn('id="btn-export-teach-drop-slots"', html)
            self.assertIn('id="station-drop-rack-pill"', html)

            # 2. Teach & Record commit (Cartesian preserving exact RPY, plus Joints mode FK)
            self.state.falcon_drop_rack = {"enabled": False, "hover_dz_m": 0.05, "slots": []}
            self.state.staged_waypoints = [
                {
                    "mode": "cartesian",
                    "x": 0.30,
                    "y": 0.08,
                    "z": 0.22,
                    "roll": 0.02,
                    "pitch": 0.05,
                    "yaw": 0.45,
                    "duration": 2.1,
                    "gripper": "open",
                    "gripper_open_m": 0.058,
                    "joints_ref": [15.0, -45.0, -45.0, -10.0, 20.0, 0.0],
                },
                {
                    "mode": "cartesian",
                    "x": 0.30,
                    "y": 0.14,
                    "z": 0.22,
                    "roll": -0.02,
                    "pitch": 0.05,
                    "yaw": 0.45,
                    "duration": 2.0,
                    "gripper": "open",
                    "gripper_open_m": 0.055,
                    "joints_ref": [25.0, -45.0, -45.0, -10.0, 25.0, 0.0],
                },
            ]
            res_commit = self.fetch(
                "/api/teach/commit",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "commit", "target": "falcon_drop_slots"}),
            )
            self.assertEqual(res_commit.code, 200)
            res_wp = self.fetch("/api/waypoints")
            wp_data = json.loads(res_wp.body)
            slots = wp_data["falcon_drop_rack"]["slots"]
            self.assertEqual(len(slots), 2)
            self.assertAlmostEqual(slots[0]["roll"], 0.02, places=4)
            self.assertAlmostEqual(slots[0]["pitch"], 0.05, places=4)
            self.assertAlmostEqual(slots[0]["yaw"], 0.45, places=4)
            self.assertEqual(slots[0]["open_mm"], 58)
            self.assertEqual(len(slots[0]["joints_drop"]), 6)
            self.assertEqual(len(slots[0]["joints_pre"]), 6)

            # 3. 6-axis Nudge Slot (X & Pitch) updates pose & validates IK; rejects z < 0.01m
            res_nx = self.fetch(
                "/api/waypoints",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "nudge_drop_slot", "index": 0, "axis": "x", "delta": 0.005}),
            )
            self.assertEqual(res_nx.code, 200)
            nx_data = json.loads(res_nx.body)
            self.assertAlmostEqual(nx_data["slot"]["x"], 0.305, places=4)

            res_np = self.fetch(
                "/api/waypoints",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "nudge_drop_slot", "index": 0, "axis": "pitch", "delta": 0.02}),
            )
            self.assertEqual(res_np.code, 200)
            self.assertAlmostEqual(json.loads(res_np.body)["slot"]["pitch"], 0.07, places=4)

            res_bad = self.fetch(
                "/api/waypoints",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "nudge_drop_slot", "index": 0, "axis": "z", "delta": -0.25}),
            )
            self.assertEqual(res_bad.code, 400)
            self.assertFalse(json.loads(res_bad.body)["success"])

            # Verify YAML persistence across reload_waypoints_from_disk
            self.state.falcon_drop_rack["enabled"] = True
            self.state.save_waypoints_to_disk()
            self.state.reload_waypoints_from_disk()
            self.assertTrue(self.state.falcon_drop_rack["enabled"])
            self.assertAlmostEqual(self.state.falcon_drop_rack["slots"][0]["x"], 0.305, places=4)

            # 4. ActionApiHandler test_drop_slot guards & execution without opening gripper
            self.state.robot_enabled = True
            self.state.dry_run = False
            q_live = np.zeros(6, dtype=np.float64)
            mock_ctrl = SimpleNamespace(
                _n=6, _dt=0.01, _running=True, _q_target=q_live.copy(), _traj=[], _moving=False,
                _send_thread=None, _stop_send=threading.Event(),
                move_to_traj=Mock(return_value=True),
                rebotarm=SimpleNamespace(get_state=lambda: (q_live.copy(), np.zeros(6), np.zeros(6))),
            )
            mock_driver = Mock()
            mock_driver.grasp.return_value = False  # Intentionally test zero-skip on stall=False!
            self.state.controller = mock_ctrl
            self.state.grasp_driver = mock_driver

            worker = RobotWorker(self.state)
            with patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05) as mj_mock, \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None):
                worker._execute_test_drop_slot({"index": 0, "step": "pre_drop"})
                self.assertEqual(mj_mock.call_count, 1)
                worker._execute_test_drop_slot({"index": 0, "step": "descend"})
                worker._execute_test_drop_slot({"index": 0, "step": "retract"})
                self.assertEqual(mock_ctrl.move_to_traj.call_count, 2)
                mock_driver.open_gripper.assert_not_called()
                mock_driver.grasp.assert_not_called()

            # Check busy guard (HTTP 409)
            self.state.status = "executing"
            res_busy = self.fetch(
                "/api/action",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "test_drop_slot", "index": 0, "step": "pre_drop"}),
            )
            self.assertEqual(res_busy.code, 409)
            self.state.status = "live"

            # 5. End-to-end batch queue execution:
            #    3 tubes queued, 2 slots configured -> places Tube 1 in Slot 1, Tube 2 in Slot 2 (even on stall=False!),
            #    then blocks BEFORE picking Tube 3 leaving Tube 3 in state.queue!
            self.state.approach_waypoints = []
            self.state.retreat_waypoints = [{"dx": 0.0, "dy": 0.0, "dz": 0.12, "duration": 1.0}]
            self.state.queue = [
                {"queue_uid": 101, "tube_id": 1, "label": "Tube #1", "p_base": [0.35, 0.05, 0.18]},
                {"queue_uid": 102, "tube_id": 2, "label": "Tube #2", "p_base": [0.35, 0.00, 0.18]},
                {"queue_uid": 103, "tube_id": 3, "label": "Tube #3", "p_base": [0.35, -0.05, 0.18]},
            ]
            mock_ctrl.move_to_traj.reset_mock()
            mock_driver.open_gripper.reset_mock()
            with patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05) as mj_run, \
                 patch("scripts.web_grasp_gui._wait_motion", return_value=None), \
                 patch("scripts.web_grasp_gui._move_ready", return_value=None) as ready_mock:
                worker._execute_queue()

            # Both slots occupied, only 2 tubes picked, Tube #3 preserved in queue!
            self.assertTrue(self.state.falcon_drop_rack["slots"][0]["occupied"])
            self.assertTrue(self.state.falcon_drop_rack["slots"][1]["occupied"])
            self.assertEqual(len(self.state.queue), 1)
            self.assertEqual(self.state.queue[0]["tube_id"], 3)
            # 2 Pre-Drop joint moves (1 per placed tube) + Ready called with open_at_ready=False
            self.assertEqual(mj_run.call_count, 2)
            self.assertEqual(len(ready_mock.call_args_list), 2)
            for c in ready_mock.call_args_list:
                self.assertFalse(c.kwargs.get("open_at_ready"))
            open_distances = [round(c.kwargs.get("distance_m", 0.0) * 1000) for c in mock_driver.open_gripper.call_args_list]
            self.assertEqual(open_distances, [58, 55])

            # 6. toggle_drop_slot_occupied & reset_drop_slots APIs
            res_tog = self.fetch(
                "/api/waypoints",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "toggle_drop_slot_occupied", "index": 0}),
            )
            self.assertEqual(res_tog.code, 200)
            self.assertFalse(json.loads(res_tog.body)["slot"]["occupied"])

            res_rst = self.fetch(
                "/api/waypoints",
                method="POST",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"action": "reset_drop_slots"}),
            )
            self.assertEqual(res_rst.code, 200)
            self.assertTrue(all(not s["occupied"] for s in json.loads(res_rst.body)["falcon_drop_rack"]["slots"]))
        finally:
            self.state.waypoints_cfg_path.write_text(orig_wps_text, encoding="utf-8")
            self.state.falcon_drop_rack = orig_drop
            self.state.approach_waypoints = orig_app
            self.state.retreat_waypoints = orig_ret
            self.state.queue = orig_queue
            self.state.controller = orig_ctrl
            self.state.grasp_driver = orig_driver
            self.state.dry_run = orig_dry
            self.state.robot_enabled = orig_enabled
            self.state.staged_waypoints = orig_staged


if __name__ == "__main__":
    unittest.main()
