"""Unit tests for Petri Dish / Well Plate simulation modes in scripts/vibration_analysis.py."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts.vibration_analysis import (
    SynchronousVibrationRecorder,
    _extract_rack_durations,
    _infer_marker_xyz_from_seed,
    _prepare_rack_vibration_profiles,
    _run_rack_motion_sequence,
    execute_dry_run,
    process_and_save_dataset,
)
from utils.vibration_utils import (
    VibrationDataset,
    analyze_data_quality,
    calculate_metrics,
    compute_fft,
    generate_summary_report,
    save_summary_report,
    zero_phase_highpass,
)


class TestVibrationAnalysisRackModes(unittest.TestCase):
    """Verify Petri Dish, Well Plate, and baseline vibration analysis pipelines."""

    def test_prepare_profiles_infers_marker_and_validates_all_floors(self) -> None:
        wp_path = Path(__file__).resolve().parent.parent / "config" / "waypoints.yaml"
        profiles = _prepare_rack_vibration_profiles("both_racks", wp_path, all_floors=True)
        self.assertEqual([p[0] for p in profiles], ["petri", "well_plate"])

        petri_tag, petri_cfg, petri_marker, petri_floors = profiles[0]
        self.assertEqual(petri_tag, "petri")
        self.assertEqual(len(petri_marker), 3)
        self.assertEqual(len(petri_floors), len(petri_cfg["floors"]))
        self.assertTrue(all(fl["valid"] for fl in petri_floors))

        wp_tag, wp_cfg, wp_marker, wp_floors = profiles[1]
        self.assertEqual(wp_tag, "well_plate")
        self.assertEqual(wp_cfg["marker"]["marker_id"], 2)
        self.assertEqual(len(wp_floors), len(wp_cfg["floors"]))
        self.assertTrue(all(fl["valid"] for fl in wp_floors))

        inferred_direct = _infer_marker_xyz_from_seed(petri_cfg)
        self.assertEqual(inferred_direct, petri_marker)

        # Verify explicit --marker-xyz override is respected
        ov = _prepare_rack_vibration_profiles("petri", wp_path, marker_xyz_override=[0.4151, 0.0597, 0.3060], all_floors=False)
        self.assertEqual(ov[0][2], [0.4151, 0.0597, 0.306])

    def test_dry_run_petri_well_plate_and_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_base = Path(tmp) / "base"
            execute_dry_run("both", 1.0, out_base, target_pose_mode="current")
            self.assertTrue((out_base / "vibration_data.csv").is_file())
            self.assertTrue((out_base / "vibration_summary.txt").is_file())

            out_both = Path(tmp) / "both_racks"
            execute_dry_run("motion", 1.0, out_both, target_pose_mode="both_racks", all_floors=True)
            csv_path = out_both / "vibration_data.csv"
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8") as f:
                phases = list(dict.fromkeys(row["phase"] for row in csv.DictReader(f)))
            # Dish stage always runs; lid stage runs only if Floor 1 lid_enabled is true in live waypoints.yaml
            self.assertIn("petri_f1_dish_slide_in_x", phases)
            self.assertIn("petri_f1_dish_retreat_out_x", phases)
            self.assertIn("well_plate_f1_slide_in_x", phases)
            self.assertIn("well_plate_f1_retreat_out_x", phases)

    def test_run_rack_motion_sequence_executes_exact_phases_and_poses(self) -> None:
        wp_path = Path(__file__).resolve().parent.parent / "config" / "waypoints.yaml"
        profiles = _prepare_rack_vibration_profiles("petri", wp_path, all_floors=False)
        fl0 = profiles[0][3][0]

        mock_ctrl = SimpleNamespace(move_to_traj=Mock(return_value=True))
        recorder = SynchronousVibrationRecorder(num_joints=6)
        phase_history: list[str] = []
        orig_set_phase = recorder.set_phase

        def _track_phase(ph: str) -> None:
            phase_history.append(ph)
            orig_set_phase(ph)

        with patch.object(recorder, "set_phase", side_effect=_track_phase), \
             patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05) as mock_mj, \
             patch("scripts.web_grasp_gui._wait_motion", return_value=None):
            _run_rack_motion_sequence(mock_ctrl, recorder, profiles)

        from scripts.web_grasp_gui import _build_rack_stage_sequence, _resolve_rack_stage_params

        two_stage = bool(profiles[0][1].get("two_stage_mode", False))
        seq_order = str(profiles[0][1].get("sequence_order", "per_floor") or "per_floor")
        stages = _build_rack_stage_sequence(profiles[0][3], two_stage=two_stage, sequence_order=seq_order)
        self.assertEqual(mock_mj.call_count, len(stages))
        expected_phases: list[str] = []
        for fl, stage_kind in stages:
            is_lid = (stage_kind == "lid")
            sfx = "_lid" if (two_stage and is_lid) else ("_dish" if two_stage else "")
            f_tag = f"petri_f{int(fl['index']) + 1}{sfx}"
            has_lift = _resolve_rack_stage_params(profiles[0][1], stage_kind)["lift_z_m"] > 1e-6
            expected_phases.extend([f"{f_tag}_to_pregrasp", f"{f_tag}_slide_in_x"])
            if has_lift:
                expected_phases.append(f"{f_tag}_lift_z")
            expected_phases.append(f"{f_tag}_retreat_out_x")
        self.assertEqual(phase_history, expected_phases)

        timings = _extract_rack_durations(profiles[0][1])
        self.assertEqual(mock_mj.call_args.kwargs["duration"], timings["move_to_pregrasp_s"])

        calls = mock_ctrl.move_to_traj.call_args_list
        self.assertEqual(len(calls), len(expected_phases) - len(stages))
        fl_first, sk_first = stages[0]
        src_first = fl_first["lid_plan"] if (two_stage and sk_first == "lid") else fl_first
        fl_last, sk_last = stages[-1]
        src_last = fl_last["lid_plan"] if (two_stage and sk_last == "lid") else fl_last
        gr = src_first["grasp_pose"]
        ret = src_last["retreat_pose"]
        self.assertEqual(calls[0].args[:6], (gr["x"], gr["y"], gr["z"], gr["roll"], gr["pitch"], gr["yaw"]))
        self.assertEqual(calls[0].kwargs["duration"], timings["slide_in_s"])
        self.assertEqual(calls[-1].args[:6], (ret["x"], ret["y"], ret["z"], ret["roll"], ret["pitch"], ret["yaw"]))
        self.assertEqual(calls[-1].kwargs["duration"], timings["slide_out_s"])

    def test_extract_rack_durations_matches_waypoints_yaml(self) -> None:
        import yaml

        wp_path = Path(__file__).resolve().parent.parent / "config" / "waypoints.yaml"
        wps_doc = yaml.safe_load(wp_path.read_text(encoding="utf-8"))
        profiles = _prepare_rack_vibration_profiles("both_racks", wp_path, all_floors=False)
        for (_, rack_cfg, _, _), yaml_key in zip(profiles, ("rack_picking", "well_plate_picking")):
            raw = wps_doc[yaml_key]
            t = _extract_rack_durations(rack_cfg)
            self.assertEqual(t["scan_ready_s"], float(raw["scan_ready_pose"]["duration"]))
            self.assertEqual(t["move_to_pregrasp_s"], float(raw["durations"]["move_to_pregrasp_s"]))
            self.assertEqual(t["slide_in_s"], float(raw["durations"]["slide_in_s"]))
            self.assertEqual(t["lift_z_s"], float(raw["durations"]["lift_z_s"]))
            self.assertEqual(t["slide_out_s"], float(raw["durations"]["slide_out_s"]))
            self.assertEqual(t["settle_s"], 0.4)
            self.assertEqual(
                t["post_retreat_durations_s"],
                [float(p["duration"]) for p in raw.get("post_retreat_waypoints", [])],
            )

    def test_full_cycle_dry_run_and_mocked_robot_sequence(self) -> None:
        wp_path = Path(__file__).resolve().parent.parent / "config" / "waypoints.yaml"
        profiles = _prepare_rack_vibration_profiles("petri", wp_path, all_floors=False)
        fl0 = profiles[0][3][0]
        f_tag = f"petri_f{int(fl0['index']) + 1}"

        fl0_tag = f"petri_f{int(fl0['index']) + 1}{'_lid' if (profiles[0][1].get('two_stage_mode') and fl0.get('lid_enabled', True)) else ('_dish' if profiles[0][1].get('two_stage_mode') else '')}"

        with tempfile.TemporaryDirectory() as tmp:
            out_full = Path(tmp) / "petri_full"
            execute_dry_run("motion", 1.0, out_full, target_pose_mode="petri", full_cycle=True)
            with (out_full / "vibration_data.csv").open("r", encoding="utf-8") as f:
                phases = list(dict.fromkeys(row["phase"] for row in csv.DictReader(f)))
            self.assertIn("petri_scan_ready", phases)
            self.assertIn(f"{fl0_tag}_to_pregrasp", phases)
            self.assertIn(f"petri_f{int(fl0['index']) + 1}{'_dish' if profiles[0][1].get('two_stage_mode') else ''}_post_retreat_1", phases)
            self.assertIn("petri_return_scan_ready", phases)

        mock_ctrl = SimpleNamespace(move_to_traj=Mock(return_value=True))
        recorder = SynchronousVibrationRecorder(num_joints=6)
        phase_history: list[str] = []
        orig_set_phase = recorder.set_phase

        def _track_phase(ph: str) -> None:
            phase_history.append(ph)
            orig_set_phase(ph)

        with patch.object(recorder, "set_phase", side_effect=_track_phase), \
             patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05) as mock_mj, \
             patch("scripts.web_grasp_gui._wait_motion", return_value=None), \
             patch("time.sleep", return_value=None):
            _run_rack_motion_sequence(mock_ctrl, recorder, profiles, full_cycle=True)

        from scripts.web_grasp_gui import _build_rack_stage_sequence, _normalize_waypoint_motion_mode

        two_stage = bool(profiles[0][1].get("two_stage_mode", False))
        stages = _build_rack_stage_sequence(
            profiles[0][3],
            two_stage=two_stage,
            sequence_order=str(profiles[0][1].get("sequence_order", "per_floor") or "per_floor"),
        )
        n_floors = len(profiles[0][3])
        self.assertIn("petri_scan_ready", phase_history)
        self.assertIn(f"petri_f{int(fl0['index']) + 1}{'_dish' if two_stage else ''}_post_retreat_1", phase_history)
        self.assertIn("petri_return_scan_ready", phase_history)
        pr_dish = profiles[0][1].get("post_retreat_waypoints", [])
        pr_lid = profiles[0][1].get("lid_post_retreat_waypoints", [])
        expected_joint_total = 0
        for _, sk in stages:
            queue = pr_lid if sk == "lid" else pr_dish
            expected_joint_total += 1 + sum(1 for p in queue if _normalize_waypoint_motion_mode(p.get("motion_mode")) == "joint")
        self.assertEqual(mock_mj.call_count, expected_joint_total)

        # Also verify Cartesian + settle_s post-retreat waypoints route through move_to_traj & sleep
        cart_cfg = {
            **profiles[0][1],
            "two_stage_mode": False,
            "post_retreat_waypoints": [
                {
                    "joints": profiles[0][1]["post_retreat_waypoints"][0]["joints"],
                    "duration": 2.2,
                    "motion_mode": "cartesian",
                    "settle_s": 0.35,
                }
            ],
        }
        cart_profiles = [(profiles[0][0], cart_cfg, profiles[0][2], profiles[0][3])]
        cart_ctrl = SimpleNamespace(move_to_traj=Mock(return_value=True))
        cart_phases: list[str] = []
        with patch.object(recorder, "set_phase", side_effect=lambda ph: cart_phases.append(ph)), \
             patch("scripts.web_grasp_gui._move_joints_min_jerk", return_value=0.05) as cart_mj, \
             patch("scripts.web_grasp_gui._wait_motion", return_value=None), \
             patch("time.sleep", return_value=None) as mock_sleep:
            _run_rack_motion_sequence(cart_ctrl, recorder, cart_profiles, full_cycle=True)

        self.assertEqual(cart_mj.call_count, n_floors)  # Only pregrasp per floor moved via joint min-jerk
        self.assertIn(f"{f_tag}_post_retreat_1_settle", cart_phases)
        self.assertEqual(cart_ctrl.move_to_traj.call_args_list[-2].kwargs["duration"], 2.2)
        self.assertTrue(any(c.args == (0.35,) for c in mock_sleep.call_args_list))


class TestVibrationOverhaulMetricsAndAlignment(unittest.TestCase):
    """Verify audited math, high-pass vibration separation, quality checks, and TX/RX alignment."""

    def test_calculate_metrics_error_p2p_and_zero_reference(self) -> None:
        t = np.linspace(0.0, 2.0, 200)
        ref = 1.2 * np.sin(2.0 * np.pi * 0.25 * t)  # 2.4 rad raw travel!
        # Constant +0.015 rad lag + +-0.002 rad oscillation => error in [0.013, 0.017]
        act = ref + 0.015 + 0.002 * np.sin(2.0 * np.pi * 10.0 * t)
        m = calculate_metrics(act, ref)
        self.assertAlmostEqual(m.p2p, 0.004, delta=0.0005)
        self.assertAlmostEqual(m.mean, 0.015, delta=0.0005)
        self.assertGreater(m.rms, abs(m.mean))
        self.assertAlmostEqual(m.max_dev, 0.017, delta=0.0005)

    def test_highpass_and_jittered_fft_separation(self) -> None:
        rng = np.random.default_rng(7)
        t_jit = np.cumsum(0.0025 + rng.uniform(-0.0006, 0.0006, size=1200))
        slow = 0.05 * np.sin(2.0 * np.pi * 0.5 * t_jit)
        vib = 0.002 * np.sin(2.0 * np.pi * 11.5 * t_jit)
        _, hp = zero_phase_highpass(t_jit, slow + vib, cutoff_hz=2.0)
        self.assertLess(float(np.sqrt(np.mean(hp**2))), 0.0020)
        self.assertGreater(float(np.sqrt(np.mean(hp**2))), 0.0010)
        spec = compute_fft(t_jit, slow + vib, top_k=2, min_freq_hz=1.0, highpass_cutoff_hz=2.0)
        self.assertGreaterEqual(len(spec.peak_frequencies_hz), 1)
        self.assertAlmostEqual(spec.peak_frequencies_hz[0], 11.5, delta=0.4)

    def test_report_consistency_and_data_quality_warnings(self) -> None:
        t = np.linspace(0.0, 4.0, 800)
        # Drop interior frames to trigger dropped-tick warning + test saturation & NaN handling
        t = np.delete(t, [100, 101, 102])
        m = len(t)
        q_cmd = np.zeros((m, 6), dtype=np.float64)
        q_act = np.zeros((m, 6), dtype=np.float64)
        v_act = np.zeros((m, 6), dtype=np.float64)
        tau_act = np.zeros((m, 6), dtype=np.float64)
        tau_act[:, 3] = 10.2  # triggers 4310 torque saturation warning

        s = np.clip(t / 2.5, 0.0, 1.0)
        mov = t < 2.5
        q_cmd[:, 3] = 0.4 * (1.0 - np.cos(np.pi * s))
        q_act[:, 3] = q_cmd[:, 3] + 0.010 * np.where(mov, np.sin(np.pi * s), 0.0) + np.where(
            mov, 0.0015 * np.sin(2.0 * np.pi * 9.0 * t), 0.0
        )
        v_act[:, 3] = np.where(mov, (2.0 * np.pi * 9.0) * 0.0015 * np.cos(2.0 * np.pi * 9.0 * t), 0.0)
        phases = ["move_phase" if ti < 2.5 else "stationary_hold" for ti in t]
        ds = VibrationDataset(
            time_s=t,
            q_cmd=q_cmd,
            q_act=q_act,
            phases=phases,
            v_act=v_act,
            tau_act=tau_act,
            cart_cmd=np.column_stack([0.3 * np.ones(m), np.zeros(m), 0.25 * np.ones(m)]),
            cart_act=np.column_stack([0.3 * np.ones(m), np.zeros(m), 0.25 * np.ones(m) + np.where(mov, 0.001 * np.sin(2.0 * np.pi * 9.0 * t), 0.0)]),
        )

        dq = analyze_data_quality(ds)
        self.assertGreaterEqual(dq["dropped_ticks"], 1)
        self.assertTrue(any("gap" in w.lower() for w in dq["warnings"]))
        self.assertTrue(any("torque" in w.lower() for w in dq["warnings"]))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            process_and_save_dataset(ds, out_dir)
            metrics = json.loads((out_dir / "vibration_metrics.json").read_text(encoding="utf-8"))
            txt = (out_dir / "vibration_summary.txt").read_text(encoding="utf-8")
            j4 = metrics["joints"]["joint_4"]
            self.assertIn(f"{j4['rms_mrad']:.3f}", txt)
            self.assertIn(f"{j4['vib_rms_mrad']:.3f}", txt)
            self.assertIn("Data Quality Warnings", txt)
            self.assertIn("moving", metrics["regime_summary"])
            self.assertIn("holding", metrics["regime_summary"])

    def test_on_control_step_eliminates_one_tick_tx_rx_offset(self) -> None:
        recorder = SynchronousVibrationRecorder(num_joints=6)
        recorder.start_recording("moving")

        # Simulate a plant that tracks the previous tick's command exactly (0 error if TX/RX aligned).
        state_holder = {"q_act": np.zeros(6, dtype=np.float64), "polls": 0}
        arm_grp = SimpleNamespace(_poll_feedback=lambda: state_holder.__setitem__("polls", state_holder["polls"] + 1))
        arm = SimpleNamespace(
            groups={"arm": arm_grp},
            get_state=lambda request_feedback=False: (
                state_holder["q_act"].copy(),
                np.zeros(6, dtype=np.float64),
                np.zeros(6, dtype=np.float64),
            ),
        )
        ctrl = SimpleNamespace(_q_target=np.zeros(6, dtype=np.float64))

        cmds = [np.full(6, k * 0.05, dtype=np.float64) for k in range(1, 6)]

        def fake_loop_cb(_arm: object, _dt: float) -> None:
            # Controller sends cmds[step] on tick step; actuator responds by next tick
            step = fake_loop_cb.idx
            ctrl._q_target = cmds[step].copy()
            state_holder["q_act"] = cmds[step].copy()
            fake_loop_cb.idx += 1

        fake_loop_cb.idx = 0

        for _ in range(len(cmds)):
            recorder.on_control_step(arm, ctrl, fake_loop_cb, 0.005)

        ds = recorder.to_dataset()
        self.assertEqual(state_holder["polls"], len(cmds))
        self.assertEqual(ds.num_samples, len(cmds) - 1)
        np.testing.assert_allclose(ds.q_cmd, ds.q_act, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
