"""Unit tests for Petri Dish / Well Plate simulation modes in scripts/vibration_analysis.py."""

import csv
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
            self.assertIn("petri_f1_slide_in_x", phases)
            self.assertIn("petri_f1_retreat_out_x", phases)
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

        self.assertEqual(mock_mj.call_count, 1)
        f_tag = f"petri_f{int(fl0['index']) + 1}"
        expected_phases = [f"{f_tag}_to_pregrasp", f"{f_tag}_slide_in_x"]
        if float(profiles[0][1]["offsets"].get("lift_z_m", 0.0)) > 1e-6:
            expected_phases.append(f"{f_tag}_lift_z")
        expected_phases.append(f"{f_tag}_retreat_out_x")
        self.assertEqual(phase_history, expected_phases)

        timings = _extract_rack_durations(profiles[0][1])
        self.assertEqual(mock_mj.call_args.kwargs["duration"], timings["move_to_pregrasp_s"])

        calls = mock_ctrl.move_to_traj.call_args_list
        self.assertEqual(len(calls), len(expected_phases) - 1)
        gr = fl0["grasp_pose"]
        ret = fl0["retreat_pose"]
        self.assertEqual(calls[0].args[:6], (gr["x"], gr["y"], gr["z"], gr["roll"], gr["pitch"], gr["yaw"]))
        self.assertEqual(calls[0].kwargs["duration"], timings["slide_in_s"])
        self.assertEqual(calls[-1].args[:6], (ret["x"], ret["y"], ret["z"], ret["roll"], ret["pitch"], ret["yaw"]))
        self.assertEqual(calls[-1].kwargs["duration"], timings["slide_out_s"])

    def test_extract_rack_durations_matches_waypoints_yaml(self) -> None:
        wp_path = Path(__file__).resolve().parent.parent / "config" / "waypoints.yaml"
        profiles = _prepare_rack_vibration_profiles("both_racks", wp_path, all_floors=False)
        petri_t = _extract_rack_durations(profiles[0][1])
        wp_t = _extract_rack_durations(profiles[1][1])

        self.assertEqual(petri_t["scan_ready_s"], 4.0)
        self.assertEqual(petri_t["move_to_pregrasp_s"], 3.0)
        self.assertEqual(petri_t["slide_in_s"], 2.5)
        self.assertEqual(petri_t["lift_z_s"], 1.6)
        self.assertEqual(petri_t["slide_out_s"], 3.0)
        self.assertEqual(petri_t["settle_s"], 0.4)
        self.assertEqual(petri_t["post_retreat_durations_s"], [2.5])

        self.assertEqual(wp_t["scan_ready_s"], 4.0)
        self.assertEqual(wp_t["move_to_pregrasp_s"], 3.0)
        self.assertEqual(wp_t["slide_in_s"], 2.5)
        self.assertEqual(wp_t["lift_z_s"], 1.6)
        self.assertEqual(wp_t["slide_out_s"], 3.0)
        self.assertEqual(wp_t["post_retreat_durations_s"], [3.0])

    def test_full_cycle_dry_run_and_mocked_robot_sequence(self) -> None:
        wp_path = Path(__file__).resolve().parent.parent / "config" / "waypoints.yaml"
        profiles = _prepare_rack_vibration_profiles("petri", wp_path, all_floors=False)
        fl0 = profiles[0][3][0]
        f_tag = f"petri_f{int(fl0['index']) + 1}"

        with tempfile.TemporaryDirectory() as tmp:
            out_full = Path(tmp) / "petri_full"
            execute_dry_run("motion", 1.0, out_full, target_pose_mode="petri", full_cycle=True)
            with (out_full / "vibration_data.csv").open("r", encoding="utf-8") as f:
                phases = list(dict.fromkeys(row["phase"] for row in csv.DictReader(f)))
            self.assertIn("petri_scan_ready", phases)
            self.assertIn(f"{f_tag}_to_pregrasp", phases)
            self.assertIn(f"{f_tag}_post_retreat_1", phases)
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

        self.assertIn("petri_scan_ready", phase_history)
        self.assertIn(f"{f_tag}_post_retreat_1", phase_history)
        self.assertIn("petri_return_scan_ready", phase_history)
        self.assertEqual(mock_mj.call_count, 2)
        self.assertEqual(mock_mj.call_args_list[1].kwargs["duration"], 2.5)


if __name__ == "__main__":
    unittest.main()
