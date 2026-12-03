#!/usr/bin/env python3
"""Unit tests for unified batch grasp reliability & cycle-time benchmark logger & analytics."""

import tempfile
import unittest
from pathlib import Path

from utils.benchmark_utils import (
    BATCH_COLUMNS,
    TRIAL_COLUMNS,
    BenchmarkRecorder,
    _read_csv_rows,
    compute_benchmark_metrics,
    format_benchmark_markdown,
    generate_benchmark_plots,
    sanitize_identifier,
    wilson_ci,
)


class TestBenchmarkRecorderAndAnalytics(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _emit_batch(
        self,
        rec: BenchmarkRecorder,
        area_id: str,
        outcomes: list[str],
        t_batch_s: float = 40.0,
    ) -> str:
        bid, seq, norm_area = rec.allocate_batch_id(area_id)
        for pos, oc in enumerate(outcomes, start=1):
            stalled = "False" if oc == "MISS_XY" else ("True" if oc in ("SUCCESS", "SLIP_RETREAT") else "")
            cw = "2.5" if oc == "MISS_XY" else ("17.2" if oc in ("SUCCESS", "SLIP_RETREAT") else "")
            rec.record_trial({
                "area_id": norm_area,
                "batch_id": bid,
                "batch_seq": seq,
                "expected_tubes": len(outcomes),
                "detected_tubes": sum(1 for x in outcomes if x != "MISS_DETECT"),
                "tube_pos_in_batch": pos,
                "tube_id": pos if oc != "MISS_DETECT" else 0,
                "label": f"Tube #{pos}",
                "conf": "0.91" if oc != "MISS_DETECT" else "",
                "p_base_x": "0.35",
                "p_base_y": "0.0",
                "p_base_z": "0.17",
                "jaw_width_mm": "17.5",
                "yolo_ms": "12.4" if oc != "MISS_DETECT" else "",
                "rayplane_ms": "0.45" if oc != "MISS_DETECT" else "",
                "t_approach_s": "0.0",
                "t_pregrasp_s": "5.4",
                "t_plunge_s": "2.4",
                "t_close_s": "1.1" if oc != "MISS_XY" else "5.0",
                "t_retreat_s": "5.8",
                "t_ready_s": "3.4",
                "t_pause_wait_s": "0.0",
                "t_pick_total_s": "18.1" if oc != "MISS_XY" else "22.0",
                "t_pick_active_s": "18.1" if oc != "MISS_XY" else "22.0",
                "grasp_stalled": stalled,
                "closed_width_mm": cw,
                "outcome": oc,
            })
        rec.record_batch(
            {
                "area_id": norm_area,
                "batch_id": bid,
                "batch_seq": seq,
                "expected_tubes": len(outcomes),
                "detected_tubes": sum(1 for x in outcomes if x != "MISS_DETECT"),
                "queued_tubes": sum(1 for x in outcomes if x != "MISS_DETECT"),
                "completed_tubes": sum(1 for x in outcomes if x not in ("MISS_DETECT", "ABORTED", "ERROR")),
                "batch_duration_s": f"{t_batch_s:.4f}",
                "throughput_tpm": f"{len(outcomes) / (t_batch_s / 60.0):.2f}",
                "batch_status": "COMPLETED",
            },
            backfill_t_batch_s=t_batch_s,
        )
        return bid

    def test_dry_run_isolation_and_identifier_sanitization(self) -> None:
        self.assertEqual(sanitize_identifier("..//rack top left!!"), "rack_top_left")
        self.assertEqual(sanitize_identifier("   "), "area_1")

        rec_dry = BenchmarkRecorder(self.base, dry_run=True)
        rec_real = BenchmarkRecorder(self.base, dry_run=False)
        self.assertEqual(rec_dry.session_id, "dryrun_test")
        self.assertEqual(rec_real.session_id, "experiment_default")
        self.assertNotEqual(rec_dry.session_dir, rec_real.session_dir)

        rec_dry.configure(armed=True, area_id="Front Left/Corner #1")
        self._emit_batch(rec_dry, "Front Left/Corner #1", ["SUCCESS", "SUCCESS"])
        self.assertEqual(rec_dry.get_status_summary()["current_area_batches"], 1)
        self.assertEqual(rec_real.get_status_summary()["total_valid_batches"], 0)

    def test_batch_exclude_restore_undo_and_counter_decrement(self) -> None:
        rec = BenchmarkRecorder(self.base, dry_run=False)
        rec.configure(armed=True, area_id="rack_nw")
        b1 = self._emit_batch(rec, "rack_nw", ["SUCCESS", "SUCCESS", "SUCCESS", "SUCCESS"])
        b2 = self._emit_batch(rec, "rack_nw", ["SUCCESS", "MISS_XY", "SUCCESS", "SUCCESS"])
        self._emit_batch(rec, "custom_zone_b", ["SUCCESS", "SLIP_RETREAT"])

        s0 = rec.get_status_summary()
        self.assertEqual(s0["area_counts"]["rack_nw"], 2)
        self.assertEqual(s0["area_counts"]["custom_zone_b"], 1)
        self.assertEqual(s0["total_valid_batches"], 3)

        # Exclude batch b2 -> decrements rack_nw counter from 2 -> 1
        s1 = rec.set_batch_excluded(b2, True)
        self.assertEqual(s1["area_counts"]["rack_nw"], 1)
        self.assertEqual(s1["excluded_batches_count"], 1)
        self.assertEqual(s1["total_valid_batches"], 2)

        # Restore batch b2 -> increments rack_nw counter back to 2 and preserves MISS_XY outcome
        s2 = rec.set_batch_excluded(b2, False)
        self.assertEqual(s2["area_counts"]["rack_nw"], 2)
        self.assertEqual(s2["excluded_batches_count"], 0)
        reloaded = BenchmarkRecorder(self.base, dry_run=False)
        self.assertEqual(reloaded.get_status_summary()["area_counts"]["rack_nw"], 2)

        # Excluding all tubes in b1 manually auto-marks b1 EXCLUDED and decrements counter cleanly
        s3 = rec.update_batch_outcomes(b1, {"1": "EXCLUDED", "2": "EXCLUDED", "3": "EXCLUDED", "4": "EXCLUDED"})
        self.assertEqual(s3["area_counts"]["rack_nw"], 1)
        self.assertEqual(s3["excluded_batches_count"], 1)

        # Restore 1 tube in b1 -> batch restores automatically
        s4 = rec.update_batch_outcomes(b1, {"1": "SUCCESS"})
        self.assertEqual(s4["area_counts"]["rack_nw"], 2)
        self.assertEqual(s4["excluded_batches_count"], 0)

        # Undo last batch (custom_zone_b) -> permanently deleted & counter decremented cleanly
        s5 = rec.undo_last_batch()
        self.assertEqual(s5["area_counts"].get("custom_zone_b", 0), 0)
        self.assertEqual(s5["total_valid_batches"], 2)
        self.assertEqual(len(_read_csv_rows(rec.batches_path, BATCH_COLUMNS)), 2)

    def test_per_tube_exclude_metrics_nominal_timing_and_plots(self) -> None:
        rec = BenchmarkRecorder(self.base, dry_run=False)
        rec.configure(armed=True, area_id="zone_center")
        b1 = self._emit_batch(rec, "zone_center", ["SUCCESS", "MISS_XY", "SLIP_RETREAT", "MISS_DETECT"])
        # Mark SLIP_RETREAT tube #3 as EXCLUDED (e.g. bumped by neighboring failure)
        rec.update_batch_outcomes(b1, {"3": "EXCLUDED"})
        self._emit_batch(rec, "zone_edge", ["SUCCESS", "SUCCESS", "SUCCESS", "SUCCESS"])

        trials = _read_csv_rows(rec.trials_path, TRIAL_COLUMNS)
        batches = _read_csv_rows(rec.batches_path, BATCH_COLUMNS)
        metrics = compute_benchmark_metrics(trials, batches)

        zc = metrics["by_area"]["zone_center"]
        # 4 rows logged, 1 EXCLUDED -> 3 valid (1 SUCCESS, 1 MISS_XY, 1 MISS_DETECT)
        self.assertEqual(zc["excluded_trials"], 1)
        self.assertEqual(zc["valid_trials"], 3)
        self.assertAlmostEqual(zc["overall_success_rate"], 1.0 / 3.0, places=3)
        self.assertAlmostEqual(zc["detection_recall"], 2.0 / 3.0, places=3)
        # Nominal cycle time uses only SUCCESS picks (18.1s, NOT 22.0s timeout from MISS_XY!)
        self.assertAlmostEqual(zc["cycle_time"]["t_pick_active_s"]["mean"], 18.1, places=2)
        self.assertEqual(zc["stall_confusion"], {"tp": 1, "fp": 0, "fn": 0, "tn": 1})

        ci_lo, ci_hi = wilson_ci(30, 30)
        self.assertGreater(ci_lo, 0.85)
        self.assertLessEqual(ci_hi, 1.0)

        md = format_benchmark_markdown(metrics)
        self.assertIn("zone_center", md)
        self.assertIn("zone_edge", md)

        plots = generate_benchmark_plots(metrics, trials, self.base / "plots")
        self.assertEqual(len(plots), 3)
        for p in plots:
            self.assertTrue(p.exists())
            self.assertGreater(p.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
