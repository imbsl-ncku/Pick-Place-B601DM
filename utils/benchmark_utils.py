"""Unified Batch Grasp Reliability & Cycle-Time Breakdown Benchmark utilities.

Provides:
- Thread-safe, atomic CSV session persistence (trials.csv + batches.csv)
- Dry-run isolation and multi-day session counter resume
- Reversible batch exclusion/restoration, per-tube EXCLUDED overrides, and last-batch undo
- 95% Wilson confidence intervals, nominal cycle-time aggregation, and Matplotlib charts
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import os
import re
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

TRIAL_COLUMNS: tuple[str, ...] = (
    "timestamp_iso",
    "session_id",
    "dry_run",
    "area_id",
    "batch_id",
    "batch_seq",
    "expected_tubes",
    "detected_tubes",
    "tube_pos_in_batch",
    "tube_id",
    "label",
    "conf",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "center_px_x",
    "center_px_y",
    "p_base_x",
    "p_base_y",
    "p_base_z",
    "jaw_width_mm",
    "yolo_ms",
    "rayplane_ms",
    "t_approach_s",
    "t_pregrasp_s",
    "t_plunge_s",
    "t_close_s",
    "t_retreat_s",
    "t_ready_s",
    "t_pause_wait_s",
    "t_pick_total_s",
    "t_pick_active_s",
    "t_batch_s",
    "grasp_stalled",
    "closed_width_mm",
    "outcome",
    "prev_outcome",
    "notes",
)

BATCH_COLUMNS: tuple[str, ...] = (
    "timestamp_iso",
    "session_id",
    "dry_run",
    "area_id",
    "batch_id",
    "batch_seq",
    "expected_tubes",
    "detected_tubes",
    "queued_tubes",
    "completed_tubes",
    "batch_duration_s",
    "throughput_tpm",
    "batch_status",
    "prev_batch_status",
)

VALID_OUTCOMES: tuple[str, ...] = (
    "SUCCESS",
    "MISS_XY",
    "SLIP_RETREAT",
    "MISS_DETECT",
    "ABORTED",
    "ERROR",
    "EXCLUDED",
)


def sanitize_identifier(raw: Any, default: str = "area_1", max_len: int = 64) -> str:
    """Sanitize a free-text area_id or session_id cleanly for CSV and path safety."""
    text = str(raw or "").strip()
    if not text:
        return default
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    cleaned = cleaned.strip("._-")
    if not cleaned:
        return default
    return cleaned[:max_len]


def _utc_now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def _to_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _to_bool(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    s = str(val or "").strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def _normalize_row(raw: Mapping[str, Any], columns: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for col in columns:
        v = raw.get(col, "")
        out[col] = "" if v is None else str(v)
    return out


def _read_csv_rows(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.exists():
        return []
    rows: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue
            rows.append(_normalize_row(row, columns))
    return rows


def _atomic_write_csv(path: Path, columns: tuple[str, ...], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(columns))
            writer.writeheader()
            for r in rows:
                writer.writerow(_normalize_row(r, columns))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _append_csv_row(path: Path, columns: tuple[str, ...], row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    need_header = (not path.exists()) or (path.stat().st_size == 0)
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        if need_header:
            writer.writeheader()
        writer.writerow(_normalize_row(row, columns))
        f.flush()
        os.fsync(f.fileno())


class BenchmarkRecorder:
    """Thread-safe, atomic session CSV recorder for batch reliability & cycle-time benchmarks."""

    def __init__(
        self,
        base_dir: str | Path,
        dry_run: bool = False,
        default_session: Optional[str] = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.dry_run = bool(dry_run)
        self._lock = threading.RLock()

        self.armed: bool = False
        self.area_id: str = "area_1"
        self.expected_tubes: int = 4
        self.target_batches: int = 30

        initial_session = default_session or ("dryrun_test" if self.dry_run else "experiment_default")
        self.session_id: str = sanitize_identifier(initial_session, default="experiment_default")

        self._batches: list[dict[str, str]] = []
        self._trials: list[dict[str, str]] = []
        self._area_counts: dict[str, int] = {}
        self._next_batch_seq: int = 1
        self._load_session_unlocked()

    @property
    def session_dir(self) -> Path:
        return self.base_dir / self.session_id

    @property
    def trials_path(self) -> Path:
        return self.session_dir / "trials.csv"

    @property
    def batches_path(self) -> Path:
        return self.session_dir / "batches.csv"

    def _recompute_counters_unlocked(self) -> None:
        counts: dict[str, int] = {}
        max_seq = 0
        for b in self._batches:
            seq = _to_int(b.get("batch_seq"), 0)
            if seq > max_seq:
                max_seq = seq
            area = sanitize_identifier(b.get("area_id"), default="area_1")
            counts.setdefault(area, 0)
            if str(b.get("batch_status", "")).upper() != "EXCLUDED":
                counts[area] = counts.get(area, 0) + 1
        self._area_counts = counts
        self._next_batch_seq = max_seq + 1

    def _load_session_unlocked(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._batches = _read_csv_rows(self.batches_path, BATCH_COLUMNS)
        self._trials = _read_csv_rows(self.trials_path, TRIAL_COLUMNS)
        self._recompute_counters_unlocked()

    def set_session(self, session_id: str) -> str:
        with self._lock:
            self.session_id = sanitize_identifier(session_id, default="experiment_default")
            self._load_session_unlocked()
            return self.session_id

    def list_sessions(self) -> list[str]:
        with self._lock:
            if not self.base_dir.exists():
                return [self.session_id]
            names = sorted(p.name for p in self.base_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
            if self.session_id not in names:
                names.append(self.session_id)
            return sorted(set(names))

    def configure(
        self,
        *,
        armed: Optional[bool] = None,
        area_id: Optional[str] = None,
        expected_tubes: Optional[int] = None,
        target_batches: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if session_id is not None and sanitize_identifier(session_id, default=self.session_id) != self.session_id:
                self.set_session(session_id)
            if armed is not None:
                self.armed = bool(armed)
            if area_id is not None:
                self.area_id = sanitize_identifier(area_id, default="area_1")
            if expected_tubes is not None:
                self.expected_tubes = max(0, min(50, int(expected_tubes)))
            if target_batches is not None:
                self.target_batches = max(1, min(1000, int(target_batches)))
            return self.get_status_summary()

    def allocate_batch_id(self, area_id: Optional[str] = None) -> tuple[str, int, str]:
        with self._lock:
            area = sanitize_identifier(area_id or self.area_id, default="area_1")
            seq = self._next_batch_seq
            self._next_batch_seq += 1
            short = uuid.uuid4().hex[:6]
            batch_id = f"{area}_b{seq:04d}_{short}"
            return batch_id, seq, area

    def record_trial(self, trial: Mapping[str, Any]) -> dict[str, str]:
        with self._lock:
            row_in = dict(trial)
            row_in.setdefault("timestamp_iso", _utc_now_iso())
            row_in.setdefault("session_id", self.session_id)
            row_in.setdefault("dry_run", str(bool(self.dry_run)))
            row_in["area_id"] = sanitize_identifier(row_in.get("area_id", self.area_id), default="area_1")
            outcome = str(row_in.get("outcome", "SUCCESS")).upper()
            if outcome not in VALID_OUTCOMES:
                outcome = "ERROR"
            row_in["outcome"] = outcome
            row = _normalize_row(row_in, TRIAL_COLUMNS)
            _append_csv_row(self.trials_path, TRIAL_COLUMNS, row)
            self._trials.append(row)
            return row

    def record_batch(
        self,
        batch: Mapping[str, Any],
        *,
        backfill_t_batch_s: Optional[float] = None,
    ) -> dict[str, str]:
        with self._lock:
            row_in = dict(batch)
            row_in.setdefault("timestamp_iso", _utc_now_iso())
            row_in.setdefault("session_id", self.session_id)
            row_in.setdefault("dry_run", str(bool(self.dry_run)))
            row_in["area_id"] = sanitize_identifier(row_in.get("area_id", self.area_id), default="area_1")
            row_in.setdefault("batch_status", "COMPLETED")
            batch_id = str(row_in.get("batch_id", ""))
            if backfill_t_batch_s is not None and batch_id:
                t_val = f"{float(backfill_t_batch_s):.4f}"
                changed = False
                for tr in self._trials:
                    if tr.get("batch_id") == batch_id:
                        tr["t_batch_s"] = t_val
                        changed = True
                if changed:
                    _atomic_write_csv(self.trials_path, TRIAL_COLUMNS, self._trials)
            row = _normalize_row(row_in, BATCH_COLUMNS)
            _append_csv_row(self.batches_path, BATCH_COLUMNS, row)
            self._batches.append(row)
            self._recompute_counters_unlocked()
            return row

    def update_batch_outcomes(
        self,
        batch_id: str,
        outcomes_by_tube: Optional[Mapping[str, str]] = None,
        *,
        expected_tubes: Optional[int] = None,
        miss_detect_delta: int = 0,
    ) -> dict[str, Any]:
        """Update individual tube verdicts (including EXCLUDED) atomically."""
        with self._lock:
            target_batch = next((b for b in self._batches if b.get("batch_id") == batch_id), None)
            if target_batch is None:
                raise KeyError(f"Batch '{batch_id}' not found in session '{self.session_id}'.")

            batch_trials = [tr for tr in self._trials if tr.get("batch_id") == batch_id]
            if outcomes_by_tube:
                for idx, tr in enumerate(batch_trials):
                    pos_key = str(tr.get("tube_pos_in_batch") or (idx + 1))
                    row_key = f"row:{idx}"
                    new_out_raw = outcomes_by_tube.get(pos_key) or outcomes_by_tube.get(row_key)
                    if new_out_raw is None:
                        continue
                    new_out = str(new_out_raw).strip().upper()
                    if new_out not in VALID_OUTCOMES:
                        raise ValueError(f"Unsupported outcome: {new_out_raw!r}")
                    old_out = str(tr.get("outcome", "SUCCESS")).upper()
                    if new_out == "EXCLUDED" and old_out != "EXCLUDED":
                        tr["prev_outcome"] = old_out
                    elif new_out != "EXCLUDED" and old_out == "EXCLUDED":
                        tr["prev_outcome"] = ""
                    tr["outcome"] = new_out

            if expected_tubes is not None:
                exp_val = max(0, min(50, int(expected_tubes)))
                target_batch["expected_tubes"] = str(exp_val)
                for tr in batch_trials:
                    tr["expected_tubes"] = str(exp_val)

            if miss_detect_delta > 0:
                max_pos = max([_to_int(tr.get("tube_pos_in_batch"), 0) for tr in batch_trials] or [0])
                for k in range(int(miss_detect_delta)):
                    new_pos = max_pos + 1 + k
                    miss_row = _normalize_row(
                        {
                            "timestamp_iso": _utc_now_iso(),
                            "session_id": self.session_id,
                            "dry_run": target_batch.get("dry_run", str(bool(self.dry_run))),
                            "area_id": target_batch.get("area_id", self.area_id),
                            "batch_id": batch_id,
                            "batch_seq": target_batch.get("batch_seq", "0"),
                            "expected_tubes": target_batch.get("expected_tubes", "4"),
                            "detected_tubes": target_batch.get("detected_tubes", "0"),
                            "tube_pos_in_batch": str(new_pos),
                            "tube_id": "0",
                            "label": "Missed Detection (Manual)",
                            "t_batch_s": target_batch.get("batch_duration_s", ""),
                            "outcome": "MISS_DETECT",
                            "notes": "Added via post-batch miss-detect counter",
                        },
                        TRIAL_COLUMNS,
                    )
                    self._trials.append(miss_row)
                    batch_trials.append(miss_row)
            elif miss_detect_delta < 0:
                to_remove = abs(int(miss_detect_delta))
                removed = 0
                kept: list[dict[str, str]] = []
                for tr in reversed(self._trials):
                    if tr.get("batch_id") == batch_id and tr.get("outcome") == "MISS_DETECT" and removed < to_remove:
                        removed += 1
                        continue
                    kept.append(tr)
                kept.reverse()
                self._trials = kept
                batch_trials = [tr for tr in self._trials if tr.get("batch_id") == batch_id]

            # Auto-sync batch_status if all rows in the batch are EXCLUDED
            if batch_trials:
                all_excluded = all(tr.get("outcome") == "EXCLUDED" for tr in batch_trials)
                cur_bstat = str(target_batch.get("batch_status", "COMPLETED")).upper()
                if all_excluded and cur_bstat != "EXCLUDED":
                    target_batch["prev_batch_status"] = cur_bstat
                    target_batch["batch_status"] = "EXCLUDED"
                elif (not all_excluded) and cur_bstat == "EXCLUDED":
                    target_batch["batch_status"] = target_batch.get("prev_batch_status") or "COMPLETED"
                    target_batch["prev_batch_status"] = ""

            _atomic_write_csv(self.trials_path, TRIAL_COLUMNS, self._trials)
            _atomic_write_csv(self.batches_path, BATCH_COLUMNS, self._batches)
            self._recompute_counters_unlocked()
            return self.get_status_summary()

    def set_batch_excluded(self, batch_id: str, excluded: bool) -> dict[str, Any]:
        """Reversibly exclude or restore an entire batch, decrementing/restoring area count."""
        with self._lock:
            target_batch = next((b for b in self._batches if b.get("batch_id") == batch_id), None)
            if target_batch is None:
                raise KeyError(f"Batch '{batch_id}' not found in session '{self.session_id}'.")

            cur_bstat = str(target_batch.get("batch_status", "COMPLETED")).upper()
            if excluded:
                if cur_bstat != "EXCLUDED":
                    target_batch["prev_batch_status"] = cur_bstat
                    target_batch["batch_status"] = "EXCLUDED"
                for tr in self._trials:
                    if tr.get("batch_id") == batch_id:
                        old_out = str(tr.get("outcome", "SUCCESS")).upper()
                        if old_out != "EXCLUDED":
                            tr["prev_outcome"] = old_out
                            tr["outcome"] = "EXCLUDED"
            else:
                restored_bstat = target_batch.get("prev_batch_status") or "COMPLETED"
                if restored_bstat == "EXCLUDED":
                    restored_bstat = "COMPLETED"
                target_batch["batch_status"] = restored_bstat
                target_batch["prev_batch_status"] = ""
                for tr in self._trials:
                    if tr.get("batch_id") == batch_id and tr.get("outcome") == "EXCLUDED":
                        tr["outcome"] = tr.get("prev_outcome") or "SUCCESS"
                        tr["prev_outcome"] = ""

            _atomic_write_csv(self.trials_path, TRIAL_COLUMNS, self._trials)
            _atomic_write_csv(self.batches_path, BATCH_COLUMNS, self._batches)
            self._recompute_counters_unlocked()
            return self.get_status_summary()

    def undo_last_batch(self, batch_id: Optional[str] = None) -> dict[str, Any]:
        """Permanently delete the most recent (or specified) batch from CSVs & decrement area count."""
        with self._lock:
            if not self._batches:
                return self.get_status_summary()
            target_id = batch_id or self._batches[-1].get("batch_id", "")
            if not any(b.get("batch_id") == target_id for b in self._batches):
                raise KeyError(f"Batch '{target_id}' not found in session '{self.session_id}'.")

            self._batches = [b for b in self._batches if b.get("batch_id") != target_id]
            self._trials = [t for t in self._trials if t.get("batch_id") != target_id]
            _atomic_write_csv(self.trials_path, TRIAL_COLUMNS, self._trials)
            _atomic_write_csv(self.batches_path, BATCH_COLUMNS, self._batches)
            self._recompute_counters_unlocked()
            return self.get_status_summary()

    def get_status_summary(self) -> dict[str, Any]:
        with self._lock:
            known_areas = sorted(self._area_counts.keys())
            if self.area_id not in self._area_counts:
                area_counts_view = dict(self._area_counts)
                area_counts_view[self.area_id] = 0
                if self.area_id not in known_areas:
                    known_areas = sorted([*known_areas, self.area_id])
            else:
                area_counts_view = dict(self._area_counts)

            valid_batches = [b for b in self._batches if str(b.get("batch_status", "")).upper() != "EXCLUDED"]
            excluded_batches = len(self._batches) - len(valid_batches)
            valid_trials = [t for t in self._trials if str(t.get("outcome", "")).upper() != "EXCLUDED"]
            excluded_trials = len(self._trials) - len(valid_trials)
            success_trials = [t for t in valid_trials if t.get("outcome") == "SUCCESS"]

            last_batch_info: Optional[dict[str, Any]] = None
            if self._batches:
                lb = self._batches[-1]
                bid = lb.get("batch_id", "")
                lb_trials = [t for t in self._trials if t.get("batch_id") == bid]
                last_batch_info = {
                    "batch_id": bid,
                    "batch_seq": _to_int(lb.get("batch_seq"), 0),
                    "area_id": lb.get("area_id", ""),
                    "batch_status": lb.get("batch_status", "COMPLETED"),
                    "expected_tubes": _to_int(lb.get("expected_tubes"), self.expected_tubes),
                    "detected_tubes": _to_int(lb.get("detected_tubes"), 0),
                    "batch_duration_s": _to_float(lb.get("batch_duration_s"), 0.0),
                    "throughput_tpm": _to_float(lb.get("throughput_tpm"), 0.0),
                    "tubes": [
                        {
                            "pos": _to_int(t.get("tube_pos_in_batch"), idx + 1),
                            "tube_id": _to_int(t.get("tube_id"), 0),
                            "label": t.get("label", ""),
                            "outcome": t.get("outcome", "SUCCESS"),
                            "grasp_stalled": _to_bool(t.get("grasp_stalled")),
                            "closed_width_mm": _to_float(t.get("closed_width_mm")),
                            "t_pick_active_s": _to_float(t.get("t_pick_active_s")),
                        }
                        for idx, t in enumerate(lb_trials)
                    ],
                }

            return {
                "armed": self.armed,
                "dry_run": self.dry_run,
                "session_id": self.session_id,
                "sessions": self.list_sessions(),
                "area_id": self.area_id,
                "expected_tubes": self.expected_tubes,
                "target_batches": self.target_batches,
                "known_areas": known_areas,
                "area_counts": area_counts_view,
                "current_area_batches": area_counts_view.get(self.area_id, 0),
                "total_valid_batches": len(valid_batches),
                "excluded_batches_count": excluded_batches,
                "total_valid_trials": len(valid_trials),
                "excluded_trials_count": excluded_trials,
                "total_success_trials": len(success_trials),
                "trials_csv": str(self.trials_path),
                "last_batch": last_batch_info,
            }


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high) as fractions in [0, 1]."""
    if total <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, float(successes) / float(total)))
    n = float(total)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _stat_summary(values: Sequence[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "mean": None, "std": None, "p50": None, "p95": None}
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def _aggregate_area(
    area_trials: list[dict[str, str]],
    area_batches: list[dict[str, str]],
) -> dict[str, Any]:
    valid_trials = [t for t in area_trials if str(t.get("outcome", "")).upper() != "EXCLUDED"]
    valid_batches = [b for b in area_batches if str(b.get("batch_status", "")).upper() != "EXCLUDED"]

    outcome_counts: dict[str, int] = {k: 0 for k in VALID_OUTCOMES}
    for t in area_trials:
        oc = str(t.get("outcome", "ERROR")).upper()
        outcome_counts[oc] = outcome_counts.get(oc, 0) + 1

    n_valid = len(valid_trials)
    n_success = outcome_counts.get("SUCCESS", 0)
    n_miss_detect = outcome_counts.get("MISS_DETECT", 0)
    n_detected = max(0, n_valid - n_miss_detect)
    n_exec_attempts = sum(
        1 for t in valid_trials if str(t.get("outcome", "")).upper() in ("SUCCESS", "MISS_XY", "SLIP_RETREAT")
    )

    ci_lo, ci_hi = wilson_ci(n_success, n_valid)
    det_lo, det_hi = wilson_ci(n_detected, n_valid)
    exec_lo, exec_hi = wilson_ci(n_success, n_exec_attempts)

    nominal = [t for t in valid_trials if str(t.get("outcome", "")).upper() == "SUCCESS"]
    stage_fields = (
        "yolo_ms",
        "rayplane_ms",
        "t_approach_s",
        "t_pregrasp_s",
        "t_plunge_s",
        "t_close_s",
        "t_retreat_s",
        "t_ready_s",
        "t_pick_total_s",
        "t_pick_active_s",
    )
    timing = {}
    for sf in stage_fields:
        vals = [v for t in nominal if (v := _to_float(t.get(sf))) is not None]
        timing[sf] = _stat_summary(vals)

    tpms = [v for b in valid_batches if (v := _to_float(b.get("throughput_tpm"))) is not None and v > 0]
    confs = [v for t in valid_trials if str(t.get("outcome", "")) != "MISS_DETECT" and (v := _to_float(t.get("conf"))) is not None]
    widths_ok = [v for t in nominal if (v := _to_float(t.get("closed_width_mm"))) is not None]
    widths_miss = [
        v for t in valid_trials
        if str(t.get("outcome", "")) == "MISS_XY" and (v := _to_float(t.get("closed_width_mm"))) is not None
    ]

    # Hardware stall detector verification against physical SUCCESS / MISS_XY
    tp = fp = fn = tn = 0
    for t in valid_trials:
        stalled = _to_bool(t.get("grasp_stalled"))
        oc = str(t.get("outcome", "")).upper()
        if stalled is None or oc not in ("SUCCESS", "MISS_XY", "SLIP_RETREAT"):
            continue
        actual_grabbed = oc in ("SUCCESS", "SLIP_RETREAT")
        if stalled and actual_grabbed:
            tp += 1
        elif stalled and not actual_grabbed:
            fp += 1
        elif not stalled and actual_grabbed:
            fn += 1
        else:
            tn += 1

    return {
        "valid_batches": len(valid_batches),
        "excluded_batches": len(area_batches) - len(valid_batches),
        "valid_trials": n_valid,
        "excluded_trials": outcome_counts.get("EXCLUDED", 0),
        "outcome_counts": outcome_counts,
        "overall_success_rate": round(n_success / n_valid, 4) if n_valid > 0 else None,
        "overall_success_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "detection_recall": round(n_detected / n_valid, 4) if n_valid > 0 else None,
        "detection_recall_ci95": [round(det_lo, 4), round(det_hi, 4)],
        "grasp_exec_success_rate": round(n_success / n_exec_attempts, 4) if n_exec_attempts > 0 else None,
        "grasp_exec_ci95": [round(exec_lo, 4), round(exec_hi, 4)],
        "cycle_time": timing,
        "throughput_tpm": _stat_summary(tpms),
        "conf": _stat_summary(confs),
        "closed_width_success_mm": _stat_summary(widths_ok),
        "closed_width_miss_mm": _stat_summary(widths_miss),
        "stall_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def compute_benchmark_metrics(
    trials_rows: Sequence[dict[str, str]],
    batches_rows: Optional[Sequence[dict[str, str]]] = None,
) -> dict[str, Any]:
    """Compute overall and per-area reliability, cycle-time breakdown, and diagnostic statistics."""
    trials_list = list(trials_rows)
    batches_list = list(batches_rows or [])

    areas: list[str] = []
    for row in [*trials_list, *batches_list]:
        a = sanitize_identifier(row.get("area_id"), default="area_1")
        if a not in areas:
            areas.append(a)

    by_area: dict[str, Any] = {}
    for a in areas:
        a_trials = [t for t in trials_list if sanitize_identifier(t.get("area_id"), default="area_1") == a]
        a_batches = [b for b in batches_list if sanitize_identifier(b.get("area_id"), default="area_1") == a]
        by_area[a] = _aggregate_area(a_trials, a_batches)

    overall = _aggregate_area(trials_list, batches_list)
    return {
        "areas": areas,
        "overall": overall,
        "by_area": by_area,
    }


def format_benchmark_markdown(metrics: Mapping[str, Any], title: str = "YOLO Tube-Picking Benchmark Report") -> str:
    """Format reliability & cycle-time tables cleanly into Markdown for slides / docs."""
    ov = metrics["overall"]
    lines = [
        f"# {title}",
        "",
        f"- **Valid Batches / Excluded**: `{ov['valid_batches']}` / `{ov['excluded_batches']}`",
        f"- **Valid Tube Picks / Excluded**: `{ov['valid_trials']}` / `{ov['excluded_trials']}`",
    ]
    if ov["overall_success_rate"] is not None:
        lo, hi = ov["overall_success_ci95"]
        lines.append(
            f"- **End-to-End Grasp Success**: **{ov['overall_success_rate']*100:.1f}%** (95% CI: {lo*100:.1f}%–{hi*100:.1f}%)"
        )
    if ov["detection_recall"] is not None:
        lines.append(f"- **Detection Recall (`detected / expected`)**: **{ov['detection_recall']*100:.1f}%**")
    ct_active = ov["cycle_time"]["t_pick_active_s"]
    if ct_active["mean"] is not None:
        lines.append(
            f"- **Nominal Active Cycle Time**: **{ct_active['mean']:.2f} ± {ct_active['std']:.2f} s/tube** (P50={ct_active['p50']:.2f}s, P95={ct_active['p95']:.2f}s)"
        )
    tpm = ov["throughput_tpm"]
    if tpm["mean"] is not None:
        lines.append(f"- **Batch Throughput**: **{tpm['mean']:.2f} ± {tpm['std']:.2f} tubes/min**")

    lines.extend([
        "",
        "## Per-Area Reliability Summary",
        "",
        "| Area ID | Valid Batches | Valid Tubes | Excluded | Det. Recall | Grasp Success (95% CI) | Active Cycle (s) | Throughput (tubes/min) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for area in metrics["areas"]:
        am = metrics["by_area"][area]
        det_str = f"{am['detection_recall']*100:.1f}%" if am["detection_recall"] is not None else "N/A"
        if am["overall_success_rate"] is not None:
            lo, hi = am["overall_success_ci95"]
            succ_str = f"{am['overall_success_rate']*100:.1f}% ({lo*100:.1f}-{hi*100:.1f}%)"
        else:
            succ_str = "N/A"
        act = am["cycle_time"]["t_pick_active_s"]
        act_str = f"{act['mean']:.2f} ± {act['std']:.2f}" if act["mean"] is not None else "N/A"
        atpm = am["throughput_tpm"]
        tpm_str = f"{atpm['mean']:.2f}" if atpm["mean"] is not None else "N/A"
        lines.append(
            f"| `{area}` | {am['valid_batches']} | {am['valid_trials']} | {am['excluded_trials']} | {det_str} | {succ_str} | {act_str} | {tpm_str} |"
        )

    lines.extend([
        "",
        "## Nominal Cycle-Time Stage Breakdown (`outcome == SUCCESS`)",
        "",
        "| Stage | Unit | N | Mean | Std | P50 | P95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    stage_labels = (
        ("yolo_ms", "YOLO Inference", "ms"),
        ("rayplane_ms", "2D->3D Ray-Plane Projection", "ms"),
        ("t_approach_s", "Approach Waypoints", "s"),
        ("t_pregrasp_s", "Pre-Grasp Hover", "s"),
        ("t_plunge_s", "Grasp Plunge", "s"),
        ("t_close_s", "Gripper Close & Stall Detect", "s"),
        ("t_retreat_s", "Retreat Waypoints", "s"),
        ("t_ready_s", "Return to Ready Pose", "s"),
        ("t_pick_active_s", "Total Active Pick Cycle", "s"),
    )
    for key, label, unit in stage_labels:
        st = ov["cycle_time"][key]
        if st["n"]:
            lines.append(f"| {label} | {unit} | {st['n']} | {st['mean']:.3f} | {st['std']:.3f} | {st['p50']:.3f} | {st['p95']:.3f} |")

    lines.extend(["", "## Outcome Distribution (Overall Valid)", ""])
    oc = ov["outcome_counts"]
    lines.append(", ".join(f"`{k}`: {v}" for k, v in oc.items() if v > 0 or k in ("SUCCESS", "MISS_XY", "SLIP_RETREAT", "MISS_DETECT")))
    lines.append("")
    return "\n".join(lines)


def _generate_cv2_fallback_plots(
    metrics: Mapping[str, Any],
    areas: Sequence[str],
    out_dir: Path,
) -> list[Path]:
    """Render minimal bar-summary PNGs via OpenCV when Matplotlib is unavailable."""
    import cv2
    import numpy as np

    specs = (
        ("success_rate_by_area.png", "Grasp Success Rate by Area", lambda a: f"{(metrics['by_area'][a]['overall_success_rate'] or 0.0) * 100.0:.1f}%", lambda a: metrics["by_area"][a]["overall_success_rate"] or 0.0),
        ("cycle_time_breakdown.png", "Mean Pick Cycle Time (s)", lambda a: f"{(metrics['by_area'][a]['cycle_time']['t_pick_active_s']['mean'] or 0.0):.2f}s", lambda a: min(1.0, (metrics["by_area"][a]["cycle_time"]["t_pick_active_s"]["mean"] or 0.0) / 15.0)),
        ("reliability_diagnostics.png", "Valid Trials per Area", lambda a: f"n={metrics['by_area'][a]['valid_trials']}", lambda a: min(1.0, metrics["by_area"][a]["valid_trials"] / max(1, max(metrics["by_area"][k]["valid_trials"] for k in areas)))),
    )
    generated: list[Path] = []
    for fname, title, label_fn, frac_fn in specs:
        canvas = np.full((360, 720, 3), 250, dtype=np.uint8)
        cv2.putText(canvas, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 41, 59), 2, cv2.LINE_AA)
        for idx, area in enumerate(areas[:8]):
            y = 78 + idx * 32
            frac = max(0.0, min(1.0, float(frac_fn(area))))
            cv2.putText(canvas, f"{area[:18]:18s} {label_fn(area)}", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (51, 65, 85), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (300, y - 14), (300 + int(380 * frac), y + 2), (14, 165, 233), -1)
        p = out_dir / fname
        cv2.imwrite(str(p), canvas)
        generated.append(p)
    return generated


def generate_benchmark_plots(
    metrics: Mapping[str, Any],
    trials_rows: Sequence[dict[str, str]],
    output_dir: str | Path,
) -> list[Path]:
    """Render publication-quality PNG charts cleanly via headless Matplotlib."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    areas = metrics["areas"]
    if not areas:
        return generated

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return _generate_cv2_fallback_plots(metrics, areas, out_dir)

    # 1. Success Rate & Failure Breakdown by Area
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.3, 1.0]})
    x = np.arange(len(areas))
    rates = [(metrics["by_area"][a]["overall_success_rate"] or 0.0) * 100.0 for a in areas]
    ci_lo = [max(0.0, r - (metrics["by_area"][a]["overall_success_ci95"][0] * 100.0)) for a, r in zip(areas, rates)]
    ci_hi = [max(0.0, (metrics["by_area"][a]["overall_success_ci95"][1] * 100.0) - r) for a, r in zip(areas, rates)]

    bars = ax1.bar(x, rates, yerr=[ci_lo, ci_hi], capsize=5, color="#0ea5e9", edgecolor="#0369a1", alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(areas, rotation=20, ha="right")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Grasp Success Rate (%)")
    ax1.set_title("Grasp Success Rate by Workspace Area (95% Wilson CI)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, r in zip(bars, rates):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, min(102, r + 4), f"{r:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    outcome_cats = ("SUCCESS", "MISS_XY", "SLIP_RETREAT", "MISS_DETECT", "ABORTED", "ERROR")
    colors = ("#10b981", "#ef4444", "#f59e0b", "#a855f7", "#64748b", "#dc2626")
    bottom = np.zeros(len(areas))
    for cat, col in zip(outcome_cats, colors):
        counts = np.array([metrics["by_area"][a]["outcome_counts"].get(cat, 0) for a in areas], dtype=float)
        if np.any(counts > 0):
            ax2.bar(x, counts, bottom=bottom, label=cat, color=col, alpha=0.9)
            bottom += counts
    ax2.set_xticks(x)
    ax2.set_xticklabels(areas, rotation=20, ha="right")
    ax2.set_ylabel("Valid Tube Trials (Excluding EXCLUDED)")
    ax2.set_title("Outcome Breakdown per Area")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p1 = out_dir / "success_rate_by_area.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated.append(p1)

    # 2. Stacked Cycle-Time Breakdown per Area
    fig, ax = plt.subplots(figsize=(10, 5))
    stage_specs = (
        ("t_approach_s", "Approach", "#6366f1"),
        ("t_pregrasp_s", "Pre-grasp", "#38bdf8"),
        ("t_plunge_s", "Grasp Plunge", "#0284c7"),
        ("t_close_s", "Gripper Close", "#f59e0b"),
        ("t_retreat_s", "Retreat", "#10b981"),
        ("t_ready_s", "Return Ready", "#8b5cf6"),
    )
    bottom = np.zeros(len(areas))
    for skey, slabel, scol in stage_specs:
        means = np.array([metrics["by_area"][a]["cycle_time"][skey]["mean"] or 0.0 for a in areas], dtype=float)
        ax.bar(x, means, bottom=bottom, label=slabel, color=scol, alpha=0.92)
        bottom += means
    for idx_a, total_h in enumerate(bottom):
        if total_h > 0:
            ax.text(x[idx_a], total_h + 0.25, f"{total_h:.2f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
    yolo_ov = metrics["overall"]["cycle_time"]["yolo_ms"]["mean"]
    rp_ov = metrics["overall"]["cycle_time"]["rayplane_ms"]["mean"]
    subtitle = "Nominal Clean Picks (outcome == SUCCESS)"
    if yolo_ov is not None:
        subtitle += f" | Background Perception: YOLO={yolo_ov:.1f}ms, 2D->3D={rp_ov or 0.0:.2f}ms"
    ax.set_xticks(x)
    ax.set_xticklabels(areas, rotation=20, ha="right")
    ax.set_ylabel("Mean Cycle Time per Tube (seconds)")
    ax.set_title(f"Cycle-Time Breakdown by Area\n{subtitle}")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    p2 = out_dir / "cycle_time_breakdown.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    generated.append(p2)

    # 3. Diagnostic Distributions (Closed Gripper Width & Active Pick Trend)
    valid_trials = [t for t in trials_rows if str(t.get("outcome", "")).upper() != "EXCLUDED"]
    fig, (d1, d2) = plt.subplots(1, 2, figsize=(12, 4.5))
    w_ok = [v for t in valid_trials if t.get("outcome") == "SUCCESS" and (v := _to_float(t.get("closed_width_mm"))) is not None]
    w_fail = [v for t in valid_trials if t.get("outcome") == "MISS_XY" and (v := _to_float(t.get("closed_width_mm"))) is not None]
    if w_ok or w_fail:
        if w_ok:
            d1.hist(w_ok, bins=15, alpha=0.75, color="#10b981", label=f"SUCCESS (n={len(w_ok)})")
        if w_fail:
            d1.hist(w_fail, bins=15, alpha=0.75, color="#ef4444", label=f"MISS_XY (n={len(w_fail)})")
        d1.set_xlabel("Measured Closed Jaw Width (mm)")
        d1.set_ylabel("Count")
        d1.set_title("Proprioceptive Jaw-Width Contact Separation")
        d1.legend(fontsize=8)
        d1.grid(axis="y", linestyle="--", alpha=0.35)
    else:
        d1.text(0.5, 0.5, "No closed_width_mm samples recorded\n(Simulated dry-run or disabled)", ha="center", va="center")
        d1.set_title("Proprioceptive Jaw-Width Separation")

    nom_times = [v for t in valid_trials if t.get("outcome") == "SUCCESS" and (v := _to_float(t.get("t_pick_active_s"))) is not None]
    if nom_times:
        d2.plot(np.arange(1, len(nom_times) + 1), nom_times, marker="o", markersize=3, linewidth=1.2, color="#0ea5e9")
        d2.set_xlabel("Nominal Pick Sequence #")
        d2.set_ylabel("Active Pick Cycle Time (s)")
        d2.set_title("Endurance Stability: Active Cycle Time vs. Pick #")
        d2.grid(True, linestyle="--", alpha=0.35)
    else:
        d2.text(0.5, 0.5, "No nominal SUCCESS picks recorded", ha="center", va="center")
        d2.set_title("Endurance Stability")
    fig.tight_layout()
    p3 = out_dir / "reliability_diagnostics.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(p3)

    return generated
