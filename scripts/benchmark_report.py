#!/usr/bin/env python3
"""Offline report & presentation chart generator for Tube-Picking Benchmarks.

Usage:
    python scripts/benchmark_report.py --session experiment_default
    python scripts/benchmark_report.py --csv data/benchmarks/experiment_default/trials.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.benchmark_utils import (
    BATCH_COLUMNS,
    TRIAL_COLUMNS,
    _read_csv_rows,
    compute_benchmark_metrics,
    format_benchmark_markdown,
    generate_benchmark_plots,
    sanitize_identifier,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Tube-Picking Benchmark CSV logs and generate presentation plots.")
    parser.add_argument("--session", default=None, help="Benchmark session folder name inside data/benchmarks/")
    parser.add_argument("--csv", default=None, help="Explicit path to trials.csv (overrides --session)")
    parser.add_argument("--batches-csv", default=None, help="Optional explicit path to batches.csv")
    parser.add_argument("--base-dir", default="data/benchmarks", help="Benchmark root directory (default: data/benchmarks)")
    parser.add_argument("--out-dir", default=None, help="Output directory for PNG charts and summaries")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = Path(args.base_dir)
    if not base_dir.is_absolute():
        base_dir = PROJECT_ROOT / base_dir

    if args.csv:
        trials_path = Path(args.csv)
        if not trials_path.is_absolute():
            trials_path = PROJECT_ROOT / trials_path
        batches_path = Path(args.batches_csv) if args.batches_csv else (trials_path.parent / "batches.csv")
        session_label = trials_path.parent.name
    else:
        sess = sanitize_identifier(args.session or "experiment_default", default="experiment_default")
        trials_path = base_dir / sess / "trials.csv"
        batches_path = base_dir / sess / "batches.csv"
        session_label = sess

    if not trials_path.exists():
        print(f"Error: trials CSV not found: {trials_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else (trials_path.parent / "report")
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    trials_rows = _read_csv_rows(trials_path, TRIAL_COLUMNS)
    batches_rows = _read_csv_rows(batches_path, BATCH_COLUMNS)
    metrics = compute_benchmark_metrics(trials_rows, batches_rows)
    md_text = format_benchmark_markdown(metrics, title=f"Tube-Picking Benchmark Report ({session_label})")

    md_path = out_dir / "benchmark_summary.md"
    json_path = out_dir / "benchmark_summary.json"
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_paths = generate_benchmark_plots(metrics, trials_rows, out_dir)
    print(md_text)
    print(f"Saved Markdown report : {md_path}")
    print(f"Saved JSON metrics    : {json_path}")
    for p in plot_paths:
        print(f"Saved chart           : {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
