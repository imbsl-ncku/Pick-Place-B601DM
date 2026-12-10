"""Vibration and dynamic tracking analysis utilities for reBot Arm B601.

Provides strictly consistent, zero-referenced tracking metrics, zero-phase
high-pass filtering (>2 Hz) to separate slow trajectory-following lag from
high-frequency mechanical chatter/stick-slip, uniform-grid FFT spectral analysis,
per-phase regime breakdowns, data-quality diagnostics, CSV persistence, and
publication-quality plotting.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure headless matplotlib backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_HIGHPASS_HZ = 2.0
HOLD_CMD_PTP_THRESHOLD_RAD = 1e-4
MOVING_CMD_VEL_THRESHOLD_RAD_S = 0.015


@dataclass
class VibrationDataset:
    """Container holding recorded joint, Cartesian, and timing data."""

    time_s: np.ndarray              # (N,) monotonic timestamps (seconds from start)
    q_cmd: np.ndarray               # (N, n_joints) commanded joint angles (rad)
    q_act: np.ndarray               # (N, n_joints) actual encoder joint angles (rad)
    phases: List[str]               # (N,) execution phase tags ('stationary', etc.)
    v_act: Optional[np.ndarray] = None    # (N, n_joints) actual joint velocities (rad/s)
    tau_act: Optional[np.ndarray] = None  # (N, n_joints) actual motor torques (Nm)

    # Cartesian trajectories computed via Forward Kinematics (Pinocchio)
    cart_cmd: Optional[np.ndarray] = None  # (N, 3) [x, y, z] in meters
    cart_act: Optional[np.ndarray] = None  # (N, 3) [x, y, z] in meters

    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_samples(self) -> int:
        return len(self.time_s)

    @property
    def num_joints(self) -> int:
        return self.q_cmd.shape[1] if self.q_cmd.ndim > 1 else 0

    @property
    def duration_s(self) -> float:
        if len(self.time_s) < 2:
            return 0.0
        return float(self.time_s[-1] - self.time_s[0])

    @property
    def sampling_rate_hz(self) -> float:
        """Median sampling rate (robust against occasional USB/OS gap spikes)."""
        if len(self.time_s) < 2:
            return 0.0
        dt = np.diff(self.time_s)
        pos_dt = dt[dt > 0]
        if len(pos_dt) == 0:
            return 0.0
        med_dt = float(np.median(pos_dt))
        return 1.0 / med_dt if med_dt > 0 else 0.0

    @property
    def joint_errors(self) -> np.ndarray:
        """Signed tracking error e(t) = q_act - q_cmd in radians."""
        return self.q_act - self.q_cmd

    @property
    def cartesian_errors_m(self) -> Optional[np.ndarray]:
        """Signed Cartesian error [dx, dy, dz] = cart_act - cart_cmd in meters."""
        if self.cart_act is not None and self.cart_cmd is not None:
            return self.cart_act - self.cart_cmd
        return None

    @property
    def cartesian_norm_errors_mm(self) -> Optional[np.ndarray]:
        """Cartesian 3D Euclidean error ||p_act - p_cmd|| in millimeters."""
        err_m = self.cartesian_errors_m
        if err_m is not None:
            return np.linalg.norm(err_m, axis=1) * 1000.0
        return None


# ---------------------------------------------------------------------------
# Forward Kinematics Calculation
# ---------------------------------------------------------------------------

def compute_cartesian_trajectories(
    q_cmd: np.ndarray,
    q_act: np.ndarray,
    repo_root: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute end-effector Cartesian XYZ trajectories for commanded and actual joints."""
    try:
        from reBotArm_control_py.kinematics import compute_fk, load_robot_model, pad_q_for_model
        model = load_robot_model()
    except Exception as exc:
        print(f"[VibrationUtils] Forward kinematics unavailable: {exc}")
        return None, None

    n_samples, n_joints = q_cmd.shape
    cart_cmd = np.zeros((n_samples, 3), dtype=np.float64)
    cart_act = np.zeros((n_samples, 3), dtype=np.float64)

    for i in range(n_samples):
        q_c_padded = pad_q_for_model(model, q_cmd[i], n_joints)
        q_a_padded = pad_q_for_model(model, q_act[i], n_joints)

        pos_c, _, _ = compute_fk(model, q_c_padded)
        pos_a, _, _ = compute_fk(model, q_a_padded)

        cart_cmd[i] = pos_c
        cart_act[i] = pos_a

    return cart_cmd, cart_act


# ---------------------------------------------------------------------------
# Statistical Metrics Calculation
# ---------------------------------------------------------------------------

@dataclass
class MetricSummary:
    rms: float
    p2p: float
    max_dev: float
    mean: float
    std: float


def calculate_metrics(
    actual: np.ndarray,
    reference: Optional[np.ndarray] = None,
) -> MetricSummary:
    """Calculate RMS, Peak-to-Peak (P2P), Max Deviation, Mean, and Std.

    When `reference` is provided (including `np.zeros_like(err)` for precomputed
    error signals), all five statistics are evaluated strictly on `e = actual - reference`:
      - `rms`: zero-referenced root mean square sqrt(mean(e^2))
      - `mean`: signed mean error / bias
      - `std`: centered standard deviation sqrt(mean((e - mean(e))^2))
      - `p2p`: error peak-to-peak excursion max(e) - min(e)
      - `max_dev`: max(|e|)

    When `reference` is None, statistics characterize fluctuation around `mean(actual)`:
      - `rms` equals `std`, `max_dev` equals max(|actual - mean|), `p2p` equals ptp(actual).
    """
    if len(actual) == 0:
        return MetricSummary(rms=0.0, p2p=0.0, max_dev=0.0, mean=0.0, std=0.0)

    actual_arr = np.asarray(actual, dtype=np.float64)
    finite_mask = np.isfinite(actual_arr)
    if reference is not None:
        ref_arr = np.asarray(reference, dtype=np.float64)
        finite_mask = finite_mask & np.isfinite(ref_arr)
        err = actual_arr[finite_mask] - ref_arr[finite_mask]
        if len(err) == 0:
            return MetricSummary(rms=0.0, p2p=0.0, max_dev=0.0, mean=0.0, std=0.0)
        mean_val = float(np.mean(err))
        std_val = float(np.std(err))
        rms_val = float(np.sqrt(np.mean(err ** 2)))
        p2p_val = float(np.ptp(err))
        max_dev = float(np.max(np.abs(err)))
    else:
        valid = actual_arr[finite_mask]
        if len(valid) == 0:
            return MetricSummary(rms=0.0, p2p=0.0, max_dev=0.0, mean=0.0, std=0.0)
        mean_val = float(np.mean(valid))
        centered = valid - mean_val
        std_val = float(np.sqrt(np.mean(centered ** 2)))
        rms_val = std_val
        p2p_val = float(np.ptp(centered))
        max_dev = float(np.max(np.abs(centered)))

    return MetricSummary(
        rms=rms_val,
        p2p=p2p_val,
        max_dev=max_dev,
        mean=mean_val,
        std=std_val,
    )


# ---------------------------------------------------------------------------
# Signal Conditioning: Uniform Resampling, Zero-Phase High-Pass & FFT
# ---------------------------------------------------------------------------

def resample_uniform(
    time_s: np.ndarray,
    signal: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Resample an irregularly spaced 1D time series onto a uniform monotonic grid."""
    t = np.asarray(time_s, dtype=np.float64).reshape(-1)
    y = np.asarray(signal, dtype=np.float64).reshape(-1)
    n = min(len(t), len(y))
    if n < 2:
        return t[:n], y[:n], 0.0

    t = t[:n]
    y = y[:n]
    finite = np.isfinite(t) & np.isfinite(y)
    t = t[finite]
    y = y[finite]
    if len(t) < 2:
        return t, y, 0.0

    # Keep strictly increasing timestamps to guarantee valid np.interp
    keep = np.concatenate(([True], np.diff(t) > 1e-9))
    t = t[keep]
    y = y[keep]
    if len(t) < 2:
        return t, y, 0.0

    t_u = np.linspace(t[0], t[-1], len(t), dtype=np.float64)
    dt_u = float(t_u[1] - t_u[0])
    y_u = np.interp(t_u, t, y)
    return t_u, y_u, dt_u


def _biquad_filter(x: np.ndarray, b: Tuple[float, float, float], a1: float, a2: float) -> np.ndarray:
    """Direct Form II Transposed IIR biquad filter (a0 = 1.0)."""
    b0, b1, b2 = b
    y = np.empty_like(x, dtype=np.float64)
    z1 = 0.0
    z2 = 0.0
    for i in range(len(x)):
        xi = float(x[i])
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        y[i] = yi
    return y


def zero_phase_highpass(
    time_s: np.ndarray,
    signal: np.ndarray,
    cutoff_hz: float = DEFAULT_HIGHPASS_HZ,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply zero-phase 4th-order Butterworth high-pass filter on a uniform grid.

    Uses odd-symmetric reflection padding + forward/backward 2nd-order biquad
    filtering (equivalent to filtfilt) to cleanly isolate >`cutoff_hz` mechanical
    vibration from slow trajectory lag without phase shift or step-edge ringing.
    """
    t_u, y_u, dt_u = resample_uniform(time_s, signal)
    n = len(y_u)
    if n < 8 or dt_u <= 0.0 or cutoff_hz <= 0.0:
        return t_u, y_u - np.mean(y_u) if n > 0 else y_u

    nyquist = 0.5 / dt_u
    duration = float(t_u[-1] - t_u[0])
    if cutoff_hz >= 0.9 * nyquist or duration < 0.35 / cutoff_hz:
        # Segment too short or Nyquist too low for IIR: fall back to linear detrend
        slope_t = t_u - t_u[0]
        coeffs = np.polyfit(slope_t, y_u, 1)
        return t_u, y_u - np.polyval(coeffs, slope_t)

    # Bilinear transform for 2nd-order Butterworth high-pass filter
    k = float(np.tan(np.pi * cutoff_hz * dt_u))
    k2 = k * k
    rt2_k = np.sqrt(2.0) * k
    denom = 1.0 + rt2_k + k2
    b0 = 1.0 / denom
    b1 = -2.0 / denom
    b2 = 1.0 / denom
    a1 = 2.0 * (k2 - 1.0) / denom
    a2 = (1.0 - rt2_k + k2) / denom

    # Odd boundary reflection around endpoints suppresses startup/ending transients
    padlen = min(n - 1, max(12, int(round(1.5 / (cutoff_hz * dt_u)))))
    left_ext = 2.0 * y_u[0] - y_u[1 : padlen + 1][::-1]
    right_ext = 2.0 * y_u[-1] - y_u[-2 : -padlen - 2 : -1]
    padded = np.concatenate([left_ext, y_u, right_ext])

    # Remove DC before filtering, then run forward + backward pass for zero phase
    base_val = float(padded[0])
    fwd = _biquad_filter(padded - base_val, (b0, b1, b2), a1, a2)
    bwd = _biquad_filter(fwd[::-1], (b0, b1, b2), a1, a2)[::-1]
    filtered = bwd[padlen : padlen + n]
    return t_u, filtered - float(np.mean(filtered))


@dataclass
class FFTSpectrum:
    frequencies_hz: np.ndarray        # (K,) frequency bins (0 to Nyquist)
    amplitudes: np.ndarray            # (K,) single-sided amplitude spectrum
    peak_frequencies_hz: List[float]  # top dominant vibration frequencies
    peak_amplitudes: List[float]      # amplitudes at peak frequencies


def compute_fft(
    time_s: np.ndarray,
    signal: np.ndarray,
    top_k: int = 3,
    min_freq_hz: float = 0.5,
    highpass_cutoff_hz: Optional[float] = None,
) -> FFTSpectrum:
    """Compute one-sided Hann-windowed FFT after uniform-grid resampling."""
    if len(signal) < 4:
        empty = np.array([], dtype=np.float64)
        return FFTSpectrum(frequencies_hz=empty, amplitudes=empty, peak_frequencies_hz=[], peak_amplitudes=[])

    if highpass_cutoff_hz is not None and highpass_cutoff_hz > 0.0:
        t_u, detrended = zero_phase_highpass(time_s, signal, cutoff_hz=highpass_cutoff_hz)
        dt = float(t_u[1] - t_u[0]) if len(t_u) >= 2 else 0.005
        eff_min_freq = max(float(min_freq_hz), float(highpass_cutoff_hz))
    else:
        t_u, y_u, dt = resample_uniform(time_s, signal)
        detrended = y_u - np.mean(y_u) if len(y_u) > 0 else y_u
        eff_min_freq = float(min_freq_hz)

    n = len(detrended)
    if n < 4 or dt <= 0.0:
        empty = np.array([], dtype=np.float64)
        return FFTSpectrum(frequencies_hz=empty, amplitudes=empty, peak_frequencies_hz=[], peak_amplitudes=[])

    window = np.hanning(n)
    windowed_signal = detrended * window
    win_scale = float(np.mean(window)) or 1.0

    rfft_vals = np.fft.rfft(windowed_signal)
    freqs = np.fft.rfftfreq(n, d=dt)
    amplitudes = (2.0 / (n * win_scale)) * np.abs(rfft_vals)
    if len(amplitudes) > 0:
        amplitudes[0] /= 2.0

    valid_idx = np.where(freqs >= eff_min_freq)[0]
    peak_freqs: List[float] = []
    peak_amps: List[float] = []

    if len(valid_idx) > 2:
        valid_amps = amplitudes[valid_idx]
        valid_freqs = freqs[valid_idx]
        local_peaks = []
        for j in range(1, len(valid_amps) - 1):
            if valid_amps[j] > valid_amps[j - 1] and valid_amps[j] > valid_amps[j + 1]:
                local_peaks.append((valid_freqs[j], valid_amps[j]))

        local_peaks.sort(key=lambda item: item[1], reverse=True)
        for f, a in local_peaks[:top_k]:
            peak_freqs.append(round(float(f), 2))
            peak_amps.append(float(a))

    return FFTSpectrum(
        frequencies_hz=freqs,
        amplitudes=amplitudes,
        peak_frequencies_hz=peak_freqs,
        peak_amplitudes=peak_amps,
    )


# ---------------------------------------------------------------------------
# Stick-Slip & Data Quality Diagnostics
# ---------------------------------------------------------------------------

def _stick_slip_flat_fraction(
    time_s: np.ndarray,
    q_cmd: np.ndarray,
    q_act: np.ndarray,
    cmd_vel_thresh: float = MOVING_CMD_VEL_THRESHOLD_RAD_S,
) -> Tuple[float, int]:
    """Measure % of active moving ticks where actual encoder position stayed unchanged."""
    if len(time_s) < 3:
        return 0.0, 0
    dt = np.diff(time_s)
    safe_dt = np.where(dt > 1e-6, dt, 1.0)
    v_cmd = np.abs(np.diff(q_cmd)) / safe_dt
    moving = (dt > 1e-6) & (v_cmd > cmd_vel_thresh)
    moving_count = int(np.sum(moving))
    if moving_count == 0:
        return 0.0, 0
    dq_act = np.abs(np.diff(q_act))
    flat_pct = float(np.mean(dq_act[moving] < 1e-6) * 100.0)
    return flat_pct, moving_count


def analyze_data_quality(dataset: VibrationDataset) -> Dict[str, Any]:
    """Audit sampling regularity, dropped frames, non-finite values, and saturation."""
    warnings: List[str] = []
    t = np.asarray(dataset.time_s, dtype=np.float64)
    n = len(t)

    non_monotonic = 0
    dropped_ticks = 0
    median_dt_ms = 0.0
    min_dt_ms = 0.0
    max_dt_ms = 0.0
    dt_jitter_cv_pct = 0.0
    median_rate_hz = 0.0

    if n >= 2:
        dt = np.diff(t)
        non_monotonic = int(np.sum(dt <= 0.0))
        pos_dt = dt[dt > 0.0]
        if len(pos_dt) > 0:
            med_dt = float(np.median(pos_dt))
            mean_dt = float(np.mean(pos_dt))
            median_dt_ms = med_dt * 1000.0
            min_dt_ms = float(np.min(pos_dt)) * 1000.0
            max_dt_ms = float(np.max(pos_dt)) * 1000.0
            median_rate_hz = 1.0 / med_dt if med_dt > 0 else 0.0
            dt_jitter_cv_pct = (float(np.std(pos_dt)) / mean_dt * 100.0) if mean_dt > 0 else 0.0
            dropped_ticks = int(np.sum(pos_dt > 2.5 * med_dt))

    nan_count = int(np.sum(~np.isfinite(t)) + np.sum(~np.isfinite(dataset.q_cmd)) + np.sum(~np.isfinite(dataset.q_act)))
    if dataset.v_act is not None:
        nan_count += int(np.sum(~np.isfinite(dataset.v_act)))
    if dataset.tau_act is not None:
        nan_count += int(np.sum(~np.isfinite(dataset.tau_act)))

    # Check if command changed yet telemetry arrays stayed completely zero (simulated or missing stream)
    cmd_span = float(np.max(np.ptp(dataset.q_cmd, axis=0))) if n > 0 else 0.0
    vel_all_zero = dataset.v_act is None or float(np.max(np.abs(dataset.v_act))) < 1e-9
    tau_saturated_joints: List[int] = []
    if dataset.tau_act is not None and dataset.tau_act.shape[0] > 0:
        # DM4340P ~10 Nm / DM4310 ~7 Nm ceiling check; flag sustained high torque (>6.5 Nm on wrist J4..J6, >9.5 Nm on J1..J3)
        for j in range(dataset.num_joints):
            ceil_nm = 6.5 if j >= 3 else 9.5
            if float(np.max(np.abs(dataset.tau_act[:, j]))) >= ceil_nm:
                tau_saturated_joints.append(j + 1)

    if non_monotonic > 0:
        warnings.append(f"{non_monotonic} non-monotonic/duplicate timestamp(s) detected.")
    if dropped_ticks > 0:
        warnings.append(f"{dropped_ticks} sampling gap(s) > 2.5x median dt ({median_dt_ms:.2f} ms, max gap {max_dt_ms:.2f} ms).")
    if dt_jitter_cv_pct > 25.0:
        warnings.append(f"High sampling jitter CV={dt_jitter_cv_pct:.1f}% (uniform resampling applied for FFT/filtering).")
    if nan_count > 0:
        warnings.append(f"{nan_count} NaN/Inf numeric entries detected in raw logs.")
    if cmd_span > 1e-3 and vel_all_zero:
        warnings.append("v_act telemetry is all zeros during motion (expected in dry-run, check feedback on hardware).")
    if tau_saturated_joints:
        warnings.append(f"Near-ceiling torque clipping observed on joint(s) {tau_saturated_joints}.")

    return {
        "sample_count": n,
        "median_rate_hz": round(median_rate_hz, 2),
        "median_dt_ms": round(median_dt_ms, 3),
        "min_dt_ms": round(min_dt_ms, 3),
        "max_dt_ms": round(max_dt_ms, 3),
        "dt_jitter_cv_pct": round(dt_jitter_cv_pct, 2),
        "non_monotonic_ticks": non_monotonic,
        "dropped_ticks": dropped_ticks,
        "nan_inf_count": nan_count,
        "vel_telemetry_present": not vel_all_zero,
        "tau_saturated_joints": tau_saturated_joints,
        "warnings": warnings,
    }


def _contiguous_phase_runs(phases: List[str]) -> List[Tuple[str, int, int]]:
    """Return ordered list of (phase_name, start_idx, end_idx_exclusive) contiguous segments."""
    if not phases:
        return []
    runs: List[Tuple[str, int, int]] = []
    start = 0
    cur = phases[0]
    for i in range(1, len(phases)):
        if phases[i] != cur:
            runs.append((cur, start, i))
            cur = phases[i]
            start = i
    runs.append((cur, start, len(phases)))
    return runs


# ---------------------------------------------------------------------------
# CSV Persistence
# ---------------------------------------------------------------------------

def save_vibration_csv(dataset: VibrationDataset, file_path: Path | str) -> None:
    """Save full time-series dataset to CSV file."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    n_samples = dataset.num_samples
    n_joints = dataset.num_joints

    headers = ["time_s", "phase"]
    for j in range(n_joints):
        headers.extend([f"q_cmd_{j+1}_rad", f"q_act_{j+1}_rad", f"q_err_{j+1}_mrad"])

    has_cart = dataset.cart_cmd is not None and dataset.cart_act is not None
    if has_cart:
        headers.extend([
            "x_cmd_m", "y_cmd_m", "z_cmd_m",
            "x_act_m", "y_act_m", "z_act_m",
            "x_err_mm", "y_err_mm", "z_err_mm",
            "norm_err_mm",
        ])

    has_vel = dataset.v_act is not None
    if has_vel:
        for j in range(n_joints):
            headers.append(f"v_act_{j+1}_rad_s")

    has_tau = dataset.tau_act is not None
    if has_tau:
        for j in range(n_joints):
            headers.append(f"tau_act_{j+1}_Nm")

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        for i in range(n_samples):
            row: List[Any] = [f"{dataset.time_s[i]:.6f}", dataset.phases[i]]

            for j in range(n_joints):
                qc = dataset.q_cmd[i, j]
                qa = dataset.q_act[i, j]
                err_mrad = (qa - qc) * 1000.0
                row.extend([f"{qc:.6f}", f"{qa:.6f}", f"{err_mrad:.4f}"])

            if has_cart:
                xc, yc, zc = dataset.cart_cmd[i]
                xa, ya, za = dataset.cart_act[i]
                xe_mm = (xa - xc) * 1000.0
                ye_mm = (ya - yc) * 1000.0
                ze_mm = (za - zc) * 1000.0
                norm_mm = np.sqrt(xe_mm**2 + ye_mm**2 + ze_mm**2)
                row.extend([
                    f"{xc:.5f}", f"{yc:.5f}", f"{zc:.5f}",
                    f"{xa:.5f}", f"{ya:.5f}", f"{za:.5f}",
                    f"{xe_mm:.3f}", f"{ye_mm:.3f}", f"{ze_mm:.3f}",
                    f"{norm_mm:.3f}",
                ])

            if has_vel:
                for j in range(n_joints):
                    row.append(f"{dataset.v_act[i, j]:.4f}")

            if has_tau:
                for j in range(n_joints):
                    row.append(f"{dataset.tau_act[i, j]:.4f}")

            writer.writerow(row)


def load_vibration_csv(file_path: Path | str) -> VibrationDataset:
    """Load VibrationDataset from a previously exported CSV file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = list(reader)

    if not rows:
        raise ValueError(f"Empty dataset in {path}")

    q_cmd_cols = [idx for idx, h in enumerate(headers) if h.startswith("q_cmd_")]
    q_act_cols = [idx for idx, h in enumerate(headers) if h.startswith("q_act_")]
    n_joints = len(q_cmd_cols)

    has_cart = "x_cmd_m" in headers and "x_act_m" in headers
    has_vel = any(h.startswith("v_act_") for h in headers)
    has_tau = any(h.startswith("tau_act_") for h in headers)

    time_list = []
    phases_list = []
    q_cmd_list = []
    q_act_list = []
    cart_cmd_list = []
    cart_act_list = []
    v_act_list = []
    tau_act_list = []

    for row in rows:
        time_list.append(float(row[0]))
        phases_list.append(row[1])

        q_cmd_list.append([float(row[c]) for c in q_cmd_cols])
        q_act_list.append([float(row[c]) for c in q_act_cols])

        if has_cart:
            cart_cmd_list.append([
                float(row[headers.index("x_cmd_m")]),
                float(row[headers.index("y_cmd_m")]),
                float(row[headers.index("z_cmd_m")]),
            ])
            cart_act_list.append([
                float(row[headers.index("x_act_m")]),
                float(row[headers.index("y_act_m")]),
                float(row[headers.index("z_act_m")]),
            ])

        if has_vel:
            v_cols = [headers.index(f"v_act_{j+1}_rad_s") for j in range(n_joints)]
            v_act_list.append([float(row[c]) for c in v_cols])

        if has_tau:
            tau_cols = [headers.index(f"tau_act_{j+1}_Nm") for j in range(n_joints)]
            tau_act_list.append([float(row[c]) for c in tau_cols])

    return VibrationDataset(
        time_s=np.array(time_list, dtype=np.float64),
        q_cmd=np.array(q_cmd_list, dtype=np.float64),
        q_act=np.array(q_act_list, dtype=np.float64),
        phases=phases_list,
        v_act=np.array(v_act_list, dtype=np.float64) if has_vel else None,
        tau_act=np.array(tau_act_list, dtype=np.float64) if has_tau else None,
        cart_cmd=np.array(cart_cmd_list, dtype=np.float64) if has_cart else None,
        cart_act=np.array(cart_act_list, dtype=np.float64) if has_cart else None,
    )


# ---------------------------------------------------------------------------
# Unified Summary Report Generation (Single Source of Truth)
# ---------------------------------------------------------------------------

def _error_metrics(err: np.ndarray) -> MetricSummary:
    """Compute strictly zero-referenced metrics on a precomputed signed error array."""
    return calculate_metrics(err, np.zeros_like(err))


def _is_holding_phase(phase_name: str, q_cmd_seg: np.ndarray) -> bool:
    """Classify a contiguous phase segment as 'holding' vs 'moving'."""
    low = phase_name.lower()
    if low == "stationary" or low.endswith("_hold") or low.endswith("_settle"):
        return True
    if len(q_cmd_seg) == 0:
        return True
    return float(np.max(np.ptp(q_cmd_seg, axis=0))) < HOLD_CMD_PTP_THRESHOLD_RAD


def generate_summary_report(
    dataset: VibrationDataset,
    highpass_hz: float = DEFAULT_HIGHPASS_HZ,
) -> Dict[str, Any]:
    """Generate unified metrics across joints, high-pass vibration, Cartesian FK, and phases."""
    n_joints = dataset.num_joints
    t = np.asarray(dataset.time_s, dtype=np.float64)
    is_motion = bool(n_joints > 0 and dataset.num_samples > 0 and np.max(np.abs(dataset.q_cmd - dataset.q_cmd[0])) > HOLD_CMD_PTP_THRESHOLD_RAD)
    quality = analyze_data_quality(dataset)

    report: Dict[str, Any] = {
        "duration_s": dataset.duration_s,
        "sample_count": dataset.num_samples,
        "sampling_rate_hz": dataset.sampling_rate_hz,
        "is_motion": is_motion,
        "highpass_cutoff_hz": float(highpass_hz),
        "data_quality": quality,
        "joints": {},
        "phases": [],
        "regime_summary": {},
    }

    has_vel = dataset.v_act is not None and bool(quality["vel_telemetry_present"])

    for j in range(n_joints):
        q_c = dataset.q_cmd[:, j]
        q_a = dataset.q_act[:, j]
        err_mrad = (q_a - q_c) * 1000.0
        m_err = _error_metrics(err_mrad)

        # High-frequency >2 Hz mechanical vibration separated from slow trajectory lag
        _, err_hp_mrad = zero_phase_highpass(t, err_mrad, cutoff_hz=highpass_hz)
        m_vib = _error_metrics(err_hp_mrad)

        fft_raw = compute_fft(t, err_mrad if is_motion else (q_a - np.mean(q_a)) * 1000.0, min_freq_hz=0.5)
        fft_vib = compute_fft(t, err_mrad, highpass_cutoff_hz=highpass_hz)

        flat_pct, moving_ticks = _stick_slip_flat_fraction(t, q_c, q_a)

        v_vib_rms = 0.0
        v_vib_p2p = 0.0
        if has_vel and dataset.v_act is not None:
            _, v_hp = zero_phase_highpass(t, dataset.v_act[:, j], cutoff_hz=highpass_hz)
            mv = _error_metrics(v_hp)
            v_vib_rms = mv.rms
            v_vib_p2p = mv.p2p

        report["joints"][f"joint_{j+1}"] = {
            "rms_rad": m_err.rms / 1000.0,
            "rms_mrad": m_err.rms,
            "mean_mrad": m_err.mean,
            "std_mrad": m_err.std,
            "p2p_rad": m_err.p2p / 1000.0,
            "p2p_mrad": m_err.p2p,
            "max_dev_rad": m_err.max_dev / 1000.0,
            "max_dev_mrad": m_err.max_dev,
            "vib_rms_mrad": m_vib.rms,
            "vib_p2p_mrad": m_vib.p2p,
            "vib_max_dev_mrad": m_vib.max_dev,
            "v_vib_rms_rad_s": v_vib_rms,
            "v_vib_p2p_rad_s": v_vib_p2p,
            "flat_while_moving_pct": flat_pct,
            "moving_samples": moving_ticks,
            "dominant_frequencies_hz": fft_raw.peak_frequencies_hz,
            "dominant_amplitudes_mrad": fft_raw.peak_amplitudes,
            "vib_dominant_frequencies_hz": fft_vib.peak_frequencies_hz,
            "vib_dominant_amplitudes_mrad": fft_vib.peak_amplitudes,
        }

    if dataset.cartesian_errors_m is not None:
        cart_err_mm = dataset.cartesian_errors_m * 1000.0
        report["cartesian"] = {}
        for idx, axis in enumerate(["x", "y", "z"]):
            m_axis = _error_metrics(cart_err_mm[:, idx])
            _, hp_axis = zero_phase_highpass(t, cart_err_mm[:, idx], cutoff_hz=highpass_hz)
            mv_axis = _error_metrics(hp_axis)
            report["cartesian"][axis] = {
                "rms_mm": m_axis.rms,
                "mean_mm": m_axis.mean,
                "std_mm": m_axis.std,
                "p2p_mm": m_axis.p2p,
                "max_dev_mm": m_axis.max_dev,
                "vib_rms_mm": mv_axis.rms,
                "vib_p2p_mm": mv_axis.p2p,
            }

        norm_mm = dataset.cartesian_norm_errors_mm
        if norm_mm is not None:
            m_norm = _error_metrics(norm_mm)
            _, hp_norm = zero_phase_highpass(t, norm_mm, cutoff_hz=highpass_hz)
            mv_norm = _error_metrics(hp_norm)
            report["cartesian"]["3d_norm"] = {
                "rms_mm": m_norm.rms,
                "mean_mm": m_norm.mean,
                "std_mm": m_norm.std,
                "p2p_mm": m_norm.p2p,
                "max_dev_mm": m_norm.max_dev,
                "vib_rms_mm": mv_norm.rms,
                "vib_p2p_mm": mv_norm.p2p,
            }

    # Contiguous per-phase & regime (moving vs holding) metrics
    runs = _contiguous_phase_runs(dataset.phases)
    j4_idx = 3 if n_joints >= 4 else max(0, n_joints - 1)
    moving_mask = np.zeros(dataset.num_samples, dtype=bool)
    holding_mask = np.zeros(dataset.num_samples, dtype=bool)

    for ph_name, i0, i1 in runs:
        if i1 - i0 < 4:
            continue
        t_seg = t[i0:i1]
        dur_seg = float(t_seg[-1] - t_seg[0]) if len(t_seg) >= 2 else 0.0
        hold_flag = _is_holding_phase(ph_name, dataset.q_cmd[i0:i1])
        if hold_flag:
            holding_mask[i0:i1] = True
        else:
            moving_mask[i0:i1] = True

        j4_err = (dataset.q_act[i0:i1, j4_idx] - dataset.q_cmd[i0:i1, j4_idx]) * 1000.0
        m_j4 = _error_metrics(j4_err)
        _, j4_hp = zero_phase_highpass(t_seg, j4_err, cutoff_hz=highpass_hz)
        mv_j4 = _error_metrics(j4_hp)
        j4_flat, _ = _stick_slip_flat_fraction(t_seg, dataset.q_cmd[i0:i1, j4_idx], dataset.q_act[i0:i1, j4_idx])

        j4_v_vib_p2p = 0.0
        if has_vel and dataset.v_act is not None:
            _, j4_v_hp = zero_phase_highpass(t_seg, dataset.v_act[i0:i1, j4_idx], cutoff_hz=highpass_hz)
            j4_v_vib_p2p = _error_metrics(j4_v_hp).p2p

        z_mean = z_rms = z_vib_p2p = c3d_rms = c3d_max = 0.0
        if dataset.cartesian_errors_m is not None:
            dz_mm = dataset.cartesian_errors_m[i0:i1, 2] * 1000.0
            mz = _error_metrics(dz_mm)
            _, dz_hp = zero_phase_highpass(t_seg, dz_mm, cutoff_hz=highpass_hz)
            mvz = _error_metrics(dz_hp)
            z_mean, z_rms, z_vib_p2p = mz.mean, mz.rms, mvz.p2p
            if dataset.cartesian_norm_errors_mm is not None:
                m3 = _error_metrics(dataset.cartesian_norm_errors_mm[i0:i1])
                c3d_rms, c3d_max = m3.rms, m3.max_dev

        report["phases"].append({
            "phase": ph_name,
            "state": "holding" if hold_flag else "moving",
            "duration_s": round(dur_seg, 3),
            "sample_count": int(i1 - i0),
            "j4_rms_mrad": m_j4.rms,
            "j4_max_dev_mrad": m_j4.max_dev,
            "j4_vib_rms_mrad": mv_j4.rms,
            "j4_vib_p2p_mrad": mv_j4.p2p,
            "j4_v_vib_p2p_rad_s": j4_v_vib_p2p,
            "j4_flat_pct": j4_flat,
            "cart_z_mean_mm": z_mean,
            "cart_z_rms_mm": z_rms,
            "cart_z_vib_p2p_mm": z_vib_p2p,
            "cart_3d_rms_mm": c3d_rms,
            "cart_3d_max_mm": c3d_max,
        })

    for regime_name, mask in (("moving", moving_mask), ("holding", holding_mask)):
        cnt = int(np.sum(mask))
        if cnt < 4 or n_joints == 0:
            continue
        dt_r = float(np.median(np.diff(t))) if len(t) >= 2 else 0.0
        err_j_all = (dataset.q_act[mask] - dataset.q_cmd[mask]) * 1000.0
        j_rms_list = [_error_metrics(err_j_all[:, j]).rms for j in range(n_joints)]
        j4_e = err_j_all[:, j4_idx]
        m_j4_r = _error_metrics(j4_e)
        _, hp_j4_r = zero_phase_highpass(t[mask], j4_e, cutoff_hz=highpass_hz)
        mv_j4_r = _error_metrics(hp_j4_r)
        entry_reg: Dict[str, Any] = {
            "sample_count": cnt,
            "approx_duration_s": round(cnt * max(dt_r, 0.0), 2),
            "worst_joint_rms_mrad": max(j_rms_list),
            "j4_rms_mrad": m_j4_r.rms,
            "j4_vib_rms_mrad": mv_j4_r.rms,
            "j4_vib_p2p_mrad": mv_j4_r.p2p,
        }
        if dataset.cartesian_errors_m is not None:
            dz_r = dataset.cartesian_errors_m[mask, 2] * 1000.0
            _, hp_dz_r = zero_phase_highpass(t[mask], dz_r, cutoff_hz=highpass_hz)
            entry_reg["cart_z_rms_mm"] = _error_metrics(dz_r).rms
            entry_reg["cart_z_vib_p2p_mm"] = _error_metrics(hp_dz_r).p2p
        report["regime_summary"][regime_name] = entry_reg

    return report


def save_summary_report(
    dataset: VibrationDataset,
    text_path: Path | str,
    json_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Save text summary and JSON metrics file, returning computed report dict."""
    metrics = generate_summary_report(dataset)
    hp = metrics["highpass_cutoff_hz"]
    dq = metrics["data_quality"]

    lines = [
        "=" * 98,
        "reBot Arm B601 — Vibration & Dynamic Tracking Analysis Report",
        "=" * 98,
        f"Test Duration:   {metrics['duration_s']:.2f} s   | Total Samples: {metrics['sample_count']}   | Median Rate: {dq['median_rate_hz']:.1f} Hz (dt jitter CV: {dq['dt_jitter_cv_pct']:.1f}%)",
        f"High-Pass Band:  >{hp:.1f} Hz (separates mechanical vibration/chatter from slow following lag)",
    ]
    if dq["warnings"]:
        lines.append("Data Quality Warnings:")
        for w in dq["warnings"]:
            lines.append(f"  [WARN] {w}")

    lines.extend([
        "-" * 98,
        f"{'Joint':<8} | {'ErrRMS':<8} | {'Mean':<8} | {'ErrP2P':<8} | {'MaxDev':<8} | {f'>{hp:.0f}HzRMS':<8} | {f'>{hp:.0f}HzP2P':<8} | {'Flat%':<6} | {f'>{hp:.0f}Hz Vib Peaks (Hz)':<20}",
        f"{'':<8} | {'(mrad)':<8} | {'(mrad)':<8} | {'(mrad)':<8} | {'(mrad)':<8} | {'(mrad)':<8} | {'(mrad)':<8} | {'Move':<6} | {'':<20}",
        "-" * 98,
    ])
    for j_name, j_data in metrics["joints"].items():
        vib_freqs = ", ".join(f"{f:.1f}" for f in j_data["vib_dominant_frequencies_hz"][:3]) or "None"
        lines.append(
            f"{j_name:<8} | {j_data['rms_mrad']:<8.3f} | {j_data['mean_mrad']:<+8.3f} | {j_data['p2p_mrad']:<8.3f} | "
            f"{j_data['max_dev_mrad']:<8.3f} | {j_data['vib_rms_mrad']:<8.3f} | {j_data['vib_p2p_mrad']:<8.3f} | "
            f"{j_data['flat_while_moving_pct']:<6.1f} | {vib_freqs:<20}"
        )

    if "cartesian" in metrics:
        lines.extend([
            "-" * 98,
            "Cartesian Tool-Tip Deviations (Forward Kinematics, zero-referenced e = act - cmd):",
            "-" * 98,
            f"{'Axis':<8} | {'ErrRMS':<8} | {'Mean':<8} | {'ErrP2P':<8} | {'MaxDev':<8} | {f'>{hp:.0f}HzRMS':<8} | {f'>{hp:.0f}HzP2P':<8}",
            "-" * 98,
        ])
        for ax_name, ax_data in metrics["cartesian"].items():
            lines.append(
                f"{ax_name:<8} | {ax_data['rms_mm']:<8.3f} | {ax_data['mean_mm']:<+8.3f} | {ax_data['p2p_mm']:<8.3f} | "
                f"{ax_data['max_dev_mm']:<8.3f} | {ax_data['vib_rms_mm']:<8.3f} | {ax_data['vib_p2p_mm']:<8.3f}"
            )

    if metrics["regime_summary"]:
        lines.extend(["-" * 98, "Regime Summary (Moving vs. Holding/Settling):"])
        for reg_name, reg in metrics["regime_summary"].items():
            z_info = f", TipZ RMS={reg['cart_z_rms_mm']:.2f}mm (>{hp:.0f}Hz P2P={reg['cart_z_vib_p2p_mm']:.2f}mm)" if "cart_z_rms_mm" in reg else ""
            lines.append(
                f"  {reg_name:<8} ({reg['approx_duration_s']:5.2f}s, n={reg['sample_count']:5d}): "
                f"J4 ErrRMS={reg['j4_rms_mrad']:.2f} mrad, J4 >{hp:.0f}Hz VibRMS={reg['j4_vib_rms_mrad']:.2f} mrad (P2P={reg['j4_vib_p2p_mrad']:.2f}){z_info}"
            )

    if metrics["phases"]:
        lines.extend([
            "-" * 98,
            f"{'Phase':<26} | {'State':<7} | {'Dur(s)':<6} | {'J4Err':<7} | {'J4Vib':<7} | {'J4Flat':<6} | {'Z_Mean':<7} | {'ZVibP2P':<7} | {'3DRMS':<6}",
            "-" * 98,
        ])
        for p in metrics["phases"]:
            lines.append(
                f"{p['phase'][:26]:<26} | {p['state']:<7} | {p['duration_s']:<6.2f} | {p['j4_rms_mrad']:<7.2f} | "
                f"{p['j4_vib_p2p_mrad']:<7.2f} | {p['j4_flat_pct']:<6.1f} | {p['cart_z_mean_mm']:<+7.2f} | "
                f"{p['cart_z_vib_p2p_mm']:<7.2f} | {p['cart_3d_rms_mm']:<6.2f}"
            )

    lines.append("=" * 98)

    t_path = Path(text_path)
    t_path.parent.mkdir(parents=True, exist_ok=True)
    t_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if json_path:
        j_path = Path(json_path)
        j_path.parent.mkdir(parents=True, exist_ok=True)
        j_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


# ---------------------------------------------------------------------------
# Visualization Plotting Functions (Driven Identically by Unified Metrics)
# ---------------------------------------------------------------------------

def plot_joint_tracking(
    dataset: VibrationDataset,
    save_path: Path | str,
    report: Optional[Dict[str, Any]] = None,
) -> None:
    """Plot commanded vs actual joint angles and tracking errors over time."""
    if report is None:
        report = generate_summary_report(dataset)
    n_joints = dataset.num_joints
    t = dataset.time_s - dataset.time_s[0]

    fig, axes = plt.subplots(n_joints, 2, figsize=(14, 2.3 * n_joints), sharex=True)
    if n_joints == 1:
        axes = np.array([axes])

    hp = report["highpass_cutoff_hz"]
    for j in range(n_joints):
        q_c = dataset.q_cmd[:, j]
        q_a = dataset.q_act[:, j]
        err_mrad = (q_a - q_c) * 1000.0
        j_data = report["joints"][f"joint_{j+1}"]

        ax_ang = axes[j, 0]
        ax_ang.plot(t, q_c, "k--", label="Cmd", linewidth=1.5, alpha=0.8)
        ax_ang.plot(t, q_a, "tab:blue", label="Actual", linewidth=1.2)
        ax_ang.set_ylabel(f"Joint {j+1} (rad)", fontsize=10, fontweight="bold")
        ax_ang.grid(True, linestyle=":", alpha=0.6)
        if j == 0:
            ax_ang.set_title("Commanded vs. Actual Angle", fontsize=11, fontweight="bold")
            ax_ang.legend(loc="upper right", framealpha=0.8)

        ax_err = axes[j, 1]
        ax_err.plot(t, err_mrad, "tab:red", linewidth=1.0)
        ax_err.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax_err.set_ylabel("Error (mrad)", fontsize=10, fontweight="bold")
        ax_err.grid(True, linestyle=":", alpha=0.6)
        ax_err.text(
            0.98, 0.88,
            f"Err RMS: {j_data['rms_mrad']:.2f} | P2P: {j_data['p2p_mrad']:.2f} mrad\n"
            f">{hp:.0f}Hz Vib RMS: {j_data['vib_rms_mrad']:.2f} | P2P: {j_data['vib_p2p_mrad']:.2f} mrad",
            transform=ax_err.transAxes,
            ha="right", va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85),
        )
        if j == 0:
            ax_err.set_title("Tracking Error: e(t) = q_act - q_cmd", fontsize=11, fontweight="bold")

    axes[-1, 0].set_xlabel("Time (s)", fontsize=10)
    axes[-1, 1].set_xlabel("Time (s)", fontsize=10)

    fig.suptitle(f"reBot Arm B601 Joint Tracking Performance (Duration: {dataset.duration_s:.1f}s)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.subplots_adjust(top=0.94)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_cartesian_tracking(
    dataset: VibrationDataset,
    save_path: Path | str,
    report: Optional[Dict[str, Any]] = None,
) -> None:
    """Plot Cartesian XYZ position variation and 3D Euclidean error."""
    if dataset.cart_cmd is None or dataset.cart_act is None:
        return
    if report is None:
        report = generate_summary_report(dataset)

    t = dataset.time_s - dataset.time_s[0]
    hp = report["highpass_cutoff_hz"]
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

    for idx, (ax_key, label_upper, col) in enumerate([("x", "X", "red"), ("y", "Y", "green"), ("z", "Z", "blue")]):
        err_mm = (dataset.cart_act[:, idx] - dataset.cart_cmd[:, idx]) * 1000.0
        ax_stats = report["cartesian"][ax_key]

        ax = axes[idx]
        ax.plot(t, err_mm, color=f"tab:{col}", linewidth=1.2, label=f"Δ{label_upper}")
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_ylabel(f"Δ{label_upper} Error (mm)", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.text(
            0.98, 0.85,
            f"Err RMS: {ax_stats['rms_mm']:.2f} mm | P2P: {ax_stats['p2p_mm']:.2f} mm | >{hp:.0f}Hz Vib P2P: {ax_stats['vib_p2p_mm']:.2f} mm",
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85),
        )

    norm_err_mm = dataset.cartesian_norm_errors_mm
    if norm_err_mm is not None:
        n_stats = report["cartesian"]["3d_norm"]
        ax_norm = axes[3]
        ax_norm.plot(t, norm_err_mm, "tab:purple", linewidth=1.3, label="||ΔP||")
        ax_norm.set_ylabel("3D Error (mm)", fontsize=10, fontweight="bold")
        ax_norm.set_xlabel("Time (s)", fontsize=10)
        ax_norm.grid(True, linestyle=":", alpha=0.6)
        ax_norm.text(
            0.98, 0.85,
            f"RMS 3D: {n_stats['rms_mm']:.2f} mm | Max: {n_stats['max_dev_mm']:.2f} mm | P2P: {n_stats['p2p_mm']:.2f} mm",
            transform=ax_norm.transAxes,
            ha="right", va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85),
        )

    fig.suptitle("Cartesian Tool-Tip Position Deviation (Forward Kinematics)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.subplots_adjust(top=0.94)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_fft_spectra(
    dataset: VibrationDataset,
    save_path: Path | str,
    report: Optional[Dict[str, Any]] = None,
) -> None:
    """Plot uniform-grid high-pass vibration FFT spectra (>2 Hz) so chatter stands out from motion lag."""
    if report is None:
        report = generate_summary_report(dataset)
    n_joints = dataset.num_joints
    t = dataset.time_s
    hp = report["highpass_cutoff_hz"]

    fig, axes = plt.subplots(n_joints, 1, figsize=(11, 2.2 * n_joints), sharex=True)
    if n_joints == 1:
        axes = np.array([axes])

    spec = FFTSpectrum(frequencies_hz=np.array([]), amplitudes=np.array([]), peak_frequencies_hz=[], peak_amplitudes=[])
    for j in range(n_joints):
        err_mrad = (dataset.q_act[:, j] - dataset.q_cmd[:, j]) * 1000.0
        spec = compute_fft(t, err_mrad, top_k=3, min_freq_hz=hp, highpass_cutoff_hz=hp)

        ax = axes[j]
        ax.plot(spec.frequencies_hz, spec.amplitudes, "tab:blue", linewidth=1.2)
        ax.set_ylabel(f"J{j+1} Amp (mrad)", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)

        peak_str = []
        for pk_f, pk_a in zip(spec.peak_frequencies_hz, spec.peak_amplitudes):
            ax.plot(pk_f, pk_a, "ro", markersize=4)
            peak_str.append(f"{pk_f:.1f}Hz ({pk_a:.2f})")

        annotation = f">{hp:.0f}Hz Peaks: {', '.join(peak_str)}" if peak_str else "No prominent peaks"
        ax.text(
            0.98, 0.85,
            annotation,
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85),
        )

    axes[-1].set_xlabel("Frequency (Hz)", fontsize=10)
    max_f = min(100.0, float(np.max(spec.frequencies_hz))) if len(spec.frequencies_hz) > 0 else 50.0
    axes[-1].set_xlim(0.0, max_f)

    fig.suptitle(f"Joint High-Frequency Vibration Spectra (Zero-Phase High-Pass >{hp:.1f} Hz)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.subplots_adjust(top=0.94)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_overview_dashboard(
    dataset: VibrationDataset,
    save_path: Path | str,
    report: Optional[Dict[str, Any]] = None,
) -> None:
    """Generate consolidated overview dashboard matching generate_summary_report() 1:1."""
    if report is None:
        report = generate_summary_report(dataset)

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 2)

    t = dataset.time_s - dataset.time_s[0]
    n_joints = dataset.num_joints
    hp = report["highpass_cutoff_hz"]

    # Panel 1: Joint Positions
    ax_joints = fig.add_subplot(gs[0, 0])
    for j in range(n_joints):
        ax_joints.plot(t, dataset.q_act[:, j], label=f"J{j+1}", linewidth=1.0)
    ax_joints.set_title("Joint Positions (rad)", fontsize=10, fontweight="bold")
    ax_joints.set_ylabel("Angle (rad)")
    ax_joints.grid(True, linestyle=":", alpha=0.5)
    ax_joints.legend(ncol=3, loc="upper right", fontsize=8)

    # Panel 2: Joint Tracking Errors
    ax_errs = fig.add_subplot(gs[1, 0])
    for j in range(n_joints):
        err_mrad = (dataset.q_act[:, j] - dataset.q_cmd[:, j]) * 1000.0
        ax_errs.plot(t, err_mrad, label=f"J{j+1}", linewidth=1.0)
    ax_errs.set_title("Tracking Errors: q_act - q_cmd (mrad)", fontsize=10, fontweight="bold")
    ax_errs.set_ylabel("Error (mrad)")
    ax_errs.set_xlabel("Time (s)")
    ax_errs.grid(True, linestyle=":", alpha=0.5)

    # Panel 3: Cartesian Tip Deviation
    ax_cart = fig.add_subplot(gs[0, 1])
    if dataset.cartesian_errors_m is not None:
        err_mm = dataset.cartesian_errors_m * 1000.0
        ax_cart.plot(t, err_mm[:, 0], "r-", label="ΔX", linewidth=1.1)
        ax_cart.plot(t, err_mm[:, 1], "g-", label="ΔY", linewidth=1.1)
        ax_cart.plot(t, err_mm[:, 2], "b-", label="ΔZ", linewidth=1.1)
        norm_mm = dataset.cartesian_norm_errors_mm
        if norm_mm is not None:
            ax_cart.plot(t, norm_mm, "m--", label="3D Norm", linewidth=1.3)
        ax_cart.set_title("Cartesian Tool Tip Deviations (mm)", fontsize=10, fontweight="bold")
        ax_cart.set_ylabel("Deviation (mm)")
        ax_cart.grid(True, linestyle=":", alpha=0.5)
        ax_cart.legend(loc="upper right", fontsize=8)
    else:
        ax_cart.text(0.5, 0.5, "Cartesian FK Unavailable", ha="center", va="center")

    # Panel 4: >2Hz Vibration Spectrum for J1, J2 & J4 (wrist pitch)
    ax_fft = fig.add_subplot(gs[1, 1])
    for j_idx, lbl, col in [(0, "Joint 1", "tab:blue"), (1, "Joint 2", "tab:orange"), (3, "Joint 4 (Pitch)", "tab:red")]:
        if j_idx < n_joints:
            sp = compute_fft(dataset.time_s, (dataset.q_act[:, j_idx] - dataset.q_cmd[:, j_idx]) * 1000.0, highpass_cutoff_hz=hp)
            ax_fft.plot(sp.frequencies_hz, sp.amplitudes, color=col, label=lbl, linewidth=1.15)
    ax_fft.set_title(f"High-Frequency Vibration Spectrum (>{hp:.0f} Hz)", fontsize=10, fontweight="bold")
    ax_fft.set_ylabel("Amplitude (mrad)")
    ax_fft.set_xlabel("Frequency (Hz)")
    ax_fft.set_xlim(0.0, 50.0)
    ax_fft.grid(True, linestyle=":", alpha=0.5)
    ax_fft.legend(loc="upper right", fontsize=8)

    # Panel 5: Exact Metrics Table Sourced 1:1 from generate_summary_report()
    ax_table = fig.add_subplot(gs[2, :])
    ax_table.axis("off")

    col_labels = [
        "Joint / Metric",
        "Err RMS",
        "Err Mean",
        "Err P2P",
        "Max Dev",
        f">{hp:.0f}Hz VibRMS",
        f">{hp:.0f}Hz VibP2P",
        f">{hp:.0f}Hz Peak",
    ]
    table_data = []
    for j in range(n_joints):
        jd = report["joints"][f"joint_{j+1}"]
        top_f = f"{jd['vib_dominant_frequencies_hz'][0]:.1f} Hz" if jd["vib_dominant_frequencies_hz"] else "None"
        table_data.append([
            f"Joint {j+1} (mrad)",
            f"{jd['rms_mrad']:.2f}",
            f"{jd['mean_mrad']:+.2f}",
            f"{jd['p2p_mrad']:.2f}",
            f"{jd['max_dev_mrad']:.2f}",
            f"{jd['vib_rms_mrad']:.2f}",
            f"{jd['vib_p2p_mrad']:.2f}",
            top_f,
        ])

    if "cartesian" in report and "3d_norm" in report["cartesian"]:
        cd = report["cartesian"]["3d_norm"]
        table_data.append([
            "Cart 3D (mm)",
            f"{cd['rms_mm']:.2f}",
            f"{cd['mean_mm']:+.2f}",
            f"{cd['p2p_mm']:.2f}",
            f"{cd['max_dev_mm']:.2f}",
            f"{cd['vib_rms_mm']:.2f}",
            f"{cd['vib_p2p_mm']:.2f}",
            "N/A",
        ])

    table = ax_table.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.scale(1.0, 1.35)
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)

    fig.suptitle(
        f"reBot Arm B601 Vibration & Tracking Dashboard | Duration: {dataset.duration_s:.1f}s @ {dataset.sampling_rate_hz:.1f}Hz",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.subplots_adjust(top=0.94)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# End-to-End Deterministic Mathematical Verification (No Hardware Needed)
# ---------------------------------------------------------------------------

def run_deterministic_math_test() -> bool:
    """Verify FFT under timing jitter, zero-referenced metrics, high-pass (>2Hz) split, and end-to-end summary."""
    print("[Self-Test] Running end-to-end deterministic mathematical verification...")

    # 1. Non-uniform timing jitter FFT test (5.0 Hz + 18.0 Hz with +-30% jitter)
    rng = np.random.default_rng(42)
    fs = 200.0
    duration = 4.0
    n = int(fs * duration)
    t_nom = np.linspace(0.0, duration, n, endpoint=False)
    jitter = rng.uniform(-0.30 / fs, 0.30 / fs, size=n)
    jitter[0] = 0.0
    t_jit = np.maximum.accumulate(t_nom + jitter)
    # Keep strictly increasing
    for k in range(1, len(t_jit)):
        if t_jit[k] <= t_jit[k - 1]:
            t_jit[k] = t_jit[k - 1] + 1e-4

    f1, a1 = 5.0, 1.50
    f2, a2 = 18.0, 0.75
    sig_jit = a1 * np.sin(2.0 * np.pi * f1 * t_jit) + a2 * np.sin(2.0 * np.pi * f2 * t_jit)
    spec = compute_fft(t_jit, sig_jit, top_k=2, min_freq_hz=1.0)
    assert len(spec.peak_frequencies_hz) >= 2, f"Missed FFT peaks under jitter: {spec.peak_frequencies_hz}"
    assert abs(spec.peak_frequencies_hz[0] - f1) < 0.3 or abs(spec.peak_frequencies_hz[1] - f1) < 0.3
    assert abs(spec.peak_frequencies_hz[0] - f2) < 0.3 or abs(spec.peak_frequencies_hz[1] - f2) < 0.3
    print(f"  OK  Jittered FFT Peaks: {spec.peak_frequencies_hz} (expected [5.0, 18.0])")

    # 2. Mixed synthetic end-to-end dataset test:
    #    Phase A ('moving', 6.0s): slow 0.4 Hz joint ramp (0 -> 1.0 rad)
    #      + 0.025 rad (25 mrad) steady bias on J4
    #      + 8.5 Hz mechanical vibration (3.0 mrad amplitude => vib RMS=2.121 mrad, vib P2P=6.0 mrad)
    #    Phase B ('stationary_hold', 2.0s): zero motion, pure quiet hold (1.0 mrad bias, 0 vib)
    #    Plus 2 synthetic dropped frames to test data-quality flagging.
    fs2 = 400.0
    t_full = np.arange(0, int(8.0 * fs2)) / fs2
    # Drop 2 interior samples cleanly to simulate serial stalls
    keep_idx = np.ones(len(t_full), dtype=bool)
    keep_idx[500:502] = False
    t_e2e = t_full[keep_idx]
    m = len(t_e2e)
    phases = ["moving" if ti < 6.0 else "stationary_hold" for ti in t_e2e]

    q_cmd = np.zeros((m, 6), dtype=np.float64)
    q_act = np.zeros((m, 6), dtype=np.float64)
    v_act = np.zeros((m, 6), dtype=np.float64)

    mov = t_e2e < 6.0
    s = np.clip(t_e2e / 6.0, 0.0, 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * s))  # smooth 0 -> 1 rad travel (1000 mrad raw travel!)
    q_cmd[:, 3] = ramp
    q_cmd[:, 0] = 0.5 * ramp

    slow_env = np.where(mov, np.sin(np.pi * s), 0.0)
    bias_j4 = 0.001 + 0.024 * slow_env  # +1 mrad static + smooth +24 mrad peak following lag
    vib_j4 = np.where(mov, 0.003 * np.sin(2.0 * np.pi * 8.5 * t_e2e), 0.0)
    v_vib_j4 = np.where(mov, (2.0 * np.pi * 8.5) * 0.003 * np.cos(2.0 * np.pi * 8.5 * t_e2e), 0.0)

    q_act[:, 0] = q_cmd[:, 0]
    q_act[:, 3] = q_cmd[:, 3] + bias_j4 + vib_j4
    v_act[:, 3] = v_vib_j4

    ds = VibrationDataset(
        time_s=t_e2e,
        q_cmd=q_cmd,
        q_act=q_act,
        phases=phases,
        v_act=v_act,
        tau_act=np.full((m, 6), -1.5, dtype=np.float64),
        cart_cmd=np.column_stack([0.3 + 0.05 * ramp, np.zeros(m), np.full(m, 0.25)]),
        cart_act=np.column_stack([0.3 + 0.05 * ramp + 0.004 * slow_env, np.zeros(m), np.full(m, 0.25) - 0.002 * slow_env + 0.001 * np.where(mov, np.sin(2.0 * np.pi * 8.5 * t_e2e), 0.0)]),
    )

    rep = generate_summary_report(ds, highpass_hz=2.0)
    j4 = rep["joints"]["joint_4"]

    # Confirm P2P is error P2P (~30 mrad = +28 - (-2)), NOT raw 1000 mrad travel!
    assert abs(j4["p2p_mrad"] - 30.0) < 0.8, f"J4 error P2P wrong (travel leaked?): {j4['p2p_mrad']}"
    assert j4["rms_mrad"] > 15.0 and abs(j4["max_dev_mrad"] - 28.0) < 0.2, f"J4 metrics unexpected: {j4}"
    # Confirm >2Hz high-pass recovers 8.5 Hz mechanical vibration cleanly without slow lag!
    assert 1.5 < j4["vib_rms_mrad"] < 2.2, f"J4 >2Hz vib RMS unexpected: {j4['vib_rms_mrad']}"
    assert abs(j4["vib_p2p_mrad"] - 6.0) < 0.4, f"J4 >2Hz vib P2P unexpected: {j4['vib_p2p_mrad']}"
    assert j4["vib_dominant_frequencies_hz"] and abs(j4["vib_dominant_frequencies_hz"][0] - 8.5) < 0.3, (
        f"Expected 8.5Hz peak, got {j4['vib_dominant_frequencies_hz']}"
    )
    # Confirm zero-referenced Cartesian RMS vs Mean vs P2P consistency
    dz_stats = rep["cartesian"]["z"]
    assert dz_stats["rms_mm"] > abs(dz_stats["mean_mm"]), "Zero-ref Z RMS must exceed magnitude of signed mean!"
    assert abs(dz_stats["vib_p2p_mm"] - 2.0) < 0.2, f"Cartesian Z >2Hz P2P mismatch: {dz_stats['vib_p2p_mm']}"
    # Confirm per-phase split (moving vs holding) and dropped-tick data quality warning
    assert [p["state"] for p in rep["phases"]] == ["moving", "holding"], f"Phases wrong: {rep['phases']}"
    assert rep["phases"][0]["j4_vib_p2p_mrad"] > 5.0 and rep["phases"][1]["j4_vib_p2p_mrad"] < 0.2
    assert rep["data_quality"]["dropped_ticks"] >= 1 and rep["data_quality"]["warnings"], "Dropped ticks not flagged!"

    print(
        f"  OK  E2E J4 ErrP2P={j4['p2p_mrad']:.2f}mrad, >2Hz VibRMS={j4['vib_rms_mrad']:.2f}mrad "
        f"(Peak={j4['vib_dominant_frequencies_hz'][0]:.1f}Hz), "
        f"Phases={[p['state'] for p in rep['phases']]}, DroppedWarnings={len(rep['data_quality']['warnings'])}"
    )
    print("[Self-Test] All deterministic mathematical verification tests PASSED!\n")
    return True


if __name__ == "__main__":
    run_deterministic_math_test()
