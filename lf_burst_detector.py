"""
Low-Frequency Burst Detector for explosion detection.

Algorithm
---------
1. Bandpass-filter the signal to the low-frequency explosion band (20–500 Hz).
2. Compute short-time RMS energy in overlapping frames (20 ms / 10 ms hop).
3. Estimate the noise floor as the 20th-percentile frame energy
   (robust to an explosion anywhere in the clip).
4. Find all frames whose SNR = energy / noise_floor exceeds `snr_threshold`.
5. Group consecutive above-threshold frames into candidate bursts.
6. For each burst, compute 10–90% rise time.
7. Classify as explosion if rise_time <= `rise_time_max_ms`.
8. Return the earliest qualifying burst as the detection.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt

from spectrogram import SensorRecording, TRangulationEvent, load_event, load_sensor_recording, compute_spectrogram, write_detection_result


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class DetectorConfig:
    freq_lo_hz: float = 20.0       # bandpass low cut
    freq_hi_hz: float = 500.0      # bandpass high cut
    filter_order: int = 4
    frame_ms: float = 20.0         # RMS frame length
    hop_ms: float = 10.0           # RMS hop length
    noise_percentile: float = 20.0 # percentile used for noise floor estimate
    snr_threshold: float = 100.0    # peak SNR to trigger a candidate burst
    rise_time_max_ms: float = 200.0 # max 10–90% rise time to accept as explosion
    min_burst_frames: int = 2      # ignore isolated single-frame spikes


# ---------------------------------------------------------------------------
# Detection result
# ---------------------------------------------------------------------------

@dataclass
class BurstCandidate:
    onset_s: float        # time of burst start
    peak_s: float         # time of peak energy
    peak_snr: float       # peak_energy / noise_floor
    rise_time_ms: float   # 10–90% rise time in ms
    is_explosion: bool    # True if rise_time <= rise_time_max_ms


@dataclass
class DetectionResult:
    sensor_id: str
    detected: bool
    onset_s: Optional[float]       # earliest explosion burst onset
    peak_snr: Optional[float]
    rise_time_ms: Optional[float]
    noise_floor: float
    all_candidates: list[BurstCandidate]


# ---------------------------------------------------------------------------
# Core detector
# ---------------------------------------------------------------------------

def _bandpass(signal: np.ndarray, sr: int, lo: float, hi: float,
              order: int) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, signal)


def _frame_rms(signal: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    n_frames = (len(signal) - frame_len) // hop_len
    frames = np.lib.stride_tricks.as_strided(
        signal,
        shape=(n_frames, frame_len),
        strides=(signal.strides[0] * hop_len, signal.strides[0]),
    )
    return np.sqrt(np.mean(frames ** 2, axis=1))


def _rise_time_ms(energy: np.ndarray, peak_idx: int,
                  hop_ms: float, search_frames: int = 60) -> float:
    """Compute 10–90% rise time in ms, searching up to `search_frames` before peak."""
    start = max(0, peak_idx - search_frames)
    segment = energy[start: peak_idx + 1]
    peak_val = energy[peak_idx]
    lo_thresh = peak_val * 0.10
    hi_thresh = peak_val * 0.90
    lo_idx = np.where(segment >= lo_thresh)[0]
    hi_idx = np.where(segment >= hi_thresh)[0]
    if len(lo_idx) == 0 or len(hi_idx) == 0:
        return float("inf")
    return (hi_idx[0] - lo_idx[0]) * hop_ms


def detect(rec: SensorRecording, cfg: DetectorConfig = DetectorConfig()) -> DetectionResult:
    sr = rec.sample_rate
    frame_len = int(cfg.frame_ms / 1000 * sr)
    hop_len   = int(cfg.hop_ms  / 1000 * sr)

    # 1. Bandpass filter
    lf = _bandpass(rec.samples, sr, cfg.freq_lo_hz, cfg.freq_hi_hz, cfg.filter_order)

    # 2. Frame-level RMS
    energy = _frame_rms(lf, frame_len, hop_len)
    times  = np.arange(len(energy)) * hop_len / sr

    # 3. Noise floor
    noise_floor = np.percentile(energy, cfg.noise_percentile) + 1e-9

    # 4. Above-threshold frames
    snr = energy / noise_floor
    above = snr >= cfg.snr_threshold

    # 5. Group into contiguous bursts
    candidates: list[BurstCandidate] = []
    in_burst = False
    burst_start = 0
    for i, flag in enumerate(np.append(above, False)):   # sentinel False at end
        if flag and not in_burst:
            burst_start = i
            in_burst = True
        elif not flag and in_burst:
            in_burst = False
            burst_frames = slice(burst_start, i)
            if (i - burst_start) < cfg.min_burst_frames:
                continue

            peak_idx = burst_start + int(np.argmax(energy[burst_frames]))
            rise_ms  = _rise_time_ms(energy, peak_idx, cfg.hop_ms)

            candidates.append(BurstCandidate(
                onset_s=times[burst_start],
                peak_s=times[peak_idx],
                peak_snr=float(snr[peak_idx]),
                rise_time_ms=rise_ms,
                is_explosion=(rise_ms <= cfg.rise_time_max_ms),
            ))

    # 6. Pick earliest explosion burst
    explosions = [c for c in candidates if c.is_explosion]
    if explosions:
        best = min(explosions, key=lambda c: c.onset_s)
        return DetectionResult(
            sensor_id=rec.sensor_id,
            detected=True,
            onset_s=best.onset_s,
            peak_snr=best.peak_snr,
            rise_time_ms=best.rise_time_ms,
            noise_floor=float(noise_floor),
            all_candidates=candidates,
        )

    return DetectionResult(
        sensor_id=rec.sensor_id,
        detected=False,
        onset_s=None,
        peak_snr=max((c.peak_snr for c in candidates), default=None),
        rise_time_ms=min((c.rise_time_ms for c in candidates), default=None),
        noise_floor=float(noise_floor),
        all_candidates=candidates,
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_detection(rec: SensorRecording, result: DetectionResult,
                   cfg: DetectorConfig = DetectorConfig(),
                   save_path: Optional[str] = None):
    """Three-panel plot: waveform | LF energy trace | spectrogram."""
    sr = rec.sample_rate
    frame_len = int(cfg.frame_ms / 1000 * sr)
    hop_len   = int(cfg.hop_ms  / 1000 * sr)

    lf = _bandpass(rec.samples, sr, cfg.freq_lo_hz, cfg.freq_hi_hz, cfg.filter_order)
    energy = _frame_rms(lf, frame_len, hop_len)
    times  = np.arange(len(energy)) * hop_len / sr
    snr    = energy / result.noise_floor

    duration   = len(rec.samples) / sr
    time_axis  = np.linspace(0, duration, len(rec.samples))
    tdoa_arrival = (rec.vt_ms - rec.timestamp_ms) / 1000.0 if rec.vt_ms else None

    fig, axes = plt.subplots(3, 1, figsize=(13, 9),
                              gridspec_kw={"hspace": 0.45, "height_ratios": [1, 1.2, 1.5]})

    status = "EXPLOSION DETECTED" if result.detected else "no detection"
    fig.suptitle(
        f"Sensor {rec.sensor_id}  –  LF Burst Detector  –  [{status}]",
        fontsize=12, fontweight="bold",
        color="crimson" if result.detected else "dimgray",
    )

    # --- Panel 1: raw waveform ---
    ax = axes[0]
    ax.plot(time_axis, rec.samples, linewidth=0.4, color="steelblue")
    ax.set_xlim(0, duration)
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform (full band)", fontsize=10)

    # --- Panel 2: LF energy + SNR ---
    ax = axes[1]
    ax.plot(times, snr, color="darkorange", linewidth=1.0, label="LF SNR")
    ax.axhline(cfg.snr_threshold, color="grey", linewidth=0.8,
               linestyle=":", label=f"threshold ({cfg.snr_threshold}x)")

    for c in result.all_candidates:
        color = "crimson" if c.is_explosion else "royalblue"
        label = f"explosion (rise={c.rise_time_ms:.0f}ms)" if c.is_explosion \
                else f"burst (rise={c.rise_time_ms:.0f}ms, too slow)"
        ax.axvspan(c.onset_s, c.peak_s, alpha=0.15, color=color)
        ax.axvline(c.onset_s, color=color, linewidth=1.2,
                   linestyle="--", label=label)

    ax.set_xlim(0, duration)
    ax.set_ylabel("SNR (×noise floor)")
    ax.set_title("Low-frequency (20–500 Hz) energy SNR", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    # --- Panel 3: spectrogram ---
    ax = axes[2]
    freqs, spec_times, Sxx_db = compute_spectrogram(rec)
    freq_mask = freqs <= 4000
    img = ax.pcolormesh(spec_times, freqs[freq_mask], Sxx_db[freq_mask],
                         shading="gouraud", cmap="inferno")
    fig.colorbar(img, ax=ax, label="dB")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Spectrogram", fontsize=10)

    # Shared vertical markers on all panels
    for ax in axes:
        if tdoa_arrival is not None and 0 <= tdoa_arrival <= duration:
            ax.axvline(tdoa_arrival, color="lime", linewidth=1.5,
                       linestyle="-", alpha=0.8, label="TDOA arrival")
        if result.onset_s is not None:
            ax.axvline(result.onset_s, color="crimson", linewidth=1.5,
                       linestyle="--", alpha=0.9)
    axes[0].legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run on a full triangulation folder
# ---------------------------------------------------------------------------

def _run_one(rec: SensorRecording, cfg: DetectorConfig,
             out: Optional[Path], label: str):
    """Detect + print + save plot for a single SensorRecording."""
    result = detect(rec, cfg)
    tdoa_s = (rec.vt_ms - rec.timestamp_ms) / 1000.0 if rec.vt_ms else None

    if result.detected:
        delta = f"  Δ={result.onset_s - tdoa_s:+.2f}s vs TDOA" if tdoa_s else ""
        print(f"  [{rec.sensor_id}] DETECTED  onset={result.onset_s:.2f}s  "
              f"SNR={result.peak_snr:.0f}x  rise={result.rise_time_ms:.0f}ms{delta}")
    else:
        reason = (f"best rise={result.rise_time_ms:.0f}ms (too slow)"
                  if result.rise_time_ms else "no burst above threshold")
        print(f"  [{rec.sensor_id}] not detected  –  {reason}")

    write_detection_result(rec, "lf", result.detected, result.onset_s)

    if out:
        save_path = str(out / f"{label}_{rec.sensor_id}_lf.png")
        plot_detection(rec, result, cfg, save_path=save_path)


def run(folder: str, output_dir: Optional[str] = "lf_out",
        cfg: DetectorConfig = DetectorConfig()):
    root = Path(folder)
    out  = Path(output_dir) if output_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    # Single sensor directory (contains .pcm directly — e.g. YouTube download)
    if list(root.glob("*.pcm")):
        print(f"Single sensor directory: {root.name}\n")
        rec = load_sensor_recording(root, tdoa_info=None)
        _run_one(rec, cfg, out, label=root.name)
        print()
        return

    # Triangulation folder — iterate over event subdirectories
    event_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    print(f"Found {len(event_dirs)} event(s) in {root.name}\n")

    for event_dir in event_dirs:
        event = load_event(event_dir)
        print(f"Event {event.event_id}")
        for rec in event.sensors:
            _run_one(rec, cfg, out, label=event.event_id)
        print()


if __name__ == "__main__":
    import sys
    folder     = sys.argv[1] if len(sys.argv) > 1 else "TRangulation-26-04-06"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "lf_out"
    run(folder, output_dir)
