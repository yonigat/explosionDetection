"""
Combined Explosion Detector: LF Burst + PANNs ensemble.

Strategy
--------
1. LF burst detector  → list of impulsive burst candidates (onset, SNR, rise time)
2. PANNs SED          → frame-level explosion probability over time
3. Combined score     → SNR_norm + λ × PANNs_norm
   - Normalise LF SNR on a log scale (1–1000x maps to 0–1).
   - Normalise PANNs score by a fixed reference (0.03, near the observed max).
   - λ controls how much PANNs can shift ranking between candidates;
     default λ=2.0 lets PANNs tip the balance but not override a large SNR gap.
4. Pick the highest-scoring candidate as the detection.

PANNs model:  CNN14 (AudioTagging + SoundEventDetection, pretrained on AudioSet)
LF band:      20–500 Hz
Explosion-related AudioSet classes used: 426, 427, 430, 436
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample as scipy_resample
import torch
from panns_inference import AudioTagging, SoundEventDetection

from spectrogram import load_event, load_sensor_recording, SensorRecording, TRangulationEvent, compute_spectrogram, write_detection_result
from lf_burst_detector import (
    DetectorConfig, DetectionResult, BurstCandidate,
    detect as lf_detect,
    _bandpass, _frame_rms,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PANNS_SR = 32000
PANNS_HOP_S = 320 / PANNS_SR          # ~0.01 s per SED frame
EXPLOSION_CLASSES = {426: "Explosion", 427: "Gunshot", 430: "Artillery", 436: "Boom"}

# Normalisation reference for PANNs score (≈ observed max across our data)
PANNS_NORM_REF = 0.03


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ScoredCandidate:
    burst: BurstCandidate
    panns_score: float      # max explosion-class prob in burst window
    snr_norm: float         # log-normalised SNR in [0, 1]
    panns_norm: float       # PANNs score / PANNS_NORM_REF, clipped to [0, 1]
    combined_score: float   # snr_norm + λ * panns_norm


@dataclass
class CombinedResult:
    sensor_id: str
    detected: bool
    onset_s: Optional[float]
    peak_snr: Optional[float]
    rise_time_ms: Optional[float]
    panns_score: Optional[float]
    combined_score: Optional[float]
    scored_candidates: list[ScoredCandidate]
    lf_result: DetectionResult
    frame_times: np.ndarray    # PANNs SED frame timestamps
    expl_probs: np.ndarray     # max explosion-class probability per frame


# ---------------------------------------------------------------------------
# PANNs helpers
# ---------------------------------------------------------------------------

def _resample_for_panns(rec: SensorRecording) -> np.ndarray:
    if rec.sample_rate == PANNS_SR:
        return rec.samples.astype(np.float32)
    n = int(len(rec.samples) * PANNS_SR / rec.sample_rate)
    return scipy_resample(rec.samples, n).astype(np.float32)


def _panns_framewise(audio_32k: np.ndarray,
                     sed: SoundEventDetection) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns
    -------
    frame_times  : (T,)    seconds
    expl_probs   : (T,)    max explosion-class probability per frame
    """
    frame_probs = sed.inference(audio_32k[None, :])[0]          # (T, 527)
    expl_probs  = frame_probs[:, list(EXPLOSION_CLASSES)].max(axis=1)
    frame_times = np.arange(len(expl_probs)) * PANNS_HOP_S
    return frame_times, expl_probs


def _panns_score_at_burst(frame_times: np.ndarray, expl_probs: np.ndarray,
                           onset_s: float, window_s: float = 0.5) -> float:
    mask = (frame_times >= onset_s) & (frame_times <= onset_s + window_s)
    return float(expl_probs[mask].max()) if mask.any() else 0.0


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

def _snr_norm(snr: float, snr_max: float = 1000.0) -> float:
    """Log-scale normalisation: SNR 1x→0, SNR 1000x→1."""
    return float(np.clip(np.log10(max(snr, 1.0)) / np.log10(snr_max), 0.0, 1.0))


def score_candidates(lf_result: DetectionResult,
                     frame_times: np.ndarray,
                     expl_probs: np.ndarray,
                     lmbda: float = 2.0) -> list[ScoredCandidate]:
    scored = []
    for burst in lf_result.all_candidates:
        p = _panns_score_at_burst(frame_times, expl_probs, burst.onset_s)
        sn = _snr_norm(burst.peak_snr)
        pn = float(np.clip(p / PANNS_NORM_REF, 0.0, 1.0))
        scored.append(ScoredCandidate(
            burst=burst,
            panns_score=p,
            snr_norm=sn,
            panns_norm=pn,
            combined_score=sn + lmbda * pn,
        ))
    return sorted(scored, key=lambda s: s.combined_score, reverse=True)


# ---------------------------------------------------------------------------
# Combined detect
# ---------------------------------------------------------------------------

def detect(rec: SensorRecording,
           at: AudioTagging,
           sed: SoundEventDetection,
           cfg: DetectorConfig = DetectorConfig(),
           lmbda: float = 2.0) -> CombinedResult:

    # 1. LF burst detection (all candidates, not just the first explosion)
    lf_result = lf_detect(rec, cfg)

    # 2. PANNs frame-level probabilities
    audio_32k = _resample_for_panns(rec)
    frame_times, expl_probs = _panns_framewise(audio_32k, sed)

    # 3. Score every candidate
    scored = score_candidates(lf_result, frame_times, expl_probs, lmbda)

    # 4. Pick best explosion candidate (must pass rise-time filter)
    explosion_candidates = [s for s in scored if s.burst.is_explosion]
    if explosion_candidates:
        best = explosion_candidates[0]  # already sorted by combined_score
        return CombinedResult(
            sensor_id=rec.sensor_id,
            detected=True,
            onset_s=best.burst.onset_s,
            peak_snr=best.burst.peak_snr,
            rise_time_ms=best.burst.rise_time_ms,
            panns_score=best.panns_score,
            combined_score=best.combined_score,
            scored_candidates=scored,
            lf_result=lf_result,
            frame_times=frame_times,
            expl_probs=expl_probs,
        )

    return CombinedResult(
        sensor_id=rec.sensor_id,
        detected=False,
        onset_s=None,
        peak_snr=None,
        rise_time_ms=None,
        panns_score=None,
        combined_score=None,
        scored_candidates=scored,
        lf_result=lf_result,
        frame_times=frame_times,
        expl_probs=expl_probs,
    )


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_result(rec: SensorRecording,
                result: CombinedResult,
                cfg: DetectorConfig = DetectorConfig(),
                save_path: Optional[str] = None):
    """Four-panel plot: waveform | LF SNR | PANNs frame probs | spectrogram."""

    sr = rec.sample_rate
    frame_len = int(cfg.frame_ms / 1000 * sr)
    hop_len   = int(cfg.hop_ms  / 1000 * sr)

    lf       = _bandpass(rec.samples, sr, cfg.freq_lo_hz, cfg.freq_hi_hz, cfg.filter_order)
    energy   = _frame_rms(lf, frame_len, hop_len)
    e_times  = np.arange(len(energy)) * hop_len / sr
    snr      = energy / result.lf_result.noise_floor

    duration    = len(rec.samples) / sr
    waveform_t  = np.linspace(0, duration, len(rec.samples))
    tdoa_s      = (rec.vt_ms - rec.timestamp_ms) / 1000.0 if rec.vt_ms else None

    frame_times = result.frame_times
    expl_probs  = result.expl_probs

    fig, axes = plt.subplots(4, 1, figsize=(14, 11),
                              gridspec_kw={"hspace": 0.5,
                                           "height_ratios": [0.8, 1.2, 1.0, 1.5]})
    status = "EXPLOSION DETECTED" if result.detected else "no detection"
    fig.suptitle(
        f"Sensor {rec.sensor_id}  –  Combined Detector  –  [{status}]",
        fontsize=12, fontweight="bold",
        color="crimson" if result.detected else "dimgray",
    )

    # Panel 1 – waveform
    axes[0].plot(waveform_t, rec.samples, linewidth=0.4, color="steelblue")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Waveform", fontsize=9)
    axes[0].set_xlim(0, duration)

    # Panel 2 – LF SNR
    axes[1].plot(e_times, snr, color="darkorange", linewidth=1.0, label="LF SNR")
    axes[1].axhline(cfg.snr_threshold, color="grey", linewidth=0.8,
                    linestyle=":", label=f"SNR threshold ({cfg.snr_threshold}x)")
    axes[1].set_ylabel("SNR (×noise)")
    axes[1].set_title("Low-Frequency (20–500 Hz) Energy SNR", fontsize=9)
    axes[1].set_xlim(0, duration)

    # Mark all candidates with their combined score
    for sc in result.scored_candidates:
        color = "crimson" if sc.burst.is_explosion else "royalblue"
        axes[1].axvline(sc.burst.onset_s, color=color, linewidth=1.0,
                        linestyle="--", alpha=0.6)
        axes[1].text(sc.burst.onset_s, axes[1].get_ylim()[1] * 0.9,
                     f"{sc.combined_score:.2f}", fontsize=6,
                     color=color, ha="center", rotation=90)
    axes[1].legend(fontsize=8)

    # Panel 3 – PANNs continuous framewise + per-candidate bars
    axes[2].plot(frame_times, expl_probs, color="purple", linewidth=0.8,
                 alpha=0.6, label="PANNs (continuous)")
    if result.scored_candidates:
        xs     = [s.burst.onset_s for s in result.scored_candidates]
        ys     = [s.panns_score   for s in result.scored_candidates]
        colors = ["crimson" if s.burst.is_explosion else "royalblue"
                  for s in result.scored_candidates]
        axes[2].bar(xs, ys, width=0.08, color=colors, alpha=0.7, label="at LF candidate")
    axes[2].set_ylabel("PANNs prob")
    axes[2].set_title("PANNs Explosion Probability", fontsize=9)
    axes[2].legend(fontsize=8)
    axes[2].set_xlim(0, duration)

    # Panel 4 – spectrogram
    freqs, spec_t, Sxx_db = compute_spectrogram(rec)
    img = axes[3].pcolormesh(spec_t, freqs[freqs <= 4000], Sxx_db[freqs <= 4000],
                              shading="gouraud", cmap="inferno")
    fig.colorbar(img, ax=axes[3], label="dB")
    axes[3].set_ylabel("Frequency (Hz)")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Spectrogram", fontsize=9)
    axes[3].set_xlim(0, duration)

    # Shared vertical markers
    for ax in axes:
        ax.set_xlim(0, duration)
        if tdoa_s is not None and 0 <= tdoa_s <= duration:
            ax.axvline(tdoa_s, color="lime", linewidth=1.5, linestyle="-",
                       alpha=0.8, label="TDOA arrival")
        if result.onset_s is not None:
            ax.axvline(result.onset_s, color="crimson", linewidth=1.5,
                       linestyle="--", alpha=0.9, label="combined detection")
    axes[0].legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run on folder
# ---------------------------------------------------------------------------

def _run_one(rec: SensorRecording, at: AudioTagging, sed: SoundEventDetection,
             cfg: DetectorConfig, lmbda: float, out: Optional[Path], label: str):
    """Detect + print + save plot for a single SensorRecording."""
    result = detect(rec, at, sed, cfg, lmbda)
    tdoa_s = (rec.vt_ms - rec.timestamp_ms) / 1000.0 if rec.vt_ms else None

    if result.detected:
        delta = f"  Δ={result.onset_s - tdoa_s:+.2f}s vs TDOA" if tdoa_s else ""
        panns = f"  PANNs={result.panns_score:.4f}"
        print(f"  [{rec.sensor_id}] DETECTED  onset={result.onset_s:.2f}s  "
              f"SNR={result.peak_snr:.0f}x  rise={result.rise_time_ms:.0f}ms"
              f"{panns}  score={result.combined_score:.3f}{delta}")
    else:
        print(f"  [{rec.sensor_id}] not detected")

    write_detection_result(rec, "combined", result.detected, result.onset_s)

    if out:
        save_path = str(out / f"{label}_{rec.sensor_id}_combined.png")
        plot_result(rec, result, cfg, save_path=save_path)


def run(folder: str, output_dir: Optional[str] = "combined_out",
        cfg: DetectorConfig = DetectorConfig(), lmbda: float = 2.0):

    root = Path(folder)
    out  = Path(output_dir) if output_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading PANNs CNN14 on {device} ...")
    at  = AudioTagging(checkpoint_path=None, device=device)
    sed = SoundEventDetection(checkpoint_path=None, device=device,
                               interpolate_mode="nearest")
    print("Models ready.\n")

    # Single sensor directory (contains .pcm directly — e.g. YouTube download)
    if list(root.glob("*.pcm")):
        print(f"Single sensor directory: {root.name}\n")
        rec = load_sensor_recording(root, tdoa_info=None)
        _run_one(rec, at, sed, cfg, lmbda, out, label=root.name)
        print()
        return

    # Triangulation folder — iterate over event subdirectories
    event_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    print(f"Found {len(event_dirs)} event(s) in {root.name}\n")

    for event_dir in event_dirs:
        event = load_event(event_dir)
        print(f"Event {event.event_id}")
        for rec in event.sensors:
            _run_one(rec, at, sed, cfg, lmbda, out, label=event.event_id)
        print()


if __name__ == "__main__":
    folder     = sys.argv[1] if len(sys.argv) > 1 else "TRangulation-26-04-06"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "combined_out"
    run(folder, output_dir)
