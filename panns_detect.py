"""
Explosion detection using PANNs (Pretrained Audio Neural Networks).

For each event in a triangulation folder:
  - Runs CNN14 AudioTagging  → clip-level probability per AudioSet class
  - Runs CNN14 SoundEventDetection → frame-level probability (detects *when*)
  - Reports explosion-related scores and estimated onset time
  - Saves a plot: spectrogram + PANNs framewise probabilities

PANNs expects 32 kHz mono audio; our PCM files are 16 kHz → resampled automatically.

Relevant AudioSet classes used:
  426 Explosion | 427 Gunshot/gunfire | 428 Machine gun |
  430 Artillery fire | 436 Boom | 466 Bang
"""

from pathlib import Path
from typing import Optional
import sys

import numpy as np
import scipy.signal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
from panns_inference import AudioTagging, SoundEventDetection, labels as AUDIOSET_LABELS

# Re-use data loading from spectrogram.py
from spectrogram import load_event, load_sensor_recording, TRangulationEvent, SensorRecording, compute_spectrogram, write_detection_result

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PANNS_SR = 32000   # PANNs models are trained at 32 kHz

# AudioSet class indices that are relevant to explosions
EXPLOSION_CLASS_INDICES = {
    426: "Explosion",
    427: "Gunshot/gunfire",
    428: "Machine gun",
    430: "Artillery fire",
    436: "Boom",
    466: "Bang",
}

# Seconds per PANNs SED frame (CNN14 default: 320-sample hop at 32kHz)
PANNS_FRAME_HOP_S = 320 / PANNS_SR   # ≈ 0.01 s


# ---------------------------------------------------------------------------
# Audio preparation
# ---------------------------------------------------------------------------

def resample_to_panns(rec: SensorRecording) -> np.ndarray:
    """Resample a SensorRecording's float32 samples to 32 kHz for PANNs."""
    if rec.sample_rate == PANNS_SR:
        return rec.samples.copy()
    num_samples = int(len(rec.samples) * PANNS_SR / rec.sample_rate)
    resampled = scipy.signal.resample(rec.samples, num_samples)
    return resampled.astype(np.float32)


# ---------------------------------------------------------------------------
# PANNs inference
# ---------------------------------------------------------------------------

def run_panns(audio_32k: np.ndarray, at: AudioTagging, sed: SoundEventDetection):
    """
    Run AudioTagging + SoundEventDetection on a single clip.

    Returns
    -------
    clip_probs  : np.ndarray shape (527,)  – clip-level class probabilities
    frame_probs : np.ndarray shape (T, 527) – frame-level class probabilities
    """
    batch = audio_32k[None, :]  # add batch dim → (1, N)


    clip_probs, _ = at.inference(batch)
    frame_probs = sed.inference(batch)

    return clip_probs[0], frame_probs[0]


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------

def top_explosion_scores(clip_probs: np.ndarray) -> list[tuple[float, str]]:
    """Return (probability, label) for explosion-related classes, sorted desc."""
    results = [
        (float(clip_probs[idx]), name)
        for idx, name in EXPLOSION_CLASS_INDICES.items()
    ]
    return sorted(results, reverse=True)


def estimate_onset(frame_probs: np.ndarray, class_idx: int,
                   threshold: float = 0.1) -> Optional[float]:
    """
    Return the time (seconds) of the first frame where the class probability
    exceeds `threshold`, or None if it never does.
    """
    frames = frame_probs[:, class_idx]
    above = np.where(frames >= threshold)[0]
    if len(above) == 0:
        return None
    return float(above[0]) * PANNS_FRAME_HOP_S


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_sensor_analysis(rec: SensorRecording,
                         clip_probs: np.ndarray,
                         frame_probs: np.ndarray,
                         save_path: Optional[str] = None):
    """
    Two-panel plot for one sensor:
      Top   – spectrogram (original 16 kHz data)
      Bottom – PANNs frame-level probabilities for explosion classes
    """
    fig, (ax_spec, ax_prob) = plt.subplots(2, 1, figsize=(12, 7),
                                            gridspec_kw={"hspace": 0.4})

    # --- Spectrogram ---
    freqs, times, Sxx_db = compute_spectrogram(rec)
    freq_mask = freqs <= 4000
    img = ax_spec.pcolormesh(times, freqs[freq_mask], Sxx_db[freq_mask],
                              shading="gouraud", cmap="inferno")
    fig.colorbar(img, ax=ax_spec, label="dB")
    ax_spec.set_xlabel("Time (s)")
    ax_spec.set_ylabel("Frequency (Hz)")

    # Mark arrival time if known
    if rec.vt_ms:
        duration = len(rec.samples) / rec.sample_rate
        arrival = (rec.vt_ms - rec.timestamp_ms) / 1000.0
        if 0 <= arrival <= duration:
            ax_spec.axvline(arrival, color="lime", linewidth=1.5,
                            linestyle="--", label="TDOA arrival")
            ax_spec.legend(fontsize=9)

    # Build title with top clip scores
    scores = top_explosion_scores(clip_probs)
    score_str = "  |  ".join(f"{n}: {p:.3f}" for p, n in scores[:3])
    ax_spec.set_title(f"Sensor {rec.sensor_id}  –  {score_str}", fontsize=10)

    # --- Frame-level probabilities ---
    frame_times = np.arange(frame_probs.shape[0]) * PANNS_FRAME_HOP_S
    for idx, name in EXPLOSION_CLASS_INDICES.items():
        probs = frame_probs[:, idx]
        if probs.max() > 0.02:   # only draw if ever non-trivial
            ax_prob.plot(frame_times, probs, label=name, linewidth=1.2)

    ax_prob.axhline(0.1, color="grey", linewidth=0.8, linestyle=":",
                    label="threshold 0.1")
    ax_prob.set_xlabel("Time (s)")
    ax_prob.set_ylabel("Probability")
    ax_prob.set_title("PANNs frame-level probabilities (explosion classes)")
    ax_prob.set_ylim(0, 1)
    ax_prob.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"    Saved: {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-event detection
# ---------------------------------------------------------------------------

def _run_one(rec: SensorRecording, at: AudioTagging, sed: SoundEventDetection,
             out: Optional[Path], label: str):
    """Run PANNs on a single SensorRecording, print results, save plot."""
    audio_32k = resample_to_panns(rec)
    clip_probs, frame_probs = run_panns(audio_32k, at, sed)

    scores = top_explosion_scores(clip_probs)
    onset = estimate_onset(frame_probs, 426, threshold=0.01)

    print(f"\n  Sensor {rec.sensor_id}")
    print(f"    Top explosion scores:")
    for prob, name in scores:
        bar = "█" * int(prob * 30)
        print(f"      {name:<20} {prob:.4f}  {bar}")
    detected = onset is not None
    if detected:
        print(f"    Explosion onset (PANNs): {onset:.2f}s")
    else:
        print(f"    Explosion onset (PANNs): not detected (p < 0.01)")

    write_detection_result(rec, "panns", detected, onset)

    if out:
        save_path = str(out / f"{label}_{rec.sensor_id}_panns.png")
        plot_sensor_analysis(rec, clip_probs, frame_probs, save_path=save_path)


def detect_event(event: TRangulationEvent,
                 at: AudioTagging,
                 sed: SoundEventDetection,
                 output_dir: Optional[Path] = None):

    print(f"\n{'='*60}")
    print(f"Event {event.event_id}")
    print(f"  Triangulated source: lon={event.location[0]:.5f} "
          f"lat={event.location[1]:.5f}  err={event.error:.6f}")

    for rec in event.sensors:
        _run_one(rec, at, sed, output_dir, label=event.event_id)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(folder: str, output_dir: Optional[str] = "panns_out"):
    root = Path(folder)
    out = Path(output_dir) if output_dir else None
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
        _run_one(rec, at, sed, out, label=root.name)
        print("\nDone.")
        return

    # Triangulation folder — iterate over event subdirectories
    event_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    print(f"Found {len(event_dirs)} event(s) in {root.name}")

    for event_dir in event_dirs:
        event = load_event(event_dir)
        detect_event(event, at, sed, output_dir=out)

    print("\nDone.")


if __name__ == "__main__":
    folder     = sys.argv[1] if len(sys.argv) > 1 else "TRangulation-26-04-06"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "panns_out"
    run(folder, output_dir)
