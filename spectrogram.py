"""
Read sensor recordings from a triangulation event directory and plot spectrograms.

Directory layout expected:
    <event_dir>/
        <event_id>.json          – triangulation result (location, TDOA data)
        <sensor_id>/
            <timestamp>.txt      – sensor metadata (id, GPS, timestamp, sample_rate, bit_depth, status)
            <timestamp>.pcm      – raw PCM audio (signed 16-bit, mono)
"""

import json
import os
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import spectrogram as scipy_spectrogram


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SensorRecording:
    sensor_id: str
    gps: tuple[float, float]       # (lon, lat)
    timestamp_ms: int
    sample_rate: int
    bit_depth: int
    status: int
    samples: np.ndarray            # float32 normalised to [-1, 1]
    vt_ms: Optional[int] = None    # arrival time from event JSON
    confidence: Optional[float] = None
    txt_path: Optional[Path] = None  # path to the source .txt metadata file


@dataclass
class TRangulationEvent:
    event_id: str
    event_time_ms: int
    location: tuple[float, float]  # (lon, lat) of estimated source
    error: float
    sensors: list[SensorRecording] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def _parse_txt(txt_path: Path) -> dict:
    """Parse the 6-line sensor metadata file."""
    lines = txt_path.read_text().strip().splitlines()
    channel = int(lines[0].strip())
    sensor_id = lines[1].strip()
    lon_str, lat_str = lines[2].strip().split()
    timestamp_ms = int(lines[3].strip())
    sr_str, bd_str = lines[4].strip().split()
    status = int(lines[5].strip())
    return {
        "channel": channel,
        "sensor_id": sensor_id,
        "gps": (float(lon_str), float(lat_str)),
        "timestamp_ms": timestamp_ms,
        "sample_rate": int(sr_str),
        "bit_depth": int(bd_str),
        "status": status,
    }


def _read_pcm(pcm_path: Path, bit_depth: int) -> np.ndarray:
    """Read a raw PCM file and normalise to float32 [-1, 1]."""
    if bit_depth == 16:
        raw = np.frombuffer(pcm_path.read_bytes(), dtype=np.int16)
        return raw.astype(np.float32) / 32768.0
    elif bit_depth == 8:
        raw = np.frombuffer(pcm_path.read_bytes(), dtype=np.uint8)
        return (raw.astype(np.float32) - 128.0) / 128.0
    elif bit_depth == 32:
        raw = np.frombuffer(pcm_path.read_bytes(), dtype=np.int32)
        return raw.astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported bit depth: {bit_depth}")


def load_sensor_recording(sensor_dir: Path, tdoa_info: Optional[dict] = None) -> SensorRecording:
    """Load a single sensor folder (one .txt + one .pcm)."""
    txt_files = list(sensor_dir.glob("*.txt"))
    pcm_files = list(sensor_dir.glob("*.pcm"))
    if not txt_files or not pcm_files:
        raise FileNotFoundError(f"Missing txt or pcm in {sensor_dir}")

    meta = _parse_txt(txt_files[0])
    samples = _read_pcm(pcm_files[0], meta["bit_depth"])

    vt_ms = None
    confidence = None
    if tdoa_info:
        vt_ms = int(tdoa_info.get("vt", 0))
        confidence = float(tdoa_info.get("Confidence", 0.0))

    return SensorRecording(
        sensor_id=meta["sensor_id"],
        gps=meta["gps"],
        timestamp_ms=meta["timestamp_ms"],
        sample_rate=meta["sample_rate"],
        bit_depth=meta["bit_depth"],
        status=meta["status"],
        samples=samples,
        vt_ms=vt_ms,
        confidence=confidence,
        txt_path=txt_files[0],
    )


def load_event(event_dir: Path) -> TRangulationEvent:
    """Load a full triangulation event directory."""
    event_id = event_dir.name

    # Parse the main JSON
    json_files = list(event_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON in {event_dir}")
    data = json.loads(json_files[0].read_text())

    # Build a lookup: sensor_id -> tdoa dict
    tdoa_by_id = {entry["id"]: entry for entry in data.get("Tdoa", [])}

    event = TRangulationEvent(
        event_id=event_id,
        event_time_ms=int(data["time"]),
        location=tuple(data["location"]),
        error=float(data["error"]),
    )

    # Load each sensor sub-directory
    for sensor_dir in sorted(event_dir.iterdir()):
        if not sensor_dir.is_dir():
            continue
        tdoa_info = tdoa_by_id.get(sensor_dir.name)
        try:
            rec = load_sensor_recording(sensor_dir, tdoa_info)
            event.sensors.append(rec)
        except FileNotFoundError:
            pass  # skip directories without data

    return event


# ---------------------------------------------------------------------------
# Detection result persistence
# ---------------------------------------------------------------------------

def write_detection_result(rec: SensorRecording, method: str,
                            detected: bool, onset_s: Optional[float]) -> None:
    """
    Append or update detection results in the sensor's .txt metadata file.

    Writes three key-value lines after the 6 standard header lines:
        <method>_detected: True/False
        <method>_onset_relative_s: <seconds from recording start> | none
        <method>_onset_absolute_ms: <Unix ms of explosion> | none

    Safe to call multiple times — re-running a method updates its existing
    lines rather than duplicating them. The parser (_parse_txt) reads only
    lines[0:6] by index, so appending here does not break loading.

    Parameters
    ----------
    rec     : SensorRecording (must have txt_path set)
    method  : one of "lf", "panns", "combined"
    detected: whether an explosion was found
    onset_s : seconds from start of recording, or None if not detected
    """
    if rec.txt_path is None:
        return

    onset_absolute_ms = (
        rec.timestamp_ms + int(onset_s * 1000) if onset_s is not None else None
    )

    new_lines = [
        f"{method}_detected: {detected}",
        f"{method}_onset_relative_s: {round(onset_s, 3) if onset_s is not None else 'none'}",
        f"{method}_onset_absolute_ms: {onset_absolute_ms if onset_absolute_ms is not None else 'none'}",
    ]

    existing = rec.txt_path.read_text().splitlines()
    prefix = f"{method}_"
    idxs = [i for i, ln in enumerate(existing) if ln.startswith(prefix)]

    if idxs:
        # Replace the existing block for this method
        start = idxs[0]
        existing[start:start + 3] = new_lines
    else:
        existing.extend(new_lines)

    rec.txt_path.write_text("\n".join(existing) + "\n")


# ---------------------------------------------------------------------------
# Audio export
# ---------------------------------------------------------------------------

def save_wav(rec: SensorRecording, path: str):
    """Save a SensorRecording as a standard WAV file."""
    # Convert normalised float32 back to int16
    pcm = (rec.samples * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)          # 2 bytes = 16-bit
        wf.setframerate(rec.sample_rate)
        wf.writeframes(pcm.tobytes())


def save_event_wavs(event: TRangulationEvent, output_dir: str):
    """Save every sensor recording in an event as a WAV file."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for rec in event.sensors:
        path = str(out / f"{event.event_id}_{rec.sensor_id}.wav")
        save_wav(rec, path)
        print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Audio export
# ---------------------------------------------------------------------------

def save_wav(rec: SensorRecording, path: str):
    """Save a SensorRecording as a standard WAV file."""
    # Convert normalised float32 back to int16
    pcm = (rec.samples * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)       # 2 bytes = 16-bit
        wf.setframerate(rec.sample_rate)
        wf.writeframes(pcm.tobytes())


def save_event_wavs(event: TRangulationEvent, output_dir: str):
    """Save every sensor recording in an event as a WAV file."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for rec in event.sensors:
        path = str(out / f"{event.event_id}_{rec.sensor_id}.wav")
        save_wav(rec, path)
        print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Spectrogram helpers
# ---------------------------------------------------------------------------

def compute_spectrogram(rec: SensorRecording, nperseg: int = 512, noverlap: int = 384):
    """Return (freqs, times, Sxx_db) for a sensor recording."""
    freqs, times, Sxx = scipy_spectrogram(
        rec.samples,
        fs=rec.sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        window="hann",
    )
    Sxx_db = 10 * np.log10(Sxx + 1e-10)
    return freqs, times, Sxx_db


def plot_event_spectrograms(event: TRangulationEvent, max_freq_hz: float = 4000.0,
                             save_path: Optional[str] = None):
    """
    Plot waveform + spectrogram for every sensor in the event.
    One column per sensor.
    """
    n = len(event.sensors)
    if n == 0:
        print("No sensors to plot.")
        return

    fig = plt.figure(figsize=(6 * n, 8))
    fig.suptitle(
        f"Event {event.event_id}\n"
        f"Estimated source: lon={event.location[0]:.5f}, lat={event.location[1]:.5f}  "
        f"err={event.error:.6f}",
        fontsize=12,
    )

    gs = gridspec.GridSpec(2, n, figure=fig, hspace=0.45, wspace=0.35)

    for col, rec in enumerate(event.sensors):
        duration = len(rec.samples) / rec.sample_rate
        time_axis = np.linspace(0, duration, len(rec.samples))

        # --- Waveform ---
        ax_wave = fig.add_subplot(gs[0, col])
        ax_wave.plot(time_axis, rec.samples, linewidth=0.4, color="steelblue")
        ax_wave.set_title(f"Sensor {rec.sensor_id}", fontsize=10)
        ax_wave.set_xlabel("Time (s)")
        ax_wave.set_ylabel("Amplitude")
        ax_wave.set_xlim(0, duration)

        # --- Spectrogram ---
        freqs, times, Sxx_db = compute_spectrogram(rec)
        freq_mask = freqs <= max_freq_hz

        ax_spec = fig.add_subplot(gs[1, col])
        img = ax_spec.pcolormesh(
            times, freqs[freq_mask], Sxx_db[freq_mask],
            shading="gouraud", cmap="inferno",
        )
        ax_spec.set_xlabel("Time (s)")
        ax_spec.set_ylabel("Frequency (Hz)")
        ax_spec.set_title(f"Spectrogram (conf={rec.confidence:.2f})" if rec.confidence else "Spectrogram",
                          fontsize=9)
        fig.colorbar(img, ax=ax_spec, label="dB")

        if rec.vt_ms and event.event_time_ms:
            # Mark the detection offset relative to start of recording
            arrival_offset = (rec.vt_ms - rec.timestamp_ms) / 1000.0
            if 0 <= arrival_offset <= duration:
                for ax in (ax_wave, ax_spec):
                    ax.axvline(arrival_offset, color="lime", linewidth=1.2,
                               linestyle="--", label="arrival")
                ax_wave.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()

    plt.close(fig)


# ---------------------------------------------------------------------------
# Main – run on all events in a directory
# ---------------------------------------------------------------------------

def process_triangulation_folder(folder: str, output_dir: Optional[str] = None,
                                   max_freq_hz: float = 4000.0):
    root = Path(folder)
    out = Path(output_dir) if output_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    event_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    print(f"Found {len(event_dirs)} event(s) in {root.name}")

    for event_dir in event_dirs:
        print(f"  Loading {event_dir.name} ...", end=" ")
        try:
            event = load_event(event_dir)
            print(f"{len(event.sensors)} sensor(s)  loc={event.location}  err={event.error:.6f}")
            save_path = str(out / f"{event.event_id}_spectrograms.png") if out else None
            plot_event_spectrograms(event, max_freq_hz=max_freq_hz, save_path=save_path)
            if out:
                save_event_wavs(event, str(out))
        except Exception as e:
            print(f"ERROR: {e}")


if __name__ == "__main__":
    import sys

    folder = sys.argv[1] if len(sys.argv) > 1 else "TRangulation-26-04-06"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "spectrograms_out"

    process_triangulation_folder(folder, output_dir=output_dir, max_freq_hz=4000.0)
