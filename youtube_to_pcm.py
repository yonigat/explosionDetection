
"""
Download audio from a YouTube URL and convert it to the project's PCM + TXT format.

Output layout
-------------
<output_dir>/
    <sensor_id>/
        <timestamp_ms>.pcm   – signed 16-bit mono PCM at 16,000 Hz
        <timestamp_ms>.txt   – 6-line sensor metadata

where sensor_id = first 8 chars of the YouTube video ID (stable, unique per video).

Real metadata filled in from YouTube
-------------------------------------
- timestamp_ms : video upload_date (YYYYMMDD) converted to midnight UTC Unix ms.
                 Falls back to current wall-clock time if unavailable.
- sample_rate  : always 16000 (we resample to match project format)
- bit_depth    : always 16

Dummy metadata (unavailable from YouTube)
------------------------------------------
- channel      : "0"
- lon lat      : "0.0 0.0"  (override with --gps "lon lat")
- status_flag  : "1"

Requirements (pip only, no system binaries needed)
------------
    pip install yt-dlp av

    av (PyAV) bundles the ffmpeg libraries — no system ffmpeg required.

Usage
-----
    # Basic
    python3 youtube_to_pcm.py <youtube_url> <output_dir>

    # With optional GPS and time trim
    python3 youtube_to_pcm.py <youtube_url> <output_dir> \\
        --gps "34.9294 32.1864" --start 10 --duration 8

API
---
    from youtube_to_pcm import download_and_convert
    sensor_dir = download_and_convert(url, output_dir, gps=(34.9294, 32.1864),
                                      start_s=10, duration_s=8)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Constants matching the project PCM format
# ---------------------------------------------------------------------------

SAMPLE_RATE = 16000
BIT_DEPTH = 16
CHANNEL = 0
STATUS_FLAG = 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_dependencies():
    """Raise a clear error if yt-dlp or av are missing."""
    missing = []
    if shutil.which("yt-dlp") is None:
        missing.append("yt-dlp  (pip install yt-dlp)")
    try:
        import av  # noqa: F401
    except ImportError:
        missing.append("av      (pip install av)")
    if missing:
        raise RuntimeError(
            "Missing required packages:\n" + "\n".join(f"  {m}" for m in missing)
        )


def _extract_video_info(url: str) -> dict:
    """
    Run yt-dlp --dump-json to get video metadata without downloading audio.
    Returns the parsed JSON dict.
    """
    result = subprocess.run(
        ["yt-dlp", "--dump-json", "--no-playlist", url],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def _upload_date_to_ms(upload_date: Optional[str]) -> int:
    """
    Convert yt-dlp's upload_date string 'YYYYMMDD' to Unix ms (midnight UTC).
    Falls back to current time if upload_date is None or malformed.
    """
    if upload_date and len(upload_date) == 8:
        try:
            dt = datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            pass
    return int(time.time() * 1000)


def _download_to_tempfile(url: str,
                           cookies_from_browser: Optional[str] = None) -> Path:
    """
    Download best-quality audio from *url* to a temporary file using yt-dlp.
    Returns the path to the downloaded file.

    Uses android_vr player client by default — works without a PO Token and
    avoids the SABR streaming 403 that the default web client hits.
    """
    tmp_dir = Path(tempfile.mkdtemp())
    # Use %(ext)s so yt-dlp fills in the actual extension (webm, m4a, etc.)
    out_template = str(tmp_dir / "audio.%(ext)s")
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f", "bestaudio/best",
        "--extractor-args", "youtube:player_client=android_vr",
        "-o", out_template,
        "--quiet",
        url,
    ]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    subprocess.run(cmd, check=True)
    # Find whatever file was written
    files = list(tmp_dir.iterdir())
    if not files:
        raise RuntimeError("yt-dlp produced no output file")
    return files[0]


def _decode_and_resample(audio_path: Path,
                          start_s: Optional[float],
                          duration_s: Optional[float]) -> np.ndarray:
    """
    Decode *audio_path* with PyAV, resample to SAMPLE_RATE mono s16,
    apply optional time trim, and return a (N,) int16 numpy array.
    """
    import av
    from av.audio.resampler import AudioResampler

    resampler = AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)

    start_pts_approx = int(start_s * SAMPLE_RATE) if start_s else 0
    max_samples = int(duration_s * SAMPLE_RATE) if duration_s else None

    pcm_chunks: list[np.ndarray] = []
    samples_so_far = 0

    with av.open(str(audio_path)) as container:
        stream = container.streams.audio[0]

        # Seek to start position if requested (approximate, frame-aligned)
        if start_s and start_s > 0:
            seek_ts = int(start_s / stream.time_base)
            container.seek(seek_ts, stream=stream)

        for frame in container.decode(stream):
            # Resample frame to target format
            for out_frame in resampler.resample(frame):
                chunk = out_frame.to_ndarray()     # shape: (1, N) for mono s16
                chunk = chunk[0]                   # → (N,)

                # If we seeked, skip samples before the true start
                if start_s and samples_so_far == 0:
                    frame_start_s = float(frame.pts * stream.time_base) if frame.pts else 0.0
                    skip = max(0, int((start_s - frame_start_s) * SAMPLE_RATE))
                    chunk = chunk[skip:]

                if len(chunk) == 0:
                    continue

                if max_samples is not None:
                    remaining = max_samples - samples_so_far
                    if remaining <= 0:
                        break
                    chunk = chunk[:remaining]

                pcm_chunks.append(chunk)
                samples_so_far += len(chunk)

                if max_samples is not None and samples_so_far >= max_samples:
                    break

        # Flush resampler
        for out_frame in resampler.resample(None):
            chunk = out_frame.to_ndarray()[0]
            if max_samples is not None:
                remaining = max_samples - samples_so_far
                chunk = chunk[:remaining]
            if len(chunk):
                pcm_chunks.append(chunk)
                samples_so_far += len(chunk)

    if not pcm_chunks:
        raise RuntimeError("No audio decoded from downloaded file")

    return np.concatenate(pcm_chunks)


def _write_txt(txt_path: Path, sensor_id: str, timestamp_ms: int,
               gps: tuple[float, float]):
    """
    Write the 6-line sensor metadata file matching the project's .txt format:
        <channel>
        <sensor_id>
        <lon> <lat>
        <timestamp_ms>
        <sample_rate> <bit_depth>
        <status_flag>
    """
    lon, lat = gps
    lines = [
        str(CHANNEL),
        sensor_id,
        f"{lon} {lat}",
        str(timestamp_ms),
        f"{SAMPLE_RATE} {BIT_DEPTH}",
        str(STATUS_FLAG),
    ]
    txt_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def download_and_convert(
    url: str,
    output_dir,
    gps: tuple = (0.0, 0.0),
    start_s: Optional[float] = None,
    duration_s: Optional[float] = None,
    cookies_from_browser: Optional[str] = None,
) -> Path:
    """
    Download audio from *url*, convert to project PCM format, and write
    the pair of files to *output_dir/<sensor_id>/<timestamp_ms>.{pcm,txt}*.

    Parameters
    ----------
    url         : YouTube (or any yt-dlp-supported) URL
    output_dir  : root directory; sub-folders are created automatically
    gps         : (lon, lat) to embed in the .txt; defaults to (0.0, 0.0)
    start_s     : trim — start offset in seconds (None = from beginning)
    duration_s  : trim — duration in seconds (None = full clip)

    Returns
    -------
    Path to the sensor sub-directory containing the .pcm and .txt files.
    """
    _check_dependencies()

    output_dir = Path(output_dir)

    # --- Fetch video metadata ---
    print(f"Fetching video info for: {url}")
    info = _extract_video_info(url)

    video_id     = info.get("id", "unknown")
    title        = info.get("title", "unknown")
    upload_date  = info.get("upload_date")
    duration_info = info.get("duration")

    sensor_id    = video_id[:8]
    timestamp_ms = _upload_date_to_ms(upload_date)

    print(f"  Title      : {title}")
    print(f"  Video ID   : {video_id}")
    print(f"  Sensor ID  : {sensor_id}  (first 8 chars of video ID)")
    print(f"  Upload date: {upload_date or 'unknown'}  →  timestamp_ms={timestamp_ms}")
    if duration_info:
        print(f"  Duration   : {duration_info:.1f}s")

    # --- Set up output paths ---
    sensor_dir = output_dir / sensor_id
    sensor_dir.mkdir(parents=True, exist_ok=True)

    pcm_path = sensor_dir / f"{timestamp_ms}.pcm"
    txt_path = sensor_dir / f"{timestamp_ms}.txt"

    # --- Download audio to temp file ---
    trim_msg = ""
    if start_s is not None or duration_s is not None:
        trim_msg = f"  (trim: start={start_s}s, duration={duration_s}s)"
    print(f"Downloading audio ...{trim_msg}")
    audio_tmp = _download_to_tempfile(url, cookies_from_browser=cookies_from_browser)
    print(f"  Downloaded: {audio_tmp.name}  ({audio_tmp.stat().st_size:,} bytes)")

    # --- Decode + resample with PyAV ---
    print(f"Decoding and resampling to {SAMPLE_RATE} Hz mono s16 ...")
    try:
        samples_i16 = _decode_and_resample(audio_tmp, start_s, duration_s)
    finally:
        # Clean up temp dir regardless of success/failure
        shutil.rmtree(audio_tmp.parent, ignore_errors=True)

    actual_duration = len(samples_i16) / SAMPLE_RATE
    print(f"  {len(samples_i16):,} samples  ({actual_duration:.2f}s)")

    # --- Write PCM ---
    samples_i16.astype("<i2").tofile(pcm_path)  # little-endian int16
    print(f"  PCM written: {pcm_path}  ({pcm_path.stat().st_size:,} bytes)")

    # --- Write metadata ---
    _write_txt(txt_path, sensor_id, timestamp_ms, gps)
    print(f"  TXT written: {txt_path}")

    print(f"\nDone. Files in: {sensor_dir}")
    return sensor_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(
        description="Download YouTube audio and convert to project PCM+TXT format."
    )
    p.add_argument("url",        help="YouTube (or yt-dlp-compatible) URL")
    p.add_argument("output_dir", help="Output root directory")
    p.add_argument(
        "--gps", default="0.0 0.0", metavar="'LON LAT'",
        help="GPS coordinates to embed in .txt, e.g. '34.9294 32.1864' (default: 0.0 0.0)",
    )
    p.add_argument(
        "--start", type=float, default=None, metavar="SECONDS",
        help="Start offset in seconds (trim from beginning)",
    )
    p.add_argument(
        "--duration", type=float, default=None, metavar="SECONDS",
        help="Duration in seconds to keep (trim length, e.g. 8 to match sensor clips)",
    )
    p.add_argument(
        "--cookies-from-browser", default=None, metavar="BROWSER",
        help="Pass cookies from a browser (e.g. chrome, firefox, safari) for age-restricted videos",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    try:
        lon_str, lat_str = args.gps.split()
        gps = (float(lon_str), float(lat_str))
    except ValueError:
        print("ERROR: --gps must be two numbers, e.g. '34.9294 32.1864'", file=sys.stderr)
        sys.exit(1)

    try:
        download_and_convert(
            url=args.url,
            output_dir=args.output_dir,
            gps=gps,
            start_s=args.start,
            duration_s=args.duration,
            cookies_from_browser=args.cookies_from_browser,
        )
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
