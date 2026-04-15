# Explosion Detection — Project Guide

## Project Goal

Detect acoustic explosions from multi-sensor field recordings and determine when they occur. Input data comes from a TDOA (Time Difference of Arrival) triangulation system that already locates events geographically; this project focuses on the audio-based detection layer on top of that.

---

## Data Format

### Triangulation folder structure
```
TRangulation-<date>/
└── <event_timestamp_ms>/          ← one folder per triangulated event
    ├── <event_id>.json            ← triangulation result
    ├── <event_id>.geojson         ← map-ready visualization
    ├── <event_id>.kml             ← Google Earth visualization
    └── <sensor_id>/               ← one sub-folder per sensor (3 per event)
        ├── <timestamp>.pcm        ← raw audio (signed 16-bit, mono)
        └── <timestamp>.txt        ← sensor metadata (6 lines)
```

### Sensor `.txt` metadata format
The first 6 lines are the original hardware metadata. Detection scripts append results below them (safe — the parser reads by line index and only uses lines 0–5).

```
<channel>
<sensor_id>
<lon> <lat>
<timestamp_ms>
<sample_rate> <bit_depth>
<status_flag>
lf_detected: True/False
lf_onset_relative_s: <seconds from recording start> | none
lf_onset_absolute_ms: <Unix ms = timestamp_ms + onset_s×1000> | none
panns_detected: True/False
panns_onset_relative_s: ...
panns_onset_absolute_ms: ...
combined_detected: True/False
combined_onset_relative_s: ...
combined_onset_absolute_ms: ...
```

### Event `.json` fields
| Field | Description |
|---|---|
| `time` | Unix ms timestamp of the triangulated event |
| `location` | `[lon, lat]` of estimated explosion source |
| `error` | Triangulation error in degrees |
| `Tdoa[].id` | Sensor identifier |
| `Tdoa[].vt` | Unix ms when sound arrived at this sensor |
| `Tdoa[].Confidence` | Detection confidence score |
| `Tdoa[].Value` | Raw signal amplitude |

### Audio format
- **Encoding:** Raw signed 16-bit PCM, little-endian, mono
- **Sample rate:** 16,000 Hz
- **Duration:** ~8 seconds per clip (128,640 samples = 257,280 bytes)
- **Normalisation:** divide by 32,768 to get float32 in [-1, 1]

### Sensors in the dataset
| Sensor ID | Approx. location |
|---|---|
| `7f242e43` | 34.8953°E, 32.1966°N |
| `a18a7267` | 34.9259°E, 32.1668°N |
| `ff6fc46` | 34.9294°E, 32.1864°N |
| `97c4996d` | varies |
| `d9b897c1` | 34.8973°E, 32.1879°N |

---

## Code Structure

### `spectrogram.py` — Data loading and visualization
**The base module. All other modules import from here.**

| Symbol | Type | Description |
|---|---|---|
| `SensorRecording` | dataclass | Parsed sensor data: ID, GPS, timestamp, sample_rate, bit_depth, float32 samples, optional `vt_ms`, `confidence`, and `txt_path` (path to source .txt file) |
| `TRangulationEvent` | dataclass | Event metadata + list of `SensorRecording`s |
| `load_sensor_recording(sensor_dir, tdoa_info)` | fn | Load one sensor folder (txt + pcm) |
| `load_event(event_dir)` | fn | Load a full event directory (json + all sensors) |
| `compute_spectrogram(rec)` | fn | Returns `(freqs, times, Sxx_db)` using scipy STFT |
| `plot_event_spectrograms(event, ...)` | fn | Multi-column waveform + spectrogram plot, one column per sensor |
| `write_detection_result(rec, method, detected, onset_s)` | fn | Append/update detection result lines in the sensor's `.txt` file (3 lines per method: `detected`, `onset_relative_s`, `onset_absolute_ms`) |
| `save_wav(rec, path)` | fn | Write sensor audio as a standard WAV file |
| `save_event_wavs(event, output_dir)` | fn | Save all sensors for an event as WAVs |
| `process_triangulation_folder(folder, output_dir)` | fn | Run spectrogram + WAV export on all events |

**Run:** `python3 spectrogram.py TRangulation-26-04-06 spectrograms_out`
**Outputs:** `spectrograms_out/<event_id>_spectrograms.png` + `<event_id>_<sensor_id>.wav`

---

### `lf_burst_detector.py` — Low-Frequency burst detector
Detects explosions using the low-frequency impulsive energy burst characteristic.

**Algorithm:**
1. Bandpass-filter to 20–500 Hz (Butterworth order 4)
2. Compute short-time RMS energy (20 ms frames, 10 ms hop)
3. Noise floor = 20th percentile of all frame energies (robust to explosion anywhere in clip)
4. Find frames with SNR ≥ `snr_threshold`; group into contiguous burst candidates
5. Compute 10–90% rise time for each burst
6. Accept as explosion if `rise_time ≤ rise_time_max_ms`
7. Return highest-combined-score explosion burst

| Symbol | Type | Description |
|---|---|---|
| `DetectorConfig` | dataclass | All tunable parameters (see below) |
| `BurstCandidate` | dataclass | `onset_s`, `peak_s`, `peak_snr`, `rise_time_ms`, `is_explosion` |
| `DetectionResult` | dataclass | Final result per sensor: `detected`, `onset_s`, `peak_snr`, `rise_time_ms`, `noise_floor`, `all_candidates` |
| `detect(rec, cfg)` | fn | Main entry point — returns `DetectionResult` |
| `plot_detection(rec, result, ...)` | fn | 3-panel plot: waveform / LF SNR / spectrogram |
| `run(folder, output_dir, cfg)` | fn | Auto-detects input: single sensor dir (`.pcm` present) or triangulation folder |

**`DetectorConfig` parameters:**
| Parameter | Default | Notes |
|---|---|---|
| `freq_lo_hz` | 20.0 | Bandpass low cut (Hz) |
| `freq_hi_hz` | 500.0 | Bandpass high cut (Hz) |
| `filter_order` | 4 | Butterworth filter order |
| `frame_ms` | 20.0 | RMS frame length |
| `hop_ms` | 10.0 | RMS hop length |
| `noise_percentile` | 20.0 | Percentile for noise floor estimate |
| `snr_threshold` | 100.0 | Min peak SNR to trigger a candidate (raised from initial 10.0 after experimentation) |
| `rise_time_max_ms` | 200.0 | Max 10–90% rise time to accept as explosion |
| `min_burst_frames` | 2 | Minimum consecutive frames to form a burst |

**Run:** `python3 lf_burst_detector.py TRangulation-26-04-06 lf_out`

---

### `panns_detect.py` — PANNs neural network detector
Uses CNN14 pretrained on AudioSet (2M YouTube clips, 527 classes) for audio tagging and frame-level sound event detection.

**Relevant AudioSet classes:**
| Index | Label |
|---|---|
| 426 | Explosion |
| 427 | Gunshot / gunfire |
| 428 | Machine gun |
| 430 | Artillery fire |
| 436 | Boom |
| 466 | Bang |

**Notes:**
- PANNs expects 32 kHz audio; clips are resampled from 16 kHz via `scipy.signal.resample`
- `AudioTagging` → clip-level probability per class
- `SoundEventDetection` → frame-level probability (~10 ms per frame)
- Model weights auto-downloaded to `~/panns_data/` on first run (needs `curl`, not `wget`)

**Known limitation:** PANNs scores on these field recordings are very low (0.001–0.03), well below the standard 0.1 threshold. The model was trained on YouTube audio (close-mic, loud) and does not generalise well to distant field sensor recordings.

**Model files** (manually downloaded to `~/panns_data/`):
- `Cnn14_mAP=0.431.pth` — AudioTagging model
- `Cnn14_DecisionLevelMax_mAP=0.385.pth` — SoundEventDetection model (symlinked as `Cnn14_DecisionLevelMax.pth`)

**Run:** `python3 panns_detect.py TRangulation-26-04-06 panns_out`

---

### `combined_detector.py` — Ensemble detector (LF + PANNs)
Combines both methods: LF burst detector finds candidates; PANNs boosts the correct one when it agrees.

**Scoring formula:**
```
combined_score = SNR_norm + λ × PANNs_norm

SNR_norm   = log10(snr) / log10(1000)      # maps 1–1000x to 0–1
PANNs_norm = panns_prob / 0.03             # normalised to observed max, clipped to [0,1]
λ          = 2.0 (default)                 # PANNs can tip balance but not override large SNR gap
```

| Symbol | Type | Description |
|---|---|---|
| `ScoredCandidate` | dataclass | `burst`, `panns_score`, `snr_norm`, `panns_norm`, `combined_score` |
| `CombinedResult` | dataclass | Final result + `scored_candidates`, `frame_times`, `expl_probs` |
| `detect(rec, at, sed, cfg, lmbda)` | fn | Main entry point — returns `CombinedResult` |
| `plot_result(rec, result, ...)` | fn | 4-panel plot: waveform / LF SNR / PANNs probs / spectrogram |
| `run(folder, output_dir, cfg, lmbda)` | fn | Auto-detects input: single sensor dir (`.pcm` present) or triangulation folder |

**Run:** `python3 combined_detector.py TRangulation-26-04-06 combined_out`

---

### `youtube_to_pcm.py` — YouTube audio ingestion
Downloads audio from a YouTube URL and converts it to the project's PCM + TXT format so recordings can be run through the detection pipeline.

**Dependencies:** `yt-dlp` + `av` (PyAV), both pip-installable. No system ffmpeg required — PyAV bundles the codec libraries.

| Symbol | Type | Description |
|---|---|---|
| `download_and_convert(url, output_dir, gps, start_s, duration_s, cookies_from_browser)` | fn | Main entry point — returns path to `<output_dir>/<sensor_id>/` |
| `_extract_video_info(url)` | fn | Calls `yt-dlp --dump-json` to get metadata without downloading |
| `_download_to_tempfile(url, cookies_from_browser)` | fn | yt-dlp with `android_vr` client → temp file (bypasses SABR 403) |
| `_decode_and_resample(audio_path, start_s, duration_s)` | fn | PyAV decodes any format → s16le 16kHz mono numpy array |
| `_write_txt(txt_path, sensor_id, timestamp_ms, gps)` | fn | Writes the 6-line metadata file |

**Metadata filling strategy:**

| Field | Source | Real / Dummy |
|---|---|---|
| channel | `"0"` | dummy |
| sensor_id | first 8 chars of YouTube video ID | real-ish |
| lon lat | CLI `--gps` arg | dummy `0.0 0.0` if not provided |
| timestamp_ms | `upload_date` from yt-dlp → midnight UTC ms | approximate |
| sample_rate bit_depth | `"16000 16"` | real (resampled by PyAV) |
| status_flag | `"1"` | dummy |

**Run:**
```bash
python3 youtube_to_pcm.py "https://youtu.be/VIDEO_ID" yt_out
python3 youtube_to_pcm.py "https://youtu.be/VIDEO_ID" yt_out --start 12 --duration 8 --gps "34.9294 32.1864"
```

---

## Detection Performance (on `TRangulation-26-04-06`)

| Method | Detected / 21 | Δ < 0.5s vs TDOA | Δ < 1.0s vs TDOA |
|---|---|---|---|
| LF burst detector | 18 / 21 | 8 | 10 |
| PANNs alone | 0 / 21 | — | — |
| Combined (LF + PANNs) | 18 / 21 | 9 | 11 |

**Known failure mode — multi-explosion clips:** The 8-second recording window often captures bursts from adjacent events in addition to the target explosion. Since both are real impulsive LF bursts, the detector may pick the wrong one. This is not solvable without external context (e.g., constraining the search window using the TDOA timestamp).

---

## Dependencies

```
numpy
scipy
matplotlib
torch
panns-inference      # installs librosa, torchlibrosa, soundfile etc.
yt-dlp               # youtube_to_pcm.py only
av                   # youtube_to_pcm.py only — PyAV, bundles ffmpeg libs (pip install av)
```

Install: `pip install numpy scipy matplotlib torch panns-inference yt-dlp av`

Python version: 3.9 (`.venv/`)

---

## Key Signal Characteristics (observed on this dataset)

| Property | Value |
|---|---|
| LF SNR at explosion burst | 10x – 766x (typically 100x–300x) |
| Rise time (impulsive) | 10–100 ms |
| Rise time (ambient / non-explosion) | 200–600 ms |
| PANNs explosion score | 0.001–0.08 (field recordings, vs ~0.5+ for YouTube) |
| TDOA arrival time in clip | 0–8 s (varies by sensor distance) |
| Clip duration | ~8.04 s |

---

## Future Work

1. **Constrain search to TDOA window** — when TDOA arrival time is known, limit candidate search to ±1s around it to eliminate the multi-explosion false positive problem
2. **Fine-tune PANNs** — requires 200+ labelled explosion clips from diverse field sensors; the current 21 recordings are insufficient
3. **Ensemble with low-frequency sub-band correlation** — check that energy rises simultaneously across multiple LF sub-bands (true explosions) vs single-band (hum, interference)
4. **SHAReD dataset** — public dataset of 326 smartphone HE recordings; could supplement training data ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11511011/))
