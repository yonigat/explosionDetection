# Explosion Detection

Acoustic explosion detection from multi-sensor field recordings. Processes audio captured by a TDOA (Time Difference of Arrival) triangulation system and determines whether an explosion occurred and when.

## How it works

Each triangulation event produces ~8 seconds of raw PCM audio from 3 sensors. Three detection approaches are implemented:

| Module | Method | Key idea |
|---|---|---|
| `lf_burst_detector.py` | Signal processing | Detects impulsive low-frequency (20–500 Hz) energy bursts |
| `panns_detect.py` | Deep learning | CNN14 pretrained on AudioSet, 527-class audio tagging |
| `combined_detector.py` | Ensemble | LF finds candidates; PANNs scores each one to pick the best |

## Project structure

```
explosionDetection/
├── spectrogram.py          # Data loading, spectrogram visualisation, WAV export
├── lf_burst_detector.py    # Low-frequency burst detector
├── panns_detect.py         # PANNs CNN14 detector
├── combined_detector.py    # Ensemble detector (LF + PANNs)
├── CLAUDE.md               # Detailed technical reference (algorithms, data format, results)
├── TRangulation-26-04-06/  # Sample dataset — 7 events, 3 sensors each
└── TRangulation-26-04-06.rar
```

## Setup

### Requirements

- Python 3.9+
- pip

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install numpy scipy matplotlib torch panns-inference yt-dlp
```

> `panns-inference` pulls in `librosa`, `torchlibrosa`, `soundfile`, and `scikit-learn` automatically.

`yt-dlp` is only needed for `youtube_to_pcm.py`. Also install `ffmpeg` via your system package manager:

```bash
brew install ffmpeg   # macOS
# apt install ffmpeg  # Debian/Ubuntu
```

### 3. Download PANNs model weights

The `panns-inference` library expects model files in `~/panns_data/`. The library tries to download them with `wget`, which is not available on macOS — run these `curl` commands instead:

```bash
mkdir -p ~/panns_data

# AudioTagging model (~312 MB)
curl -L "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1" \
     -o ~/panns_data/Cnn14_mAP=0.431.pth

# SoundEventDetection model (~312 MB)
curl -L "https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1" \
     -o "~/panns_data/Cnn14_DecisionLevelMax_mAP=0.385.pth"

# Required symlink (library looks for this exact filename)
ln -s ~/panns_data/Cnn14_DecisionLevelMax_mAP=0.385.pth \
      ~/panns_data/Cnn14_DecisionLevelMax.pth

# AudioSet class labels (required by panns-inference)
curl -s "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/class_labels_indices.csv" \
     -o ~/panns_data/class_labels_indices.csv
```

> Steps 3 and 4 are only needed if you want to run `panns_detect.py` or `combined_detector.py`. `spectrogram.py` and `lf_burst_detector.py` have no PANNs dependency.

## Usage

All scripts follow the same pattern: `python3 <script>.py <input_folder> <output_folder>`

### Spectrograms and WAV export

```bash
python3 spectrogram.py TRangulation-26-04-06 spectrograms_out
```

Produces one spectrogram PNG per event and one WAV file per sensor recording.

### Low-frequency burst detector

```bash
python3 lf_burst_detector.py TRangulation-26-04-06 lf_out
```

Prints detection results to stdout and saves a 3-panel plot (waveform / LF SNR / spectrogram) per sensor.

### PANNs detector

```bash
python3 panns_detect.py TRangulation-26-04-06 panns_out
```

Runs CNN14 AudioTagging + SoundEventDetection on every sensor clip.

### Combined detector (recommended)

```bash
python3 combined_detector.py TRangulation-26-04-06 combined_out
```

Runs both methods and produces a 4-panel plot (waveform / LF SNR / PANNs probabilities / spectrogram) per sensor.

### YouTube audio ingestion

Download audio from a YouTube URL and convert it to the PCM + TXT format used by this project:

```bash
# Full video, dummy GPS
python3 youtube_to_pcm.py "https://youtu.be/VIDEO_ID" yt_out

# Trim to 8 s starting at 12 s, with real GPS
python3 youtube_to_pcm.py "https://youtu.be/VIDEO_ID" yt_out \
    --start 12 --duration 8 --gps "34.9294 32.1864"
```

Output: `yt_out/<sensor_id>/<timestamp_ms>.pcm` and `.txt`, ready to be loaded with `load_event` after wrapping in an event directory with a JSON stub, or processed directly via `load_sensor_recording`.

**Metadata notes:**
- `sensor_id` = first 8 characters of the YouTube video ID
- `timestamp_ms` = video upload date (midnight UTC); falls back to current time
- `lon/lat` = `0.0 0.0` unless `--gps` is provided

## Input data format

Each event folder contains:

- **`<event_id>.json`** — triangulation result: estimated source location, error, and per-sensor TDOA data
- **`<sensor_id>/<timestamp>.pcm`** — raw signed 16-bit mono PCM at 16,000 Hz (~8 s)
- **`<sensor_id>/<timestamp>.txt`** — sensor metadata: ID, GPS coordinates, timestamp, sample rate, bit depth

See `CLAUDE.md` for the full data format specification.

## Using the API

```python
from pathlib import Path
from spectrogram import load_event
from lf_burst_detector import detect, DetectorConfig
from combined_detector import detect as combined_detect, AudioTagging, SoundEventDetection

# Load an event
event = load_event(Path("TRangulation-26-04-06/20260406104039748"))

# LF detector on one sensor
cfg = DetectorConfig()
result = detect(event.sensors[0], cfg)
print(result.detected, result.onset_s, result.peak_snr)

# Combined detector
at  = AudioTagging(checkpoint_path=None, device="cpu")
sed = SoundEventDetection(checkpoint_path=None, device="cpu", interpolate_mode="nearest")
result = combined_detect(event.sensors[0], at, sed, cfg)
print(result.onset_s, result.combined_score)
```

## Performance on sample dataset (7 events, 21 sensor clips)

| Method | Detected | Onset within 0.5s of TDOA | Onset within 1.0s |
|---|---|---|---|
| LF burst detector | 18 / 21 | 8 | 10 |
| PANNs alone | 0 / 21 | — | — |
| Combined | 18 / 21 | 9 | 11 |

The main remaining challenge is that sensors sometimes capture multiple explosions in one 8-second window (from adjacent events), and the detector may pick the wrong burst. See `CLAUDE.md` for details and planned mitigations.
