# EfficientAT `dymn10_as` — AudioSet benchmarking pipeline

A self-contained, minimal benchmark for the pretrained EfficientAT **`dymn10_as`**
AudioSet model (Dynamic MobileNet, 10.57 M parameters, 527 classes).

It measures model loading, single-clip latency, throughput, RAM/VRAM, utilization,
RTF, and tagging quality on **20 AudioSet evaluation clips**, with a small browser UI
and CSV/JSON output.

> This is a separate project. It does not modify or import any existing YAMNet setup.

---

## What is included

| File | Purpose |
|---|---|
| `efficientat_bench.py` | Model loading, 32 kHz resampling, log-mel preprocessing, inference, timers, metrics, CSV/JSON export |
| `download_samples.py` | Downloads Google's AudioSet eval manifest, fetches 20 ten-second clips with `yt-dlp`, converts to **32 kHz mono WAV**, writes ground-truth labels |
| `benchmark.py` | Headless CLI benchmark |
| `app.py` | FastAPI server + JSON API |
| `index.html` | Browser UI to load the model, run inference, and inspect per-clip top-5 labels |
| `assets/class_labels_indices.csv` | Official AudioSet 527-class ontology (model output order) |
| `third_party/EfficientAT/` | Minimal vendored upstream model code (MIT, see its `LICENSE`) |
| `requirements.txt` | Python dependencies |

Generated at runtime (ignored by git): `samples/`, `resources/dymn10_as.pt`,
`results/`, `.cache/audioset/`.

---

## Setup (Windows PowerShell)

Run these from the project folder:

```powershell
cd "C:\Users\PBuva\Downloads\ANALYTICS\stt_bench\efficient_at_test"

python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch **first**. Use the CUDA 12.4 build for an NVIDIA GPU:

```powershell
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

Or the CPU build (no GPU):

```powershell
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

Then the remaining dependencies:

```powershell
pip install -r requirements.txt
```

Verify the environment:

```powershell
python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

> `torch==2.5.1` is pinned because the upstream EfficientAT preprocessing uses
> `torchaudio.compliance.kaldi.get_mel_banks`. Newer nightly releases may remove it.
> If you need a newer CUDA build for a very recent GPU, you can override the pin; the
> rest of the pipeline is unchanged.

---

## 1. Obtain the 20 AudioSet clips

Install ffmpeg and make sure it is on `PATH` (reopen the terminal afterwards):

```powershell
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
# Alternative: choco install ffmpeg -y
```

`yt-dlp` is already installed by `requirements.txt`. Update it if downloads fail:

```powershell
python -m pip install -U yt-dlp
```

Download 20 clips (this is the only step that downloads audio):

```powershell
python download_samples.py --target 20
```

What it does:

1. Caches Google's public `eval_segments.csv` and `class_labels_indices.csv` in
   `.cache/audioset/` (not the 1.1 TB corpus).
2. Deterministically samples candidates, downloads only the labelled 10-second
   segment from YouTube, and retries other candidates when a video is unavailable.
3. Converts each clip to **32 kHz mono PCM WAV** with ffmpeg.
4. Writes `samples/metadata.csv` with YouTube ID, segment times, and AudioSet
   ground-truth label names/mids.

Result:

```
samples/
  audio/
    00_<youtube_id>.wav
    ...
    19_<youtube_id>.wav
  metadata.csv
```

If YouTube blocks some videos, rerun with more candidates and/or browser cookies:

```powershell
python download_samples.py --target 20 --max-candidates 300 --cookies-from-browser chrome
```

You can also supply your own 20 clips later; put audio in `samples/audio/` and use this
manifest format (`labels` is semicolon-separated; commas inside label names are fine):

```csv
file,ytid,start_s,end_s,duration_s,labels,label_mids
audio/00_xxx.wav,xxx,30.000,40.000,10.000,Speech;Male speech, man speaking,/m/09x0r;/m/05zppz
```

The inference pipeline resamples any input sample rate to 32 kHz mono itself, but
preparing WAVs at 32 kHz avoids repeated decoding work in the benchmark.

---

## 2. Run the headless benchmark

Pre-cache the pretrained weights and measure a clean disk-load time:

```powershell
python benchmark.py --download-model
```

Run the benchmark (first run already has weights cached):

```powershell
python benchmark.py --device auto --repeats 3 --warmup 1
```

Useful options:

```powershell
python benchmark.py --device cuda --repeats 5 --warmup 2
python benchmark.py --device cpu  --repeats 3 --warmup 1
python benchmark.py --threshold 0.3
python benchmark.py --samples-dir samples --output-dir results
```

Outputs (also printed to the terminal):

- `results/benchmark_<timestamp>.json` — full config, environment, model info,
  aggregate metrics, per-clip top-5 predictions, per-repeat timings.
- `results/benchmark_<timestamp>_samples.csv` — one row per clip.
- `results/latest.json` / `results/latest_samples.csv` — most recent run.

---

## 3. Run the browser UI

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>.

1. Click **Load model** (first click downloads `dymn10_as.pt`, ~40 MB, from the
   official GitHub release).
2. Set repeats / warm-up / threshold.
3. Click **Run benchmark**.
4. Inspect aggregate metrics and per-clip top-5 predictions; each clip has an audio
   player. Results are saved automatically.

The UI is a single static `index.html` with vanilla JS; there is no frontend build step.

Useful environment variables for the server:

```powershell
$env:EFFICIENTAT_DEVICE="cpu"     # or cuda, cuda:0, auto (default)
$env:EFFICIENTAT_THREADS="8"      # optional CPU thread cap
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

API endpoints: `GET /api/status`, `GET /api/samples`, `POST /api/model/load`,
`POST /api/benchmark`, `GET /api/results/latest`, `GET /audio/{path}`.

Example headless API call:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/benchmark -H "Content-Type: application/json" -d '{"repeats":3,"warmup":1,"threshold":0.5}'
```

---

## Metrics: exact definitions

All timings are **batch size 1** and use `perf_counter`; CUDA runs synchronize before
each boundary. Warm-up passes are excluded from latency and utilization.

| Metric | Definition |
|---|---|
| **Model load time** | Instantiate `dymn10_as`, load state dict, move model + mel transform to device. Includes the ~40 MB weight download on the first run; use `--download-model` to pre-cache. |
| **Per-audio inference latency** | `preprocess_ms` (host→device copy + 128-bin log-mel) + `forward_ms` (CNN forward). Median across repeats is shown per clip. |
| **Average / median / P95 latency** | Pooled over all measured runs (`20 clips × repeats`). |
| **Throughput** | Measured runs ÷ wall-clock time of the measurement loop (samples/s). |
| **Peak RAM** | Max RSS sampled every 50 ms during measurement; plus process-lifetime peak working set (`peak_wset` on Windows, `ru_maxrss` on Unix). |
| **Peak GPU VRAM** | `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` after resetting peaks post-warm-up. Device-wide NVML used-memory peak is also recorded. |
| **Model size / params** | Sum of parameters (fp32 equivalent size) and actual cached checkpoint size. |
| **CPU / GPU utilization** | Mean `psutil.cpu_percent`, process CPU %, and NVML GPU utilization sampled every 50 ms. Short runs make these approximate. |
| **RTF** | Processing time ÷ audio duration. Aggregate = total latency ÷ total audio processed; lower is faster than real time. |
| **Top-1 accuracy** | Fraction of clips where the highest-scoring predicted label is in that clip's AudioSet ground-truth set. |
| **Top-5 accuracy** | Fraction of clips where at least one ground-truth label is in the top-5 predictions. |
| **Multi-label P/R/F1** | At probability threshold 0.5 (configurable). A class is predicted positive if `p >= threshold`; ground truth is the AudioSet positive-label set. Macro = mean per-clip P/R/F1; micro = pooled TP/FP/FN over 527 classes. |

AudioSet annotations list positive labels only (no verified exhaustive negatives), so
precision — especially at a 0.5 threshold — is **indicative**, not a complete negative
evaluation. Top-1/top-5 over only 20 clips are coarse estimates. Use more clips or the
full AudioSet eval HDF for publication-grade numbers.

### Pipeline details

- Input audio: any format supported by librosa/soundfile, decoded to mono and
  **resampled to 32,000 Hz** (soxr via librosa), then padded/truncated to 10 s.
- Preprocessing: EfficientAT `AugmentMelSTFT` in eval mode — 128 mel bins, 800-sample
  window, 320-sample hop, 1024-point FFT, pre-emphasis, log + fast normalization.
- Model: vendored `models.dymn.model.get_model(pretrained_name="dymn10_as",
  width_mult=1.0, num_classes=527)`, 527-class MLP head, sigmoid probabilities.
- CUDA uses upstream-style fp16 autocast; CPU uses float32 (upstream recommendation).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ffmpeg` not found | Install with winget/choco, reopen the terminal, check `ffmpeg -version`. |
| YouTube says “Sign in to confirm you're not a bot” | `python download_samples.py --cookies-from-browser chrome` or use a `cookies.txt` with `--cookies`. |
| Not all 20 clips downloaded | Rerun; it resumes. Increase `--max-candidates`. |
| First model load is slow | It downloads weights; run `python benchmark.py --download-model` once. |
| CUDA not available | The code falls back to CPU automatically. Reinstall the correct CUDA PyTorch wheel and verify with the command above. |
| `torchaudio.compliance` import error | Use the pinned torch/torchaudio versions in `requirements.txt`. |
| Port 8000 busy | `python -m uvicorn app:app --port 8001`. |
| No audio in UI | Ensure files exist under `samples/audio/` and `samples/metadata.csv` uses relative paths. |

---

## Attribution

Model code and pretrained `dymn10_as` weights are from
[EfficientAT](https://github.com/fschmid56/EfficientAT) by Florian Schmid (MIT license).
The vendored subset is limited to the DyMN model, dynamic blocks, MobileNet block types,
and mel preprocessing. AudioSet labels/ontology belong to Google's AudioSet project.
Audio clips remain subject to the terms of the source YouTube videos.
