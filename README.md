# Real-Time Browser VAD + Parakeet-TDT STT + EfficientAT Audio Classification Pipeline

A high-performance, modular audio processing pipeline connecting **Silero VAD** (running client-side in the browser via ONNX Runtime Web WebAssembly) with two local Python inference microservices:
1. **Parakeet-TDT STT Service** (`nvidia/parakeet-tdt-0.6b-v3` via `onnx-asr`, int8 on port `8001`)
2. **EfficientAT Audio Event Classifier** (`dymn10_as` Dynamic MobileNetV3, 527 AudioSet classes on port `8002`)

> **Architecture Note**: Only VAD-approved speech segments are sent to downstream models. Non-speech audio is strictly filtered out by the browser VAD and rejected chunks are counted in session statistics without making downstream requests. When a confirmed speech segment is emitted, it is dispatched to **both** Parakeet-TDT STT (for high-accuracy multilingual transcription) and EfficientAT (to detect and classify background noise and acoustic events occurring during speech).

---

## 1. Project Directory Structure

The repository is organized into dedicated frontend, service, model, and test directories:

```text
vad_stt_pipeline/
├── frontend/                     # Client application (browser UI)
│   ├── index.html                # Main real-time dashboard interface
│   └── js/                       # Modular ES6 JavaScript components
│       ├── app.js                # UI controller, event dispatcher & orchestration
│       ├── adapters.js           # AudioWorklet microphone capture & resampling
│       ├── audio.js              # WAV encoder, resampling, Float32 audio utilities
│       ├── compression_worker.js # Dedicated Web Worker for FFmpeg.wasm MP3 encoding (64 kbps)
│       ├── engine.js             # Silero VAD ONNX Web inference engine
│       ├── mic_processor.js      # AudioWorkletProcessor script
│       ├── tracker.js            # Streaming speech tracker & pause threshold accumulator
│       └── vad_worker.js         # Dedicated Web Worker for background VAD inference
├── services/                     # Backend Python microservices
│   ├── __init__.py
│   ├── audio_decoder.py          # Shared FFmpeg MP3 -> 16 kHz PCM decoder (+ WAV fallback)
│   ├── web_server.py             # Static file server with COOP/COEP isolation & report API
│   ├── stt_service.py            # FastAPI Parakeet-TDT STT service (port 8001)
│   └── classifier_service.py     # FastAPI EfficientAT audio event classifier (port 8002)
├── models/                       # Local model weights, architectures & label maps
│   ├── silero_vad.onnx           # Silero VAD v5 ONNX model
│   ├── preprocess.py             # EfficientAT AugmentMelSTFT feature extractor
│   ├── dymn/                     # Dynamic MobileNetV3 architecture modules
│   ├── mn/                       # MobileNet building blocks and utilities
│   └── efficientat/
│       ├── dymn10_as.pt          # Pretrained EfficientAT dymn10_as AudioSet weights (527 classes)
│       └── class_labels_indices.csv # AudioSet 527 class ontology mapping
├── vendor/                       # Vendored client dependencies
│   ├── ort/                      # ONNX Runtime Web 1.31.1 (SIMD + threaded WASM & JS)
│   └── ffmpeg/                   # Local FFmpeg.wasm core JS/WASM (libmp3lame)
├── tests/                        # Automated unit and E2E test suite
│   ├── fixtures/
│   │   └── test_speech.wav       # 16 kHz mono reference audio fixture
│   ├── test_tracker.mjs          # Unit tests for speech tracker logic
│   ├── test_pipeline_e2e.mjs     # Node.js end-to-end VAD + STT test
│   ├── test_browser_load.py      # Playwright browser load & WASM init verification
│   ├── test_browser_pipeline_e2e.py # Playwright browser STT transcription verification
│   ├── test_classifier_pipeline_e2e.py # Playwright VAD + STT + EfficientAT multi-service test
│   ├── test_mp3_compression_benchmark.py # E2E WAV vs MP3 64 kbps compression & WER/CER benchmark
│   ├── test_pause_scenario.py    # Intra-sentence pause threshold test
│   └── test_silence_scenario.py  # 100-chunk silence rejection test
├── reports/                      # Exported session JSON reports
├── test_results/                 # Saved benchmark outputs and test records
├── assets_manifest.json          # File integrity and model provenance hashes
├── server.py                     # Root launcher -> services.web_server
├── stt_server.py                 # Root launcher -> services.stt_service
├── classifier_server.py          # Root launcher -> services.classifier_service
└── README.md                     # Documentation
```

---

## 2. Architecture & Processing Flow

```text
+-------------------------------------------------------+
|                     Microphone                        |
|                    getUserMedia()                     |
+-------------------------------------------------------+
                            |
                            v
+-------------------------------------------------------+
|                  Audio Processing                     |
|           Web Audio API / AudioWorklet                |
|              16 kHz, mono, Float32                    |
+-------------------------------------------------------+
                            | (512 samples = 32 ms chunk)
                            v
+-------------------------------------------------------+
|                          VAD                          |
|             Silero VAD (ONNX Runtime Web)             |
|              Web Worker continuous loop               |
+-------------------------------------------------------+
             |                               |
             | Speech (p >= 0.5)             | Non-speech (p < 0.5)
             v                               v
+--------------------------------+     +-------------------------------+
|     VAD-Approved Utterance     |     |      Rejected Non-Speech      |
|    Speech Segment (>=250ms)    |     |   (Filtered out completely;   |
+--------------------------------+     |    no model requests sent)    |
             |                         +-------------------------------+
             +--------------------+
             |                    |
             v                    v
+-------------------------------+  +-------------------------------+
|          STT Service          |  |      Classifier Service       |
|    Parakeet-TDT-0.6B-v3       |  |   EfficientAT (dymn10_as)     |
|      FastAPI (Port 8001)      |  |      FastAPI (Port 8002)      |
|       POST /transcribe        |  |        POST /classify         |
|                               |  |                               |
| Input: 16 kHz mono            |  | Resampled: 16 kHz -> 32 kHz   |
| Transcribes speech            |  | Classifies speech & detects   |
| utterance to text             |  | background noise in utterance |
+-------------------------------+  +-------------------------------+
             \                            /
              \                          /
               v                        v
+---------------------------------------------------------------+
|                       Dashboard UI                            |
| - VAD Decision badge: SPEECH                                  |
| - Transcripts from Parakeet-TDT STT                           |
| - Detected background noise & acoustic event confidence bars  |
| - Independent STT and Classification latency metrics          |
| - Audio playback (▶ Play) for confirmed speech segments       |
+---------------------------------------------------------------+
                                |
                                v
+---------------------------------------------------------------+
|                        JSON Report                            |
| Session statistics, transcripts, background noise predictions |
+---------------------------------------------------------------+
```

---

## 3. Independent Service Architecture

| Service | Port | Location / Entrypoint | Model & Runtime | Input Format | Output |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Web UI Server** | `8000` | `server.py` or `services/web_server.py` | Python static server with COOP/COEP isolation | Static assets | Serves web app & saves backup reports |
| **STT Service** | `8001` | `stt_server.py` or `services/stt_service.py` | Parakeet-TDT-0.6B-v3 (`nvidia/parakeet-tdt-0.6b-v3` via `onnx-asr`, int8) | MP3 (`audio/mpeg`, decoded via FFmpeg) or 16 kHz WAV fallback | Speech transcript & processing latency |
| **Classifier Service** | `8002` | `classifier_server.py` or `services/classifier_service.py` | EfficientAT `dymn10_as` (`torch`, 527 AudioSet classes) | MP3 (`audio/mpeg`) or 16 kHz WAV -> 16 kHz PCM -> 32 kHz resampled | Multi-label sound events & confidence scores |

---

## 4. Prerequisites & Installation

### System FFmpeg
FFmpeg must be available on `PATH` for backend MP3 decoding (`ffmpeg -f mp3 -i pipe:0 -ac 1 -ar 16000 -f f32le pipe:1`).

### Python Environment
Python **3.10** or **3.11** is recommended.

Install the required Python dependencies:

```bash
pip install fastapi uvicorn onnxruntime soundfile numpy librosa torch torchaudio torchvision onnx-asr huggingface_hub
```

*(Optional: For running automated Playwright browser tests)*:
```bash
pip install playwright
playwright install chromium
```

### Node.js (Optional for running `.mjs` unit tests)
Node.js v18+ (uses native `fetch` and ES modules; no `npm install` required).

---

## 5. How to Run (Step-by-Step)

Open **3 separate terminal tabs** in the project directory:

```powershell
cd c:\Users\PBuva\Downloads\ANALYTICS\stt_bench\vad_stt_pipeline
```

### Terminal 1: Parakeet-TDT STT Service (Port 8001)
```powershell
python stt_server.py --port 8001
```
*Loads `nvidia/parakeet-tdt-0.6b-v3` model via `onnx-asr` using int8 quantization.*  
*Health Check*: [http://127.0.0.1:8001/health](http://127.0.0.1:8001/health)

### Terminal 2: EfficientAT Audio Classifier (Port 8002)
```powershell
python classifier_server.py --port 8002
```
*Pre-warms EfficientAT `dymn10_as` model covering 527 AudioSet event categories.*  
*Health Check*: [http://127.0.0.1:8002/health](http://127.0.0.1:8002/health)  
*Models Info*: [http://127.0.0.1:8002/models](http://127.0.0.1:8002/models)

### Terminal 3: Static Web Dashboard Server (Port 8000)
```powershell
python server.py --port 8000
```
*Serves frontend with required `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers for multi-threaded WASM.*  
*Health Check*: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)

---

## 6. Using the Browser Dashboard

1. Open **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)** in Chrome, Edge, or Firefox.
2. Confirm the three status indicators in the header are green:
   - `Silero VAD: Ready (WASM)`
   - `STT: Connected (Parakeet-TDT-0.6B-v3)`
   - `Classifier: Connected (EfficientAT (dymn10_as))`
3. Click **Start Recording** and allow microphone access.
4. Speak into your microphone and test background sounds:
   - **Speech segments**: VAD detects confirmed speech utterances. The segment is sent to **both** STT and EfficientAT:
     - Parakeet-TDT STT provides the speech transcript (e.g. `"Testing Voice Activity Detection and Speech Recognition Pipeline"`).
     - EfficientAT analyzes the audio to classify both speech and any concurrent background noise (e.g. `Speech: 0.94`, `Music: 0.38`, `Keyboard typing: 0.25`, `Laughter: 0.19`).
   - **Non-speech / Silence**: Audio is filtered out by VAD. No network requests are made to STT or EfficientAT, and non-speech chunks are recorded in the session statistics.
5. Click **Stop Recording**:
   - The session JSON report is generated and downloaded automatically.
   - Click **View JSON** to inspect the report modal.

---

## 7. Microservices & API Reference

### Parakeet-TDT STT Service (`services/stt_service.py` on Port 8001)
- `GET /health` — Service health, loaded model (`nvidia/parakeet-tdt-0.6b-v3`), and runtime (`onnx-asr` int8).
- `POST /transcribe` — Accepts 16 kHz mono WAV audio (`multipart/form-data` or raw body). Returns:
  ```json
  {
    "status": "SUCCESS",
    "transcript": "Testing Voice Activity Detection and Speech Recognition Pipeline",
    "stt_processing_time_ms": 1450.2,
    "total_request_time_ms": 1455.1,
    "audio_duration_seconds": 5.344,
    "model": "nvidia/parakeet-tdt-0.6b-v3",
    "stt_runtime": "onnx-asr"
  }
  ```

### EfficientAT Classifier Service (`services/classifier_service.py` on Port 8002)
- `GET /health` — Service health, active model, and class count (527 classes):
  ```json
  {
    "status": "ok",
    "service": "audio-classifier",
    "model": "EfficientAT (dymn10_as)",
    "model_loaded": true,
    "num_classes": 527,
    "device": "cpu",
    "sample_rate": 32000,
    "input_sample_rate": 16000,
    "min_audio_ms": 25
  }
  ```
- `GET /models` — Available classifier models metadata.
- `POST /classify` — Accepts WAV audio of a speech segment. Automatically resamples 16 kHz input to 32 kHz using `librosa.resample`. Returns detected audio classes (speech + background noise):
  ```json
  {
    "status": "SUCCESS",
    "segment_id": "1",
    "start_time_seconds": 1.28,
    "end_time_seconds": 3.68,
    "vad_decision": "SPEECH",
    "model": "EfficientAT (dymn10_as)",
    "score_type": "sigmoid_scores",
    "predictions": [
      { "class_id": 0, "label": "Speech", "score": 0.9421 },
      { "class_id": 1, "label": "Male speech, man speaking", "score": 0.6834 },
      { "class_id": 137, "label": "Music", "score": 0.2105 }
    ],
    "classification_time_ms": 38.5,
    "total_request_time_ms": 45.2,
    "audio_duration_seconds": 2.4,
    "sample_rate_resampled": 32000
  }
  ```

### Web UI Server (`services/web_server.py` on Port 8000)
- `GET /api/health` — Verifies asset integrity (WASM, ONNX weights, JS modules).
- `GET /api/reports` — Lists archived session JSON reports in `./reports/`.
- `POST /api/save-report` — Backup endpoint for storing session JSON reports.

---

## 8. Technical Details & Resampling Pipeline

1. **Browser MP3 Compression & Dual Parallel Dispatch**: When VAD detects a speech segment, the frontend encodes a 16 kHz mono WAV and compresses it to MP3 (64 kbps default via `libmp3lame`) inside a dedicated FFmpeg.wasm Web Worker (`compression_worker.js`), keeping the UI responsive (~18 ms frame delta). It then dispatches parallel `audio/mpeg` POST requests to Port 8001 (STT) and Port 8002 (EfficientAT), transparently falling back to `audio/wav` if compression is disabled or unavailable. On the backend, `services/audio_decoder.py` decodes MP3 via `ffmpeg` back into 16 kHz mono float32 PCM (or reads WAV via `soundfile`).
2. **STT Model: Parakeet-TDT 0.6B v3**:
   - Developed by NVIDIA, Parakeet-TDT uses a FastConformer-TDT architecture with 600M parameters.
   - Decodes speech up to 3x faster than standard Conformer Transducers through duration prediction token skipping.
   - Deployed locally via `onnx-asr` in int8 precision on CPU.
3. **Resampling Pipeline for Audio Event Classification (16 kHz -> 32 kHz)**:
   - Silero VAD and Parakeet-TDT STT operate natively on **16 kHz mono audio**.
   - EfficientAT (`dymn10_as`) operates on **32 kHz mono audio**.
   - The classifier service uses `librosa.resample(pcm, orig_sr=16000, target_sr=32000)` to accurately resample the waveform in time domain with anti-aliasing prior to spectrogram extraction, ensuring STT remains completely untouched at 16 kHz.
4. **EfficientAT Preprocessing & Inference**:
   - Audio spectrograms are computed using `AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320)`.
   - Log-mel power spectrogram is normalized via `(melspec + 4.5) / 5.0`.
   - Dynamic MobileNetV3 (`DyMN`) processes tensor shape `(1, 1, 128, T)`.
   - Multi-label sigmoid activation `torch.sigmoid(logits)` computes calibrated event probabilities across 527 AudioSet classes.
5. **Zero Overhead for Non-Speech**: Silence and ambient non-speech audio are completely eliminated before hitting the network. VAD simply increments the rejected chunk counter and maintains a rolling pre-roll buffer, ensuring 0 compute load on STT and EfficientAT during silence.

---

## 9. Automated Test Suite

All tests are located in `tests/` and can be executed individually:

```powershell
# 1. Speech tracker segmentation & silence boundary logic
node tests/test_tracker.mjs

# 2. VAD pipeline + Parakeet-TDT STT transcription test
node tests/test_pipeline_e2e.mjs

# 3. Browser page load and Silero VAD WASM initialization
python tests/test_browser_load.py

# 4. Intra-sentence pause threshold handling (<500 ms)
python tests/test_pause_scenario.py

# 5. Silence rejection verification (100 silence chunks, 0 STT/EfficientAT requests)
python tests/test_silence_scenario.py

# 6. Full browser transcription test with reference speech
python tests/test_browser_pipeline_e2e.py

# 7. Multi-service VAD -> STT + EfficientAT test (verifies 0 non-speech segments to EfficientAT)
python tests/test_classifier_pipeline_e2e.py

# 8. Self-contained MP3 compression E2E & WAV vs MP3 (64 kbps) benchmark
python tests/test_mp3_compression_benchmark.py
```
