import argparse
import csv
import os
import sys
import time
import traceback
from typing import Optional, List, Dict, Any

import librosa
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models.dymn.model import get_model as get_dymn
from models.preprocess import AugmentMelSTFT
from services.audio_decoder import decode_audio_to_16k_mono

app = FastAPI(
    title="EfficientAT Audio Event Classification Server",
    description="Local AudioSet classification service using EfficientAT (dymn10_as) for VAD + STT pipeline",
    version="2.0.0",
)

# Custom middleware to add Cross-Origin-Resource-Policy and CORS headers
class CorpHeaderMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "*"
        return response

app.add_middleware(CorpHeaderMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.path.join(ROOT_DIR, "models", "efficientat")
MODEL_PATH = os.path.join(MODEL_DIR, "dymn10_as.pt")
CLASS_MAP_PATH = os.path.join(MODEL_DIR, "class_labels_indices.csv")

model_instance: Optional[torch.nn.Module] = None
mel_extractor: Optional[AugmentMelSTFT] = None
class_map: Dict[int, str] = {}

def load_class_map() -> Dict[int, str]:
    mapping = {}
    if not os.path.exists(CLASS_MAP_PATH):
        raise FileNotFoundError(f"Class labels file not found at {CLASS_MAP_PATH}")
    with open(CLASS_MAP_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mapping[int(row["index"])] = row["display_name"]
    return mapping

def get_model():
    global model_instance, mel_extractor, class_map
    if model_instance is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"EfficientAT model weights not found at {MODEL_PATH}")
        print(f"Loading EfficientAT (dymn10_as) model from {MODEL_PATH}...")
        t0 = time.perf_counter()

        # Instantiate DyMN architecture with width_mult=1.0 and T_max=1.0
        m = get_dymn(width_mult=1.0, pretrained_name=None, strides=[2, 2, 2, 2], T_max=1.0)
        state_dict = torch.load(MODEL_PATH, map_location="cpu")
        m.load_state_dict(state_dict)
        m.eval()

        # Instantiate Mel spectrogram extractor (32 kHz, n_mels=128, win_length=800, hopsize=320)
        mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320)
        mel.eval()

        class_map = load_class_map()

        # Pre-warm model and librosa resampler with dummy 16 kHz -> 32 kHz pass
        with torch.no_grad():
            dummy_16k = np.zeros(16000, dtype=np.float32)
            dummy_32k = librosa.resample(dummy_16k, orig_sr=16000, target_sr=32000)
            dummy_wav = torch.from_numpy(dummy_32k[None, :].astype(np.float32))
            dummy_spec = mel(dummy_wav)
            m(dummy_spec.unsqueeze(1))

        model_instance = m
        mel_extractor = mel
        t1 = time.perf_counter()
        print(f"EfficientAT (dymn10_as) loaded and pre-warmed successfully in {(t1 - t0)*1000:.1f} ms with {len(class_map)} classes.")
    return model_instance, mel_extractor

@app.on_event("startup")
async def startup_event():
    get_model()

@app.get("/health")
@app.get("/api/health")
async def health():
    is_loaded = model_instance is not None
    return {
        "status": "ok",
        "service": "audio-classifier",
        "model": "EfficientAT (dymn10_as)",
        "model_loaded": is_loaded,
        "num_classes": len(class_map) if is_loaded else 527,
        "device": "cpu",
        "sample_rate": 32000,
        "input_sample_rate": 16000,
        "min_audio_ms": 25,
    }

@app.get("/models")
@app.get("/api/models")
async def get_models():
    return {
        "models": [
            {
                "id": "dymn10_as",
                "name": "EfficientAT (dymn10_as)",
                "description": "Dynamic MobileNetV3 (AudioSet 527 classes, 32 kHz)",
                "sample_rate": 32000,
                "input_sample_rate": 16000,
                "min_audio_ms": 25,
                "loaded": model_instance is not None,
                "score_type": "sigmoid_scores",
            }
        ],
        "active_model": "dymn10_as",
    }

@app.post("/classify")
async def classify(request: Request):
    t_start = time.perf_counter()
    audio_bytes = b""
    filename: Optional[str] = None
    segment_id: Optional[Any] = None
    start_time_seconds: Optional[float] = None
    end_time_seconds: Optional[float] = None
    vad_decision: Optional[str] = None
    top_k: int = 5
    score_threshold: float = 0.15

    # Check query params for defaults and segment metadata
    qp = request.query_params
    if "segment_id" in qp:
        segment_id = qp["segment_id"]
    if "start_time" in qp or "start_time_seconds" in qp:
        try:
            start_time_seconds = float(qp.get("start_time") or qp.get("start_time_seconds"))
        except (ValueError, TypeError):
            pass
    if "end_time" in qp or "end_time_seconds" in qp:
        try:
            end_time_seconds = float(qp.get("end_time") or qp.get("end_time_seconds"))
        except (ValueError, TypeError):
            pass
    if "vad_decision" in qp:
        vad_decision = qp["vad_decision"]
    if "top_k" in qp:
        try:
            top_k = max(1, min(50, int(qp["top_k"])))
        except ValueError:
            pass
    if "score_threshold" in qp:
        try:
            score_threshold = max(0.0, min(1.0, float(qp["score_threshold"])))
        except ValueError:
            pass

    content_type = request.headers.get("content-type", "").lower()

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            file = form.get("file") or form.get("audio")
            if file and hasattr(file, "read"):
                filename = getattr(file, "filename", None)
                file_ct = getattr(file, "content_type", "") or ""
                audio_bytes = await file.read()
                content_type = file_ct or content_type
            elif isinstance(file, bytes):
                audio_bytes = file

            if "segment_id" in form:
                segment_id = form.get("segment_id")
            if "start_time_seconds" in form:
                try:
                    start_time_seconds = float(form.get("start_time_seconds"))
                except (ValueError, TypeError):
                    pass
            if "end_time_seconds" in form:
                try:
                    end_time_seconds = float(form.get("end_time_seconds"))
                except (ValueError, TypeError):
                    pass
            if "vad_decision" in form:
                vad_decision = str(form.get("vad_decision"))
            if "top_k" in form:
                try:
                    top_k = max(1, min(50, int(form.get("top_k"))))
                except (ValueError, TypeError):
                    pass
            if "score_threshold" in form:
                try:
                    score_threshold = max(0.0, min(1.0, float(form.get("score_threshold"))))
                except (ValueError, TypeError):
                    pass
        else:
            audio_bytes = await request.body()
            if "x-segment-id" in request.headers:
                segment_id = request.headers["x-segment-id"]
            if "x-start-time" in request.headers:
                try:
                    start_time_seconds = float(request.headers["x-start-time"])
                except ValueError:
                    pass
            if "x-end-time" in request.headers:
                try:
                    end_time_seconds = float(request.headers["x-end-time"])
                except ValueError:
                    pass
            if "x-vad-decision" in request.headers:
                vad_decision = request.headers["x-vad-decision"]

        if not audio_bytes:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "ERROR",
                    "error": "No audio payload received",
                    "segment_id": segment_id,
                    "model": "EfficientAT (dymn10_as)",
                    "predictions": [],
                    "classification_time_ms": 0,
                    "audio_duration_seconds": 0,
                },
            )

        # Decode MP3 (via FFmpeg) or WAV (fallback) into 16 kHz mono float32 PCM
        try:
            pcm, sample_rate, audio_format, decode_time_ms = decode_audio_to_16k_mono(
                audio_bytes,
                content_type=content_type,
                filename=filename,
            )
        except Exception as decode_err:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "ERROR",
                    "error": f"Failed to decode audio: {decode_err}",
                    "segment_id": segment_id,
                    "model": "EfficientAT (dymn10_as)",
                    "predictions": [],
                    "classification_time_ms": round((time.perf_counter() - t_start) * 1000, 2),
                    "audio_duration_seconds": 0,
                },
            )

        original_duration = float(len(pcm) / sample_rate) if sample_rate > 0 else 0.0

        # EfficientAT requires 32000 Hz input. Resample 16 kHz PCM from VAD/decoder to 32 kHz
        if sample_rate != 32000:
            pcm_32k = librosa.resample(pcm, orig_sr=sample_rate, target_sr=32000)
        else:
            pcm_32k = pcm

        # Ensure amplitude range is within [-1.0, 1.0]
        max_abs = np.max(np.abs(pcm_32k)) if len(pcm_32k) > 0 else 0.0
        if max_abs > 1.0:
            pcm_32k = pcm_32k / max_abs

        waveform = torch.from_numpy(pcm_32k[None, :].astype(np.float32))

        model, mel = get_model()

        t_infer_start = time.perf_counter()
        with torch.no_grad():
            spec = mel(waveform)  # (1, 128, T)
            model_input = spec.unsqueeze(1)  # (1, 1, 128, T)
            logits, features = model(model_input)
            scores = torch.sigmoid(logits.float()).squeeze().cpu().numpy()
        t_infer_end = time.perf_counter()

        scores = np.atleast_1d(scores)

        # Identify top predictions above threshold
        top_indices = np.argsort(scores)[::-1]
        predictions: List[Dict[str, Any]] = []

        for idx in top_indices:
            score_val = float(scores[idx])
            if len(predictions) < top_k and (score_val >= score_threshold or len(predictions) == 0):
                label_name = class_map.get(int(idx), f"Unknown Class {idx}")
                predictions.append({
                    "class_id": int(idx),
                    "label": label_name,
                    "score": round(score_val, 4),
                })
            elif len(predictions) >= top_k:
                break

        classification_time_ms = round((t_infer_end - t_infer_start) * 1000, 2)
        total_time_ms = round((t_infer_end - t_start) * 1000, 2)

        return {
            "status": "SUCCESS",
            "segment_id": segment_id,
            "start_time_seconds": start_time_seconds,
            "end_time_seconds": end_time_seconds,
            "vad_decision": vad_decision,
            "model": "EfficientAT (dymn10_as)",
            "score_type": "sigmoid_scores",
            "predictions": predictions,
            "classification_time_ms": classification_time_ms,
            "decode_time_ms": decode_time_ms,
            "total_request_time_ms": total_time_ms,
            "audio_format": audio_format,
            "audio_duration_seconds": round(original_duration, 3),
            "sample_rate_resampled": 32000,
        }

    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={
                "status": "ERROR",
                "error": str(exc),
                "segment_id": segment_id,
                "model": "EfficientAT (dymn10_as)",
                "predictions": [],
                "classification_time_ms": round((time.perf_counter() - t_start) * 1000, 2),
                "audio_duration_seconds": 0,
            },
        )

def main():
    parser = argparse.ArgumentParser(description="Local EfficientAT Audio Event Classification Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8002, help="Port to listen on (default 8002)")
    args = parser.parse_args()

    # Pre-warm model at startup
    get_model()

    print(f"\n=======================================================")
    print(f" EfficientAT Classifier Server listening on http://{args.host}:{args.port}")
    print(f" Endpoints:")
    print(f"   GET  /health   - Service and model status")
    print(f"   GET  /models   - Available models")
    print(f"   POST /classify - Classify audio segment (returns JSON)")
    print(f"=======================================================\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()
