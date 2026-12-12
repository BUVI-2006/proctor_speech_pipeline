import argparse
import os
import sys
import time
import traceback
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
import onnx_asr

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from services.audio_decoder import decode_audio_to_16k_mono

app = FastAPI(
    title="Parakeet-TDT STT Server",
    description="Local Speech-to-Text inference service using nvidia/parakeet-tdt-0.6b-v3 for browser VAD pipeline",
    version="2.0.0"
)

# Custom middleware to add Cross-Origin-Resource-Policy and CORS headers to all responses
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

model_instance = None
model_config = {
    "model_name": "nvidia/parakeet-tdt-0.6b-v3",
    "onnx_model_id": "nemo-parakeet-tdt-0.6b-v3",
    "quantization": "int8",
    "runtime": "onnx-asr"
}

def get_model():
    global model_instance
    if model_instance is None:
        print(f"Loading {model_config['model_name']} ({model_config['quantization']}) via {model_config['runtime']}...")
        t0 = time.perf_counter()
        model_instance = onnx_asr.load_model(
            model_config["onnx_model_id"],
            quantization=model_config["quantization"]
        )
        t1 = time.perf_counter()
        print(f"Parakeet-TDT model loaded successfully in {(t1 - t0)*1000:.1f} ms")
    return model_instance

@app.on_event("startup")
async def startup_event():
    get_model()

@app.get("/health")
@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "service": "stt-parakeet",
        "stt_model": "Parakeet-TDT-0.6B-v3",
        "model_name": model_config["model_name"],
        "stt_runtime": model_config["runtime"],
        "quantization": model_config["quantization"],
        "sample_rate": 16000,
        "model_loaded": model_instance is not None
    }

@app.post("/transcribe")
async def transcribe(request: Request):
    t_start = time.perf_counter()
    audio_bytes = b""
    filename = None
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
        else:
            audio_bytes = await request.body()

        if not audio_bytes:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "ERROR",
                    "error": "No audio payload received",
                    "transcript": "",
                    "stt_processing_time_ms": 0,
                    "audio_duration_seconds": 0
                }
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
                    "transcript": "",
                    "stt_processing_time_ms": round((time.perf_counter() - t_start) * 1000, 2),
                    "audio_duration_seconds": 0
                }
            )

        audio_duration = float(len(pcm) / 16000.0)

        # Skip inference if audio is empty or virtually zero duration (< 10 ms)
        if len(pcm) < 160:
            return {
                "status": "SUCCESS",
                "transcript": "",
                "stt_processing_time_ms": round((time.perf_counter() - t_start) * 1000, 2),
                "decode_time_ms": decode_time_ms,
                "audio_format": audio_format,
                "audio_duration_seconds": round(audio_duration, 3),
                "model": model_config["model_name"]
            }

        # Run Parakeet-TDT inference
        model = get_model()
        t_infer_start = time.perf_counter()
        raw_result = model.recognize(pcm.astype(np.float32), sample_rate=16000)
        transcript = raw_result.strip() if isinstance(raw_result, str) else str(raw_result).strip()
        t_infer_end = time.perf_counter()

        stt_processing_time_ms = round((t_infer_end - t_infer_start) * 1000, 2)
        total_time_ms = round((t_infer_end - t_start) * 1000, 2)

        return {
            "status": "SUCCESS",
            "transcript": transcript,
            "stt_processing_time_ms": stt_processing_time_ms,
            "decode_time_ms": decode_time_ms,
            "total_request_time_ms": total_time_ms,
            "audio_format": audio_format,
            "audio_duration_seconds": round(audio_duration, 3),
            "model": model_config["model_name"],
            "stt_runtime": model_config["runtime"]
        }

    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={
                "status": "ERROR",
                "error": str(exc),
                "transcript": "",
                "stt_processing_time_ms": round((time.perf_counter() - t_start) * 1000, 2),
                "audio_duration_seconds": 0
            }
        )

def main():
    parser = argparse.ArgumentParser(description="Local Parakeet-TDT-0.6B-v3 STT Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8001, help="Port to listen on (default 8001)")
    parser.add_argument("--quantization", default="int8", help="Quantization (int8 or None)")
    args = parser.parse_args()

    model_config["quantization"] = args.quantization

    # Warm up model at start
    get_model()

    print(f"\n=======================================================")
    print(f" Parakeet-TDT STT Server listening on http://{args.host}:{args.port}")
    print(f" Model: {model_config['model_name']} ({model_config['quantization']})")
    print(f" Endpoints:")
    print(f"   GET  /health     - Health check")
    print(f"   POST /transcribe - Transcribe WAV audio (returns JSON)")
    print(f"=======================================================\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()
