"""Minimal FastAPI UI/API for the EfficientAT dymn10_as benchmark.

Run:
    python -m uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from efficientat_bench import (
    DEFAULT_CLIP_SECONDS,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SAMPLES_DIR,
    MODEL_NAME,
    ROOT,
    WEIGHTS_DIR,
    BenchmarkEngine,
    read_samples,
    save_results,
)

logger = logging.getLogger("efficientat_bench")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="EfficientAT dymn10_as benchmark", version="1.0")

ENGINE = BenchmarkEngine(
    device=os.environ.get("EFFICIENTAT_DEVICE", "auto"),
    clip_seconds=DEFAULT_CLIP_SECONDS,
    threads=int(os.environ["EFFICIENTAT_THREADS"])
    if os.environ.get("EFFICIENTAT_THREADS")
    else None,
)
RUN_LOCK = threading.Lock()
LATEST_JSON = DEFAULT_RESULTS_DIR / "latest.json"


class BenchmarkRequest(BaseModel):
    repeats: int = Field(default=3, ge=1, le=50)
    warmup: int = Field(default=1, ge=0, le=20)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    limit: Optional[int] = Field(default=None, ge=1, le=1000)


def _audio_duration(path: Path) -> Optional[float]:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return round(float(info.frames) / float(info.samplerate), 3)
    except Exception:
        return None


def _sample_payload(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload = []
    for sample in samples:
        rel = sample["file"]
        payload.append(
            {
                "file": rel,
                "name": sample["name"],
                "ytid": sample.get("ytid", ""),
                "labels": sample.get("ground_truth", []),
                "label_mids": sample.get("ground_truth_mids", []),
                "labeled": sample.get("labeled", False),
                "duration_s": _audio_duration(sample["path"]),
                "audio_url": "/audio/" + quote(rel),
            }
        )
    return payload


def _load_latest() -> Optional[dict[str, Any]]:
    if ENGINE.latest_result is not None:
        return ENGINE.latest_result
    if LATEST_JSON.is_file():
        try:
            return json.loads(LATEST_JSON.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("Failed to read %s", LATEST_JSON)
    return None


@app.get("/")
def index() -> FileResponse:
    path = ROOT / "index.html"
    if not path.is_file():
        raise HTTPException(404, "index.html not found")
    return FileResponse(path, media_type="text/html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "model": MODEL_NAME}


@app.get("/api/status")
def status() -> dict[str, Any]:
    try:
        samples = read_samples(
            DEFAULT_SAMPLES_DIR,
            labels=ENGINE.labels,
            mid_to_label=ENGINE.mid_to_label,
        )
        sample_count = len(samples)
        labeled_count = sum(1 for s in samples if s["labeled"])
        read_error = None
    except Exception as exc:  # noqa: BLE001
        sample_count = labeled_count = 0
        read_error = str(exc)

    return {
        "model": MODEL_NAME,
        "model_loaded": ENGINE.model_loaded,
        "device": str(ENGINE.device),
        "torch_threads": ENGINE.threads,
        "sample_count": sample_count,
        "labeled_sample_count": labeled_count,
        "weights_cached": (WEIGHTS_DIR / f"{MODEL_NAME}.pt").is_file(),
        "latest_available": LATEST_JSON.is_file() or ENGINE.latest_result is not None,
        "samples_dir": str(DEFAULT_SAMPLES_DIR),
        "read_error": read_error,
    }


@app.get("/api/samples")
def samples() -> dict[str, Any]:
    try:
        items = read_samples(
            DEFAULT_SAMPLES_DIR,
            labels=ENGINE.labels,
            mid_to_label=ENGINE.mid_to_label,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not read samples: {exc}") from exc
    return {"count": len(items), "samples": _sample_payload(items)}


@app.post("/api/model/load")
def load_model() -> dict[str, Any]:
    if not RUN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "A benchmark or model load is already running.")
    try:
        load_ms = ENGINE.load_model(verbose=False)
        return {"ok": True, "load_ms": round(load_ms, 3), "model": ENGINE.model_info()}
    except Exception as exc:  # noqa: BLE001
        logger.exception("Model load failed")
        raise HTTPException(500, f"Model load failed: {exc}") from exc
    finally:
        RUN_LOCK.release()


@app.post("/api/benchmark")
def benchmark(request: BenchmarkRequest) -> dict[str, Any]:
    if not RUN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "A benchmark or model load is already running.")
    try:
        items = read_samples(
            DEFAULT_SAMPLES_DIR,
            labels=ENGINE.labels,
            mid_to_label=ENGINE.mid_to_label,
            limit=request.limit,
        )
        if not items:
            raise HTTPException(
                400,
                "No audio samples found. Run: python download_samples.py --target 20",
            )

        def progress(index: int, total: int, row: dict[str, Any]) -> None:
            logger.info(
                "[%02d/%02d] %s %.2f ms top1=%s",
                index,
                total,
                row["name"],
                row["latency_ms_median"],
                row["top1"],
            )

        result = ENGINE.run_benchmark(
            items,
            repeats=request.repeats,
            warmup=request.warmup,
            threshold=request.threshold,
            progress=progress,
        )
        saved = save_results(result, DEFAULT_RESULTS_DIR)
        result = {**result, "saved": saved}
        return result
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Benchmark failed")
        raise HTTPException(500, f"Benchmark failed: {exc}") from exc
    finally:
        RUN_LOCK.release()


@app.get("/api/results/latest")
def latest() -> JSONResponse:
    result = _load_latest()
    if result is None:
        raise HTTPException(404, "No benchmark result yet.")
    return JSONResponse(result)


@app.get("/audio/{rel_path:path}")
def audio(rel_path: str) -> FileResponse:
    base = DEFAULT_SAMPLES_DIR.resolve()
    target = (base / rel_path).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise HTTPException(403, "Invalid audio path") from exc
    if not target.is_file():
        raise HTTPException(404, "Audio file not found")

    media_type = {
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".opus": "audio/ogg",
    }.get(target.suffix.lower(), "application/octet-stream")
    return FileResponse(target, media_type=media_type)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
