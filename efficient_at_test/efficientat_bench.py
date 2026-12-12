"""Core benchmarking engine for EfficientAT ``dymn10_as`` on AudioSet clips.

The model code is vendored from https://github.com/fschmid56/EfficientAT
(MIT license, see ``third_party/EfficientAT/LICENSE``).  Audio is decoded and
resampled to 32 kHz mono, converted to the model's 128-bin log-mel input, and
classified into the 527 AudioSet ontology classes.

Timing convention (single-sample, batch size 1):
    preprocess_ms : host->device copy + log-mel spectrogram
    forward_ms    : CNN forward pass (sigmoid/top-k excluded)
    latency_ms    : preprocess_ms + forward_ms
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import platform
import shutil
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parent
VENDOR_DIR = ROOT / "third_party" / "EfficientAT"
ASSETS_DIR = ROOT / "assets"
LABELS_CSV = ASSETS_DIR / "class_labels_indices.csv"
WEIGHTS_DIR = ROOT / "resources"
DEFAULT_SAMPLES_DIR = ROOT / "samples"
DEFAULT_RESULTS_DIR = ROOT / "results"

MODEL_NAME = "dymn10_as"
MODEL_WIDTH = 1.0
SAMPLE_RATE = 32000
N_MELS = 128
WINDOW_SIZE = 800
HOP_SIZE = 320
DEFAULT_CLIP_SECONDS = 10.0
HEAD_TYPE = "mlp"

# Make the vendored EfficientAT checkout importable as the ``models`` package.
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))


# --------------------------------------------------------------------------- #
# Labels / samples
# --------------------------------------------------------------------------- #

def load_label_table(path: Path = LABELS_CSV) -> tuple[list[str], dict[str, str]]:
    """Return AudioSet display names ordered by model output index + mid map."""
    if not path.is_file():
        raise FileNotFoundError(f"AudioSet label table missing: {path}")

    rows: list[tuple[int, str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append((int(row["index"]), row["mid"].strip(), row["display_name"].strip()))
    rows.sort(key=lambda r: r[0])
    expected = list(range(len(rows)))
    if [r[0] for r in rows] != expected:
        raise ValueError(f"Label table {path} is not indexed 0..{len(rows) - 1}")
    labels = [r[2] for r in rows]
    mid_to_label = {r[1]: r[2] for r in rows}
    return labels, mid_to_label


def _split_list_field(raw: Optional[str]) -> list[str]:
    """Parse ';'/'|' separated labels, or a JSON list. Commas are kept intact."""
    if not raw:
        return []
    raw = str(raw).strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            value = json.loads(raw)
            if isinstance(value, list):
                return [str(v).strip() for v in value if str(v).strip()]
        except json.JSONDecodeError:
            pass
    for sep in (";", "|"):
        if sep in raw:
            return [part.strip() for part in raw.split(sep) if part.strip()]
    return [raw]


def read_samples(
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    *,
    labels: Optional[list[str]] = None,
    mid_to_label: Optional[dict[str, str]] = None,
    limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Read ``samples/metadata.csv`` (or fall back to ``samples/audio/*.wav``)."""
    samples_dir = Path(samples_dir)
    if labels is None or mid_to_label is None:
        labels, mid_to_label = load_label_table()
    label_to_index = {name: i for i, name in enumerate(labels)}

    entries: list[dict[str, Any]] = []
    meta_path = samples_dir / "metadata.csv"
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                rel = (row.get("file") or row.get("filename") or row.get("audio") or "").strip()
                if not rel:
                    continue
                gt = _split_list_field(row.get("labels"))
                mids = _split_list_field(row.get("label_mids"))
                if not gt and mids:
                    gt = [mid_to_label.get(mid, mid) for mid in mids]
                entries.append(
                    {
                        "file": rel,
                        "ytid": (row.get("ytid") or "").strip(),
                        "ground_truth": _dedupe(gt),
                        "ground_truth_mids": _dedupe(mids),
                    }
                )
    else:
        audio_dir = samples_dir / "audio"
        search_dir = audio_dir if audio_dir.is_dir() else samples_dir
        for path in sorted(search_dir.rglob("*")):
            if path.suffix.lower() not in {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}:
                continue
            entries.append(
                {
                    "file": str(path.relative_to(samples_dir)).replace("\\", "/"),
                    "ytid": "",
                    "ground_truth": [],
                    "ground_truth_mids": [],
                }
            )

    out: list[dict[str, Any]] = []
    for entry in entries:
        path = (samples_dir / entry["file"]).resolve()
        if not path.is_file():
            continue
        gt = entry["ground_truth"]
        gt_indices = [label_to_index[name] for name in gt if name in label_to_index]
        out.append(
            {
                **entry,
                "path": path,
                "name": path.name,
                "ground_truth": gt,
                "ground_truth_indices": gt_indices,
                "labeled": bool(gt_indices),
            }
        )

    out.sort(key=lambda s: s["file"])
    if limit is not None:
        out = out[: max(0, int(limit))]
    return out


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def load_audio_32k(
    path: Path,
    *,
    clip_seconds: float = DEFAULT_CLIP_SECONDS,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode any format to mono float32, resample properly to 32 kHz, pad/trim."""
    import librosa
    import soundfile as sf

    source_sr: Optional[int] = None
    source_duration: Optional[float] = None
    try:
        info = sf.info(str(path))
        source_sr = int(info.samplerate)
        source_duration = float(info.frames) / float(info.samplerate)
    except Exception:
        pass

    waveform, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    waveform = np.asarray(waveform, dtype=np.float32)

    target_len = int(round(clip_seconds * sample_rate))
    original_len = int(waveform.shape[0])
    if original_len < target_len:
        waveform = np.pad(waveform, (0, target_len - original_len))
    elif original_len > target_len:
        waveform = waveform[:target_len]

    meta = {
        "source_sample_rate": source_sr,
        "source_duration_s": round(source_duration, 4) if source_duration else None,
        "resampled": bool(source_sr is not None and source_sr != sample_rate),
        "padded": bool(original_len < target_len),
        "truncated": bool(original_len > target_len),
        "clip_duration_s": round(target_len / sample_rate, 4),
    }
    return np.ascontiguousarray(waveform, dtype=np.float32), meta


# --------------------------------------------------------------------------- #
# Resource sampling
# --------------------------------------------------------------------------- #

class ResourceSampler(threading.Thread):
    """Background sampler for CPU %, process RSS and (optionally) GPU util."""

    def __init__(self, device: torch.device, interval_s: float = 0.05) -> None:
        super().__init__(daemon=True, name="resource-sampler")
        self.device = device
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self.cpu_pct: list[float] = []
        self.process_cpu_pct: list[float] = []
        self.rss: list[int] = []
        self.gpu_pct: list[float] = []
        self.gpu_mem: list[int] = []
        self._nvml = None
        self._handle = None

    def _init_nvml(self) -> None:
        if self.device.type != "cuda":
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            index = self.device.index or 0
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            self._nvml = None
            self._handle = None

    def run(self) -> None:
        process = psutil.Process()
        psutil.cpu_percent(interval=None)
        process.cpu_percent(interval=None)
        self._init_nvml()
        while not self._stop_event.is_set():
            try:
                self.cpu_pct.append(float(psutil.cpu_percent(interval=None)))
                self.process_cpu_pct.append(float(process.cpu_percent(interval=None)))
                self.rss.append(int(process.memory_info().rss))
                if self._handle is not None:
                    util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                    mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    self.gpu_pct.append(float(util.gpu))
                    self.gpu_mem.append(int(mem.used))
            except Exception:
                pass
            self._stop_event.wait(self.interval_s)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=2.0)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    @staticmethod
    def _mean(values: list[float]) -> Optional[float]:
        return round(float(statistics.fmean(values)), 3) if values else None

    def summary(self) -> dict[str, Any]:
        return {
            "cpu_utilization_pct": self._mean(self.cpu_pct),
            "process_cpu_utilization_pct": self._mean(self.process_cpu_pct),
            "gpu_utilization_pct": self._mean(self.gpu_pct),
            "gpu_memory_used_peak_mb": (
                round(max(self.gpu_mem) / (1024**2), 2) if self.gpu_mem else None
            ),
            "sampled_peak_rss_mb": (
                round(max(self.rss) / (1024**2), 2) if self.rss else None
            ),
            "samples_collected": len(self.rss),
        }


def _process_peak_bytes(process: psutil.Process) -> int:
    """Lifetime peak working set where the OS exposes it, otherwise RSS."""
    try:
        info = process.memory_info()
        for attr in ("peak_wset", "peak_rss"):
            value = getattr(info, attr, None)
            if value:
                return int(value)
    except Exception:
        pass
    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if platform.system() == "Darwin" else value * 1024
    except Exception:
        return int(process.memory_info().rss)


# --------------------------------------------------------------------------- #
# Model engine
# --------------------------------------------------------------------------- #

def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.", file=sys.stderr)
        name = "cpu"
    return torch.device(name)


@contextlib.contextmanager
def _quiet_stdout(enabled: bool):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


class BenchmarkEngine:
    """Loads dymn10_as once and benchmarks any number of 32 kHz mono clips."""

    def __init__(
        self,
        device: str = "auto",
        *,
        clip_seconds: float = DEFAULT_CLIP_SECONDS,
        threads: Optional[int] = None,
    ) -> None:
        self.device = resolve_device(device)
        self.clip_seconds = float(clip_seconds)
        if threads:
            torch.set_num_threads(int(threads))
        self.threads = torch.get_num_threads()
        self.labels, self.mid_to_label = load_label_table()
        self._model = None
        self._mel = None
        self.model_load_ms: Optional[float] = None
        self.vram_after_load_mb: Optional[float] = None
        self.latest_result: Optional[dict[str, Any]] = None
        self._vram_after_load_bytes: Optional[int] = None

    # -- setup ------------------------------------------------------------- #

    @staticmethod
    def _ensure_vendor() -> None:
        required = [
            VENDOR_DIR / "models" / "dymn" / "model.py",
            VENDOR_DIR / "models" / "dymn" / "dy_block.py",
            VENDOR_DIR / "models" / "mn" / "block_types.py",
            VENDOR_DIR / "models" / "preprocess.py",
        ]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise RuntimeError(
                "Vendored EfficientAT sources are missing:\n  "
                + "\n  ".join(missing)
                + "\nRe-create the project assets (see README)."
            )

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def load_model(self, *, verbose: bool = False) -> float:
        """Instantiate + load the pretrained model. Returns load time in ms."""
        if self._model is not None:
            return float(self.model_load_ms or 0.0)

        self._ensure_vendor()
        started = time.perf_counter()

        # Import lazily so the CLI can print a useful vendor error first.
        import importlib

        model_module = importlib.import_module("models.dymn.model")
        preprocess_module = importlib.import_module("models.preprocess")

        model_module.model_dir = str(WEIGHTS_DIR)
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

        with _quiet_stdout(enabled=not verbose):
            model = model_module.get_model(
                num_classes=len(self.labels),
                pretrained_name=MODEL_NAME,
                width_mult=MODEL_WIDTH,
            )
            mel = preprocess_module.AugmentMelSTFT(
                n_mels=N_MELS,
                sr=SAMPLE_RATE,
                win_length=WINDOW_SIZE,
                hopsize=HOP_SIZE,
            )

        model.eval()
        mel.eval()
        model.to(self.device)
        mel.to(self.device)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.cuda.synchronize(self.device)
            self._vram_after_load_bytes = int(torch.cuda.memory_allocated(self.device))
            self.vram_after_load_mb = round(
                self._vram_after_load_bytes / (1024**2), 2
            )

        self._model = model
        self._mel = mel
        self.model_load_ms = (time.perf_counter() - started) * 1000.0
        return self.model_load_ms

    # -- inference --------------------------------------------------------- #

    @contextlib.contextmanager
    def _autocast(self):
        if self.device.type == "cuda":
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                yield
        else:
            with torch.no_grad():
                yield

    def infer(self, waveform: np.ndarray) -> dict[str, Any]:
        """Run one clip (mono float32, 32 kHz) and return timings + probabilities."""
        if self._model is None or self._mel is None:
            raise RuntimeError("Call load_model() before infer().")

        is_cuda = self.device.type == "cuda"
        tensor = torch.from_numpy(waveform).unsqueeze(0)

        if is_cuda:
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()
        tensor = tensor.to(self.device, non_blocking=is_cuda)

        with self._autocast():
            spec = self._mel(tensor)
            if is_cuda:
                torch.cuda.synchronize(self.device)
            t_after_pre = time.perf_counter()

            logits, _ = self._model(spec.unsqueeze(0))
            if is_cuda:
                torch.cuda.synchronize(self.device)
            t_after_forward = time.perf_counter()

            probs = torch.sigmoid(logits.float()).squeeze(0).cpu().numpy()

        return {
            "preprocess_ms": (t_after_pre - t_start) * 1000.0,
            "forward_ms": (t_after_forward - t_after_pre) * 1000.0,
            "latency_ms": (t_after_forward - t_start) * 1000.0,
            "probs": probs,
        }

    # -- reporting --------------------------------------------------------- #

    def model_info(self) -> dict[str, Any]:
        if self._model is None:
            return {
                "name": MODEL_NAME,
                "loaded": False,
                "device": str(self.device),
                "model_load_ms": None,
            }

        total = sum(p.numel() for p in self._model.parameters())
        trainable = sum(p.numel() for p in self._model.parameters() if p.requires_grad)
        checkpoint = WEIGHTS_DIR / f"{MODEL_NAME}.pt"
        checkpoint_bytes = checkpoint.stat().st_size if checkpoint.is_file() else None

        info: dict[str, Any] = {
            "name": MODEL_NAME,
            "loaded": True,
            "num_parameters": int(total),
            "num_trainable_parameters": int(trainable),
            "param_size_mb": round(total * 4 / (1024**2), 2),
            "checkpoint_size_mb": (
                round(checkpoint_bytes / (1024**2), 2) if checkpoint_bytes else None
            ),
            "checkpoint_path": str(checkpoint) if checkpoint.is_file() else None,
            "model_load_ms": round(float(self.model_load_ms or 0.0), 3),
            "device": str(self.device),
            "dtype": "float16 (autocast)" if self.device.type == "cuda" else "float32",
            "threads": self.threads,
        }
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            info["gpu_name"] = props.name
            info["gpu_total_vram_mb"] = round(props.total_memory / (1024**2), 2)
            info["vram_after_load_mb"] = self.vram_after_load_mb
        return info

    def environment_info(self) -> dict[str, Any]:
        env = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
        }
        if self.device.type == "cuda":
            env["cuda"] = torch.version.cuda
            env["cudnn"] = torch.backends.cudnn.version()
        return env

    # -- benchmark --------------------------------------------------------- #

    def run_benchmark(
        self,
        samples: list[dict[str, Any]],
        *,
        repeats: int = 3,
        warmup: int = 1,
        threshold: float = 0.5,
        progress: Optional[Callable[[int, int, dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        if not samples:
            raise ValueError("No audio samples found.")
        if repeats < 1:
            raise ValueError("repeats must be >= 1")

        self.load_model()

        # Decode / resample once; timing below covers preprocess + forward only.
        loaded: list[dict[str, Any]] = []
        for sample in samples:
            waveform, audio_meta = load_audio_32k(
                sample["path"], clip_seconds=self.clip_seconds
            )
            loaded.append({**sample, "waveform": waveform, "audio_meta": audio_meta})

        # Warm-up passes (excluded from latency / utilization).
        for _ in range(max(0, int(warmup))):
            for item in loaded:
                self.infer(item["waveform"])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        process = psutil.Process()
        baseline_rss = int(process.memory_info().rss)
        sampler = ResourceSampler(self.device)
        sampler.start()

        all_latency: list[float] = []
        all_forward: list[float] = []
        all_preprocess: list[float] = []
        rows: list[dict[str, Any]] = []

        wall_start = time.perf_counter()
        try:
            for index, item in enumerate(loaded, start=1):
                runs: list[dict[str, float]] = []
                probs: Optional[np.ndarray] = None
                for _ in range(int(repeats)):
                    result = self.infer(item["waveform"])
                    probs = result.pop("probs")
                    runs.append({k: round(float(v), 4) for k, v in result.items()})
                    all_latency.append(float(result["latency_ms"]))
                    all_forward.append(float(result["forward_ms"]))
                    all_preprocess.append(float(result["preprocess_ms"]))

                assert probs is not None
                row = self._build_sample_row(item, runs, probs, threshold)
                rows.append(row)
                if progress is not None:
                    progress(index, len(loaded), row)
        finally:
            wall_seconds = time.perf_counter() - wall_start
            sampler.stop()

        # Peak VRAM from PyTorch's allocator (inference only).
        peak_alloc_mb = peak_reserved_mb = None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_alloc_mb = round(
                torch.cuda.max_memory_allocated(self.device) / (1024**2), 2
            )
            peak_reserved_mb = round(
                torch.cuda.max_memory_reserved(self.device) / (1024**2), 2
            )

        rss_after = int(process.memory_info().rss)
        resource = sampler.summary()
        peak_sampled = resource.get("sampled_peak_rss_mb")
        peak_ram_mb = round(
            max(baseline_rss, rss_after, int((peak_sampled or 0) * 1024**2))
            / (1024**2),
            2,
        )

        durations = [float(r["duration_s"]) for r in rows]
        total_audio_s = sum(durations) * int(repeats)
        total_latency_s = sum(all_latency) / 1000.0
        latency_stats = _stats(all_latency)
        forward_stats = _stats(all_forward)
        preprocess_stats = _stats(all_preprocess)
        per_sample_rtf = [float(r["rtf"]) for r in rows]

        labeled = [r for r in rows if r["labeled"]]
        metrics: dict[str, Any] = {
            "latency_ms": latency_stats,
            "forward_ms": forward_stats,
            "preprocess_ms": preprocess_stats,
            "throughput_samples_per_sec": round(
                len(all_latency) / wall_seconds, 3
            ) if wall_seconds > 0 else None,
            "rtf": {
                "mean": _round(statistics.fmean(per_sample_rtf)) if per_sample_rtf else None,
                "median": _round(statistics.median(per_sample_rtf)) if per_sample_rtf else None,
                "aggregate": (
                    _round(total_latency_s / total_audio_s) if total_audio_s > 0 else None
                ),
            },
            "peak_ram_mb": peak_ram_mb,
            "process_peak_ram_mb": round(_process_peak_bytes(process) / (1024**2), 2),
            "baseline_rss_mb": round(baseline_rss / (1024**2), 2),
            "rss_after_mb": round(rss_after / (1024**2), 2),
            "ram_delta_mb": round((rss_after - baseline_rss) / (1024**2), 2),
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_reserved_mb,
            "vram_after_load_mb": self.vram_after_load_mb,
            "cpu_utilization_pct": resource.get("cpu_utilization_pct"),
            "process_cpu_utilization_pct": resource.get("process_cpu_utilization_pct"),
            "gpu_utilization_pct": resource.get("gpu_utilization_pct"),
            "gpu_memory_used_peak_mb": resource.get("gpu_memory_used_peak_mb"),
            "total_wall_time_s": round(wall_seconds, 4),
            "total_audio_processed_s": round(total_audio_s, 3),
            "top1_accuracy": _mean_bool([r["top1_hit"] for r in labeled]),
            "top5_accuracy": _mean_bool([r["top5_hit"] for r in labeled]),
            "multilabel": self._multilabel_metrics(labeled),
            "labeled_samples": len(labeled),
            "unlabeled_samples": len(rows) - len(labeled),
        }

        result: dict[str, Any] = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": {
                "model": MODEL_NAME,
                "device": str(self.device),
                "sample_rate": SAMPLE_RATE,
                "n_mels": N_MELS,
                "window_size": WINDOW_SIZE,
                "hop_size": HOP_SIZE,
                "clip_seconds": self.clip_seconds,
                "repeats": int(repeats),
                "warmup_passes": int(warmup),
                "threshold": float(threshold),
                "batch_size": 1,
                "sample_count": len(rows),
                "labeled_sample_count": len(labeled),
            },
            "model": self.model_info(),
            "environment": self.environment_info(),
            "metrics": metrics,
            "samples": [_public_sample_row(r) for r in rows],
        }
        self.latest_result = result
        return result

    def _build_sample_row(
        self,
        item: dict[str, Any],
        runs: list[dict[str, float]],
        probs: np.ndarray,
        threshold: float,
    ) -> dict[str, Any]:
        order = np.argsort(probs)[::-1]
        top5 = [
            {
                "label": self.labels[int(i)],
                "index": int(i),
                "score": round(float(probs[int(i)]), 6),
            }
            for i in order[:5]
        ]
        gt_indices = set(int(i) for i in item.get("ground_truth_indices", []))
        predicted = set(int(i) for i in np.flatnonzero(probs >= threshold))
        labeled = bool(gt_indices)

        true_positive = len(gt_indices & predicted)
        false_positive = len(predicted - gt_indices)
        false_negative = len(gt_indices - predicted)
        if labeled:
            precision = true_positive / (true_positive + false_positive) if (
                true_positive + false_positive
            ) else 0.0
            recall = true_positive / (true_positive + false_negative)
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )
        else:
            precision = recall = f1 = None

        latencies = [r["latency_ms"] for r in runs]
        forwards = [r["forward_ms"] for r in runs]
        pres = [r["preprocess_ms"] for r in runs]
        duration = float(item["audio_meta"]["clip_duration_s"])
        latency_median = statistics.median(latencies)

        return {
            "file": item["file"],
            "name": item["name"],
            "ytid": item.get("ytid", ""),
            "duration_s": duration,
            "audio_meta": item["audio_meta"],
            "ground_truth": list(item.get("ground_truth", [])),
            "ground_truth_mids": list(item.get("ground_truth_mids", [])),
            "labeled": labeled,
            "top5": top5,
            "top1": top5[0]["label"],
            "top1_score": top5[0]["score"],
            "top1_hit": bool(int(order[0]) in gt_indices) if labeled else None,
            "top5_hit": (
                any(int(i) in gt_indices for i in order[:5]) if labeled else None
            ),
            "latency_ms_median": round(latency_median, 4),
            "latency_ms_mean": round(statistics.fmean(latencies), 4),
            "forward_ms_median": round(statistics.median(forwards), 4),
            "preprocess_ms_median": round(statistics.median(pres), 4),
            "rtf": round(latency_median / (duration * 1000.0), 8) if duration else None,
            "precision": _round(precision),
            "recall": _round(recall),
            "f1": _round(f1),
            "threshold": float(threshold),
            "runs": runs,
            "_counts": (true_positive, false_positive, false_negative),
        }

    @staticmethod
    def _multilabel_metrics(labeled: list[dict[str, Any]]) -> dict[str, Any]:
        if not labeled:
            return {
                "precision_macro": None,
                "recall_macro": None,
                "f1_macro": None,
                "precision_micro": None,
                "recall_micro": None,
                "f1_micro": None,
            }

        precisions = [float(r["precision"]) for r in labeled]
        recalls = [float(r["recall"]) for r in labeled]
        f1s = [float(r["f1"]) for r in labeled]

        tp = fp = fn = 0
        for row in labeled:
            counts = row.get("_counts", (0, 0, 0))
            tp += int(counts[0])
            fp += int(counts[1])
            fn += int(counts[2])

        precision_micro = tp / (tp + fp) if (tp + fp) else 0.0
        recall_micro = tp / (tp + fn) if (tp + fn) else 0.0
        f1_micro = (
            2 * precision_micro * recall_micro / (precision_micro + recall_micro)
            if (precision_micro + recall_micro) > 0
            else 0.0
        )
        return {
            "precision_macro": _round(statistics.fmean(precisions)),
            "recall_macro": _round(statistics.fmean(recalls)),
            "f1_macro": _round(statistics.fmean(f1s)),
            "precision_micro": _round(precision_micro),
            "recall_micro": _round(recall_micro),
            "f1_micro": _round(f1_micro),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "count": int(arr.size),
    }


def _round(value: Optional[float], digits: int = 6) -> Optional[float]:
    return round(float(value), digits) if value is not None else None


def _mean_bool(values: list[Optional[bool]]) -> Optional[float]:
    vals = [bool(v) for v in values if v is not None]
    return _round(statistics.fmean(vals)) if vals else None


def _public_sample_row(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not k.startswith("_")}


# --------------------------------------------------------------------------- #
# Result persistence
# --------------------------------------------------------------------------- #

def save_results(
    result: dict[str, Any], output_dir: Path = DEFAULT_RESULTS_DIR
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())

    json_path = output_dir / f"benchmark_{stamp}.json"
    csv_path = output_dir / f"benchmark_{stamp}_samples.csv"
    latest_json = output_dir / "latest.json"
    latest_csv = output_dir / "latest_samples.csv"

    payload = json.dumps(result, indent=2, ensure_ascii=False)
    json_path.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    fieldnames = [
        "file",
        "ytid",
        "duration_s",
        "ground_truth",
        "top1",
        "top1_score",
        "top1_hit",
        "top5_hit",
        "latency_ms_median",
        "latency_ms_mean",
        "forward_ms_median",
        "preprocess_ms_median",
        "rtf",
        "precision",
        "recall",
        "f1",
        "top5",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in result.get("samples", []):
            writer.writerow(
                {
                    "file": row["file"],
                    "ytid": row.get("ytid", ""),
                    "duration_s": row["duration_s"],
                    "ground_truth": ";".join(row.get("ground_truth", [])),
                    "top1": row["top1"],
                    "top1_score": row["top1_score"],
                    "top1_hit": row["top1_hit"],
                    "top5_hit": row["top5_hit"],
                    "latency_ms_median": row["latency_ms_median"],
                    "latency_ms_mean": row["latency_ms_mean"],
                    "forward_ms_median": row["forward_ms_median"],
                    "preprocess_ms_median": row["preprocess_ms_median"],
                    "rtf": row["rtf"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "f1": row["f1"],
                    "top5": json.dumps(row.get("top5", []), ensure_ascii=False),
                }
            )
    shutil.copyfile(csv_path, latest_csv)

    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "latest_json": str(latest_json),
        "latest_csv": str(latest_csv),
    }
