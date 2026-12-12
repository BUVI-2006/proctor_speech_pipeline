import argparse
import gc
import json
import math
import os
import platform
import re
import shutil
import sys
import threading
import time
import wave
from datetime import datetime, timezone

import numpy as np
import psutil

REPO = "nvidia/canary-1b-v2"
ASSET_SUFFIXES = (".json", ".txt", ".model", ".jinja")
WEIGHT_SUFFIX = ".safetensors"
SAMPLE_RATE = 16000
MB = 1048576
GB = 1073741824

STAGE_METHODS = {
    "assetRetrieval": "time.perf_counter() around listing the repo and hf_hub_download of config, tokenizer, processor and chat_template files",
    "modelWeightRetrieval": "time.perf_counter() around hf_hub_download of the .safetensors weight file(s)",
    "runtimeInitialization": "time.perf_counter() around importing torch, transformers, CanaryForConditionalGeneration, AutoProcessor and initializing CUDA",
    "modelLoading": "time.perf_counter() around CanaryForConditionalGeneration.from_pretrained, moving to target device/dtype and eval()",
    "pipelineConstruction": "time.perf_counter() around AutoProcessor.from_pretrained, encoder timing hooks and parameter/buffer inspection",
}

LIMITATIONS = [
    "Uses the Hugging Face Transformers implementation of nvidia/canary-1b-v2 (CanaryForConditionalGeneration + CanaryProcessor) via model.safetensors rather than the 6.36 GB NeMo .nemo archive.",
    "CUDA operations are asynchronous; torch.cuda.synchronize() is called before and after timed inference and model-load regions so GPU kernel execution is included in latency.",
    "On CUDA, default dtype is float16 (unless overridden with --dtype) to fit comfortably within 6 GB laptop VRAM with headroom for activations and KV cache.",
    "process_rss is the resident memory of this Python process sampled via psutil every 20 ms during loading and each inference run; spikes shorter than 20 ms may be missed.",
    "Peak VRAM is measured via PyTorch CUDA allocator stats (max_memory_allocated and max_memory_reserved) reset per run while also tracking the global session maximum; NVML device/process memory is also queried when supported by the driver.",
    "Accuracy, WER, and CER are reported both normalized (lowercased, punctuation removed, whitespace collapsed) and raw (case and punctuation preserved, matching Canary's PnC output).",
    "Audio is captured with PortAudio (sounddevice) at 16 kHz mono; if the input device rejects 16 kHz it is captured at its default rate and resampled to 16 kHz.",
]


class Stopwatch:
    def __init__(self):
        self.t0 = time.perf_counter()

    def ms(self):
        return (time.perf_counter() - self.t0) * 1000.0

    def sec(self):
        return time.perf_counter() - self.t0


def category(name):
    return "model_weights" if name.endswith(WEIGHT_SUFFIX) else "tokenizer_config"


def bytes_to_mb(b):
    return None if b is None else round(b / MB, 2)


def bytes_to_gb(b):
    return None if b is None else round(b / GB, 4)


def fmt_mb(b):
    return "n/a" if b is None else f"{b / MB:.1f}"


def delta(before, after):
    if before.get("status") == "measured" and after.get("status") == "measured":
        diff = after["bytes"] - before["bytes"]
        return {"status": "measured", "bytes": diff, "mb": bytes_to_mb(diff)}
    return {"status": "unsupported", "bytes": None, "mb": None, "reason": "baseline or checkpoint not measured"}


def cpu_name():
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class TextMetrics:
    def __init__(self):
        import jiwer

        self.jiwer = jiwer

    def _compute_pair(self, reference, hypothesis):
        ref = reference.strip()
        hyp = hypothesis.strip()

        if not ref:
            raise ValueError("Reference text must not be empty.")

        w_out = self.jiwer.process_words(ref, hyp)
        c_out = self.jiwer.process_characters(ref, hyp)

        wer = float(w_out.wer)
        cer = float(c_out.cer)
        word_acc = max(0.0, 1.0 - wer)
        char_acc = max(0.0, 1.0 - cer)
        ref_words = w_out.hits + w_out.substitutions + w_out.deletions
        hyp_words = w_out.hits + w_out.substitutions + w_out.insertions
        ref_chars = c_out.hits + c_out.substitutions + c_out.deletions
        hyp_chars = c_out.hits + c_out.substitutions + c_out.insertions

        return {
            "reference": ref,
            "hypothesis": hyp,
            "exactMatch": ref == hyp,
            "wer": round(wer, 6),
            "werPct": round(wer * 100.0, 2),
            "cer": round(cer, 6),
            "cerPct": round(cer * 100.0, 2),
            "wordAccuracy": round(word_acc, 6),
            "wordAccuracyPct": round(word_acc * 100.0, 2),
            "charAccuracy": round(char_acc, 6),
            "charAccuracyPct": round(char_acc * 100.0, 2),
            "wordEdits": {
                "hits": int(w_out.hits),
                "substitutions": int(w_out.substitutions),
                "deletions": int(w_out.deletions),
                "insertions": int(w_out.insertions),
                "refWords": int(ref_words),
                "hypWords": int(hyp_words),
            },
            "charEdits": {
                "hits": int(c_out.hits),
                "substitutions": int(c_out.substitutions),
                "deletions": int(c_out.deletions),
                "insertions": int(c_out.insertions),
                "refChars": int(ref_chars),
                "hypChars": int(hyp_chars),
            },
        }

    def evaluate(self, reference, hypothesis):
        raw = self._compute_pair(reference, hypothesis)
        norm_ref = normalize_text(reference)
        norm_hyp = normalize_text(hypothesis)
        normalized = self._compute_pair(norm_ref or reference.strip(), norm_hyp)
        return {
            "normalized": normalized,
            "raw": raw,
        }

    def aggregate(self, runs, key="normalized"):
        if not runs:
            return None
        refs = [r["accuracyMetrics"][key]["reference"] for r in runs]
        hyps = [r["accuracyMetrics"][key]["hypothesis"] for r in runs]
        w_out = self.jiwer.process_words(refs, hyps)
        c_out = self.jiwer.process_characters(refs, hyps)
        wer = float(w_out.wer)
        cer = float(c_out.cer)
        word_acc = max(0.0, 1.0 - wer)
        char_acc = max(0.0, 1.0 - cer)
        exact_matches = sum(1 for r in runs if r["accuracyMetrics"][key]["exactMatch"])
        return {
            "corpusWer": round(wer, 6),
            "corpusWerPct": round(wer * 100.0, 2),
            "corpusCer": round(cer, 6),
            "corpusCerPct": round(cer * 100.0, 2),
            "corpusWordAccuracy": round(word_acc, 6),
            "corpusWordAccuracyPct": round(word_acc * 100.0, 2),
            "corpusCharAccuracy": round(char_acc, 6),
            "corpusCharAccuracyPct": round(char_acc * 100.0, 2),
            "meanRunWerPct": round(sum(r["accuracyMetrics"][key]["werPct"] for r in runs) / len(runs), 2),
            "meanRunCerPct": round(sum(r["accuracyMetrics"][key]["cerPct"] for r in runs) / len(runs), 2),
            "meanRunWordAccuracyPct": round(
                sum(r["accuracyMetrics"][key]["wordAccuracyPct"] for r in runs) / len(runs), 2
            ),
            "meanRunCharAccuracyPct": round(
                sum(r["accuracyMetrics"][key]["charAccuracyPct"] for r in runs) / len(runs), 2
            ),
            "exactMatches": exact_matches,
            "totalRuns": len(runs),
            "exactMatchRatePct": round((exact_matches / len(runs)) * 100.0, 2),
        }


class MemoryMeter:
    def __init__(self):
        self.proc = psutil.Process(os.getpid())

    def snapshot(self):
        gc.collect()
        rss = {"metric": "process_rss", "method": "psutil memory_info().rss"}
        try:
            rss_b = self.proc.memory_info().rss
            rss.update(status="measured", bytes=rss_b, mb=bytes_to_mb(rss_b))
        except Exception as e:
            rss.update(status="failed", bytes=None, mb=None, reason=f"{type(e).__name__}: {e}")

        uss = {"metric": "process_uss", "method": "psutil memory_full_info().uss"}
        try:
            uss_b = self.proc.memory_full_info().uss
            uss.update(status="measured", bytes=uss_b, mb=bytes_to_mb(uss_b))
        except Exception as e:
            uss.update(status="failed", bytes=None, mb=None, reason=f"{type(e).__name__}: {e}")

        return {"processRss": rss, "processUss": uss}

    def cpu_seconds(self):
        t = self.proc.cpu_times()
        return t.user + t.system


class PeakSampler:
    def __init__(self, interval=0.02):
        self.proc = psutil.Process(os.getpid())
        self.interval = interval
        self.peak = 0
        self.stop_event = threading.Event()
        self.thread = None

    def loop(self):
        while not self.stop_event.is_set():
            try:
                self.peak = max(self.peak, self.proc.memory_info().rss)
            except Exception:
                pass
            self.stop_event.wait(self.interval)

    def start(self):
        self.peak = self.proc.memory_info().rss
        self.stop_event.clear()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)
        return {
            "metric": "process_rss_peak",
            "status": "measured",
            "bytes": self.peak,
            "mb": bytes_to_mb(self.peak),
            "method": f"maximum RSS sampled every {int(self.interval * 1000)} ms",
        }


class VramMeter:
    def __init__(self):
        self.torch = None
        self.device_index = 0
        self.is_cuda = False
        self.nvml_handle = None
        self.nvml = None
        self.gpu_name = None
        self.total_vram_bytes = None

    def bind(self, torch_mod, device):
        self.torch = torch_mod
        if device.type != "cuda":
            self.is_cuda = False
            return
        self.is_cuda = True
        self.device_index = device.index if device.index is not None else torch_mod.cuda.current_device()
        props = torch_mod.cuda.get_device_properties(self.device_index)
        self.gpu_name = props.name
        self.total_vram_bytes = int(props.total_memory)
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
            self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception:
            self.nvml = None
            self.nvml_handle = None

    def sync(self):
        if self.is_cuda and self.torch is not None:
            self.torch.cuda.synchronize(self.device_index)

    def reset_peak(self):
        if self.is_cuda and self.torch is not None:
            self.sync()
            self.torch.cuda.reset_peak_memory_stats(self.device_index)

    def _nvml_snapshot(self):
        if not self.nvml_handle or not self.nvml:
            return None
        info = {}
        try:
            mem = self.nvml.nvmlDeviceGetMemoryInfo(self.nvml_handle)
            info["deviceUsedBytes"] = int(mem.used)
            info["deviceUsedMB"] = bytes_to_mb(int(mem.used))
            info["deviceTotalBytes"] = int(mem.total)
            info["deviceTotalMB"] = bytes_to_mb(int(mem.total))
        except Exception:
            pass
        pid = os.getpid()
        proc_used = None
        for getter_name in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
            getter = getattr(self.nvml, getter_name, None)
            if not getter:
                continue
            try:
                for p in getter(self.nvml_handle):
                    if p.pid == pid and getattr(p, "usedGpuMemory", None) is not None:
                        val = int(p.usedGpuMemory)
                        if val > 0 and val < (1 << 60):
                            proc_used = max(proc_used or 0, val)
            except Exception:
                pass
        if proc_used is not None:
            info["processUsedBytes"] = proc_used
            info["processUsedMB"] = bytes_to_mb(proc_used)
        return info or None

    def snapshot(self):
        if not self.is_cuda or self.torch is None:
            return {"status": "not_applicable", "reason": "running on CPU"}
        self.sync()
        alloc = int(self.torch.cuda.memory_allocated(self.device_index))
        res = int(self.torch.cuda.memory_reserved(self.device_index))
        peak_alloc = int(self.torch.cuda.max_memory_allocated(self.device_index))
        peak_res = int(self.torch.cuda.max_memory_reserved(self.device_index))
        free_b, total_b = self.torch.cuda.mem_get_info(self.device_index)
        out = {
            "status": "measured",
            "allocatedBytes": alloc,
            "allocatedMB": bytes_to_mb(alloc),
            "reservedBytes": res,
            "reservedMB": bytes_to_mb(res),
            "peakAllocatedBytes": peak_alloc,
            "peakAllocatedMB": bytes_to_mb(peak_alloc),
            "peakReservedBytes": peak_res,
            "peakReservedMB": bytes_to_mb(peak_res),
            "deviceFreeBytes": int(free_b),
            "deviceFreeMB": bytes_to_mb(int(free_b)),
            "deviceTotalBytes": int(total_b),
            "deviceTotalMB": bytes_to_mb(int(total_b)),
        }
        nvml_info = self._nvml_snapshot()
        if nvml_info:
            out["nvml"] = nvml_info
        return out


class ModelStore:
    def __init__(self, directory, skip_network_check):
        self.dir = directory
        self.skip_network_check = skip_network_check
        self.weight_names = []

    def path(self, name):
        return os.path.join(self.dir, *name.split("/"))

    def present(self):
        if not os.path.isdir(self.dir):
            return []
        return sorted(n for n in os.listdir(self.dir) if os.path.isfile(os.path.join(self.dir, n)))

    def clear(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def fetch_assets(self):
        local = self.present()
        if self.skip_network_check and "config.json" in local and any(n.endswith(WEIGHT_SUFFIX) for n in local):
            names = local
        else:
            from huggingface_hub import list_repo_files

            names = [n for n in list_repo_files(REPO) if "/" not in n]
        self.weight_names = [n for n in names if n.endswith(WEIGHT_SUFFIX)]
        asset_names = [n for n in names if n.endswith(ASSET_SUFFIXES)]
        return self.fetch(asset_names)

    def fetch(self, names):
        from huggingface_hub import hf_hub_download

        rows = []
        for name in names:
            existed = os.path.exists(self.path(name))
            sw = Stopwatch()
            if not (existed and self.skip_network_check):
                hf_hub_download(repo_id=REPO, filename=name, local_dir=self.dir)
            ms = sw.ms()
            size_b = os.path.getsize(self.path(name))
            rows.append(
                {
                    "file": name,
                    "category": category(name),
                    "bytes": size_b,
                    "mb": bytes_to_mb(size_b),
                    "fetchMs": round(ms, 1),
                    "downloadedThisRun": not existed,
                }
            )
        return rows


class CanaryEngine:
    def __init__(self, store, threads, device_arg, dtype_arg, source_lang, target_lang, punctuation):
        self.store = store
        self.threads = threads
        self.device_arg = device_arg
        self.dtype_arg = dtype_arg
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.punctuation = punctuation
        self.torch = None
        self.transformers = None
        self.device = None
        self.dtype = None
        self.model = None
        self.processor = None
        self.encoder_t0 = None
        self.encoder_ms = None
        self.parameter_count = None
        self.parameter_bytes = None
        self.buffer_bytes = None

    def _resolve_device_and_dtype(self, torch):
        if self.device_arg == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif self.device_arg == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False.")
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")

        if self.dtype_arg == "auto":
            if dev.type == "cuda":
                dt = torch.float16
            else:
                dt = torch.float32
        else:
            dt = {
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }[self.dtype_arg]
        return dev, dt

    def import_runtime(self):
        import torch
        import transformers
        from transformers import AutoProcessor, CanaryForConditionalGeneration

        self.torch = torch
        self.transformers = transformers
        self.processor_cls = AutoProcessor
        self.model_cls = CanaryForConditionalGeneration
        torch.set_num_threads(self.threads)
        self.device, self.dtype = self._resolve_device_and_dtype(torch)
        if self.device.type == "cuda":
            # Ensure CUDA context is initialized inside runtimeInitialization stage
            torch.cuda.init()
            _ = torch.zeros(1, device=self.device)
            torch.cuda.synchronize(self.device)

    def load_model(self):
        self.model = self.model_cls.from_pretrained(self.store.dir, dtype=self.dtype)
        self.model = self.model.to(self.device)
        self.model.eval()
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def _sync(self):
        if self.device is not None and self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def encoder_start(self, module, args):
        self._sync()
        self.encoder_t0 = time.perf_counter()

    def encoder_end(self, module, args, output):
        self._sync()
        self.encoder_ms = (time.perf_counter() - self.encoder_t0) * 1000.0

    def build(self):
        self.processor = self.processor_cls.from_pretrained(self.store.dir)
        self.eos = self.processor.tokenizer.eos_token_id
        self.pad = self.processor.tokenizer.pad_token_id
        encoder = self.model.model.encoder
        encoder.register_forward_pre_hook(self.encoder_start)
        encoder.register_forward_hook(self.encoder_end)
        params = list(self.model.parameters())
        buffers = list(self.model.buffers())
        self.parameter_count = sum(p.numel() for p in params)
        self.parameter_bytes = sum(p.numel() * p.element_size() for p in params)
        self.buffer_bytes = sum(b.numel() * b.element_size() for b in buffers)

    def transcribe(self, audio, max_new_tokens):
        self.encoder_ms = None
        sw = Stopwatch()
        inputs = self.processor.apply_transcription_request(
            audio=audio,
            source_language=self.source_lang,
            target_language=self.target_lang,
            punctuation=self.punctuation,
        )
        moved = {}
        for k, v in inputs.items():
            if hasattr(v, "is_floating_point") and v.is_floating_point():
                moved[k] = v.to(device=self.device, dtype=self.dtype)
            elif hasattr(v, "to"):
                moved[k] = v.to(device=self.device)
            else:
                moved[k] = v
        self._sync()
        preprocess_ms = sw.ms()

        prompt_len = int(moved["decoder_input_ids"].shape[1]) if "decoder_input_ids" in moved else 0

        sw = Stopwatch()
        with self.torch.inference_mode():
            ids = self.model.generate(**moved, max_new_tokens=max_new_tokens)
        self._sync()
        generate_ms = sw.ms()

        sw = Stopwatch()
        decoded = self.processor.batch_decode(ids, skip_special_tokens=True)
        text = decoded[0].strip() if decoded else ""
        postprocess_ms = sw.ms()

        gen_seq = ids[0, prompt_len:]
        if self.pad is not None:
            gen_seq = gen_seq[gen_seq != self.pad]
        if self.eos is not None:
            gen_seq = gen_seq[gen_seq != self.eos]
        tokens = int(gen_seq.numel())

        encoder_ms = self.encoder_ms
        decoder_ms = (generate_ms - encoder_ms) if encoder_ms is not None else None
        return {
            "text": text,
            "preprocessMs": preprocess_ms,
            "encoderMs": encoder_ms,
            "decoderMs": decoder_ms,
            "generateMs": generate_ms,
            "postprocessMs": postprocess_ms,
            "generatedTokens": tokens,
        }


class Recorder:
    def __init__(self, device=None):
        import sounddevice as sd

        self.sd = sd
        self.device = device
        self.rate = SAMPLE_RATE
        self.resampled = False
        try:
            sd.check_input_settings(device=device, samplerate=SAMPLE_RATE, channels=1)
        except Exception:
            self.rate = int(sd.query_devices(device, "input")["default_samplerate"])
            self.resampled = True

    def to_16k(self, audio):
        if audio.size == 0:
            return audio
        n = int(round(audio.size * SAMPLE_RATE / self.rate))
        x = np.linspace(0, audio.size - 1, n)
        return np.interp(x, np.arange(audio.size), audio).astype(np.float32)

    def record(self):
        frames = []

        def callback(indata, count, time_info, status):
            frames.append(indata[:, 0].copy())

        with self.sd.InputStream(samplerate=self.rate, channels=1, dtype="float32", device=self.device, callback=callback):
            input("  Recording... Speak clearly, then press Enter to stop. ")
        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        if self.resampled:
            audio = self.to_16k(audio)
        return np.clip(audio, -1.0, 1.0).astype(np.float32)


def load_wav_16k(path):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} in {path}")
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE and audio.size > 0:
        n = int(round(audio.size * SAMPLE_RATE / sr))
        x = np.linspace(0, audio.size - 1, n)
        audio = np.interp(x, np.arange(audio.size), audio).astype(np.float32)
        return np.clip(audio, -1.0, 1.0).astype(np.float32), sr, True
    return np.clip(audio, -1.0, 1.0).astype(np.float32), sr, False


def save_wav_16k(path, audio):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


class Reporter:
    def __init__(self, text_metrics):
        self.text_metrics = text_metrics

    def avg(self, values, digits=3):
        return round(sum(values) / len(values), digits) if values else None

    def summarize(self, runs, checkpoints, ram_peaks, stages, warmup, storage, vram_session):
        ok = [r for r in runs if r["outcome"] == "transcribed"]
        ms = [r["latency"]["inferenceMs"] for r in runs]
        base = next((c for c in checkpoints if c["label"] == "before_load"), None)
        after_ready = next((c for c in checkpoints if c["label"] == "after_pipeline_ready"), None)
        after_warmup = next((c for c in checkpoints if c["label"] == "after_warmup"), None)

        increases = {}
        if base:
            for c in checkpoints:
                if c["label"] != "before_load":
                    increases[c["label"]] = {
                        "processRss": delta(base["processRss"], c["processRss"]),
                        "processUss": delta(base["processUss"], c["processUss"]),
                    }

        measured_ram_peaks = [p["bytes"] for p in ram_peaks if p["status"] == "measured"]
        peak_ram_bytes = max(measured_ram_peaks) if measured_ram_peaks else None

        total_audio_sec = sum(r["audioSec"] for r in runs)
        total_infer_sec = sum(r["latency"]["inferenceSec"] for r in runs)
        total_tokens = sum(r["throughput"]["generatedTokens"] for r in runs)
        total_words = sum(r["accuracyMetrics"]["normalized"]["wordEdits"]["hypWords"] for r in runs)
        total_chars = sum(r["accuracyMetrics"]["normalized"]["charEdits"]["hypChars"] for r in runs)

        # Runtime space summary (RAM increase + VRAM held at rest after warmup)
        ram_runtime_delta_b = (
            delta(base["processRss"], after_warmup["processRss"])["bytes"]
            if (base and after_warmup)
            else (delta(base["processRss"], after_ready["processRss"])["bytes"] if (base and after_ready) else None)
        )
        vram_runtime_alloc_b = after_warmup["vram"].get("allocatedBytes") if after_warmup else None
        vram_runtime_res_b = after_warmup["vram"].get("reservedBytes") if after_warmup else None

        return {
            "runsCompleted": len(runs),
            "transcribedRuns": len(ok),
            "emptyRuns": len(runs) - len(ok),
            "accuracy": {
                "normalized": self.text_metrics.aggregate(runs, "normalized"),
                "raw": self.text_metrics.aggregate(runs, "raw"),
            },
            "latencyMs": {
                "avg": self.avg(ms, 2),
                "min": round(min(ms), 2) if ms else None,
                "max": round(max(ms), 2) if ms else None,
                "totalMs": round(sum(ms), 2) if ms else None,
                "preprocessAvg": self.avg([r["latency"]["preprocessMs"] for r in runs], 2),
                "encoderAvg": self.avg([r["latency"]["encoderMs"] for r in runs if r["latency"]["encoderMs"] is not None], 2),
                "decoderAvg": self.avg([r["latency"]["decoderMs"] for r in runs if r["latency"]["decoderMs"] is not None], 2),
                "generateAvg": self.avg([r["latency"]["generateMs"] for r in runs], 2),
                "postprocessAvg": self.avg([r["latency"]["postprocessMs"] for r in runs], 2),
            },
            "rtf": {
                "avg": self.avg([r["rtf"] for r in runs], 4),
                "min": round(min(r["rtf"] for r in runs), 4) if runs else None,
                "max": round(max(r["rtf"] for r in runs), 4) if runs else None,
                "overall": round(total_infer_sec / total_audio_sec, 4) if total_audio_sec > 0 else None,
            },
            "throughput": {
                "avgAudioSecPerSec": self.avg([r["throughput"]["audioSecPerSec"] for r in runs], 2),
                "overallAudioSecPerSec": round(total_audio_sec / total_infer_sec, 2) if total_infer_sec > 0 else None,
                "avgTokensPerSec": self.avg([r["throughput"]["tokensPerSec"] for r in runs], 2),
                "overallTokensPerSec": round(total_tokens / total_infer_sec, 2) if total_infer_sec > 0 else None,
                "avgWordsPerSec": self.avg([r["throughput"]["wordsPerSec"] for r in runs], 2),
                "overallWordsPerSec": round(total_words / total_infer_sec, 2) if total_infer_sec > 0 else None,
                "avgCharsPerSec": self.avg([r["throughput"]["charsPerSec"] for r in runs], 2),
                "overallCharsPerSec": round(total_chars / total_infer_sec, 2) if total_infer_sec > 0 else None,
            },
            "modelLoadingTime": {
                "assetRetrievalMs": stages.get("assetRetrieval", {}).get("ms"),
                "modelWeightRetrievalMs": stages.get("modelWeightRetrieval", {}).get("ms"),
                "runtimeInitializationMs": stages.get("runtimeInitialization", {}).get("ms"),
                "modelLoadingMs": stages.get("modelLoading", {}).get("ms"),
                "pipelineConstructionMs": stages.get("pipelineConstruction", {}).get("ms"),
                "modelLoadIntoMemoryMs": round(
                    (stages.get("modelLoading", {}).get("ms") or 0.0)
                    + (stages.get("pipelineConstruction", {}).get("ms") or 0.0),
                    1,
                ),
                "totalInitializationMs": stages.get("totalInitialization", {}).get("ms"),
                "warmupMs": warmup.get("ms") if warmup else None,
            },
            "peakRamUsage": {
                "status": "measured" if peak_ram_bytes is not None else "unsupported",
                "bytes": peak_ram_bytes,
                "mb": bytes_to_mb(peak_ram_bytes),
                "method": "maximum sampled process RSS across load, warmup, and all runs",
            },
            "peakVramUsage": vram_session,
            "modelDiskSpace": {
                "bytes": storage["onDiskModelStore"]["totalBytes"],
                "mb": storage["onDiskModelStore"]["totalMB"],
                "gb": storage["onDiskModelStore"]["totalGB"],
                "bytesByCategory": storage["onDiskModelStore"]["bytesByCategory"],
                "transferredThisRunBytes": storage["transferred"]["bytes"],
            },
            "modelRuntimeSpace": {
                "inMemoryParameterCount": storage["inMemoryParameters"]["count"],
                "inMemoryParametersAndBuffersBytes": storage["inMemoryParameters"]["totalBytes"],
                "inMemoryParametersAndBuffersMB": storage["inMemoryParameters"]["totalMB"],
                "ramIncreaseAfterLoadAndWarmupBytes": ram_runtime_delta_b,
                "ramIncreaseAfterLoadAndWarmupMB": bytes_to_mb(ram_runtime_delta_b),
                "vramAllocatedAfterLoadAndWarmupBytes": vram_runtime_alloc_b,
                "vramAllocatedAfterLoadAndWarmupMB": bytes_to_mb(vram_runtime_alloc_b),
                "vramReservedAfterLoadAndWarmupBytes": vram_runtime_res_b,
                "vramReservedAfterLoadAndWarmupMB": bytes_to_mb(vram_runtime_res_b),
                "combinedActiveRuntimeSpaceMB": round(
                    (bytes_to_mb(ram_runtime_delta_b) or 0.0) + (bytes_to_mb(vram_runtime_res_b) or 0.0), 2
                ),
            },
            "memoryIncreaseFromBaseline": increases,
            "cpuCoresUsedAvg": self.avg([r["cpuCoresUsed"] for r in runs], 2),
        }

    def print_report(self, report):
        s = report["sessions"][0]
        m = s["summary"]
        print("\n" + "=" * 88)
        print(f"Benchmark Report: {s['config']['model']} ({s['config']['backend']}, {s['config']['dtype']})")
        print("=" * 88)

        print("\nModel Loading Time (ms)")
        for k, v in s["init"]["stages"].items():
            print(f"  {k:<26}{v['ms']}")
        print(f"  {'modelLoadIntoMemory':<26}{m['modelLoadingTime']['modelLoadIntoMemoryMs']}")
        print(f"  {'warmup':<26}{s['warmup']['ms']}")

        print("\nMemory & Storage Summary")
        print(f"  Model disk space        : {m['modelDiskSpace']['mb']} MB ({m['modelDiskSpace']['gb']} GB)")
        print(
            f"  Model parameters/buffers: {m['modelRuntimeSpace']['inMemoryParametersAndBuffersMB']} MB"
            f" ({m['modelRuntimeSpace']['inMemoryParameterCount']:,} params)"
        )
        print(f"  RAM runtime increase    : {m['modelRuntimeSpace']['ramIncreaseAfterLoadAndWarmupMB']} MB")
        print(
            f"  VRAM runtime (alloc/res): {m['modelRuntimeSpace']['vramAllocatedAfterLoadAndWarmupMB']} / "
            f"{m['modelRuntimeSpace']['vramReservedAfterLoadAndWarmupMB']} MB"
        )
        print(f"  Peak RAM (process RSS)  : {m['peakRamUsage']['mb']} MB")
        pv = m["peakVramUsage"]
        if pv.get("status") == "measured":
            print(
                f"  Peak VRAM (alloc / res) : {pv['peakAllocatedMB']} / {pv['peakReservedMB']} MB"
                f" (of {pv['deviceTotalMB']} MB)"
            )
        else:
            print(f"  Peak VRAM               : {pv.get('reason', 'n/a')}")

        print("\nPer-Run Results")
        print(
            f"  {'run':<4}{'aud(s)':>7}{'lat(ms)':>9}{'rtf':>7}{'tok/s':>7}"
            f"{'acc%':>7}{'wer%':>7}{'cer%':>7}{'ramMB':>8}{'vramMB':>8}  text"
        )
        for r in s["runs"]:
            nm = r["accuracyMetrics"]["normalized"]
            vram_mb = (
                r["vramPeakDuringRun"]["peakAllocatedMB"]
                if r["vramPeakDuringRun"].get("status") == "measured"
                else "n/a"
            )
            print(
                f"  {r['run']:<4}{r['audioSec']:>7.2f}{r['latency']['inferenceMs']:>9.1f}{r['rtf']:>7.3f}"
                f"{r['throughput']['tokensPerSec']:>7.1f}{nm['wordAccuracyPct']:>7.1f}"
                f"{nm['werPct']:>7.1f}{nm['cerPct']:>7.1f}{r['peakRamDuringRun']['mb']:>8.1f}"
                f"{str(vram_mb):>8}  {r['hypothesisText'] or '(empty)'}"
            )

        acc_n = m["accuracy"]["normalized"]
        acc_r = m["accuracy"]["raw"]
        if acc_n:
            print("\nAggregate Accuracy (6-Run Summary)")
            print(
                f"  Normalized (case/punct ignored) -> Word Acc: {acc_n['corpusWordAccuracyPct']}% | "
                f"WER: {acc_n['corpusWerPct']}% | CER: {acc_n['corpusCerPct']}% | "
                f"Char Acc: {acc_n['corpusCharAccuracyPct']}% | Exact: {acc_n['exactMatches']}/{acc_n['totalRuns']}"
            )
            print(
                f"  Raw (case/punct preserved)      -> Word Acc: {acc_r['corpusWordAccuracyPct']}% | "
                f"WER: {acc_r['corpusWerPct']}% | CER: {acc_r['corpusCerPct']}% | "
                f"Exact: {acc_r['exactMatches']}/{acc_r['totalRuns']}"
            )
        print(
            f"\nLatency avg/min/max (ms): {m['latencyMs']['avg']} / {m['latencyMs']['min']} / {m['latencyMs']['max']}"
            f" | Avg RTF: {m['rtf']['avg']} | Throughput: {m['throughput']['avgAudioSecPerSec']}x realtime"
            f", {m['throughput']['avgTokensPerSec']} tok/s"
        )


class Benchmark:
    def __init__(self, args):
        self.args = args
        self.store = ModelStore(args.model_dir, args.no_network_check)
        self.engine = CanaryEngine(
            self.store,
            threads=args.threads,
            device_arg=args.device_type,
            dtype_arg=args.dtype,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            punctuation=not args.no_punctuation,
        )
        self.meter = MemoryMeter()
        self.vram = VramMeter()
        self.text_metrics = TextMetrics()
        self.reporter = Reporter(self.text_metrics)
        self.t_zero = time.perf_counter()
        self.stages = {}
        self.files = []
        self.checkpoints = []
        self.runs = []
        self.ram_peaks = []
        self.warmup = None
        self.cache_state = None
        self.recorder = None
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.session_peak_vram_alloc = 0
        self.session_peak_vram_res = 0
        self.session_vram_nvml_peak = 0

    def _update_session_vram_peaks(self, vram_snap):
        if vram_snap.get("status") != "measured":
            return
        self.session_peak_vram_alloc = max(self.session_peak_vram_alloc, vram_snap.get("peakAllocatedBytes") or 0)
        self.session_peak_vram_res = max(self.session_peak_vram_res, vram_snap.get("peakReservedBytes") or 0)
        nvml = vram_snap.get("nvml") or {}
        if "processUsedBytes" in nvml:
            self.session_vram_nvml_peak = max(self.session_vram_nvml_peak, nvml["processUsedBytes"])

    def checkpoint(self, label):
        snap = self.meter.snapshot()
        snap["label"] = label
        snap["atSeconds"] = round(time.perf_counter() - self.t_zero, 2)
        vram_snap = self.vram.snapshot()
        snap["vram"] = vram_snap
        self._update_session_vram_peaks(vram_snap)
        self.checkpoints.append(snap)
        return snap

    def timed(self, name, func):
        sw = Stopwatch()
        result = func()
        self.stages[name] = {"ms": round(sw.ms(), 1), "status": "measured", "method": STAGE_METHODS[name]}
        return result

    def load(self):
        if self.args.cold:
            self.store.clear()
        before = self.store.present()
        self.cache_state = {
            "modelFilesPresentBeforeLoad": len(before),
            "verifiedEmptyBeforeLoad": len(before) == 0,
            "clearedByThisScript": bool(self.args.cold),
            "claim": "cold: model directory verified empty before load"
            if not before
            else "warm: model files already on disk before load",
        }
        self.checkpoint("before_load")
        sampler = PeakSampler()
        sampler.start()

        self.files += self.timed("assetRetrieval", self.store.fetch_assets)
        self.checkpoint("after_asset_retrieval")

        self.files += self.timed("modelWeightRetrieval", lambda: self.store.fetch(self.store.weight_names))
        self.checkpoint("after_weight_retrieval")

        self.timed("runtimeInitialization", self.engine.import_runtime)
        self.vram.bind(self.engine.torch, self.engine.device)
        self.checkpoint("after_runtime_init")

        self.timed("modelLoading", self.engine.load_model)
        self.checkpoint("after_model_loading")

        self.timed("pipelineConstruction", self.engine.build)
        self.stages["totalInitialization"] = {
            "ms": round(sum(s["ms"] for s in self.stages.values()), 1),
            "status": "measured",
            "method": "sum of the sequential stage timings; memory checkpoints between stages are excluded",
        }
        self.checkpoint("after_pipeline_ready")
        self.ram_peaks.append(sampler.stop())

        self.vram.reset_peak()
        sw = Stopwatch()
        self.engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), 8)
        self.warmup = {"ms": round(sw.ms(), 1), "note": "1.0 s silence clip, first inference after load"}
        self.checkpoint("after_warmup")

    def run_single(self, n, reference_text, audio, capture_rate, resampled, audio_source):
        seconds = float(audio.size) / SAMPLE_RATE
        max_new = max(16, math.ceil(seconds * 12))

        before = self.meter.snapshot()
        cpu0 = self.meter.cpu_seconds()
        sampler = PeakSampler()
        sampler.start()
        self.vram.reset_peak()

        sw = Stopwatch()
        result = self.engine.transcribe(audio, max_new)
        total_ms = sw.ms()
        total_sec = total_ms / 1000.0

        cpu_s = self.meter.cpu_seconds() - cpu0
        ram_peak = sampler.stop()
        self.ram_peaks.append(ram_peak)
        after = self.checkpoint(f"after_run_{n}")
        vram_run = after["vram"]

        acc = self.text_metrics.evaluate(reference_text, result["text"])
        hyp_words = acc["normalized"]["wordEdits"]["hypWords"]
        hyp_chars = acc["normalized"]["charEdits"]["hypChars"]
        gen_sec = result["generateMs"] / 1000.0

        rtf = total_sec / seconds if seconds > 0 else 0.0
        audio_tps = seconds / total_sec if total_sec > 0 else 0.0
        tok_ps = result["generatedTokens"] / total_sec if total_sec > 0 else 0.0
        decode_tok_ps = result["generatedTokens"] / gen_sec if gen_sec > 0 else 0.0
        words_ps = hyp_words / total_sec if total_sec > 0 else 0.0
        chars_ps = hyp_chars / total_sec if total_sec > 0 else 0.0

        run_obj = {
            "run": n,
            "audioSource": audio_source,
            "audioSec": round(seconds, 3),
            "captureSampleRate": capture_rate,
            "resampledTo16k": resampled,
            "referenceText": reference_text.strip(),
            "hypothesisText": result["text"],
            "outcome": "transcribed" if result["text"] else "empty",
            "accuracyMetrics": acc,
            "latency": {
                "inferenceMs": round(total_ms, 2),
                "inferenceSec": round(total_sec, 4),
                "preprocessMs": round(result["preprocessMs"], 2),
                "encoderMs": round(result["encoderMs"], 2) if result["encoderMs"] is not None else None,
                "decoderMs": round(result["decoderMs"], 2) if result["decoderMs"] is not None else None,
                "generateMs": round(result["generateMs"], 2),
                "postprocessMs": round(result["postprocessMs"], 2),
            },
            "rtf": round(rtf, 4),
            "rtfx": round(audio_tps, 2),
            "throughput": {
                "audioSecPerSec": round(audio_tps, 2),
                "generatedTokens": result["generatedTokens"],
                "maxNewTokens": max_new,
                "tokensPerSec": round(tok_ps, 2),
                "decodeTokensPerSec": round(decode_tok_ps, 2),
                "wordsPerSec": round(words_ps, 2),
                "charsPerSec": round(chars_ps, 2),
            },
            "cpuTimeMs": round(cpu_s * 1000.0, 1),
            "cpuCoresUsed": round(cpu_s / total_sec, 2) if total_sec > 0 else 0.0,
            "memoryBefore": before,
            "memoryAfter": {"processRss": after["processRss"], "processUss": after["processUss"]},
            "memoryIncrease": {
                "processRss": delta(before["processRss"], after["processRss"]),
                "processUss": delta(before["processUss"], after["processUss"]),
            },
            "peakRamDuringRun": ram_peak,
            "vramPeakDuringRun": vram_run,
        }
        self.runs.append(run_obj)

        nm = acc["normalized"]
        vram_str = f" | Peak VRAM: {vram_run['peakAllocatedMB']} MB" if vram_run.get("status") == "measured" else ""
        print(
            f"  [Run {n}] Audio: {run_obj['audioSec']}s | Latency: {run_obj['latency']['inferenceMs']}ms"
            f" | RTF: {run_obj['rtf']} ({run_obj['rtfx']}x) | Tok/s: {run_obj['throughput']['tokensPerSec']}"
            f" | Acc: {nm['wordAccuracyPct']}% | WER: {nm['werPct']}% | CER: {nm['cerPct']}%"
            f" | Peak RAM: {ram_peak['mb']} MB{vram_str}"
        )
        print(f"  Reference : {run_obj['referenceText']}")
        print(f"  Predicted : {run_obj['hypothesisText'] or '(empty)'}")

    def collect_interactive(self):
        self.recorder = Recorder(self.args.device)
        total = self.args.runs
        print(f"\nStarting {total}-run interactive dictation benchmark.")
        print("For each run: (1) enter the original text you will speak, (2) press Enter to start & speak, (3) press Enter to stop.\n")

        n = 1
        while len(self.runs) < total:
            print(f"--- Run {n}/{total} ---")
            ref_text = input(f"Enter original text for Run {n}: ").strip()
            if not ref_text:
                print("  Reference text cannot be empty. Please enter the sentence you will speak.")
                continue

            while True:
                input("  Press Enter when ready to start speaking... ")
                audio = self.recorder.record()
                if audio.size < SAMPLE_RATE * 0.3:
                    print("  Recording too short (< 0.3 s). Please speak again for the same reference text.")
                    continue
                break

            audio_source = "microphone"
            if self.args.save_audio_dir:
                wav_path = os.path.join(self.args.save_audio_dir, f"run_{n}.wav")
                save_wav_16k(wav_path, audio)
                audio_source = wav_path

            self.run_single(n, ref_text, audio, self.recorder.rate, self.recorder.resampled, audio_source)
            n += 1

    def collect_non_interactive(self):
        if self.args.manifest:
            with open(self.args.manifest, encoding="utf-8") as f:
                items = json.load(f)
            pairs = [(item["text"], item["audio"]) for item in items]
        else:
            if len(self.args.texts) != len(self.args.audio_files):
                raise ValueError("--texts and --audio-files must have the same number of entries.")
            pairs = list(zip(self.args.texts, self.args.audio_files))

        for n, (ref_text, wav_path) in enumerate(pairs, start=1):
            audio, sr, resampled = load_wav_16k(wav_path)
            self.run_single(n, ref_text, audio, sr, resampled, wav_path)

    def storage(self):
        by_cat = {}
        for f in self.files:
            by_cat[f["category"]] = by_cat.get(f["category"], 0) + f["bytes"]
        downloaded = sum(f["bytes"] for f in self.files if f["downloadedThisRun"])
        total_disk = sum(f["bytes"] for f in self.files)
        param_b = self.engine.parameter_bytes or 0
        buf_b = self.engine.buffer_bytes or 0
        total_mem_b = param_b + buf_b
        return {
            "onDiskModelStore": {
                "status": "measured",
                "totalBytes": total_disk,
                "totalMB": bytes_to_mb(total_disk),
                "totalGB": bytes_to_gb(total_disk),
                "bytesByCategory": by_cat,
                "files": self.files,
                "method": "os.path.getsize of each file in the local model directory",
            },
            "inMemoryParameters": {
                "status": "measured" if self.engine.parameter_count else "unsupported",
                "count": self.engine.parameter_count,
                "parameterBytes": self.engine.parameter_bytes,
                "bufferBytes": self.engine.buffer_bytes,
                "totalBytes": total_mem_b if self.engine.parameter_count else None,
                "totalMB": bytes_to_mb(total_mem_b) if self.engine.parameter_count else None,
                "method": "sum of numel * element_size over model.parameters() and model.buffers()",
            },
            "transferred": {
                "status": "estimated",
                "bytes": downloaded,
                "mb": bytes_to_mb(downloaded),
                "method": "sum of on-disk sizes of files downloaded in this run; 0 when already cached",
            },
        }

    def vram_session_summary(self):
        if not self.vram.is_cuda:
            return {"status": "not_applicable", "reason": "running on CPU"}
        out = {
            "status": "measured",
            "gpuName": self.vram.gpu_name,
            "deviceTotalBytes": self.vram.total_vram_bytes,
            "deviceTotalMB": bytes_to_mb(self.vram.total_vram_bytes),
            "peakAllocatedBytes": self.session_peak_vram_alloc,
            "peakAllocatedMB": bytes_to_mb(self.session_peak_vram_alloc),
            "peakReservedBytes": self.session_peak_vram_res,
            "peakReservedMB": bytes_to_mb(self.session_peak_vram_res),
            "method": "maximum PyTorch CUDA max_memory_allocated / max_memory_reserved across load, warmup, and all runs",
        }
        if self.session_vram_nvml_peak > 0:
            out["nvmlProcessPeakBytes"] = self.session_vram_nvml_peak
            out["nvmlProcessPeakMB"] = bytes_to_mb(self.session_vram_nvml_peak)
        return out

    def environment(self):
        torch = self.engine.torch
        env = {
            "runtime": "python",
            "pythonVersion": platform.python_version(),
            "os": platform.platform(),
            "cpu": cpu_name(),
            "logicalCores": psutil.cpu_count(logical=True),
            "physicalCores": psutil.cpu_count(logical=False),
            "totalRamGB": round(psutil.virtual_memory().total / GB, 2),
            "torchVersion": torch.__version__ if torch else None,
            "torchThreads": torch.get_num_threads() if torch else None,
            "cudaAvailable": bool(torch and torch.cuda.is_available()),
            "gpuName": self.vram.gpu_name,
            "gpuTotalVramMB": bytes_to_mb(self.vram.total_vram_bytes),
            "transformersVersion": self.engine.transformers.__version__ if self.engine.transformers else None,
            "numpyVersion": np.__version__,
        }
        return env

    def report(self):
        storage = self.storage()
        vram_session = self.vram_session_summary()
        summary = self.reporter.summarize(
            self.runs,
            self.checkpoints,
            self.ram_peaks,
            self.stages,
            self.warmup,
            storage,
            vram_session,
        )
        backend = "pytorch-cuda" if (self.engine.device and self.engine.device.type == "cuda") else "pytorch-cpu"
        dtype_name = str(self.engine.dtype).replace("torch.", "") if self.engine.dtype else self.args.dtype
        return {
            "schemaVersion": 2,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "environment": self.environment(),
            "limitations": LIMITATIONS,
            "sessions": [
                {
                    "id": 1,
                    "startedAt": self.started_at,
                    "mode": "cold" if self.cache_state and self.cache_state["verifiedEmptyBeforeLoad"] else "warm",
                    "memoryMode": "process_rss_and_cuda_vram" if backend == "pytorch-cuda" else "process_rss",
                    "cacheState": self.cache_state,
                    "config": {
                        "model": REPO,
                        "backend": backend,
                        "dtype": dtype_name,
                        "threads": self.args.threads,
                        "sourceLanguage": self.args.source_lang,
                        "targetLanguage": self.args.target_lang,
                        "punctuation": not self.args.no_punctuation,
                        "targetRuns": self.args.runs,
                        "decoding": "CanaryForConditionalGeneration.generate greedy defaults, max_new_tokens = max(16, ceil(12 * audio seconds))",
                    },
                    "init": {"stages": self.stages, "files": self.files},
                    "warmup": self.warmup,
                    "checkpoints": self.checkpoints,
                    "runs": self.runs,
                    "storage": storage,
                    "summary": summary,
                }
            ],
        }

    def save(self):
        out_dir = os.path.dirname(os.path.abspath(self.args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(self.args.out, "w", encoding="utf-8") as f:
            json.dump(self.report(), f, indent=2, default=str)

    def run(self):
        print(f"Loading {REPO}...")
        self.load()
        dev_str = str(self.engine.device)
        dt_str = str(self.engine.dtype).replace("torch.", "")
        print(
            f"Model ready on {dev_str} ({dt_str}) in {self.stages['totalInitialization']['ms']} ms "
            f"(weights load {self.stages['modelLoading']['ms']} ms, warm-up {self.warmup['ms']} ms)"
        )
        try:
            if self.args.manifest or self.args.audio_files:
                self.collect_non_interactive()
            else:
                self.collect_interactive()
        finally:
            self.checkpoint("after_all_tests")
            self.save()
        self.reporter.print_report(self.report())
        print(f"\nReport saved to {self.args.out}")


def parse():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Interactive 6-run ASR benchmark for nvidia/canary-1b-v2")
    p.add_argument("--runs", "--utterances", dest="runs", type=int, default=6, help="Number of dictation runs (default: 6)")
    p.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    p.add_argument("--device-type", choices=["auto", "cuda", "cpu"], default="auto", help="Inference device (default: auto)")
    p.add_argument(
        "--dtype",
        choices=["auto", "float16", "fp16", "bfloat16", "bf16", "float32", "fp32"],
        default="auto",
        help="Model precision (default: auto -> float16 on CUDA, float32 on CPU)",
    )
    p.add_argument("--source-lang", default="en", help="Source audio language code (default: en)")
    p.add_argument("--target-lang", default="en", help="Target output language code (default: en)")
    p.add_argument("--no-punctuation", action="store_true", help="Disable punctuation and capitalization prompt token")
    p.add_argument("--cold", action="store_true", help="Clear local model directory before load to benchmark cold download")
    p.add_argument("--no-network-check", action="store_true", help="Skip Hugging Face Hub metadata checks if cached locally")
    p.add_argument("--device", type=int, default=None, help="PortAudio input device index")
    p.add_argument("--list-devices", action="store_true", help="List available audio input/output devices and exit")
    p.add_argument("--save-audio-dir", default=None, help="Optional directory to save recorded 16 kHz WAV clips")
    p.add_argument("--manifest", default=None, help="Optional JSON manifest [{'text': ..., 'audio': ...}] for non-interactive runs")
    p.add_argument("--audio-files", nargs="+", default=None, help="Optional WAV files for non-interactive runs")
    p.add_argument("--texts", nargs="+", default=None, help="Reference texts matching --audio-files")
    p.add_argument("--model-dir", default=os.path.join(here, "models", *REPO.split("/")), help="Local model cache directory")
    p.add_argument(
        "--out",
        default=os.path.join(here, "test_results", "canary_1b_v2_bench.json"),
        help="Output JSON report path",
    )
    return p.parse_args()


def main():
    args = parse()
    if args.list_devices:
        import sounddevice

        print(sounddevice.query_devices())
        return
    Benchmark(args).run()


if __name__ == "__main__":
    main()
