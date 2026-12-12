import argparse
import gc
import json
import math
import os
import platform
import shutil
import sys
import threading
import time
from datetime import datetime, timezone

import numpy as np
import psutil

REPO = "openai/whisper-tiny"
ASSET_SUFFIXES = (".json", ".txt", ".model")
WEIGHT_SUFFIX = ".safetensors"
SAMPLE_RATE = 16000
MB = 1048576
STAGE_METHODS = {
    "assetRetrieval": "time.perf_counter() around listing the repo and hf_hub_download of tokenizer, processor and config files, fetched sequentially",
    "modelWeightRetrieval": "time.perf_counter() around hf_hub_download of the .safetensors weight file(s)",
    "runtimeInitialization": "time.perf_counter() around importing torch, transformers and the Whisper classes",
    "modelLoading": "time.perf_counter() around WhisperForConditionalGeneration.from_pretrained (weights deserialized and model instantiated) and eval()",
    "pipelineConstruction": "time.perf_counter() around processor load, encoder timing hooks and parameter inspection",
}
LIMITATIONS = [
    "This run uses the original Hugging Face checkpoint openai/whisper-tiny (multilingual, fp32) on PyTorch CPU. Earlier Moonshine Tiny runs used a different model, so this is a model comparison, not a runtime-only comparison.",
    "Whisper pads every input to a fixed 30 s window, so encoder cost does not scale with audio length; audio longer than 30 s is truncated by the feature extractor.",
    "Decoding uses model.generate with greedy defaults, language and task fixed (default en, transcribe) to skip language detection, and the same cap as the Moonshine runs: 6 new tokens per second of audio.",
    "process_rss is the resident memory of this Python process (interpreter, numpy, torch native libraries, model tensors, allocator arenas). It is not equivalent to Chrome measureUserAgentSpecificMemory or Firefox about:processes values; compare increases, not absolutes.",
    "The before_load baseline is taken after numpy and psutil are imported and before torch and transformers are imported, so the library import cost is included in the increase.",
    "Files are fetched sequentially here, while the browser fetched them concurrently, so retrieval stage times are not directly comparable. runtimeInitialization is the torch and transformers import, not WASM download and compile. modelLoading corresponds to browser session creation only loosely.",
    "encoderMs is measured with forward hooks on the encoder inside generate(); decoderMs is generateMs minus encoderMs and includes the generation loop overhead.",
    "Total initialization is the sum of the sequential stage timings; memory checkpoints taken between stages are excluded.",
    "Peak RSS is sampled every 20 ms during each phase; spikes shorter than that can be missed.",
    "Results describe this server CPU and thread count, not student laptops.",
    "Audio is captured with PortAudio at 16 kHz; if the device refuses 16 kHz it is captured at its default rate and linearly resampled (reported per utterance).",
    "A warm run still contacts the Hub for file metadata unless --no-network-check is used.",
]


class Stopwatch:
    def __init__(self):
        self.t0 = time.perf_counter()

    def ms(self):
        return (time.perf_counter() - self.t0) * 1000


def category(name):
    return "model_weights" if name.endswith(WEIGHT_SUFFIX) else "tokenizer_config"


def delta(before, after):
    if before.get("status") == "measured" and after.get("status") == "measured":
        return {"status": "measured", "bytes": after["bytes"] - before["bytes"]}
    return {"status": "unsupported", "bytes": None, "reason": "baseline or checkpoint not measured"}


def mb(b):
    return "n/a" if b is None else f"{b / MB:.1f}"


def cpu_name():
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


class MemoryMeter:
    def __init__(self):
        self.proc = psutil.Process(os.getpid())

    def snapshot(self):
        gc.collect()
        rss = {"metric": "process_rss", "method": "psutil memory_info().rss: resident memory of this Python process"}
        try:
            rss.update(status="measured", bytes=self.proc.memory_info().rss)
        except Exception as e:
            rss.update(status="failed", bytes=None, reason=f"{type(e).__name__}: {e}")
        uss = {"metric": "process_uss", "method": "psutil memory_full_info().uss: memory unique to this process"}
        try:
            uss.update(status="measured", bytes=self.proc.memory_full_info().uss)
        except Exception as e:
            uss.update(status="failed", bytes=None, reason=f"{type(e).__name__}: {e}")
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
            self.peak = max(self.peak, self.proc.memory_info().rss)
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
            "method": f"maximum RSS sampled every {int(self.interval * 1000)} ms while the phase ran",
        }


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
        return self.fetch([n for n in names if n.endswith(ASSET_SUFFIXES)])

    def fetch(self, names):
        from huggingface_hub import hf_hub_download

        rows = []
        for name in names:
            existed = os.path.exists(self.path(name))
            sw = Stopwatch()
            if not (existed and self.skip_network_check):
                hf_hub_download(repo_id=REPO, filename=name, local_dir=self.dir)
            ms = sw.ms()
            rows.append(
                {
                    "file": name,
                    "category": category(name),
                    "bytes": os.path.getsize(self.path(name)),
                    "fetchMs": round(ms, 1),
                    "downloadedThisRun": not existed,
                }
            )
        return rows


class WhisperTorch:
    def __init__(self, store, threads, language):
        self.store = store
        self.threads = threads
        self.language = language
        self.torch = None
        self.transformers = None
        self.model = None
        self.processor = None
        self.encoder_t0 = None
        self.encoder_ms = None
        self.parameter_count = None
        self.parameter_bytes = None

    def import_runtime(self):
        import torch
        import transformers
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self.torch = torch
        self.transformers = transformers
        self.processor_cls = AutoProcessor
        self.model_cls = WhisperForConditionalGeneration
        torch.set_num_threads(self.threads)

    def load_model(self):
        self.model = self.model_cls.from_pretrained(self.store.dir).to(self.torch.float32)
        self.model.eval()

    def encoder_start(self, module, args):
        self.encoder_t0 = time.perf_counter()

    def encoder_end(self, module, args, output):
        self.encoder_ms = (time.perf_counter() - self.encoder_t0) * 1000

    def build(self):
        self.processor = self.processor_cls.from_pretrained(self.store.dir)
        self.eos = self.processor.tokenizer.eos_token_id
        encoder = self.model.get_encoder()
        encoder.register_forward_pre_hook(self.encoder_start)
        encoder.register_forward_hook(self.encoder_end)
        params = list(self.model.parameters())
        self.parameter_count = sum(p.numel() for p in params)
        self.parameter_bytes = sum(p.numel() * p.element_size() for p in params)

    def transcribe(self, audio, max_new_tokens):
        self.encoder_ms = None
        sw = Stopwatch()
        inputs = self.processor(audio, return_tensors="pt", sampling_rate=SAMPLE_RATE)
        preprocess_ms = sw.ms()
        sw = Stopwatch()
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, language=self.language, task="transcribe", max_new_tokens=max_new_tokens)
        generate_ms = sw.ms()
        sw = Stopwatch()
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        postprocess_ms = sw.ms()
        tokens = int((ids[0] < self.eos).sum().item())
        encoder_ms = self.encoder_ms
        return {
            "text": text,
            "preprocessMs": preprocess_ms,
            "encoderMs": encoder_ms,
            "decoderMs": generate_ms - encoder_ms if encoder_ms is not None else None,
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
            input("Recording. Press Enter to stop... ")
        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        if self.resampled:
            audio = self.to_16k(audio)
        return np.clip(audio, -1.0, 1.0).astype(np.float32)


class Reporter:
    def summarize(self, utterances, checkpoints, peaks):
        ok = [u for u in utterances if u["outcome"] == "transcribed"]
        ms = [u["inferenceMs"] for u in ok]
        base = next((c for c in checkpoints if c["label"] == "before_load"), None)
        increases = {}
        if base:
            for c in checkpoints:
                if c["label"] != "before_load":
                    increases[c["label"]] = {
                        "processRss": delta(base["processRss"], c["processRss"]),
                        "processUss": delta(base["processUss"], c["processUss"]),
                    }
        measured = [p["bytes"] for p in peaks if p["status"] == "measured"]
        return {
            "utterances": len(utterances),
            "transcribed": len(ok),
            "empty": len(utterances) - len(ok),
            "inferenceMs": {
                "avg": self.avg(ms),
                "min": min(ms) if ms else None,
                "max": max(ms) if ms else None,
            },
            "encoderMsAvg": self.avg([u["encoderMs"] for u in ok if u["encoderMs"] is not None]),
            "decoderMsAvg": self.avg([u["decoderMs"] for u in ok if u["decoderMs"] is not None]),
            "rtfAvg": self.avg([u["rtf"] for u in ok]),
            "cpuCoresUsedAvg": self.avg([u["cpuCoresUsed"] for u in ok]),
            "memoryIncreaseFromBaseline": increases,
            "peakProcessRss": {"status": "measured", "bytes": max(measured), "method": "maximum of all sampled phase peaks"}
            if measured
            else {"status": "unsupported", "bytes": None, "reason": "no peak sampled"},
        }

    def avg(self, values):
        return round(sum(values) / len(values), 3) if values else None

    def print_report(self, report):
        s = report["sessions"][0]
        print("\nInitialization (ms)")
        for k, v in s["init"]["stages"].items():
            print(f"  {k:<24}{v['ms']}")
        print(f"  {'warmup':<24}{s['warmup']['ms']}")
        print("\nMemory checkpoints (MB, process_rss / process_uss)")
        for c in s["checkpoints"]:
            print(f"  {c['label']:<24}{mb(c['processRss']['bytes']):>10}{mb(c['processUss']['bytes']):>10}")
        print("\nUtterances")
        print(f"  {'n':<3}{'audio s':>9}{'infer ms':>10}{'enc ms':>9}{'dec ms':>9}{'rtf':>8}{'cores':>7}  text")
        for u in s["utterances"]:
            print(
                f"  {u['n']:<3}{u['audioSec']:>9}{u['inferenceMs']:>10}{str(u['encoderMs']):>9}{str(u['decoderMs']):>9}"
                f"{u['rtf']:>8}{u['cpuCoresUsed']:>7}  {u['text']}"
            )
        m = s["summary"]
        print(
            f"\nInference avg/min/max ms: {m['inferenceMs']['avg']} / {m['inferenceMs']['min']} / {m['inferenceMs']['max']}"
            f"   avg RTF: {m['rtfAvg']}   peak RSS MB: {mb(m['peakProcessRss']['bytes'])}"
        )


class Benchmark:
    def __init__(self, args):
        self.args = args
        self.store = ModelStore(args.model_dir, args.no_network_check)
        self.engine = WhisperTorch(self.store, args.threads, args.language)
        self.meter = MemoryMeter()
        self.reporter = Reporter()
        self.t_zero = time.perf_counter()
        self.stages = {}
        self.files = []
        self.checkpoints = []
        self.utterances = []
        self.peaks = []
        self.warmup = None
        self.cache_state = None
        self.recorder = None
        self.started_at = datetime.now(timezone.utc).isoformat()

    def checkpoint(self, label):
        snap = self.meter.snapshot()
        snap["label"] = label
        snap["atSeconds"] = round(time.perf_counter() - self.t_zero, 2)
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
        self.peaks.append(sampler.stop())
        sw = Stopwatch()
        self.engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), 4)
        self.warmup = {"ms": round(sw.ms(), 1), "note": "silence clip, first inference after load"}
        self.checkpoint("after_warmup")

    def run_utterance(self, n, audio):
        seconds = audio.size / SAMPLE_RATE
        max_new = max(8, math.ceil(seconds * 6))
        before = self.meter.snapshot()
        cpu0 = self.meter.cpu_seconds()
        sampler = PeakSampler()
        sampler.start()
        sw = Stopwatch()
        result = self.engine.transcribe(audio, max_new)
        total_ms = sw.ms()
        cpu_s = self.meter.cpu_seconds() - cpu0
        peak = sampler.stop()
        self.peaks.append(peak)
        after = self.checkpoint(f"after_utterance_{n}")
        u = {
            "n": n,
            "audioSec": round(seconds, 2),
            "inferenceMs": round(total_ms, 1),
            "preprocessMs": round(result["preprocessMs"], 1),
            "encoderMs": round(result["encoderMs"], 1) if result["encoderMs"] is not None else None,
            "decoderMs": round(result["decoderMs"], 1) if result["decoderMs"] is not None else None,
            "generateMs": round(result["generateMs"], 1),
            "postprocessMs": round(result["postprocessMs"], 1),
            "generatedTokens": result["generatedTokens"],
            "maxNewTokens": max_new,
            "rtf": round(total_ms / 1000 / seconds, 3),
            "roundTripMs": None,
            "roundTripNote": "not applicable: no worker boundary in the Python script",
            "cpuTimeMs": round(cpu_s * 1000, 1),
            "cpuCoresUsed": round(cpu_s / (total_ms / 1000), 2),
            "captureSampleRate": self.recorder.rate,
            "resampledTo16k": self.recorder.resampled,
            "memoryBefore": before,
            "memoryAfter": {"processRss": after["processRss"], "processUss": after["processUss"]},
            "memoryIncrease": {
                "processRss": delta(before["processRss"], after["processRss"]),
                "processUss": delta(before["processUss"], after["processUss"]),
            },
            "peakDuringInference": peak,
            "text": result["text"],
            "outcome": "transcribed" if result["text"] else "empty",
        }
        self.utterances.append(u)
        print(f"  {u['audioSec']} s audio, inference {u['inferenceMs']} ms, RTF {u['rtf']}: {u['text'] or '(empty)'}")

    def collect(self):
        while len(self.utterances) < self.args.utterances:
            n = len(self.utterances) + 1
            input(f"\nUtterance {n}/{self.args.utterances}: press Enter, then speak... ")
            audio = self.recorder.record()
            if audio.size < SAMPLE_RATE * 0.3:
                print("  recording too short, try again")
                continue
            self.run_utterance(n, audio)

    def storage(self):
        by_cat = {}
        for f in self.files:
            by_cat[f["category"]] = by_cat.get(f["category"], 0) + f["bytes"]
        downloaded = sum(f["bytes"] for f in self.files if f["downloadedThisRun"])
        return {
            "onDiskModelStore": {
                "status": "measured",
                "totalBytes": sum(f["bytes"] for f in self.files),
                "bytesByCategory": by_cat,
                "files": self.files,
                "method": "os.path.getsize of each file in the model directory",
            },
            "inMemoryParameters": {
                "status": "measured" if self.engine.parameter_count else "unsupported",
                "count": self.engine.parameter_count,
                "bytes": self.engine.parameter_bytes,
                "method": "sum of numel and numel * element_size over model.parameters()",
            },
            "transferred": {
                "status": "estimated",
                "bytes": downloaded,
                "method": "sum of on-disk sizes of files downloaded in this run; 0 when all files already existed. Wire-level overhead is not observable through hf_hub_download",
            },
        }

    def environment(self):
        torch = self.engine.torch
        return {
            "runtime": "python",
            "pythonVersion": platform.python_version(),
            "os": platform.platform(),
            "cpu": cpu_name(),
            "logicalCores": psutil.cpu_count(logical=True),
            "physicalCores": psutil.cpu_count(logical=False),
            "totalRamGB": round(psutil.virtual_memory().total / 1024**3, 1),
            "torchVersion": torch.__version__ if torch else None,
            "torchThreads": torch.get_num_threads() if torch else None,
            "transformersVersion": self.engine.transformers.__version__ if self.engine.transformers else None,
            "numpyVersion": np.__version__,
        }

    def report(self):
        summary = self.reporter.summarize(self.utterances, self.checkpoints, self.peaks)
        return {
            "schemaVersion": 1,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "environment": self.environment(),
            "limitations": LIMITATIONS,
            "sessions": [
                {
                    "id": 1,
                    "startedAt": self.started_at,
                    "mode": "cold" if self.cache_state and self.cache_state["verifiedEmptyBeforeLoad"] else "warm",
                    "memoryMode": "process_rss",
                    "cacheState": self.cache_state,
                    "config": {
                        "model": REPO,
                        "backend": "pytorch-cpu",
                        "dtype": "fp32",
                        "threads": self.args.threads,
                        "language": self.args.language,
                        "decoding": "model.generate greedy defaults, language and task fixed, max_new_tokens = max(8, ceil(6 * audio seconds))",
                    },
                    "init": {"stages": self.stages, "files": self.files},
                    "warmup": self.warmup,
                    "checkpoints": self.checkpoints,
                    "utterances": self.utterances,
                    "storage": self.storage(),
                    "summary": summary,
                }
            ],
        }

    def save(self):
        with open(self.args.out, "w") as f:
            json.dump(self.report(), f, indent=2, default=str)

    def run(self):
        self.recorder = Recorder(self.args.device)
        print("Loading model on CPU")
        self.load()
        print(f"Model ready in {self.stages['totalInitialization']['ms']} ms, warm-up {self.warmup['ms']} ms")
        try:
            self.collect()
        finally:
            self.checkpoint("after_all_tests")
            self.save()
        self.reporter.print_report(self.report())
        print(f"\nReport saved to {self.args.out}")


def parse():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--utterances", type=int, default=5)
    p.add_argument("--language", default="en")
    p.add_argument("--cold", action="store_true")
    p.add_argument("--no-network-check", action="store_true")
    p.add_argument("--device", type=int, default=None)
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--model-dir", default=os.path.join(here, "models", *REPO.split("/")))
    p.add_argument("--out", default=os.path.join(here, "whisper_tiny_bench_server_cpu.json"))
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