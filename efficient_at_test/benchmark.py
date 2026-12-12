"""Command-line benchmark for EfficientAT dymn10_as on prepared AudioSet clips.

Examples
--------
    python benchmark.py --device auto
    python benchmark.py --device cuda --repeats 5 --warmup 2
    python benchmark.py --download-model   # cache weights, measure load time
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from efficientat_bench import (
    DEFAULT_CLIP_SECONDS,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SAMPLES_DIR,
    MODEL_NAME,
    BenchmarkEngine,
    read_samples,
    save_results,
)


def _fmt(value, digits: int = 3, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "cuda:0", "cuda:1"]
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--clip-seconds", type=float, default=DEFAULT_CLIP_SECONDS)
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (optional).")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Only load/cache dymn10_as and print model info; runs no audio.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    engine = BenchmarkEngine(
        device=args.device,
        clip_seconds=args.clip_seconds,
        threads=args.threads,
    )

    if args.download_model:
        print(f"Loading {MODEL_NAME} (downloads weights on first run)...")
        load_ms = engine.load_model(verbose=args.verbose)
        info = engine.model_info()
        print(f"Loaded in {load_ms:.1f} ms on {info['device']}")
        print(json.dumps(info, indent=2))
        return 0

    try:
        samples = read_samples(
            args.samples_dir,
            labels=engine.labels,
            mid_to_label=engine.mid_to_label,
            limit=args.limit,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR reading samples: {exc}", file=sys.stderr)
        return 2

    if not samples:
        print(
            f"No usable samples found in {args.samples_dir}.\n"
            "Run: python download_samples.py --target 20",
            file=sys.stderr,
        )
        return 2
    if len(samples) != 20:
        print(
            f"WARNING: expected 20 samples, found {len(samples)}.",
            file=sys.stderr,
        )

    def progress(index: int, total: int, row: dict) -> None:
        print(
            f"[{index:02d}/{total}] {row['name']} | "
            f"{row['latency_ms_median']:.2f} ms | "
            f"top1={row['top1']} ({row['top1_score']:.3f})"
        )

    print(f"Loading {MODEL_NAME} on {engine.device} ...")
    result = engine.run_benchmark(
        samples,
        repeats=args.repeats,
        warmup=args.warmup,
        threshold=args.threshold,
        progress=progress,
    )

    metrics = result["metrics"]
    model = result["model"]
    lat = metrics["latency_ms"]
    fwd = metrics["forward_ms"]
    pre = metrics["preprocess_ms"]
    ml = metrics["multilabel"]

    print("\n" + "=" * 72)
    print(f"EfficientAT {MODEL_NAME} - AudioSet benchmark")
    print("=" * 72)
    print(
        f"Device: {model['device']} | dtype: {model['dtype']} | "
        f"params: {model['num_parameters']:,} | "
        f"checkpoint: {_fmt(model.get('checkpoint_size_mb'), 2, ' MB')}"
    )
    if model.get("gpu_name"):
        print(f"GPU: {model['gpu_name']} ({_fmt(model.get('gpu_total_vram_mb'), 0, ' MB')})")
    print(f"Model load time: {model['model_load_ms']:.1f} ms (includes first-run download)")
    print(
        f"Samples: {len(result['samples'])} "
        f"({metrics['labeled_samples']} labelled) | repeats: {args.repeats} | "
        f"threshold: {args.threshold:.2f}"
    )
    print()
    print(
        f"Latency (preprocess+forward): mean {_fmt(lat['mean'], 2)} ms | "
        f"median {_fmt(lat['median'], 2)} ms | P95 {_fmt(lat['p95'], 2)} ms"
    )
    print(
        f"  forward: {_fmt(fwd['mean'], 2)} ms mean | "
        f"preprocess: {_fmt(pre['mean'], 2)} ms mean"
    )
    print(
        f"Throughput: {_fmt(metrics['throughput_samples_per_sec'], 2)} samples/s | "
        f"RTF: {_fmt(metrics['rtf']['aggregate'], 6)} "
        f"(mean {_fmt(metrics['rtf']['mean'], 6)})"
    )
    print(
        f"RAM: peak {_fmt(metrics['peak_ram_mb'], 1, ' MB')} | "
        f"process lifetime peak {_fmt(metrics['process_peak_ram_mb'], 1, ' MB')}"
    )
    if metrics.get("peak_vram_allocated_mb") is not None:
        print(
            f"VRAM: peak allocated {_fmt(metrics['peak_vram_allocated_mb'], 1, ' MB')} | "
            f"reserved {_fmt(metrics['peak_vram_reserved_mb'], 1, ' MB')}"
        )
    print(
        f"Utilization: CPU {_fmt(metrics.get('cpu_utilization_pct'), 1, '%')} | "
        f"process CPU {_fmt(metrics.get('process_cpu_utilization_pct'), 1, '%')} | "
        f"GPU {_fmt(metrics.get('gpu_utilization_pct'), 1, '%')}"
    )
    print()
    print(
        f"Top-1 accuracy (hit in GT set): {_fmt(metrics['top1_accuracy'], 4)} | "
        f"Top-5: {_fmt(metrics['top5_accuracy'], 4)}"
    )
    print(
        f"Multi-label @ {args.threshold:.2f}: "
        f"P {_fmt(ml['precision_macro'], 4)} / R {_fmt(ml['recall_macro'], 4)} / "
        f"F1 {_fmt(ml['f1_macro'], 4)} (macro) | "
        f"micro F1 {_fmt(ml['f1_micro'], 4)}"
    )
    print(
        f"Total wall time: {_fmt(metrics['total_wall_time_s'], 2)} s | "
        f"audio processed: {_fmt(metrics['total_audio_processed_s'], 1)} s"
    )

    if not args.no_save:
        paths = save_results(result, args.output_dir)
        print("\nSaved:")
        for key, path in paths.items():
            print(f"  {key}: {path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
