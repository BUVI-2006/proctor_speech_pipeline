"""Build an Excel benchmark report for EfficientAT dymn10_as.

Reads the saved benchmark JSON plus the AudioSet label table and eval manifest,
recomputes classification metrics from the saved predictions, and writes a
formatted .xlsx modelled on the reference Moonshine/Whisper workbook.

Usage:
    python export_excel.py
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Optional

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.data_source import StrRef
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "latest.json"
LABELS_CSV = ROOT / "assets" / "class_labels_indices.csv"
EVAL_CSV = ROOT / ".cache" / "audioset" / "eval_segments.csv"
META_CSV = ROOT / "samples" / "metadata.csv"
OUT = ROOT / "results" / "efficientat_dymn10_as_benchmark.xlsx"

THRESHOLD = 0.5

# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def load_label_maps() -> tuple[dict[str, str], dict[str, int]]:
    mid_to_label: dict[str, str] = {}
    label_to_index: dict[str, int] = {}
    with LABELS_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            mid_to_label[row["mid"].strip()] = row["display_name"].strip()
            label_to_index[row["display_name"].strip()] = int(row["index"])
    return mid_to_label, label_to_index


def load_eval_manifest() -> dict[tuple[str, float], list[str]]:
    """Map (youtube id, start second) -> AudioSet mid labels.

    The official CSV puts a space before each quoted field, so a plain
    csv.reader splits multi-label rows incorrectly. Split manually instead.
    """
    out: dict[tuple[str, float], list[str]] = {}
    with EVAL_CSV.open("r", encoding="utf-8", newline="") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [part.strip() for part in line.split(",")]
            ytid, start = parts[0], round(float(parts[1]), 3)
            raw = ",".join(parts[3:]).strip().strip('"')
            out[(ytid, start)] = [m.strip() for m in raw.split(",") if m.strip()]
    return out


def load_metadata() -> dict[str, dict[str, str]]:
    with META_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        return {row["file"]: row for row in csv.DictReader(fh)}


def classify() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    result = json.loads(RESULTS.read_text(encoding="utf-8"))
    mid_to_label, label_to_index = load_label_maps()
    manifest = load_eval_manifest()
    metadata = load_metadata()

    rows: list[dict[str, Any]] = []
    for sample in result["samples"]:
        meta = metadata[sample["file"]]
        key = (meta["ytid"].strip(), round(float(meta["start_s"]), 3))
        mids = manifest[key]
        gt_names = [mid_to_label.get(mid, mid) for mid in mids]
        gt_indices = {label_to_index[name] for name in gt_names if name in label_to_index}

        top5 = sample["top5"]
        order = [item["index"] for item in top5]
        predicted = {item["index"] for item in top5 if item["score"] >= THRESHOLD}

        tp = len(gt_indices & predicted)
        fp = len(predicted - gt_indices)
        fn = len(gt_indices - predicted)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        rows.append(
            {
                "clip": " · ".join(filter(None, [Path(sample["file"]).stem[:2], sample["ytid"]])),
                "ytid": sample["ytid"],
                "duration": sample["duration_s"],
                "gt_names": gt_names,
                "top1": sample["top1"],
                "top1_score": sample["top1_score"],
                "top5": [item["label"] for item in top5],
                "top5_scores": [item["score"] for item in top5],
                "top1_hit": int(order[0] in gt_indices),
                "top5_hit": int(any(i in gt_indices for i in order[:5])),
                "latency": sample["latency_ms_median"],
                "forward": sample["forward_ms_median"],
                "preprocess": sample["preprocess_ms_median"],
                "rtf": sample["rtf"],
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    n = len(rows)
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    precision_micro = tp / (tp + fp) if (tp + fp) else 0.0
    recall_micro = tp / (tp + fn) if (tp + fn) else 0.0
    summary = {
        "n": n,
        "top1_pct": 100.0 * sum(r["top1_hit"] for r in rows) / n,
        "top5_pct": 100.0 * sum(r["top5_hit"] for r in rows) / n,
        "f1_macro_pct": 100.0 * statistics.fmean(r["f1"] for r in rows),
        "precision_macro_pct": 100.0 * statistics.fmean(r["precision"] for r in rows),
        "recall_macro_pct": 100.0 * statistics.fmean(r["recall"] for r in rows),
        "precision_micro_pct": 100.0 * precision_micro,
        "recall_micro_pct": 100.0 * recall_micro,
        "f1_micro_pct": 100.0 * (2 * precision_micro * recall_micro / (precision_micro + recall_micro)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
    return result, rows, summary


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #

FONT_NAME = "Arial"
THIN = Side(style="thin", color="FFBFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
SECTION_FILL = PatternFill("solid", fgColor="FFDCE6F2")
HEADER_FILL = PatternFill("solid", fgColor="FF1F3A5F")
SUB_FILL = PatternFill("solid", fgColor="FFF2F2F2")
TOTAL_FILL = PatternFill("solid", fgColor="FFF7F9FC")
WHITE = "FFFFFFFF"


def style_range(ws, row: int, first_col: int, last_col: int, *, border=True) -> None:
    for col in range(first_col, last_col + 1):
        cell = ws.cell(row=row, column=col)
        cell.font = Font(name=FONT_NAME, size=10)
        if border:
            cell.border = BORDER
        cell.alignment = Alignment(vertical="top", wrap_text=True)


def section(ws, row: int, text: str) -> int:
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=19)
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = Font(name=FONT_NAME, size=11, bold=True)
    cell.fill = SECTION_FILL
    cell.alignment = Alignment(vertical="center")
    ws.row_dimensions[row].height = 20
    return row + 1


def table_header(ws, row: int, values: list[tuple[int, str, Optional[int]]]) -> None:
    """values = [(col, text, merge_to_col_or_None), ...]"""
    ws.row_dimensions[row].height = 27
    for col, text, merge_to in values:
        if merge_to:
            ws.merge_cells(start_row=row, start_column=col, end_row=row, end_column=merge_to)
            for c in range(col, merge_to + 1):
                ws.cell(row=row, column=c).border = BORDER
                ws.cell(row=row, column=c).fill = HEADER_FILL
        cell = ws.cell(row=row, column=col, value=text)
        cell.font = Font(name=FONT_NAME, size=10, bold=True, color=WHITE)
        cell.fill = HEADER_FILL
        cell.border = BORDER
        cell.alignment = Alignment(
            horizontal="left" if col == 1 else "center", vertical="center", wrap_text=True
        )


def kv_row(
    ws,
    row: int,
    label: str,
    value: Any,
    unit: str,
    note: str,
    *,
    number_format: Optional[str] = None,
    bold_label: bool = False,
) -> None:
    style_range(ws, row, 1, 19)
    ws.cell(row=row, column=1, value=label).font = Font(
        name=FONT_NAME, size=10, bold=bold_label
    )
    value_cell = ws.cell(row=row, column=2, value=value)
    value_cell.alignment = Alignment(horizontal="right", vertical="top", wrap_text=True)
    if number_format:
        value_cell.number_format = number_format
    ws.cell(row=row, column=3, value=unit).alignment = Alignment(
        horizontal="left", vertical="top", wrap_text=True
    )
    ws.merge_cells(start_row=row, start_column=4, end_row=row, end_column=19)
    for c in range(4, 20):
        ws.cell(row=row, column=c).border = BORDER
    ws.cell(row=row, column=4, value=note).alignment = Alignment(
        vertical="top", wrap_text=True
    )
    ws.row_dimensions[row].height = 28 if len(note) > 80 else 20


def sub_header(ws, row: int, text: str) -> int:
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=19)
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = Font(name=FONT_NAME, size=10, bold=True, italic=True)
    cell.fill = SUB_FILL
    for c in range(1, 20):
        ws.cell(row=row, column=c).fill = SUB_FILL
    return row + 1


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #


def build() -> Path:
    data, rows, summary = classify()
    cfg = data["config"]
    model = data["model"]
    env = data["environment"]
    metrics = data["metrics"]

    wb = Workbook()
    ws = wb.active
    ws.title = "EfficientAT dymn10_as"
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A4"

    widths = {
        "A": 26,
        "B": 13,
        "C": 9,
        "D": 36,
        "E": 24,
        "F": 48,
        "G": 10,
        "H": 10,
        "I": 10,
        "J": 11,
        "K": 11,
        "L": 12,
        "M": 8,
        "N": 10,
        "O": 10,
        "P": 10,
        "Q": 10,
        "R": 10,
        "S": 14,
    }
    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    pending: list[tuple[str, str]] = []

    # Title ----------------------------------------------------------------- #
    ws.merge_cells("A1:S1")
    title = ws["A1"]
    title.value = "EfficientAT dymn10_as benchmark: CPU (Python, PyTorch)"
    title.font = Font(name=FONT_NAME, size=14, bold=True)
    title.alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 24

    ws.merge_cells("A2:S2")
    subtitle = ws["A2"]
    subtitle.value = (
        "AudioSet evaluation, 20 clips x 10 s at 32 kHz mono, batch size 1, "
        "1 warm-up pass, 1 timed repeat. Headline metrics first; details below."
    )
    subtitle.font = Font(name=FONT_NAME, size=10, italic=True, color="FF404040")
    ws.row_dimensions[2].height = 18

    r = 4
    r = section(ws, r, "1. Key results (main metrics first)")
    table_header(
        ws,
        r,
        [
            (1, "Metric", None),
            (2, "Value", None),
            (3, "Unit", None),
            (4, "What it means / how it is computed", 19),
        ],
    )
    r += 1

    r = sub_header(ws, r, "Classification quality")
    classify_rows: dict[str, int] = {}
    classify_specs = [
        (
            "top1",
            "Top-1 accuracy",
            "Share of clips whose single highest-scoring AudioSet label is one of the clip's ground-truth labels.",
            "0.00",
        ),
        (
            "top5",
            "Top-5 accuracy",
            "Share of clips with at least one ground-truth label among the five highest-scoring predictions.",
            "0.00",
        ),
        (
            "f1_macro",
            "Multilabel F1 score, macro",
            "F1 at threshold 0.5 averaged over the 20 clips (each clip weighted equally).",
            "0.00",
        ),
        (
            "f1_micro",
            "Multilabel F1 score, micro",
            "F1 at threshold 0.5 pooled over all label decisions (dominated by the most frequent labels).",
            "0.00",
        ),
        (
            "precision_macro",
            "Precision, macro",
            "Mean per-clip precision of labels scoring >= 0.5.",
            "0.00",
        ),
        (
            "recall_macro",
            "Recall, macro",
            "Mean per-clip recall of the ground-truth labels.",
            "0.00",
        ),
        (
            "precision_micro",
            "Precision, micro",
            "Total true positives / total predicted positives across all clips.",
            "0.00",
        ),
        (
            "recall_micro",
            "Recall, micro",
            "Total true positives / total ground-truth positives across all clips.",
            "0.00",
        ),
    ]
    for key, label, note, fmt in classify_specs:
        classify_rows[key] = r
        kv_row(ws, r, label, None, "%", note, number_format=fmt)
        pending.append((f"B{r}", key))
        r += 1

    for key, label in [
        ("tp", "True positives"),
        ("fp", "False positives"),
        ("fn", "False negatives"),
    ]:
        classify_rows[key] = r
        kv_row(ws, r, label, None, "count", "Label-level counts at threshold 0.5, pooled over the 20 clips.", number_format="0")
        pending.append((f"B{r}", key))
        r += 1

    r = sub_header(ws, r, "Latency and throughput (single clip at a time)")
    lat_rows: dict[str, int] = {}
    latency_specs = [
        ("lat_mean", "Average latency", "ms", "Mean of the 20 per-clip median latencies.", "0.00"),
        ("lat_median", "Median latency", "ms", "Median of the 20 per-clip median latencies.", "0.00"),
        ("lat_p95", "P95 latency", "ms", "95th percentile across clips (linear interpolation); worst-case tail for interactive use.", "0.00"),
        ("lat_min", "Minimum latency", "ms", "Fastest clip.", "0.00"),
        ("lat_max", "Maximum latency", "ms", "Slowest clip.", "0.00"),
        ("lat_std", "Latency standard deviation", "ms", "Sample standard deviation across the 20 clips.", "0.00"),
    ]
    for key, label, unit, note, fmt in latency_specs:
        lat_rows[key] = r
        kv_row(ws, r, label, None, unit, note, number_format=fmt)
        pending.append((f"B{r}", key))
        r += 1

    kv_row(
        ws, r, "Real-time factor (RTF)", metrics["rtf"]["mean"], "-",
        "Mean latency divided by the 10 s clip duration. Below 1.0 is faster than real time.", number_format="0.00000",
    )
    r += 1
    kv_row(
        ws, r, "Throughput", metrics["throughput_samples_per_sec"], "clips/s",
        "Measured clips per second of wall time, including Python loop overhead between runs.", number_format="0.000",
    )
    r += 1
    kv_row(
        ws, r, "Total measured wall time", metrics["total_wall_time_s"], "s",
        "Wall time of the 20 timed inferences; excludes model load and warm-up.", number_format="0.000",
    )
    r += 1
    kv_row(
        ws, r, "Audio processed", metrics["total_audio_processed_s"], "s",
        "20 clips x 10 s. Divide by wall time to sanity-check RTF.", number_format="0.0",
    )
    r += 1

    r = sub_header(ws, r, "Footprint and resources")
    footprint_specs = [
        ("Model load time", model["model_load_ms"], "ms", "Lazy import of EfficientAT model/preprocess code, checkpoint deserialisation, device move and eval(); excludes the first torch import.", "0.00"),
        ("Model parameters", model["num_parameters"], "count", "Sum of numel over all parameters (all trainable in this inference setup).", "#,##0"),
        ("Parameter tensor size", model["param_size_mb"], "MB", "In-memory fp32 parameter footprint (count x 4 bytes).", "0.00"),
        ("Checkpoint file size", model["checkpoint_size_mb"], "MB", "dymn10_as.pt on disk.", "0.00"),
        ("Peak process RAM", metrics["peak_ram_mb"], "MB", "Maximum process RSS observed around inference (whole Python process, not model-only).", "0.00"),
        ("Peak GPU VRAM, allocated", metrics["peak_vram_allocated_mb"], "MB", "Not applicable: the run used CPU. Would come from torch.cuda.max_memory_allocated on a GPU run.", "0.00"),
        ("GPU memory used, peak", metrics["gpu_memory_used_peak_mb"], "MB", "Not applicable: no NVIDIA device was sampled.", "0.00"),
        ("CPU utilisation, system", metrics["cpu_utilization_pct"], "%", "Whole-machine CPU use during the timed loop (psutil).", "0.00"),
        ("CPU utilisation, process", metrics["process_cpu_utilization_pct"], "% of one core", "Benchmark process only; 129.2% means about 1.29 logical cores busy.", "0.00"),
    ]
    for label, value, unit, note, fmt in footprint_specs:
        kv_row(ws, r, label, value if value is not None else "n/a", unit, note, number_format=fmt)
        r += 1

    r += 2

    # 2. Test setup --------------------------------------------------------- #
    r = section(ws, r, "2. Test setup")
    table_header(ws, r, [(1, "Item", None), (2, "Value", 19)])
    r += 1
    setup = [
        ("Model", "EfficientAT dymn10_as (width 1.0, fp32, PyTorch CPU) with the pretrained AudioSet classification head"),
        ("Checkpoint", "resources/dymn10_as.pt (42,498,109 bytes), loaded from local disk; no download during the run"),
        ("Task", "Multi-label audio tagging over 527 AudioSet classes (sigmoid outputs, no softmax across classes)"),
        ("Machine", f"{env['cpu']}, {env['cpu_count_physical']} physical / {env['cpu_count']} logical cores, Windows-10-10.0.26300"),
        ("Software", f"Python {env['python']}, PyTorch {env['torch']}, NumPy / librosa / psutil"),
        ("Threads", f"{model['threads']} PyTorch threads (torch.set_num_threads)"),
        ("Device", f"{model['device']} ({model['dtype']})"),
        ("Data source", "20 AudioSet eval clips listed in samples/metadata.csv, obtained with download_audioset.py from the official eval_segments manifest"),
        ("Ground truth", "AudioSet eval_segments.csv mids resolved to display names; clips may have several positive labels"),
        ("Clip preparation", "Decoded and resampled once to 32 kHz mono, padded or truncated to exactly 10.0 s (librosa.load sr=32000)"),
        ("Input features", f"{cfg['n_mels']} log-mel bins, window {cfg['window_size']} samples, hop {cfg['hop_size']} samples, 32 kHz"),
        ("Batch size", f"{cfg['batch_size']} clip per forward pass"),
        ("Timed repeats", f"{cfg['repeats']} per clip after {cfg['warmup_passes']} warm-up pass over all clips"),
        ("Scoring threshold", f"{cfg['threshold']:.2f} for multilabel precision / recall / F1"),
        ("Timing boundary", "Host-to-device copy + log-mel preprocessing + CNN forward. Audio decode/resample happens once before timing and is excluded"),
    ]
    for label, value in setup:
        style_range(ws, r, 1, 19)
        ws.cell(row=r, column=1, value=label).font = Font(name=FONT_NAME, size=10, bold=True)
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=19)
        for c in range(2, 20):
            ws.cell(row=r, column=c).border = BORDER
        ws.cell(row=r, column=2, value=value).alignment = Alignment(vertical="top", wrap_text=True)
        ws.row_dimensions[r].height = 30 if len(value) > 95 else 20
        r += 1

    r += 2

    # 3. Initialization ----------------------------------------------------- #
    r = section(ws, r, "3. Model initialization and warm-up")
    table_header(
        ws,
        r,
        [
            (1, "Stage", None),
            (2, "Time (ms)", None),
            (3, "Status", None),
            (4, "How it was measured", 19),
        ],
    )
    r += 1
    init_rows = [
        ("Total model load (until model ready)", model["model_load_ms"], "measured", "time.perf_counter() around load_model(): lazy EfficientAT imports, checkpoint deserialisation, model + log-mel construction, .to(device), eval().", "0.0"),
        ("Checkpoint retrieval", "n/a", "not applicable", "The checkpoint was already on disk; no network transfer is included.", None),
        ("Runtime import (EfficientAT modules)", None, "included in total", "importlib.import_module of models.dymn.model and models.preprocess happens inside the timed block.", None),
        ("Model instantiation and weight load", None, "included in total", "get_model(..., pretrained_name='dymn10_as') inside the timed block.", None),
        ("Log-mel front-end construction", None, "included in total", "AugmentMelSTFT (128 mels, 32 kHz) built and moved to the device inside the timed block.", None),
        ("Device move and eval()", None, "included in total", "model.to(device), mel.to(device), model.eval(), mel.eval().", None),
        ("Warm-up (1 pass over 20 clips)", None, "excluded from metrics", "Runs before the sampler and wall clock start; discarded so the first-call allocator/JIT cost does not inflate latency.", None),
    ]
    for label, value, status, note, fmt in init_rows:
        style_range(ws, r, 1, 19)
        ws.cell(row=r, column=1, value=label).font = Font(name=FONT_NAME, size=10)
        vcell = ws.cell(row=r, column=2, value=value if value is not None else "included")
        vcell.alignment = Alignment(horizontal="right", vertical="top")
        if fmt and value is not None:
            vcell.number_format = fmt
        ws.cell(row=r, column=3, value=status).alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
        ws.merge_cells(start_row=r, start_column=4, end_row=r, end_column=19)
        for c in range(4, 20):
            ws.cell(row=r, column=c).border = BORDER
        ws.cell(row=r, column=4, value=note).alignment = Alignment(vertical="top", wrap_text=True)
        ws.row_dimensions[r].height = 32 if len(note) > 95 else 20
        r += 1

    r += 2

    # 4. Storage ------------------------------------------------------------ #
    r = section(ws, r, "4. Model storage size")
    table_header(
        ws,
        r,
        [
            (1, "Item", None),
            (2, "Category", None),
            (3, "Size (bytes)", None),
            (4, "Size (MB)", None),
            (5, "Note", 19),
        ],
    )
    r += 1
    checkpoint_bytes = 42_498_109
    labels_bytes = 14_675
    storage = [
        ("dymn10_as.pt", "model weights (fp32)", checkpoint_bytes, "Pretrained AudioSet checkpoint; the only model artefact loaded."),
        ("class_labels_indices.csv", "label table", labels_bytes, "527 AudioSet mids and display names, used for scoring and reporting."),
    ]
    first_storage = r
    for name, category, size, note in storage:
        style_range(ws, r, 1, 19)
        ws.cell(row=r, column=1, value=name)
        ws.cell(row=r, column=2, value=category)
        ws.cell(row=r, column=3, value=size).number_format = "#,##0"
        ws.cell(row=r, column=4, value=f"=C{r}/1048576").number_format = "0.00"
        ws.merge_cells(start_row=r, start_column=5, end_row=r, end_column=19)
        for c in range(5, 20):
            ws.cell(row=r, column=c).border = BORDER
        ws.cell(row=r, column=5, value=note)
        r += 1
    last_storage = r - 1
    style_range(ws, r, 1, 19)
    ws.cell(row=r, column=1, value="Total model and label table").font = Font(name=FONT_NAME, size=10, bold=True)
    ws.cell(row=r, column=3, value=f"=SUM(C{first_storage}:C{last_storage})").number_format = "#,##0"
    ws.cell(row=r, column=4, value=f"=C{r}/1048576").number_format = "0.00"
    ws.merge_cells(start_row=r, start_column=5, end_row=r, end_column=19)
    for c in range(1, 20):
        ws.cell(row=r, column=c).fill = TOTAL_FILL
        ws.cell(row=r, column=c).border = BORDER
    ws.cell(row=r, column=5, value="Does not include the Python/PyTorch runtime or librosa/NumPy dependencies.")
    r += 1

    style_range(ws, r, 1, 19)
    ws.cell(row=r, column=1, value="Parameters in memory").font = Font(name=FONT_NAME, size=10, bold=True)
    ws.cell(row=r, column=3, value=model["num_parameters"]).number_format = "#,##0"
    ws.cell(row=r, column=4, value=f"=C{r}/1000000").number_format = "0.00"
    ws.merge_cells(start_row=r, start_column=5, end_row=r, end_column=19)
    for c in range(1, 20):
        ws.cell(row=r, column=c).border = BORDER
    ws.cell(row=r, column=5, value="Parameters x 4 bytes in fp32 = 40.24 MB, which is slightly smaller than the serialised file.")
    r += 1

    r += 2

    # 5. Resources ---------------------------------------------------------- #
    r = section(ws, r, "5. Runtime resources and utilization")
    table_header(
        ws,
        r,
        [
            (1, "Checkpoint", None),
            (2, "Value", None),
            (3, "Unit", None),
            (4, "Note", 19),
        ],
    )
    r += 1
    resource_rows = [
        ("Baseline process RSS before timed loop", metrics["baseline_rss_mb"], "MB", "After model load and warm-up; before the sampler starts.", "0.00"),
        ("Process RSS after all clips", metrics["rss_after_mb"], "MB", "Whole Python process, including interpreter, torch and tensors.", "0.00"),
        ("RSS change during inference", metrics["ram_delta_mb"], "MB", "Small because the model and buffers are already resident; clips are processed one at a time.", "0.00"),
        ("Peak observed process RSS", metrics["peak_ram_mb"], "MB", "Maximum of baseline, post-run RSS and the 50 ms sampler peak.", "0.00"),
        ("Peak GPU VRAM, allocated", metrics["peak_vram_allocated_mb"], "MB", "Not applicable on this CPU run.", "0.00"),
        ("Peak GPU VRAM, reserved", metrics["peak_vram_reserved_mb"], "MB", "Not applicable on this CPU run.", "0.00"),
        ("GPU utilization", metrics["gpu_utilization_pct"], "%", "Not applicable: no GPU device in this run.", "0.00"),
        ("GPU memory used, peak", metrics["gpu_memory_used_peak_mb"], "MB", "Not applicable: NVML sampling skipped.", "0.00"),
        ("System CPU utilization", metrics["cpu_utilization_pct"], "%", "Whole machine during inference.", "0.00"),
        ("Process CPU utilization", metrics["process_cpu_utilization_pct"], "% of one core", "Approximately 1.29 of 20 logical cores; inference is single-stream.", "0.00"),
        ("Sampling interval", 50, "ms", "ResourceSampler polls RSS / CPU / GPU at this interval.", "0"),
    ]
    for label, value, unit, note, fmt in resource_rows:
        kv_row(ws, r, label, value if value is not None else "n/a", unit, note, number_format=fmt)
        r += 1

    r += 2

    # 6. Per-clip ----------------------------------------------------------- #
    r = section(ws, r, "6. Per-clip results (accuracy and F1 are computed from these rows)")
    table_header(
        ws,
        r,
        [
            (1, "Clip", None),
            (2, "Duration (s)", None),
            (3, "Ground-truth labels", None),
            (4, "Top-1 prediction", None),
            (5, "Top-5 predictions", None),
            (6, "Top-1 score", None),
            (7, "Top-1 hit", None),
            (8, "Top-5 hit", None),
            (9, "Latency (ms)", None),
            (10, "Forward (ms)", None),
            (11, "Preprocess (ms)", None),
            (12, "RTF", None),
            (13, "Precision", None),
            (14, "Recall", None),
            (15, "F1", None),
            (16, "TP", None),
            (17, "FP", None),
            (18, "FN", None),
            (19, "ytid", None),
        ],
    )
    header_row = r
    r += 1
    clip_first = r
    for row in rows:
        style_range(ws, r, 1, 19)
        ws.cell(row=r, column=1, value=row["clip"])
        ws.cell(row=r, column=2, value=row["duration"]).number_format = "0.000"
        ws.cell(row=r, column=3, value=" / ".join(row["gt_names"]))
        ws.cell(row=r, column=4, value=row["top1"])
        ws.cell(row=r, column=5, value=" · ".join(row["top5"]))
        ws.cell(row=r, column=6, value=row["top1_score"]).number_format = "0.000"
        hit_fmt = '"yes";"yes";"no"'
        ws.cell(row=r, column=7, value=row["top1_hit"]).number_format = hit_fmt
        ws.cell(row=r, column=8, value=row["top5_hit"]).number_format = hit_fmt
        ws.cell(row=r, column=9, value=row["latency"]).number_format = "#,##0.0"
        ws.cell(row=r, column=10, value=row["forward"]).number_format = "#,##0.0"
        ws.cell(row=r, column=11, value=row["preprocess"]).number_format = "#,##0.0"
        ws.cell(row=r, column=12, value=row["rtf"]).number_format = "0.0000"
        ws.cell(row=r, column=13, value=row["precision"]).number_format = "0.00"
        ws.cell(row=r, column=14, value=row["recall"]).number_format = "0.00"
        ws.cell(row=r, column=15, value=row["f1"]).number_format = "0.00"
        ws.cell(row=r, column=16, value=row["tp"]).number_format = "0"
        ws.cell(row=r, column=17, value=row["fp"]).number_format = "0"
        ws.cell(row=r, column=18, value=row["fn"]).number_format = "0"
        ws.cell(row=r, column=19, value=row["ytid"])
        for c in (1, 3, 4, 5, 19):
            ws.cell(row=r, column=c).alignment = Alignment(vertical="top", wrap_text=True)
        ws.row_dimensions[r].height = 30
        r += 1
    clip_last = r - 1

    for col in ("P", "Q", "R", "S"):
        ws.column_dimensions[col].hidden = True

    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=19)
    note = ws.cell(
        row=r,
        column=1,
        value=(
            "Hit columns are 1/0 and display as yes/no. A clip is a hit in Top-1/Top-5 when any of its ground-truth "
            "labels appears at that rank. P/R/F1 use every label scoring >= 0.5 (all such labels fell inside the saved Top-5). "
            "TP/FP/FN columns are hidden and feed the micro averages."
        ),
    )
    note.font = Font(name=FONT_NAME, size=9, italic=True, color="FF595959")
    note.alignment = Alignment(vertical="top", wrap_text=True)
    ws.row_dimensions[r].height = 30
    r += 1

    # Resolve deferred summary formulas now that clip rows are known.
    formula_map = {
        "top1": f"=100*AVERAGE(G{clip_first}:G{clip_last})",
        "top5": f"=100*AVERAGE(H{clip_first}:H{clip_last})",
        "f1_macro": f"=100*AVERAGE(O{clip_first}:O{clip_last})",
        "precision_macro": f"=100*AVERAGE(M{clip_first}:M{clip_last})",
        "recall_macro": f"=100*AVERAGE(N{clip_first}:N{clip_last})",
        "precision_micro": f"=100*SUM(P{clip_first}:P{clip_last})/(SUM(P{clip_first}:P{clip_last})+SUM(Q{clip_first}:Q{clip_last}))",
        "recall_micro": f"=100*SUM(P{clip_first}:P{clip_last})/(SUM(P{clip_first}:P{clip_last})+SUM(R{clip_first}:R{clip_last}))",
        "f1_micro": None,  # filled below
        "tp": f"=SUM(P{clip_first}:P{clip_last})",
        "fp": f"=SUM(Q{clip_first}:Q{clip_last})",
        "fn": f"=SUM(R{clip_first}:R{clip_last})",
        "lat_mean": f"=AVERAGE(I{clip_first}:I{clip_last})",
        "lat_median": f"=MEDIAN(I{clip_first}:I{clip_last})",
        "lat_p95": f"=PERCENTILE(I{clip_first}:I{clip_last},0.95)",
        "lat_min": f"=MIN(I{clip_first}:I{clip_last})",
        "lat_max": f"=MAX(I{clip_first}:I{clip_last})",
        "lat_std": f"=STDEV(I{clip_first}:I{clip_last})",
    }
    pm = classify_rows["precision_micro"]
    rm = classify_rows["recall_micro"]
    formula_map["f1_micro"] = f"=2*B{pm}*B{rm}/(B{pm}+B{rm})"

    for coordinate, key in pending:
        ws[coordinate] = formula_map[key]

    r += 1

    # 7. Charts ------------------------------------------------------------- #
    r = section(ws, r, "7. Charts")
    charts_row = r

    def make_chart(title: str, col: int, y_title: str) -> BarChart:
        chart = BarChart()
        chart.type = "col"
        chart.style = 10
        chart.title = title
        chart.y_axis.title = y_title
        chart.x_axis.title = "Clip (YouTube ID)"
        chart.legend = None
        data_ref = Reference(ws, min_col=col, min_row=header_row, max_row=clip_last)
        cats = Reference(ws, min_col=19, min_row=clip_first, max_row=clip_last)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats)
        # Force a text category axis so the YouTube IDs render instead of 0..19.
        chart.series[0].cat.numRef = None
        chart.series[0].cat.strRef = StrRef(
            f"'{ws.title}'!$S${clip_first}:$S${clip_last}"
        )
        chart.width = 15
        chart.height = 7.5
        chart.gapWidth = 40
        return chart

    ws.add_chart(make_chart("Latency per clip (ms)", 9, "Latency (ms)"), f"A{charts_row}")
    ws.add_chart(make_chart("Real-time factor per clip (lower is better)", 12, "RTF"), f"E{charts_row}")
    ws.add_chart(make_chart("Multilabel F1 per clip (threshold 0.5)", 15, "F1"), f"J{charts_row}")

    r = charts_row + 17

    # 8. Notes -------------------------------------------------------------- #
    r = section(ws, r, "8. Notes and limits of this run")
    table_header(ws, r, [(1, "Note", 19)])
    r += 1
    notes = [
        "Accuracy and F1 were recomputed after the run from the saved Top-5 predictions, because samples/metadata.csv stored quoted mids (e.g. \"/m/07ptfmf\") that the benchmark's label mapper did not resolve. As a result, results/latest.json reports labeled_sample_count = 0 and null accuracy/F1, while this workbook reports the correct values against the official AudioSet eval manifest. The predictions, latencies and all other JSON metrics are unchanged.",
        "Ground truth comes from .cache/audioset/eval_segments.csv, not from the single first label kept in samples/metadata.csv. AudioSet eval clips often carry several positive labels (for example Music + Ska), so multilabel metrics are the fair comparison; Top-1 is a stricter, less forgiving view.",
        "Only 20 clips from a single run were evaluated. The 95% confidence interval on a 75% Top-1 accuracy with n=20 is roughly +/- 19 percentage points, so treat this as a smoke test of the pipeline, not a benchmark-grade AudioSet score.",
        "Multilabel precision/recall/F1 use a fixed 0.5 sigmoid threshold. AudioSet is class-imbalanced, so macro and micro scores differ substantially; adjusting the threshold trades precision for recall. Only the saved Top-5 scores per clip were available offline; every score above 0.5 happened to fall inside that Top-5, so the counts are complete for this run.",
        "Latency is host-to-device copy + log-mel preprocessing + CNN forward for one 10 s clip at batch size 1. Audio decode and resampling are done once before timing and are excluded; a production pipeline would include them.",
        "Only one timed repeat per clip was used (repeats = 1), after one warm-up pass over all clips. A single run is noisier than the recommended 3-5 repeats; per-clip latency is therefore a single measurement, and the P95 is estimated from just 20 points.",
        "RTF = per-clip latency / 10 s. The aggregate RTF of 0.0279 means the model needs about 28 ms of compute per second of audio on this CPU.",
        "Throughput is measured clips per second of wall time (3.575), including Python loop overhead between inferences. It is not the same as batch throughput; batching would raise it but change the latency definition.",
        "Peak RAM is the RSS of the whole Python process (interpreter, PyTorch, NumPy, model, buffers), sampled every 50 ms. It is not model-only memory and spikes shorter than 50 ms can be missed. The process baseline is already about 540 MB before inference.",
        "No GPU was used, so VRAM and GPU utilisation are reported as n/a. On a CUDA run the same code records torch.cuda.max_memory_allocated/reserved and NVML utilisation.",
        "Model load time (4.39 s) includes the lazy import of the EfficientAT model and preprocessing modules plus checkpoint deserialisation and the device move. The very first import of torch at process start is outside this figure, so the first cold start of the whole process is longer.",
        "The checkpoint is fp32 and has 10.55 M parameters (40.24 MB in memory, 42.50 MB on disk). It ran with 14 PyTorch threads on a 14-physical-core / 20-logical-core CPU; process CPU use was about 1.29 cores, so the workload is effectively single-stream.",
        "The 20 clips were chosen from the official eval manifest and downloaded with yt-dlp; YouTube availability can change over time, so a re-download may not reproduce exactly the same files.",
    ]
    for text in notes:
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=19)
        cell = ws.cell(row=r, column=1, value=text)
        cell.font = Font(name=FONT_NAME, size=10)
        cell.alignment = Alignment(vertical="top", wrap_text=True)
        cell.border = BORDER
        ws.row_dimensions[r].height = 42 if len(text) > 220 else 30
        r += 1

    # Page setup ------------------------------------------------------------ #
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = "1:1"

    wb.calculation.fullCalcOnLoad = True

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)

    print(f"Wrote {OUT}")
    print(
        "Top-1 {:.2f}% | Top-5 {:.2f}% | F1 macro {:.2f}% | F1 micro {:.2f}% | "
        "latency mean {:.1f} ms | RTF {:.5f}".format(
            summary["top1_pct"],
            summary["top5_pct"],
            summary["f1_macro_pct"],
            summary["f1_micro_pct"],
            statistics.fmean(r["latency"] for r in rows),
            cfg and metrics["rtf"]["mean"],
        )
    )
    return OUT


if __name__ == "__main__":
    build()
