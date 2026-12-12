"""Download 20 AudioSet evaluation clips and prepare 32 kHz mono WAVs.

AudioSet audio itself is hosted on YouTube.  This script:
  1. downloads Google's public eval manifest + label ontology,
  2. picks candidates (deterministically seeded, or IDs you provide),
  3. downloads only the labelled 10-second segment with yt-dlp,
  4. converts it to 32 kHz mono PCM WAV with ffmpeg,
  5. writes ``samples/metadata.csv`` with the AudioSet ground-truth labels.

Requirements: ``yt-dlp`` (in requirements.txt) and ``ffmpeg`` on PATH.
No audio is downloaded automatically; you must run this script yourself.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import random
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLES_DIR = ROOT / "samples"
ASSETS_DIR = ROOT / "assets"
LABELS_CSV = ASSETS_DIR / "class_labels_indices.csv"
CACHE_DIR = ROOT / ".cache" / "audioset"

EVAL_CSV_URL = (
    "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/eval_segments.csv"
)
LABELS_CSV_URL = (
    "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
)


def download_if_missing(path: Path, url: str) -> None:
    if path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n  -> {path}")
    request = urllib.request.Request(url, headers={"User-Agent": "efficientat-bench/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    path.write_bytes(data)


def load_label_map() -> dict[str, str]:
    if not LABELS_CSV.is_file():
        download_if_missing(LABELS_CSV, LABELS_CSV_URL)
    mid_to_label: dict[str, str] = {}
    with LABELS_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            mid_to_label[row["mid"].strip()] = row["display_name"].strip()
    return mid_to_label


def load_eval_rows(path: Path) -> list[dict[str, Any]]:
    """Parse Google's eval_segments.csv (comment header + quoted labels)."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        header: Optional[list[str]] = None
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                if "YTID" in stripped and header is None:
                    header = [c.strip() for c in stripped.lstrip("# ").split(",")]
                continue
            if header is None:
                header = ["YTID", "start_seconds", "end_seconds", "positive_labels"]
            fields = next(csv.reader([stripped]))
            if len(fields) < 4:
                continue
            record = dict(zip(header, fields))
            try:
                start = float(record["start_seconds"])
                end = float(record["end_seconds"])
            except (KeyError, TypeError, ValueError):
                continue
            labels_raw = record.get("positive_labels", "").strip()
            mids = [m.strip() for m in labels_raw.split(",") if m.strip()]
            if not mids or end <= start:
                continue
            rows.append(
                {
                    "ytid": record.get("YTID", "").strip(),
                    "start": start,
                    "end": end,
                    "mids": mids,
                }
            )
    return rows


def check_tools() -> tuple[str, bool]:
    ffmpeg = shutil.which("ffmpeg")
    has_ytdlp = importlib.util.find_spec("yt_dlp") is not None
    if not has_ytdlp:
        print(
            "ERROR: yt-dlp is not installed. Run: pip install -U yt-dlp",
            file=sys.stderr,
        )
    if not ffmpeg:
        print(
            "ERROR: ffmpeg is not on PATH. Install it (e.g. winget install Gyan.FFmpeg) "
            "and reopen the terminal.",
            file=sys.stderr,
        )
    if not has_ytdlp or not ffmpeg:
        raise SystemExit(2)
    return ffmpeg, has_ytdlp


def download_clip(
    *,
    row: dict[str, Any],
    destination: Path,
    ffmpeg: str,
    timeout_s: int,
    cookies: Optional[str],
    cookies_from_browser: Optional[str],
) -> None:
    ytid = row["ytid"]
    url = f"https://www.youtube.com/watch?v={ytid}"
    section = f"*{row['start']:.3f}-{row['end']:.3f}"

    with tempfile.TemporaryDirectory(prefix="audioset_") as tmp:
        tmpdir = Path(tmp)
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-playlist",
            "--no-warnings",
            "--no-progress",
            "--quiet",
            "--force-keyframes-at-cuts",
            "--download-sections",
            section,
            "-f",
            "bestaudio/best",
            "-o",
            str(tmpdir / f"{ytid}.%(ext)s"),
            url,
        ]
        if cookies:
            cmd[4:4] = ["--cookies", cookies]
        if cookies_from_browser:
            cmd[4:4] = ["--cookies-from-browser", cookies_from_browser]

        subprocess.run(cmd, check=True, timeout=timeout_s)

        candidates = [
            p
            for p in tmpdir.iterdir()
            if p.is_file() and p.suffix.lower() not in {".part", ".ytdl", ".json"}
        ]
        if not candidates:
            raise RuntimeError("yt-dlp produced no audio file")
        source = max(candidates, key=lambda p: p.stat().st_size)

        destination.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-map_metadata",
            "-1",
            "-t",
            "10",
            "-ar",
            "32000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(destination),
        ]
        subprocess.run(ffmpeg_cmd, check=True, timeout=timeout_s)


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as fh:
        return fh.getnframes() / float(fh.getframerate())


def write_metadata(samples_dir: Path, rows: list[dict[str, Any]]) -> None:
    path = samples_dir / "metadata.csv"
    tmp = path.with_suffix(".csv.tmp")
    fieldnames = [
        "file",
        "ytid",
        "start_s",
        "end_s",
        "duration_s",
        "labels",
        "label_mids",
    ]
    rows = sorted(rows, key=lambda r: r["file"])
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def existing_manifest(samples_dir: Path) -> list[dict[str, Any]]:
    path = samples_dir / "metadata.csv"
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download 20 AudioSet eval clips as 32 kHz mono WAV."
    )
    parser.add_argument("--target", type=int, default=20)
    parser.add_argument("--max-candidates", type=int, default=150)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument(
        "--ytids",
        default="",
        help="Optional comma-separated YouTube IDs to try first, in order.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--timeout", type=int, default=180, help="Per-clip timeout (s).")
    parser.add_argument(
        "--cookies",
        default=None,
        help="Path to a Netscape cookies.txt file for yt-dlp (age/bot-restricted videos).",
    )
    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        help="Pass-through to yt-dlp, e.g. chrome or firefox.",
    )
    parser.add_argument("--delay", type=float, default=0.0)
    args = parser.parse_args()

    ffmpeg, _ = check_tools()
    samples_dir: Path = args.samples_dir
    audio_dir = samples_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Public manifest + ontology are cached (not audio).
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    eval_csv = CACHE_DIR / "eval_segments.csv"
    download_if_missing(eval_csv, EVAL_CSV_URL)
    mid_to_label = load_label_map()

    eval_rows = load_eval_rows(eval_csv)
    if not eval_rows:
        print("ERROR: could not parse any rows from eval_segments.csv", file=sys.stderr)
        return 2
    by_ytid = {row["ytid"]: row for row in eval_rows}

    manifest = existing_manifest(samples_dir)
    if args.overwrite:
        for path in audio_dir.glob("*.wav"):
            path.unlink(missing_ok=True)
        manifest = []
    rows_written = [row for row in manifest if (samples_dir / row["file"]).is_file()]
    completed_ytids = {row["ytid"] for row in rows_written}
    if len(rows_written) >= args.target:
        print(f"Already have {len(rows_written)} samples in {samples_dir}. Nothing to do.")
        return 0

    explicit = [x.strip() for x in args.ytids.split(",") if x.strip()]
    if explicit:
        candidates = [by_ytid[y] for y in explicit if y in by_ytid]
        missing = [y for y in explicit if y not in by_ytid]
        if missing:
            print(f"Warning: IDs not in eval manifest (ignored): {', '.join(missing)}")
    else:
        candidates = list(eval_rows)
        random.Random(args.seed).shuffle(candidates)

    target = args.target
    attempts = 0
    failures: list[tuple[str, str]] = []
    print(
        f"Need {target - len(rows_written)} more clip(s); "
        f"trying up to {args.max_candidates} candidate(s)."
    )

    for row in candidates:
        if len(rows_written) >= target or attempts >= args.max_candidates:
            break
        ytid = row["ytid"]
        if not ytid or ytid in completed_ytids:
            continue
        attempts += 1

        index = len(rows_written)
        destination = audio_dir / f"{index:02d}_{ytid}.wav"
        if destination.exists() and not args.overwrite:
            destination.unlink()  # avoid reusing a different segment

        labels = [mid_to_label.get(mid, mid) for mid in row["mids"]]
        print(
            f"[{attempts}/{args.max_candidates}] {ytid} "
            f"{row['start']:.1f}-{row['end']:.1f}s :: {', '.join(labels[:4])}"
        )
        try:
            download_clip(
                row=row,
                destination=destination,
                ffmpeg=ffmpeg,
                timeout_s=args.timeout,
                cookies=args.cookies,
                cookies_from_browser=args.cookies_from_browser,
            )
            duration = wav_duration(destination)
            if duration < 1.0:
                raise RuntimeError(f"converted clip is too short ({duration:.2f}s)")

            rel_file = f"audio/{destination.name}"
            rows_written.append(
                {
                    "file": rel_file,
                    "ytid": ytid,
                    "start_s": f"{row['start']:.3f}",
                    "end_s": f"{row['end']:.3f}",
                    "duration_s": f"{duration:.3f}",
                    "labels": ";".join(labels),
                    "label_mids": ";".join(row["mids"]),
                }
            )
            completed_ytids.add(ytid)
            write_metadata(samples_dir, rows_written)
            print(f"    saved {rel_file} ({duration:.2f}s)")
        except subprocess.TimeoutExpired:
            failures.append((ytid, "timeout"))
            print("    skipped: timeout")
        except subprocess.CalledProcessError as exc:
            failures.append((ytid, f"exit {exc.returncode}"))
            print(f"    skipped: yt-dlp/ffmpeg failed (exit {exc.returncode})")
            if destination.exists():
                destination.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001 - report per-candidate failures
            failures.append((ytid, str(exc)[:160]))
            print(f"    skipped: {exc}")
            if destination.exists():
                destination.unlink(missing_ok=True)

        if args.delay:
            import time

            time.sleep(args.delay)

    # Renumber files so a resume or a gap still yields 00..19.
    write_metadata(samples_dir, rows_written)
    print()
    print(f"Prepared {len(rows_written)}/{target} samples in {samples_dir / 'audio'}")
    print(f"Manifest: {samples_dir / 'metadata.csv'}")
    if failures:
        print(f"Failed candidates: {len(failures)} (rerun the script to try more).")
    if len(rows_written) < target:
        print(
            "WARNING: not enough clips downloaded. Re-run with a larger "
            "--max-candidates or pass --cookies-from-browser chrome.",
            file=sys.stderr,
        )
        return 1

    print("\nNext steps:")
    print("  python benchmark.py --device auto --repeats 3 --warmup 1")
    print("  python -m uvicorn app:app --host 127.0.0.1 --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
