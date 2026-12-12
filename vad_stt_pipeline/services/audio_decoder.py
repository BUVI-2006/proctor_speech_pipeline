"""Shared audio decoding helper for backend STT and Classifier services.

Decodes incoming MP3 (audio/mpeg) via FFmpeg into 16 kHz mono float32 PCM,
while keeping WAV (soundfile) decoding as the uncompressed fallback.
"""

import io
import subprocess
import time
from typing import Optional, Tuple

import numpy as np
import soundfile as sf


TARGET_SAMPLE_RATE = 16000


def resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    target_length = int(round(len(audio) * target_sr / orig_sr))
    return np.interp(
        np.linspace(0, len(audio), target_length, endpoint=False),
        np.arange(len(audio)),
        audio,
    ).astype(np.float32)


def is_mp3_payload(
    audio_bytes: bytes,
    content_type: str = "",
    filename: Optional[str] = None,
) -> bool:
    """Detect whether payload is MP3 via HTTP metadata or binary header magic."""
    ct = (content_type or "").lower()
    if "audio/mpeg" in ct or "audio/mp3" in ct:
        return True
    if filename and filename.lower().endswith(".mp3"):
        return True
    if len(audio_bytes) >= 4 and audio_bytes[:4] == b"RIFF":
        return False
    if len(audio_bytes) >= 3 and audio_bytes[:3] == b"ID3":
        return True
    if len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0:
        return True
    return False


def decode_mp3_with_ffmpeg(audio_bytes: bytes, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Decode MP3 bytes via FFmpeg subprocess pipe into 16 kHz mono float32 PCM."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "mp3",
        "-i",
        "pipe:0",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=audio_bytes, capture_output=True, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"FFmpeg MP3 decode failed (code {proc.returncode}): {err_msg}")
    if not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def decode_audio_to_16k_mono(
    audio_bytes: bytes,
    content_type: str = "",
    filename: Optional[str] = None,
) -> Tuple[np.ndarray, int, str, float]:
    """Decode MP3 or WAV bytes into 16 kHz mono float32 PCM.

    Returns:
        (pcm_16k_mono, sample_rate, detected_format, decode_time_ms)
    """
    t0 = time.perf_counter()
    if is_mp3_payload(audio_bytes, content_type=content_type, filename=filename):
        pcm = decode_mp3_with_ffmpeg(audio_bytes, target_sr=TARGET_SAMPLE_RATE)
        decode_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return pcm, TARGET_SAMPLE_RATE, "mp3", decode_ms

    pcm, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if pcm.ndim > 1:
        pcm = np.mean(pcm, axis=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        pcm = resample_linear(pcm, sample_rate, TARGET_SAMPLE_RATE)
    else:
        pcm = pcm.astype(np.float32)
    decode_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return pcm, TARGET_SAMPLE_RATE, "wav", decode_ms
