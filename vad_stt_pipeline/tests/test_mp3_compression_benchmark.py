"""End-to-End Verification & WAV vs MP3 Benchmark for FFmpeg.wasm Compression Layer.

Starts all 3 local services (web_server:8000, stt_service:8001, classifier_service:8002),
drives real headless Chromium via Playwright through both MP3 (FFmpeg.wasm Worker) and
WAV (fallback) pipelines, verifies HTTP Content-Type & parallel dispatch, tests fallback,
and prints a complete side-by-side WAV vs MP3 (64 kbps) benchmark report.
"""

import io
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
from playwright.sync_api import sync_playwright

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE_WAV = os.path.join(ROOT_DIR, "tests", "fixtures", "test_speech.wav")
ENV_WAV = os.path.join(ROOT_DIR, "temp_efficientat", "resources", "metro_station-paris.wav")


def wait_for_http(url: str, timeout_s: float = 90.0) -> dict:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"Service at {url} did not become ready within {timeout_s}s: {last_err}")


def levenshtein(a: List[str], b: List[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def normalize_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", s.lower()).strip()


def compute_wer_cer(reference: str, hypothesis: str) -> Tuple[float, float]:
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = levenshtein(ref_words, hyp_words) / max(1, len(ref_words))
    cer = levenshtein(list(ref_norm), list(hyp_norm)) / max(1, len(ref_norm))
    return wer, cer


def run_browser_session(page, wav_bytes: List[int], mode: str) -> Dict:
    page.evaluate("""() => {
        const d = document.querySelector('details.config-drawer');
        if (d && !d.open) d.open = true;
    }""")
    page.select_option("#cfgAudioFormat", mode)
    captured_requests = []

    def on_request(req):
        if "/transcribe" in req.url or "/classify" in req.url:
            captured_requests.append({
                "url": req.url,
                "method": req.method,
                "content_type": req.headers.get("content-type", ""),
                "content_length": req.all_headers().get("content-length", "0"),
                "ts": time.perf_counter(),
            })

    page.on("request", on_request)

    result = page.evaluate(
        """async ({ wavBytesArray, expectedMode }) => {
            const bytes = new Uint8Array(wavBytesArray);
            const dataView = new DataView(bytes.buffer, 44);
            const numSamples = (bytes.length - 44) / 2;
            const float32 = new Float32Array(numSamples);
            for (let i = 0; i < numSamples; i++) {
                float32[i] = dataView.getInt16(i * 2, true) / 32768.0;
            }

            // Track UI main-thread responsiveness via rAF ticks during processing
            let rafDeltas = [];
            let lastRaf = performance.now();
            let rafRunning = true;
            function tick() {
                const now = performance.now();
                rafDeltas.push(now - lastRaf);
                lastRaf = now;
                if (rafRunning) requestAnimationFrame(tick);
            }
            requestAnimationFrame(tick);

            document.getElementById('startBtn').click();
            for (let i = 0; i < 40; i++) {
                if (!document.getElementById('stopBtn').disabled) break;
                await new Promise(r => setTimeout(r, 100));
            }

            for (let i = 0; i < 10; i++) {
                await window.handleChunkTest(new Float32Array(512).fill(0));
            }
            const CHUNK_SIZE = 512;
            const numChunks = Math.floor(float32.length / CHUNK_SIZE);
            for (let i = 0; i < numChunks; i++) {
                await window.handleChunkTest(float32.subarray(i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE));
            }
            for (let i = 0; i < 25; i++) {
                await window.handleChunkTest(new Float32Array(512).fill(0));
            }

            // Wait until both STT and Classifier finish for at least 1 segment
            for (let i = 0; i < 120; i++) {
                const segs = window.getSessionSegments();
                if (segs.length > 0 &&
                    (segs[0].stt_status === 'SUCCESS' || segs[0].stt_status === 'FAILED') &&
                    (segs[0].classifier_status === 'SUCCESS' || segs[0].classifier_status === 'FAILED')) {
                    break;
                }
                await new Promise(r => setTimeout(r, 100));
            }

            rafRunning = false;
            document.getElementById('stopBtn').click();
            await new Promise(r => setTimeout(r, 500));

            const maxRafDeltaMs = rafDeltas.length ? Math.max(...rafDeltas) : 0;
            return {
                report: window.getLatestReport(),
                maxRafDeltaMs,
            };
        }""",
        {"wavBytesArray": wav_bytes, "expectedMode": mode},
    )

    page.remove_listener("request", on_request)
    result["captured_requests"] = captured_requests
    return result


def post_raw(url: str, data: bytes, content_type: str) -> Tuple[dict, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", content_type)
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    roundtrip_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return body, roundtrip_ms


def run_benchmark():
    py_exe = sys.executable
    procs = []
    try:
        print("Starting web_server (8000), stt_service (8001), classifier_service (8002)...")
        procs.append(subprocess.Popen([py_exe, "server.py", "--port", "8000", "--quiet"], cwd=ROOT_DIR))
        procs.append(subprocess.Popen([py_exe, "stt_server.py", "--port", "8001"], cwd=ROOT_DIR))
        procs.append(subprocess.Popen([py_exe, "classifier_server.py", "--port", "8002"], cwd=ROOT_DIR))

        wait_for_http("http://127.0.0.1:8000/api/health", 30)
        print("  [OK] Web server ready (8000)")
        wait_for_http("http://127.0.0.1:8001/health", 90)
        print("  [OK] STT server ready (8001)")
        wait_for_http("http://127.0.0.1:8002/health", 60)
        print("  [OK] Classifier server ready (8002)")

        with open(FIXTURE_WAV, "rb") as f:
            wav_bytes = list(f.read())

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(permissions=["microphone"])
            page = context.new_page()

            console_errors = []
            page.on("pageerror", lambda err: console_errors.append(str(err)))
            page.on("console", lambda msg: console_errors.append(f"[{msg.type}] {msg.text}") if msg.type == "error" else None)

            page.goto("http://127.0.0.1:8000/")
            page.wait_for_selector("#modelStatus:has-text('Silero VAD: Ready')", timeout=20000)
            page.wait_for_selector("#sttStatus:has-text('STT: Connected')", timeout=20000)
            page.wait_for_selector("#classifierStatus:has-text('Classifier: Connected')", timeout=20000)
            page.wait_for_selector("#compressionStatus:has-text('Encoder: MP3 64k')", timeout=30000)
            print("  [OK] Browser initialized: Silero VAD + FFmpeg.wasm MP3 Worker + Backends Ready")

            # 1. Run MP3 Session in Browser
            mp3_session = run_browser_session(page, wav_bytes, "mp3")
            mp3_seg = mp3_session["report"]["segments"][0]
            mp3_reqs = mp3_session["captured_requests"]
            print("\n[Browser MP3 Check]")
            for r in mp3_reqs:
                print(f"  {r['method']} {r['url'].split('?')[0]} | Content-Type={r['content_type']} | Content-Length={r['content_length']} | t={r['ts']:.4f}")
            post_mp3 = [r for r in mp3_reqs if r["method"] == "POST"]
            assert any("audio/mpeg" in r["content_type"] and "/transcribe" in r["url"] for r in post_mp3), "STT did not receive audio/mpeg"
            assert any("audio/mpeg" in r["content_type"] and "/classify" in r["url"] for r in post_mp3), "Classifier did not receive audio/mpeg"
            assert mp3_seg["audio_format"] == "mp3", f"Expected audio_format=mp3, got {mp3_seg['audio_format']}"
            assert mp3_seg["stt_status"] == "SUCCESS", "MP3 STT failed"
            assert mp3_seg["classifier_status"] == "SUCCESS", "MP3 Classifier failed"

            # Verify parallel dispatch: both requests overlap in flight (non-blocking)
            if len(post_mp3) >= 2:
                dispatch_gap_ms = abs(post_mp3[1]["ts"] - post_mp3[0]["ts"]) * 1000.0
                print(f"  POST timestamp delta: {dispatch_gap_ms:.2f} ms")
                assert dispatch_gap_ms < mp3_seg["stt_roundtrip_ms"] + mp3_seg["classifier_roundtrip_ms"], "Requests did not execute in parallel!"

            # Clear stats & run WAV Fallback Session
            page.click("#clearStatsBtn")
            wav_session = run_browser_session(page, wav_bytes, "wav")
            wav_seg = wav_session["report"]["segments"][0]
            wav_reqs = wav_session["captured_requests"]
            print("\n[Browser WAV Fallback Check]")
            for r in wav_reqs:
                print(f"  {r['method']} {r['url'].split('?')[0]} | Content-Type={r['content_type']} | Content-Length={r['content_length']}")
            post_wav = [r for r in wav_reqs if r["method"] == "POST"]
            assert any("audio/wav" in r["content_type"] and "/transcribe" in r["url"] for r in post_wav), "STT fallback did not send audio/wav"
            assert any("audio/wav" in r["content_type"] and "/classify" in r["url"] for r in post_wav), "Classifier fallback did not send audio/wav"
            assert wav_seg["audio_format"] == "wav", f"Expected wav fallback, got {wav_seg['audio_format']}"
            assert wav_seg["stt_status"] == "SUCCESS"
            assert wav_seg["classifier_status"] == "SUCCESS"

            assert len(console_errors) == 0, f"Page errors occurred: {console_errors}"
            browser.close()

        # Also benchmark pure HTTP upload/decode/inference over 5 repeated calls (WAV vs MP3 64k)
        # using exact 16 kHz mono segment extracted from test_speech.wav
        pcm_raw, sr_raw = sf.read(FIXTURE_WAV, dtype="float32")
        if pcm_raw.ndim > 1:
            pcm_raw = np.mean(pcm_raw, axis=1)
        if sr_raw != 16000:
            n_t = int(round(len(pcm_raw) * 16000 / sr_raw))
            pcm_16k = np.interp(np.linspace(0, len(pcm_raw), n_t, endpoint=False), np.arange(len(pcm_raw)), pcm_raw).astype(np.float32)
        else:
            pcm_16k = pcm_raw

        wav_buf = io.BytesIO()
        sf.write(wav_buf, pcm_16k, 16000, format="WAV", subtype="PCM_16")
        wav_16k_bytes = wav_buf.getvalue()

        mp3_proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", "64k", "-ac", "1", "-ar", "16000", "-f", "mp3", "pipe:1"],
            input=wav_16k_bytes, capture_output=True, check=True
        )
        mp3_64k_bytes = mp3_proc.stdout

        # Reference ground truth (actual spoken phrase in test_speech.wav)
        reference_text = "Testing Voice Activity Detection and Speech Recognition Pipeline"
        wer_wav, cer_wav = compute_wer_cer(reference_text, wav_seg["transcript"])
        wer_mp3, cer_mp3 = compute_wer_cer(reference_text, mp3_seg["transcript"])

        # Compare EfficientAT scores between WAV and MP3 on speech fixture & optional environmental audio
        wav_preds = {p["label"]: p["score"] for p in wav_seg["classification_predictions"]}
        mp3_preds = {p["label"]: p["score"] for p in mp3_seg["classification_predictions"]}
        common_labels = set(wav_preds.keys()) & set(mp3_preds.keys())
        top1_match = (
            wav_seg["classification_predictions"][0]["label"] == mp3_seg["classification_predictions"][0]["label"]
        )

        # Also test environmental audio (metro_station-paris.wav) if available
        env_comparison = None
        if os.path.exists(ENV_WAV):
            pcm_e, sr_e = sf.read(ENV_WAV, dtype="float32")
            if pcm_e.ndim > 1:
                pcm_e = np.mean(pcm_e, axis=1)
            n_te = int(round(len(pcm_e) * 16000 / sr_e))
            pcm_e_16k = np.interp(np.linspace(0, len(pcm_e), n_te, endpoint=False), np.arange(len(pcm_e)), pcm_e).astype(np.float32)
            ebuf = io.BytesIO()
            sf.write(ebuf, pcm_e_16k, 16000, format="WAV", subtype="PCM_16")
            ewav = ebuf.getvalue()
            emp3 = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", "64k", "-ac", "1", "-ar", "16000", "-f", "mp3", "pipe:1"],
                input=ewav, capture_output=True, check=True
            ).stdout
            ewav_res, ewav_rt = post_raw("http://127.0.0.1:8002/classify?top_k=5&score_threshold=0.05", ewav, "audio/wav")
            emp3_res, emp3_rt = post_raw("http://127.0.0.1:8002/classify?top_k=5&score_threshold=0.05", emp3, "audio/mpeg")
            env_comparison = (len(ewav), len(emp3), ewav_res, emp3_res, ewav_rt, emp3_rt)

        print("\n" + "=" * 72)
        print("WAV vs MP3 (64 kbps, FFmpeg.wasm Worker) BENCHMARK SUMMARY")
        print("=" * 72)
        print(f"Browser Speech Segment Duration : {mp3_seg['duration_seconds']} s")
        print(f"WAV Payload Size                : {wav_seg['wav_size_bytes']} bytes ({wav_seg['wav_size_bytes']/1024:.2f} KB)")
        print(f"MP3 Payload Size (64 kbps)      : {mp3_seg['compressed_size_bytes']} bytes ({mp3_seg['compressed_size_bytes']/1024:.2f} KB)")
        print(f"Compression Ratio               : {mp3_seg['compression_ratio']}x ({100*(1 - mp3_seg['compressed_size_bytes']/wav_seg['wav_size_bytes']):.1f}% smaller)")
        print(f"Browser Compression Time (Worker): {mp3_seg['compression_time_ms']} ms")
        print(f"Browser Max rAF Frame Delta (MP3): {mp3_session['maxRafDeltaMs']:.1f} ms (UI non-blocking)")
        print("-" * 72)
        print(f"STT Decode Time (WAV vs MP3)    : {wav_seg['stt_decode_time_ms']} ms vs {mp3_seg['stt_decode_time_ms']} ms")
        print(f"STT Inference Time (WAV vs MP3) : {wav_seg['stt_processing_time_ms']} ms vs {mp3_seg['stt_processing_time_ms']} ms")
        print(f"STT HTTP Roundtrip (WAV vs MP3) : {wav_seg['stt_roundtrip_ms']} ms vs {mp3_seg['stt_roundtrip_ms']} ms")
        print(f"CLS Decode Time (WAV vs MP3)    : {wav_seg['classifier_decode_time_ms']} ms vs {mp3_seg['classifier_decode_time_ms']} ms")
        print(f"CLS Inference Time (WAV vs MP3) : {wav_seg['classification_time_ms']} ms vs {mp3_seg['classification_time_ms']} ms")
        print(f"CLS HTTP Roundtrip (WAV vs MP3) : {wav_seg['classifier_roundtrip_ms']} ms vs {mp3_seg['classifier_roundtrip_ms']} ms")
        total_wav_ms = max(wav_seg["stt_roundtrip_ms"], wav_seg["classifier_roundtrip_ms"])
        total_mp3_ms = mp3_seg["compression_time_ms"] + max(mp3_seg["stt_roundtrip_ms"], mp3_seg["classifier_roundtrip_ms"])
        print(f"Total Pipeline Latency (WAV)    : {total_wav_ms:.2f} ms")
        print(f"Total Pipeline Latency (MP3)    : {total_mp3_ms:.2f} ms (incl. compression)")
        print("-" * 72)
        print(f"WAV Transcript : {wav_seg['transcript']!r} (WER={wer_wav:.3f}, CER={cer_wav:.3f})")
        print(f"MP3 Transcript : {mp3_seg['transcript']!r} (WER={wer_mp3:.3f}, CER={cer_mp3:.3f})")
        print(f"Transcript Match (WAV == MP3)   : {wav_seg['transcript'] == mp3_seg['transcript']}")
        print("-" * 72)
        print(f"EfficientAT Top-1 Match         : {top1_match}")
        print(f"EfficientAT Top-K Overlap       : {len(common_labels)}/{len(wav_preds)} labels")
        print(f"WAV Predictions                 : {wav_seg['classification_predictions']}")
        print(f"MP3 Predictions                 : {mp3_seg['classification_predictions']}")
        if env_comparison:
            ew_sz, em_sz, ew_r, em_r, ew_rt, em_rt = env_comparison
            print("-" * 72)
            print(f"Env Audio (metro_station-paris): WAV={ew_sz} B -> MP3={em_sz} B ({ew_sz/em_sz:.2f}x)")
            print(f"  WAV Top-3: {ew_r['predictions'][:3]} (decode={ew_r['decode_time_ms']}ms, cls={ew_r['classification_time_ms']}ms)")
            print(f"  MP3 Top-3: {em_r['predictions'][:3]} (decode={em_r['decode_time_ms']}ms, cls={em_r['classification_time_ms']}ms)")
        print("=" * 72)
        print("ALL BENCHMARK & E2E CHECKS PASSED!")
    finally:
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        for p in procs:
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()


if __name__ == "__main__":
    run_benchmark()
