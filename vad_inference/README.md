# Silero VAD browser benchmark (Chrome vs Firefox)

Silero VAD runs in the browser on ONNX Runtime Web (WASM). Marimba-Bench audio is injected digitally; there is no microphone or speaker in the benchmark path and no backend inference. `server.py` only serves files and stores JSON reports.

## Run
1. `python fetch_assets.py` downloads and verifies ONNX Runtime Web 1.31.1 into `vendor/ort/` and the Silero model into `models/` (needs internet once).
2. `python server.py`, then open http://127.0.0.1:8000/ in Chrome and again in Firefox.
3. Pick Silero VAD and a mode (Offline or Real-time paced), then press Start. The dataset loads from the Hugging Face datasets server automatically. The JSON report is saved to `results/` when the run ends (Download JSON also works).
4. Run the same mode in both browsers, open the "Chrome vs Firefox" tab and press "Load saved reports".

Keep the tab in the foreground during paced runs: browsers throttle timers in hidden tabs (the report flags this).

## Files
- New: `index.html`, `bench.js`, `report.js`, `server.py`, `tests/`
- Existing, unchanged: `engine.js`, `vad_worker.js`, `scorer.js`, `audio.js`, `adapters.js`, `memory.js`, `mic_processor.js`, `manifest.json`, `fetch_assets.py`
- `node tests/run_node.mjs` checks the runner end to end with a stubbed ONNX session (no browser, no network).

## Memory and CPU notes
- Chromium: `measureUserAgentSpecificMemory` works only when cross-origin isolated (the default server mode).
- Firefox has no equivalent API. The page offers manual entry from `about:processes` at each checkpoint, stored as `manual_process_memory`, separate from the Chromium metric.
- If the Hugging Face audio fetch is blocked by the isolation headers, start `python server.py --no-isolation` (Chromium page memory then reports unsupported).
- Web pages cannot read OS CPU utilisation, so the report marks it unsupported and gives a worker duty-cycle proxy plus main-thread lag instead.
