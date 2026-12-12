#!/usr/bin/env python3
"""Static server for the Silero VAD browser benchmark.

Serves this folder with the headers the benchmark needs (correct MIME types for .mjs/.wasm,
optional cross-origin isolation) and stores JSON reports in ./results. It does no inference.
"""
import argparse
import json
import os
import re
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
MAX_REPORT_BYTES = 64 * 1024 * 1024
REQUIRED_ASSETS = [
    "vendor/ort/ort.wasm.min.mjs",
    "vendor/ort/ort-wasm-simd-threaded.mjs",
    "vendor/ort/ort-wasm-simd-threaded.wasm",
    "models/silero_vad.onnx",
]


class Handler(SimpleHTTPRequestHandler):
    isolation = True
    quiet = False
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".json": "application/json",
        ".onnx": "application/octet-stream",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        if self.isolation:
            # Needed for performance.measureUserAgentSpecificMemory (Chromium) and SharedArrayBuffer threads.
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def log_message(self, fmt, *args):
        if not self.quiet:
            super().log_message(fmt, *args)

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            missing = [a for a in REQUIRED_ASSETS if not os.path.isfile(os.path.join(ROOT, *a.split("/")))]
            return self.send_json({"ok": not missing, "missing": missing, "isolation": self.isolation, "hint": "run: python fetch_assets.py" if missing else None})
        if path == "/api/reports":
            os.makedirs(RESULTS, exist_ok=True)
            items = []
            for name in sorted(os.listdir(RESULTS)):
                if name.endswith(".json"):
                    st = os.stat(os.path.join(RESULTS, name))
                    items.append({"name": name, "bytes": st.st_size, "modified": st.st_mtime})
            return self.send_json({"reports": items})
        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/report":
            return self.send_json({"error": "not found"}, 404)
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_REPORT_BYTES:
            return self.send_json({"error": "bad content length"}, 400)
        raw = self.rfile.read(length)
        try:
            doc = json.loads(raw)
        except ValueError:
            return self.send_json({"error": "body is not valid JSON"}, 400)
        if not str(doc.get("schema", "")).startswith("silero-vad-browser-bench/"):
            return self.send_json({"error": "not a benchmark report (schema mismatch)"}, 400)
        name = parse_qs(url.query).get("name", [""])[0]
        name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(name)) or time.strftime("silero_vad_%Y%m%d_%H%M%S.json")
        if not name.endswith(".json"):
            name += ".json"
        os.makedirs(RESULTS, exist_ok=True)
        with open(os.path.join(RESULTS, name), "wb") as f:
            f.write(json.dumps(doc, indent=2).encode())
        self.send_json({"saved": "results/" + name, "bytes": os.path.getsize(os.path.join(RESULTS, name))})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-isolation", action="store_true", help="omit COOP/COEP headers (Chromium page memory API and threads then unavailable)")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    Handler.isolation = not a.no_isolation
    Handler.quiet = a.quiet
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Serving {ROOT}\nOpen http://{a.host}:{a.port}/ in Chrome and in Firefox  (cross-origin isolation: {'on' if Handler.isolation else 'off'})")
    missing = [x for x in REQUIRED_ASSETS if not os.path.isfile(os.path.join(ROOT, *x.split("/")))]
    if missing:
        print("Missing assets, run `python fetch_assets.py` first:", ", ".join(missing))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
