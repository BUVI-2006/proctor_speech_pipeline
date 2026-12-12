#!/usr/bin/env python3
"""HTTP Static Server for the Browser VAD + STT + Classification Pipeline Demo.

Serves the frontend files with correct MIME types for .wasm, .mjs, .onnx, and .js.
Configures cross-origin isolation (COOP/COEP) required by threaded WASM.
Saves session JSON reports to ./reports/ if submitted.
"""
import argparse
import json
import os
import re
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")
REQUIRED_ASSETS = [
    "vendor/ort/ort.wasm.min.mjs",
    "vendor/ort/ort-wasm-simd-threaded.mjs",
    "vendor/ort/ort-wasm-simd-threaded.wasm",
    "vendor/ffmpeg/ffmpeg-core.js",
    "vendor/ffmpeg/ffmpeg-core.wasm",
    "models/silero_vad.onnx",
    "frontend/js/engine.js",
    "frontend/js/tracker.js",
    "frontend/js/mic_processor.js",
    "frontend/js/audio.js",
    "frontend/js/adapters.js",
    "frontend/js/compression_worker.js",
    "frontend/js/app.js",
    "frontend/index.html",
]

class PipelineHandler(SimpleHTTPRequestHandler):
    isolation = True
    quiet = False
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".json": "application/json",
        ".onnx": "application/octet-stream",
        ".mp3": "audio/mpeg",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        if self.isolation:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, fmt, *args):
        if not self.quiet:
            super().log_message(fmt, *args)

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            missing = [a for a in REQUIRED_ASSETS if not os.path.isfile(os.path.join(ROOT, *a.split("/")))]
            return self.send_json({
                "status": "ok" if not missing else "degraded",
                "service": "web-server",
                "isolation": self.isolation,
                "missing_assets": missing
            })
        if path == "/api/reports":
            os.makedirs(REPORTS, exist_ok=True)
            items = []
            for name in sorted(os.listdir(REPORTS)):
                if name.endswith(".json"):
                    st = os.stat(os.path.join(REPORTS, name))
                    items.append({"name": name, "bytes": st.st_size, "modified": st.st_mtime})
            return self.send_json({"reports": items})

        # Rewrite root request to frontend/index.html if requested
        if path in ("/", "/index.html"):
            self.path = "/frontend/index.html"

        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        if url.path == "/api/save-report":
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 64 * 1024 * 1024:
                return self.send_json({"error": "Invalid content length"}, 400)
            raw = self.rfile.read(length)
            try:
                doc = json.loads(raw)
            except Exception:
                return self.send_json({"error": "Body is not valid JSON"}, 400)

            os.makedirs(REPORTS, exist_ok=True)
            session_id = doc.get("session", {}).get("session_id", "session")
            safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(session_id))
            filename = f"report_{safe_id}_{time.strftime('%Y%m%d_%H%M%S')}.json"
            filepath = os.path.join(REPORTS, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2)

            return self.send_json({"status": "SUCCESS", "saved": f"reports/{filename}", "bytes": len(raw)})

        return self.send_json({"error": "Endpoint not found"}, 404)

def main():
    parser = argparse.ArgumentParser(description="Static server for Browser VAD + STT Demo")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default 8000)")
    parser.add_argument("--no-isolation", action="store_true", help="Omit COOP/COEP headers")
    parser.add_argument("--quiet", action="store_true", help="Reduce access logging")
    args = parser.parse_args()

    PipelineHandler.isolation = not args.no_isolation
    PipelineHandler.quiet = args.quiet

    missing = [a for a in REQUIRED_ASSETS if not os.path.isfile(os.path.join(ROOT, *a.split("/")))]
    if missing:
        print("Warning: Missing assets:", missing)

    server = ThreadingHTTPServer((args.host, args.port), PipelineHandler)
    print(f"\n=======================================================")
    print(f" Web UI Server listening on http://{args.host}:{args.port}")
    print(f" Cross-origin isolation: {'ENABLED (COOP/COEP)' if PipelineHandler.isolation else 'DISABLED'}")
    print(f" Open http://{args.host}:{args.port}/ in Chrome, Edge, or Firefox")
    print(f"=======================================================\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
