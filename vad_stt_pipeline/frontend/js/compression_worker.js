/**
 * Dedicated Web Worker for browser-side WAV -> MP3 compression via FFmpeg.wasm (@ffmpeg/core).
 * Keeps audio encoding off the main UI thread so VAD and UI remain responsive.
 */

class CompressionWorkerHandler {
  constructor() {
    this.core = null;
    this.isReady = false;
    this.recentLogs = [];
    this._queue = Promise.resolve();
  }

  enqueue(fn) {
    const task = this._queue.then(fn, fn);
    this._queue = task.catch(() => {});
    return task;
  }

  async init({ coreUrl, wasmUrl }) {
    const t0 = performance.now();
    try {
      const wasmRes = await fetch(wasmUrl);
      if (!wasmRes.ok) {
        throw new Error(`Failed to fetch FFmpeg WASM from ${wasmUrl}: HTTP ${wasmRes.status}`);
      }
      const wasmBinary = new Uint8Array(await wasmRes.arrayBuffer());

      const mod = await import(/* @vite-ignore */ coreUrl);
      const createFFmpegCore = mod.default;
      if (typeof createFFmpegCore !== "function") {
        throw new Error("createFFmpegCore export not found in ffmpeg-core.js");
      }

      this.core = await createFFmpegCore({
        wasmBinary,
        locateFile: (path) => (path.endsWith(".wasm") ? wasmUrl : coreUrl),
      });

      this.core.setLogger(({ type, message }) => {
        if (type === "stderr" && message) {
          this.recentLogs.push(message);
          if (this.recentLogs.length > 30) {
            this.recentLogs.shift();
          }
        }
      });

      this.isReady = true;
      return { ok: true, initMs: performance.now() - t0 };
    } catch (err) {
      this.isReady = false;
      return { ok: false, error: `${err.name}: ${err.message}` };
    }
  }

  compressWavToMp3({ wavBuffer, bitrateKbps = 64, sampleRate = 16000 }) {
    return this.enqueue(async () => {
      if (!this.core || !this.isReady) {
        throw new Error("FFmpeg compression core not initialized");
      }

      const t0 = performance.now();
      const inputName = "input.wav";
      const outputName = "output.mp3";
      this.recentLogs = [];

      const wavBytes = new Uint8Array(wavBuffer);
      try {
        this.core.FS.writeFile(inputName, wavBytes);
        this.core.reset();
        this.core.exec(
          "-i", inputName,
          "-vn",
          "-c:a", "libmp3lame",
          "-b:a", `${Number(bitrateKbps) || 64}k`,
          "-ac", "1",
          "-ar", String(Number(sampleRate) || 16000),
          outputName
        );

        const ret = this.core.ret;
        this.core.reset();
        if (ret !== 0) {
          throw new Error(`FFmpeg exited with code ${ret}: ${this.recentLogs.slice(-4).join(" | ")}`);
        }

        const rawOut = this.core.FS.readFile(outputName);
        // Copy to a standalone ArrayBuffer safe for zero-copy Worker transfer
        const mp3Bytes = new Uint8Array(rawOut);
        const compressionTimeMs = performance.now() - t0;

        return {
          ok: true,
          mp3Bytes,
          wavSizeBytes: wavBytes.byteLength,
          mp3SizeBytes: mp3Bytes.byteLength,
          compressionTimeMs,
        };
      } finally {
        try { this.core.FS.unlink(inputName); } catch {}
        try { this.core.FS.unlink(outputName); } catch {}
      }
    });
  }
}

const handler = new CompressionWorkerHandler();

self.onmessage = async (e) => {
  const { id, type, ...payload } = e.data;
  try {
    if (type === "init") {
      const res = await handler.init(payload);
      self.postMessage({ id, type, ...res });
    } else if (type === "compressWavToMp3") {
      const res = await handler.compressWavToMp3(payload);
      self.postMessage({ id, type, ...res }, [res.mp3Bytes.buffer]);
    } else {
      self.postMessage({ id, type, ok: false, error: `Unknown message type: ${type}` });
    }
  } catch (err) {
    self.postMessage({
      id,
      type,
      ok: false,
      error: `${err?.name || "Error"}: ${err?.message || String(err)}`,
    });
  }
};
