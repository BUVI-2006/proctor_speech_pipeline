import { SileroVadEngine, SAMPLE_RATE, CHUNK } from "./engine.js";

class VadWorkerHandler {
  constructor() {
    this.ort = null;
    this.engine = null;
    this.modelBytes = null;
    this.isReady = false;
  }

  async init({ ortUrl, mjsUrl, wasmUrl, modelUrl, threads = 1 }) {
    try {
      this.ort = await import(ortUrl);
      this.ort.env.wasm.numThreads = threads;
      this.ort.env.wasm.proxy = false;
      if (mjsUrl && wasmUrl) {
        this.ort.env.wasm.wasmPaths = { mjs: mjsUrl, wasm: wasmUrl };
      }

      // Fetch WASM binary directly
      if (wasmUrl) {
        const wasmRes = await fetch(wasmUrl);
        if (!wasmRes.ok) throw new Error(`Failed to fetch WASM from ${wasmUrl}: HTTP ${wasmRes.status}`);
        this.ort.env.wasm.wasmBinary = await wasmRes.arrayBuffer();
      }

      // Fetch model bytes
      const res = await fetch(modelUrl);
      if (!res.ok) throw new Error(`Failed to fetch model from ${modelUrl}: HTTP ${res.status}`);
      this.modelBytes = new Uint8Array(await res.arrayBuffer());

      // Create Silero VAD session
      this.engine = new SileroVadEngine(this.ort);
      await this.engine.create(this.modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });

      // Warmup pass with zeros
      const warmupChunk = new Float32Array(CHUNK);
      await this.engine.process(warmupChunk);
      this.engine.reset();

      this.isReady = true;
      return { ok: true, sampleRate: SAMPLE_RATE, chunk: CHUNK };
    } catch (err) {
      return { ok: false, error: `${err.name}: ${err.message}` };
    }
  }

  reset() {
    if (this.engine) {
      this.engine.reset();
    }
    return { ok: true };
  }

  async processChunk({ chunkId, chunk }) {
    if (!this.engine) {
      throw new Error("VAD engine not initialized");
    }
    const t0 = performance.now();
    const prob = await this.engine.process(chunk);
    const inferMs = performance.now() - t0;
    return { chunkId, prob, inferMs };
  }

  async release() {
    if (this.engine) {
      await this.engine.release();
      this.engine = null;
    }
    this.isReady = false;
    return { ok: true };
  }
}

const handler = new VadWorkerHandler();

self.onmessage = async (e) => {
  const { id, type, ...payload } = e.data;
  try {
    if (type === "init") {
      const res = await handler.init(payload);
      self.postMessage({ id, type, ...res });
    } else if (type === "reset") {
      const res = handler.reset();
      self.postMessage({ id, type, ...res });
    } else if (type === "processChunk") {
      const res = await handler.processChunk(payload);
      self.postMessage({ id, type, ok: true, ...res });
    } else if (type === "release") {
      const res = await handler.release();
      self.postMessage({ id, type, ...res });
    } else {
      self.postMessage({ id, type, ok: false, error: `Unknown type: ${type}` });
    }
  } catch (err) {
    self.postMessage({ id, type, ok: false, error: `${err.name}: ${err.message}` });
  }
};
