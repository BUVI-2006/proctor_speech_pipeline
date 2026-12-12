import { SileroVadEngine, VadPipeline } from "./engine.js";

class VadWorker {
  constructor() {
    this.ort = null;
    this.engine = null;
    this.pipeline = null;
    this.wasmBytes = null;
    this.modelBytes = null;
    this.queue = Promise.resolve();
  }

  abs() {
    return performance.timeOrigin + performance.now();
  }

  entries() {
    return performance.getEntriesByType("resource").map((e) => {
      const visible = e.transferSize > 0 || e.encodedBodySize > 0;
      return {
        url: e.name,
        durationMs: +e.duration.toFixed(2),
        sizeStatus: visible ? "measured" : "unsupported",
        transferBytes: visible ? e.transferSize : null,
        encodedBytes: visible ? e.encodedBodySize : null,
        decodedBytes: visible ? e.decodedBodySize : null,
      };
    });
  }

  async ping() {
    return { ok: true, abs: this.abs() };
  }

  async importRuntime({ ortUrl, mjsUrl, wasmUrl, threads }) {
    const t0 = performance.now();
    this.ort = await import(ortUrl);
    this.ort.env.wasm.numThreads = threads;
    this.ort.env.wasm.proxy = false;
    this.ort.env.wasm.wasmPaths = { mjs: mjsUrl, wasm: wasmUrl };
    return { ok: true, ms: performance.now() - t0, version: this.ort.env.versions ? this.ort.env.versions.common : null };
  }

  async fetchWasm({ url }) {
    const t0 = performance.now();
    const res = await fetch(url);
    this.wasmBytes = await res.arrayBuffer();
    this.ort.env.wasm.wasmBinary = this.wasmBytes;
    return { ok: true, ms: performance.now() - t0, bytes: this.wasmBytes.byteLength, status: res.status };
  }

  async fetchModel({ url }) {
    const t0 = performance.now();
    const res = await fetch(url);
    this.modelBytes = new Uint8Array(await res.arrayBuffer());
    return { ok: true, ms: performance.now() - t0, bytes: this.modelBytes.byteLength, status: res.status };
  }

  async createSession() {
    const t0 = performance.now();
    this.engine = new SileroVadEngine(this.ort);
    await this.engine.create(this.modelBytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    const ms = performance.now() - t0;
    this.pipeline = new VadPipeline(this.engine, () => this.abs());
    return { ok: true, ms, inputNames: this.engine.session.inputNames, outputNames: this.engine.session.outputNames };
  }

  async warmup() {
    const t0 = performance.now();
    this.pipeline.begin(32);
    await this.pipeline.push(new Float32Array(16000), this.abs(), this.abs());
    await this.pipeline.end();
    return { ok: true, ms: performance.now() - t0 };
  }

  async diagnosticSession() {
    const t0 = performance.now();
    const second = new SileroVadEngine(this.ort);
    await second.create(this.modelBytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    const ms = performance.now() - t0;
    await second.release();
    return { ok: true, ms };
  }

  async begin({ expectedChunks, live }) {
    this.pipeline.live = live ? (p) => postMessage({ live: p }) : null;
    this.pipeline.begin(expectedChunks);
    return { ok: true };
  }

  async push({ samples, sentAbs, scheduledAbs }) {
    await this.pipeline.push(samples, sentAbs, scheduledAbs);
    return null;
  }

  async end() {
    const r = await this.pipeline.end();
    return { ok: true, result: r, transfer: [r.probs.buffer, r.inferMs.buffer, r.startAbs.buffer, r.endAbs.buffer, r.arrivalAbs.buffer, r.scheduledAbs.buffer] };
  }

  async heap() {
    if (!performance.memory) return { metric: "js_heap_worker", status: "unsupported", bytes: null, method: "performance.memory (worker JS heap only)", reason: "performance.memory not implemented in this browser" };
    return { metric: "js_heap_worker", status: "measured", bytes: performance.memory.usedJSHeapSize, method: "performance.memory.usedJSHeapSize (worker JS heap only, excludes WASM memory)" };
  }

  async resources() {
    return { ok: true, entries: this.entries(), crossOriginIsolated: self.crossOriginIsolated };
  }

  async dispose() {
    if (this.engine) await this.engine.release();
    this.engine = null;
    this.pipeline = null;
    this.wasmBytes = null;
    this.modelBytes = null;
    return { ok: true };
  }

  handle(data) {
    const { id, type, ...payload } = data;
    this.queue = this.queue.then(async () => {
      let result;
      let transfer = [];
      try {
        result = await this[type](payload);
        if (result && result.transfer) {
          transfer = result.transfer;
          delete result.transfer;
        }
      } catch (err) {
        result = { ok: false, error: `${err && err.name}: ${err && err.message}` };
      }
      if (result !== null) postMessage({ id, result }, transfer);
    });
  }
}

const worker = new VadWorker();
onmessage = (e) => worker.handle(e.data);
