import { SAMPLE_RATE, CHUNK, CHUNK_MS, SegmentBuilder } from "./engine.js";
import { DatasetAdapter, MicAdapter } from "./adapters.js";
import { MemoryProbe, MEMORY_DEFINITIONS, MANUAL_SOURCES } from "./memory.js";
import { Scorer } from "./scorer.js";
import * as R from "./report.js";

export const SCHEMA = "silero-vad-browser-bench/1";
export const FEATURES = { MEMORY_DEFINITIONS, MANUAL_SOURCES };

/* ---------------- worker RPC ---------------- */
export class WorkerClient {
  constructor(worker) {
    this.w = worker;
    this.seq = 0;
    this.pending = new Map();
    this.errors = [];
    this.onLive = null;
    this.w.onmessage = (e) => {
      const d = e.data;
      if (d && d.live !== undefined) { if (this.onLive) this.onLive(d.live); return; }
      const p = this.pending.get(d.id);
      if (!p) { if (d.result && d.result.ok === false) this.errors.push(d.result.error); return; }
      this.pending.delete(d.id);
      if (d.result && d.result.ok === false) p.reject(new Error(d.result.error)); else p.resolve(d.result);
    };
    this.w.onerror = (e) => {
      const err = new Error(`worker error: ${e.message || e}`);
      for (const p of this.pending.values()) p.reject(err);
      this.pending.clear();
      this.errors.push(err.message);
    };
  }
  call(type, payload = {}, transfer = []) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => { this.pending.set(id, { resolve, reject }); this.w.postMessage({ id, type, ...payload }, transfer); });
  }
  post(type, payload, transfer = []) { this.w.postMessage({ id: ++this.seq, type, ...payload }, transfer); }
  terminate() { this.w.terminate(); }
}

/* ---------------- samplers ---------------- */
export class LagSampler {
  constructor(intervalMs = 10) { this.interval = intervalMs; this.lags = []; this.timer = null; }
  start() {
    this.lags = [];
    this.last = performance.now();
    this.timer = setInterval(() => { const n = performance.now(); this.lags.push(Math.max(0, n - this.last - this.interval)); this.last = n; }, this.interval);
  }
  stop() { clearInterval(this.timer); const d = R.describe(this.lags); return d ? { ...d, intervalMs: this.interval, status: "measured", method: "setInterval drift on the main thread; max is the longest block of the event loop" } : { status: "failed", reason: "no samples" }; }
}

class HeapSampler {
  constructor(probe, ms = 200) { this.probe = probe; this.ms = ms; this.samples = []; }
  start() { this.timer = setInterval(() => { const m = this.probe.mainHeap(); if (m.status === "measured") this.samples.push(m.bytes); }, this.ms); }
  stop() { clearInterval(this.timer); const d = R.describe(this.samples); return d ? { status: "measured", metric: "js_heap_main_sampled", samples: d.n, peakBytes: d.max, minBytes: d.min, method: "performance.memory.usedJSHeapSize every 200 ms (main thread JS heap only)" } : { status: "unsupported", metric: "js_heap_main_sampled", peakBytes: null, reason: "performance.memory not implemented in this browser" }; }
}

/** Repeats measureUserAgentSpecificMemory while inference runs (Chromium only, needs cross-origin isolation). */
class UaPeakSampler {
  constructor(probe, now) { this.probe = probe; this.now = now; this.results = []; this.running = false; }
  start() { this.t0 = this.now(); this.running = true; this.loop = this.run(); }
  async run() { while (this.running) { const r = await this.probe.process(); if (r.status !== "measured") { this.status = r; return; } this.results.push({ atMs: this.now() - this.t0, bytes: r.bytes }); } }
  async stop() {
    this.running = false;
    await Promise.race([this.loop, new Promise((res) => setTimeout(res, 30000))]);
    if (this.status) return { status: this.status.status, peakBytes: null, reason: this.status.reason, metric: "ua_specific_memory" };
    if (!this.results.length) return { status: "not_captured", peakBytes: null, metric: "ua_specific_memory", reason: "no measurement completed while inference was running (each call can take seconds); see the post_inference checkpoint instead" };
    return { status: "measured", metric: "ua_specific_memory", peakBytes: Math.max(...this.results.map((r) => r.bytes)), samples: this.results, method: "max of measureUserAgentSpecificMemory calls completed during the inference phase" };
  }
}

/* ---------------- environment ---------------- */
export function browserInfo() {
  const ua = navigator.userAgent;
  let family = "unknown", version = null;
  const ff = ua.match(/Firefox\/([\d.]+)/);
  const ch = ua.match(/(?:Chrome|Chromium)\/([\d.]+)/);
  if (ff) { family = "firefox"; version = ff[1]; } else if (ch) { family = "chromium"; version = ch[1]; }
  const brands = navigator.userAgentData && navigator.userAgentData.brands ? navigator.userAgentData.brands.map((b) => `${b.brand} ${b.version}`) : null;
  return { family, version, brands, userAgent: ua };
}

function timerResolutionMs() {
  let best = Infinity;
  for (let k = 0; k < 20; k++) { const a = performance.now(); let b = a; while (b === a) b = performance.now(); best = Math.min(best, b - a); }
  return best;
}

function simdSupported() {
  try { return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11])); } catch { return false; }
}

export function environment() {
  return {
    browser: browserInfo(),
    platform: (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform,
    hardwareConcurrency: navigator.hardwareConcurrency || null,
    deviceMemoryGB: navigator.deviceMemory || null,
    crossOriginIsolated: !!self.crossOriginIsolated,
    sharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
    secureContext: !!self.isSecureContext,
    wasmSimd: simdSupported(),
    webgpuApiPresent: !!navigator.gpu,
    timerResolutionMs: timerResolutionMs(),
    origin: location.origin,
  };
}

export function defaultDeps() {
  return {
    createWorker: () => new Worker(new URL("./vad_worker.js", import.meta.url), { type: "module" }),
    now: () => performance.timeOrigin + performance.now(),
    perfNow: () => performance.now(),
    sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
    probe: new MemoryProbe(),
    environment,
    makeAdapter: (manifest) => new DatasetAdapter(manifest),
    longTasks: () => {
      if (typeof PerformanceObserver === "undefined" || !(PerformanceObserver.supportedEntryTypes || []).includes("longtask")) {
        return { stop: () => ({ status: "unsupported", reason: "Long Tasks API not implemented in this browser" }) };
      }
      const list = [];
      const po = new PerformanceObserver((l) => { for (const e of l.getEntries()) list.push(e.duration); });
      po.observe({ entryTypes: ["longtask"] });
      return { stop: () => { po.disconnect(); return { status: "measured", count: list.length, totalMs: list.reduce((a, b) => a + b, 0), maxMs: list.length ? Math.max(...list) : 0, method: "PerformanceObserver longtask (main thread tasks over 50 ms)" }; } };
    },
    visibility: () => {
      let hidden = document.visibilityState === "hidden";
      const h = () => { if (document.visibilityState === "hidden") hidden = true; };
      document.addEventListener("visibilitychange", h);
      return { stop: () => { document.removeEventListener("visibilitychange", h); return hidden; } };
    },
    mainResources: () => performance.getEntriesByType("resource").filter((e) => /vendor\/|models\//.test(e.name)).map((e) => ({ url: e.name, durationMs: +e.duration.toFixed(2), transferBytes: e.transferSize || null, encodedBytes: e.encodedBodySize || null, decodedBytes: e.decodedBodySize || null })),
    fetchJson: async (url) => { const r = await fetch(url, { cache: "no-store" }); if (!r.ok) throw new Error(`${url} ${r.status}`); return r.json(); },
  };
}

/* ---------------- engine initialisation (shared by benchmark and mic demo) ---------------- */
async function calibrateClock(client, deps, n = 30) {
  let best = null;
  for (let i = 0; i < n; i++) {
    const a = deps.now();
    const r = await client.call("ping");
    const b = deps.now();
    const rtt = b - a;
    if (!best || rtt < best.rttMs) best = { rttMs: rtt, offsetMs: r.abs - (a + b) / 2 };
  }
  return { ...best, uncertaintyMs: best.rttMs / 2, samples: n, method: "min-RTT ping; offset = worker clock minus main clock" };
}

export async function initEngine(cfg, deps, client, hooks = {}) {
  const init = { stages: {} };
  const t0 = deps.perfNow();
  const s = deps.perfNow();
  const cal = await calibrateClock(client, deps);
  init.workerStartupMs = deps.perfNow() - s;
  init.clockCalibration = cal;
  const imp = await client.call("importRuntime", { ortUrl: cfg.ortUrl, mjsUrl: cfg.mjsUrl, wasmUrl: cfg.wasmUrl, threads: cfg.threads });
  const wasm = await client.call("fetchWasm", { url: cfg.wasmUrl });
  init.runtimeInitializationMs = imp.ms;
  init.onnxruntimeWebVersion = imp.version;
  init.wasmRetrievalMs = wasm.ms;
  init.wasmBytes = wasm.bytes;
  if (hooks.afterRuntime) await hooks.afterRuntime();
  const model = await client.call("fetchModel", { url: cfg.modelUrl });
  init.modelRetrievalMs = model.ms;
  init.modelBytes = model.bytes;
  const sess = await client.call("createSession");
  init.sessionCreationMs = sess.ms;
  init.inputNames = sess.inputNames;
  init.outputNames = sess.outputNames;
  const warm = await client.call("warmup");
  init.warmupMs = warm.ms;
  init.totalInitializationMs = deps.perfNow() - t0;
  init.totalInitializationNote = "Wall time on the main thread from first ping to end of warm-up (includes worker start and clock calibration).";
  if (hooks.afterModel) await hooks.afterModel();
  if (cfg.diagnosticSession !== false) {
    const diag = await client.call("diagnosticSession");
    init.diagnosticSecondSessionMs = diag.ms;
    init.wasmInstantiationEstimateMs = Math.max(0, sess.ms - diag.ms);
    init.sessionCreationExcludingWasmMs = diag.ms;
    init.derivedNote = "wasmInstantiationEstimateMs = first session creation minus a second session creation (WASM already instantiated). Derived, not directly measured; ONNX Runtime Web does not expose WASM compile time separately. Model loading and session creation are one step in ORT.";
  }
  return init;
}

/* ---------------- benchmark ---------------- */
export class AbortError extends Error {}

export async function runBenchmark(cfg, deps, hooks = {}) {
  const log = hooks.log || (() => {});
  const progress = hooks.progress || (() => {});
  const checkAbort = () => { if (hooks.aborted && hooks.aborted()) throw new AbortError("aborted by user"); };
  const manifest = cfg.manifest;
  const mode = cfg.mode;
  const passes = Math.max(1, cfg.passes || 1);
  const rows = manifest.rows.slice(0, cfg.maxRows || manifest.rows.length);
  const scorer = new Scorer();
  const builder = new SegmentBuilder(manifest.vad);
  const createdAt = new Date().toISOString();
  const runStart = deps.perfNow();
  const vis = deps.visibility ? deps.visibility() : { stop: () => false };
  const unsupported = [];

  const worker = deps.createWorker();
  const client = new WorkerClient(worker);
  const checkpoints = [];
  let workerAlive = true;

  async function checkpoint(name, extra = {}) {
    checkAbort();
    log(`memory checkpoint: ${name}`);
    const metrics = {};
    metrics.ua_specific_memory = cfg.uaMemory === false ? { metric: "ua_specific_memory", status: "skipped", bytes: null, reason: "disabled in settings" } : await deps.probe.process();
    metrics.js_heap_main = deps.probe.mainHeap();
    metrics.js_heap_worker = workerAlive && client.seq > 0 ? await client.call("heap") : { metric: "js_heap_worker", status: "not_applicable", bytes: null, reason: "worker not running at this checkpoint" };
    metrics.manual_process_memory = deps.probe.blankManual();
    if (deps.probe.manualMode && cfg.manualPause && hooks.manualEntry) {
      const v = await hooks.manualEntry(name, MANUAL_SOURCES, extra.prompt || "");
      metrics.manual_process_memory = v && Number.isFinite(v.valueMB)
        ? { metric: "manual_process_memory", status: "provided", valueMB: v.valueMB, method: v.source, reason: null }
        : { metric: "manual_process_memory", status: "skipped", valueMB: null, method: null, reason: "user skipped this checkpoint" };
    }
    const cp = { name, atMs: deps.perfNow() - runStart, metrics };
    checkpoints.push(cp);
    if (hooks.checkpoint) hooks.checkpoint(cp);
  }

  try {
    /* phase 1: init */
    log("starting worker and initialising ONNX Runtime Web (WASM)");
    await checkpoint("baseline");
    const lagInit = new LagSampler(); lagInit.start();
    const init = await initEngine(cfg, deps, client, {
      afterRuntime: () => checkpoint("after_runtime_init"),
      afterModel: () => checkpoint("after_model_loading"),
    });
    const lagInitStats = lagInit.stop();
    const offsetMs = init.clockCalibration.offsetMs;
    log(`init done in ${init.totalInitializationMs.toFixed(0)} ms (${init.onnxruntimeWebVersion || "ort"})`);

    /* phase 2: dataset */
    checkAbort();
    const adapter = deps.makeAdapter(manifest);
    const recs = [];
    const lagData = new LagSampler(); lagData.start();
    const dataStart = deps.perfNow();
    for (let i = 0; i < rows.length; i++) {
      checkAbort();
      progress({ phase: "dataset", done: i, total: rows.length });
      let rec;
      for (let attempt = 1; ; attempt++) {
        try { rec = await adapter.load(rows[i]); break; }
        catch (e) { if (attempt >= 3) throw new Error(`row ${rows[i].n} (${rows[i].id}): ${e.message}`); log(`row ${rows[i].n} failed (${e.message}), retry ${attempt}`); await deps.sleep(1000 * attempt); }
      }
      recs.push(rec);
      log(`loaded row ${rows[i].n}: ${rec.id} ${(rec.pcm.length / SAMPLE_RATE).toFixed(2)} s, ${rec.labels.length} labels`);
    }
    const datasetLoadWallMs = deps.perfNow() - dataStart;
    const lagDataStats = lagData.stop();
    const datasetBuffers = {
      pcmBytes: recs.reduce((t, r) => t + r.pcm.byteLength, 0),
      labelBytes: recs.reduce((t, r) => t + r.labels.byteLength, 0),
      wavBytesTransient: recs.reduce((t, r) => t + r.wavBytes, 0),
      note: "PCM and label arrays stay in the main thread for the whole run; downloaded WAV bytes are released after decoding. This is kept separate from model/runtime memory.",
    };
    datasetBuffers.retainedBytes = datasetBuffers.pcmBytes + datasetBuffers.labelBytes;
    await checkpoint("after_dataset_decoding");

    /* phase 3: inference */
    const rawInfer = [], rawQueue = [], rawLatency = [], rawJitter = [];
    const results = recs.map((r) => ({
      n: r.entry.n, config: r.entry.config, datasetIndex: r.entry.datasetIndex, id: r.id, idMatchesManifest: r.idMatchesManifest,
      pcmSha256: r.pcmSha256, samples: r.pcm.length, audioSec: r.pcm.length / SAMPLE_RATE,
      source: { sampleRate: r.sourceSampleRate, channels: r.sourceChannels, bits: r.sourceBits, wavBytes: r.wavBytes },
      load: r.timings, passes: [],
    }));
    const heapS = new HeapSampler(deps.probe); heapS.start();
    const uaS = new UaPeakSampler(deps.probe, deps.now);
    if (cfg.uaMemory !== false) uaS.start();
    const lagInf = new LagSampler(); lagInf.start();
    const longTasks = deps.longTasks ? deps.longTasks() : { stop: () => ({ status: "unsupported" }) };
    const offlineBlock = cfg.offlineBlockSamples || 8192;
    const infStart = deps.perfNow();
    const waitUntil = async (target) => { for (;;) { const d = target - deps.now(); if (d <= 0) return; if (d > 3) await deps.sleep(d - 2); } };
    let baseProbs = null;
    for (let pass = 0; pass < passes; pass++) {
      if (pass === 0) baseProbs = [];
      for (let i = 0; i < recs.length; i++) {
        checkAbort();
        progress({ phase: "inference", pass: pass + 1, passes, done: i, total: recs.length });
        const rec = recs[i];
        const total = rec.pcm.length;
        await client.call("begin", { expectedChunks: Math.ceil(total / CHUNK) + 1, live: false });
        let chunkGenMs = 0;
        const wall0 = deps.perfNow();
        if (mode === "paced") {
          const t0 = deps.now();
          for (let off = 0; off < total; off += CHUNK) {
            const end = Math.min(off + CHUNK, total);
            const scheduled = t0 + end / (SAMPLE_RATE / 1000);
            await waitUntil(scheduled);
            const g0 = deps.perfNow();
            const block = adapter.blockAt(rec.pcm, off, CHUNK);
            chunkGenMs += deps.perfNow() - g0;
            client.post("push", { samples: block, sentAbs: deps.now(), scheduledAbs: scheduled }, [block.buffer]);
          }
        } else {
          for (let off = 0; off < total; off += offlineBlock) {
            const g0 = deps.perfNow();
            const block = adapter.blockAt(rec.pcm, off, offlineBlock);
            chunkGenMs += deps.perfNow() - g0;
            const t = deps.now();
            client.post("push", { samples: block, sentAbs: t, scheduledAbs: t }, [block.buffer]);
          }
        }
        const end = await client.call("end");
        const wallMs = deps.perfNow() - wall0;
        if (client.errors.length) throw new Error(`worker reported: ${client.errors[0]}`);
        const res = end.result;
        const pt = R.passTiming({ res, wallMs, chunkGenMs, audioSec: results[i].audioSec, mode, chunkMs: CHUNK_MS, offsetMs });
        results[i].passes.push(pt);
        rawInfer.push(res.inferMs);
        if (pt._raw) { rawQueue.push(pt._raw.queue); rawLatency.push(pt._raw.latency); rawJitter.push(pt._raw.sendJitter); }
        if (pass === 0) {
          const labels = rec.labels, n = labels.length, hop = results[i].audioSec / n;
          const segs = builder.build(res.probs, total);
          const segSec = segs.map((s) => [s.start / SAMPLE_RATE, s.end / SAMPLE_RATE]);
          const pred = scorer.frameMask(segSec, n, hop);
          const counts = scorer.counts(labels, pred);
          results[i].frames = n;
          results[i].hopSec = hop;
          results[i].truthSpeechFraction = labels.reduce((t, v) => t + v, 0) / n;
          results[i].segmentsSec = segSec;
          results[i].counts = counts;
          results[i].rates = scorer.rates(counts);
          results[i].auroc = scorer.auroc(scorer.frameScores(res.probs, n, hop), labels);
          const py = rec.entry.python;
          results[i].python = py ? { counts: py, delta: { tp: counts.tp - py.tp, fp: counts.fp - py.fp, tn: counts.tn - py.tn, fn: counts.fn - py.fn }, rates: scorer.rates(py) } : null;
          results[i].probs = Array.from(res.probs, (v) => Math.round(v * 1e6) / 1e6);
          results[i].determinism = { maxAbsProbDiffVsFirstPass: 0 };
          baseProbs[i] = res.probs;
        } else {
          let d = 0;
          const b = baseProbs[i];
          for (let k = 0; k < b.length; k++) d = Math.max(d, Math.abs(b[k] - res.probs[k]));
          results[i].determinism.maxAbsProbDiffVsFirstPass = Math.max(results[i].determinism.maxAbsProbDiffVsFirstPass, d);
        }
        if (hooks.recording) hooks.recording(results[i], pass);
      }
    }
    const inferenceWallMs = deps.perfNow() - infStart;
    const lagInfStats = lagInf.stop();
    const longTaskStats = longTasks.stop();
    const heapStats = heapS.stop();
    log("inference finished; waiting for peak memory measurement to settle");
    const uaPeak = cfg.uaMemory === false ? { status: "skipped", peakBytes: null, metric: "ua_specific_memory", reason: "disabled in settings" } : await uaS.stop();
    const hiddenDuringRun = vis.stop();
    await checkpoint("post_inference", { prompt: "Enter the highest Memory value you saw for this tab in about:processes during the inference run, or the current value." });

    /* phase 4: teardown */
    const resources = await client.call("resources");
    await client.call("dispose");
    workerAlive = false;
    client.terminate();
    const mainResources = deps.mainResources ? deps.mainResources() : [];
    recs.length = 0;
    await deps.sleep(500);
    await checkpoint("post_test");

    const aggregate = R.aggregate(results, { mode, chunkMs: CHUNK_MS, passes, rawInfer, rawQueue, rawLatency, rawJitter, pythonRef: manifest.pythonReference, scorer });
    const env = deps.environment();
    for (const cp of checkpoints) for (const m of Object.values(cp.metrics)) if (["unsupported", "failed", "not_applicable"].includes(m.status)) { const key = `${m.metric}: ${m.reason || m.status}`; if (!unsupported.includes(key)) unsupported.push(key); }
    if (longTaskStats.status === "unsupported") unsupported.push(`longtask: ${longTaskStats.reason}`);
    const cpu = {
      osCpuUtilisation: { status: "unsupported", reason: "Web pages cannot read per-tab or per-process CPU utilisation in Chrome or Firefox. Read it manually from Chrome Task Manager or Firefox about:processes if needed." },
      workerBusyFraction: { status: "measured", value: aggregate.performance.workerBusyFraction, method: "sum of per-chunk inference time in the worker divided by wall time. This is a duty-cycle proxy for one thread, not OS CPU percent." },
      mainThreadLagInit: lagInitStats, mainThreadLagDataset: lagDataStats, mainThreadLagInference: lagInfStats, longTasks: longTaskStats,
      hardwareConcurrency: env.hardwareConcurrency,
      backgroundTab: { hiddenDuringRun, note: hiddenDuringRun ? "The tab was hidden at some point: browsers throttle timers in hidden tabs, so paced timing and lag are unreliable. Repeat with the tab in the foreground." : "Tab stayed visible." },
    };
    const assets = await (deps.fetchJson ? deps.fetchJson(cfg.assetsManifestUrl).catch(() => null) : null);
    return {
      schema: SCHEMA, createdAt, runId: `${env.browser.family}-${mode}-${createdAt.replace(/[:.]/g, "-")}`,
      config: {
        model: "silero_vad.onnx", mode, executionProvider: "wasm", graphOptimizationLevel: "all", threads: cfg.threads, passes, rows: rows.length,
        sampleRate: SAMPLE_RATE, chunkSamples: CHUNK, chunkMs: CHUNK_MS, contextSamples: 64, offlineBlockSamples: mode === "offline" ? offlineBlock : null,
        vad: manifest.vad, dataset: manifest.dataset, split: manifest.split, selection: manifest.selection, frameLabelHopRule: "hop = recording duration / number of frame labels",
        inputMode: "digital dataset injection (no microphone, no speakers)",
      },
      environment: env,
      assets: {
        onnxruntimeWebVersion: init.onnxruntimeWebVersion || (assets && assets.onnxruntimeWeb && assets.onnxruntimeWeb.version) || null,
        onnxruntimeWeb: assets ? assets.onnxruntimeWeb || null : null, silero: assets && assets.sileroVad ? { version: assets.sileroVad.version, sha256: assets.sileroVad.file.sha256, bytes: assets.sileroVad.file.bytes } : null,
        note: "hashes come from assets_manifest.json written by fetch_assets.py, which verified them at download time",
      },
      initialization: init,
      dataset: { rows: rows.length, loadWallMs: datasetLoadWallMs, note: "Includes network time to the Hugging Face datasets server; reported separately from inference." },
      memory: { definitions: MEMORY_DEFINITIONS, manualMode: deps.probe.manualMode, checkpoints, peakInference: { ua: uaPeak, mainJsHeap: heapStats, note: "Peak is the maximum observed value; short spikes between samples can be missed." }, datasetBuffers, derived: R.memoryDerived(checkpoints, datasetBuffers) },
      cpu,
      recordings: results,
      aggregate,
      inferencePhaseWallMs: inferenceWallMs,
      resources: { worker: resources.entries, workerCrossOriginIsolated: resources.crossOriginIsolated, main: mainResources },
      unsupported,
      limitations: [
        "Frame labels are scored with hop = duration / label count and the same SegmentBuilder settings as the Python reference; compare counts with aggregate.accuracy.deltaVsPython.",
        "ONNX Runtime Web does not report WASM compile time or model parse time separately; the second-session estimate is derived.",
        "Timer resolution differs by browser (see environment.timerResolutionMs); Firefox may coarsen timestamps.",
      ],
    };
  } catch (e) {
    try { client.terminate(); } catch {}
    vis.stop();
    throw e;
  }
}

/* ---------------- production path: microphone demo ---------------- */
export async function runMicDemo(cfg, deps, hooks = {}) {
  const client = new WorkerClient(deps.createWorker());
  const init = await initEngine({ ...cfg, diagnosticSession: false }, deps, client);
  client.onLive = hooks.onProb || null;
  await client.call("begin", { expectedChunks: 4000, live: true });
  const mic = new MicAdapter();
  const info = await mic.start((block) => { const t = deps.now(); client.post("push", { samples: block, sentAbs: t, scheduledAbs: t }, [block.buffer]); });
  if (hooks.onStatus) hooks.onStatus(`microphone running (context ${info.contextRate} Hz -> ${SAMPLE_RATE} Hz), auto-stops after about 125 s`);
  return {
    init,
    async stop() {
      await mic.stop();
      const end = await client.call("end");
      const r = end.result;
      await client.call("dispose");
      client.terminate();
      const lat = new Float64Array(r.count);
      for (let i = 0; i < r.count; i++) lat[i] = r.endAbs[i] - init.clockCalibration.offsetMs - r.arrivalAbs[i];
      return { chunks: r.count, inferenceMs: R.describe(r.inferMs), arrivalToResultMs: R.describe(lat), speechChunkFraction: r.probs.filter((p) => p >= cfg.manifest.vad.threshold).length / r.count };
    },
  };
}

/* ---------------- saving ---------------- */
export function reportFileName(report) {
  return `silero_vad_${report.environment.browser.family}_${report.config.mode}_${report.createdAt.replace(/[:.]/g, "-")}.json`;
}

export async function saveReport(report) {
  const name = reportFileName(report);
  const res = await fetch(`/api/report?name=${encodeURIComponent(name)}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(report, null, 2) });
  if (!res.ok) throw new Error(`save failed: ${res.status} ${await res.text()}`);
  return res.json();
}
