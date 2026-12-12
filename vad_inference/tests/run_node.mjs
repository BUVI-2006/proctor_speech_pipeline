import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
globalThis.self = globalThis; globalThis.onmessage = null;
// --- shim worker around the REAL vad_worker.js ---
const shim = { onmessage: null, postMessage(d) { setImmediate(() => globalThis.onmessage({ data: d })); }, terminate() {} };
globalThis.postMessage = (msg) => setImmediate(() => shim.onmessage && shim.onmessage({ data: msg }));
await import(pathToFileURL(path.join(ROOT, "vad_worker.js")).href);

// --- fake network for the dataset adapter and asset fetches ---
const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "manifest.json"), "utf8"));
function wav(rate, samples) {
  const b = Buffer.alloc(44 + samples.length * 2);
  b.write("RIFF", 0); b.writeUInt32LE(36 + samples.length * 2, 4); b.write("WAVE", 8); b.write("fmt ", 12);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(rate, 24); b.writeUInt32LE(rate * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34);
  b.write("data", 36); b.writeUInt32LE(samples.length * 2, 40);
  samples.forEach((v, i) => b.writeInt16LE(Math.round(v * 32767), 44 + i * 2));
  return b;
}
const RATE = 8000, SECS = Number(process.env.SECS || 3), FRAMES = 60; // 0.05 s hop
const truthFor = (n) => Array.from({ length: FRAMES }, (_, i) => { const t = i * (SECS / FRAMES); return t >= 0.6 + 0.1 * n && t < 1.8 + 0.1 * n ? 1 : 0; });
const audioFor = (n) => { const t = truthFor(n); return Float32Array.from({ length: RATE * SECS }, (_, i) => (t[Math.min(FRAMES - 1, Math.floor((i / (RATE * SECS)) * FRAMES))] ? 0.3 * Math.sin(2 * Math.PI * 220 * i / RATE) : 0)); };
let fetchCount = 0;
globalThis.fetch = async (url) => {
  fetchCount++;
  const u = new URL(url);
  if (u.hostname === "rows.test") {
    const idx = Number(u.searchParams.get("offset")); const row = manifest.rows.find((r) => r.datasetIndex === idx && r.config === u.searchParams.get("config"));
    return new Response(JSON.stringify({ rows: [{ row: { id: row.id, audio: [{ src: `http://audio.test/${row.n}.wav`, type: "audio/wav" }], frame_labels: truthFor(row.n) }, truncated_cells: [] }] }));
  }
  if (u.hostname === "audio.test") { const n = Number(u.pathname.match(/(\d+)/)[1]); return new Response(wav(RATE, audioFor(n)), { headers: { "content-type": "audio/wav" } }); }
  return new Response(new Uint8Array(1024)); // wasm / model bytes
};
manifest.rowsApi = "http://rows.test/rows";

const B = await import(pathToFileURL(path.join(ROOT, "bench.js")).href);
const R = await import(pathToFileURL(path.join(ROOT, "report.js")).href);
const { MemoryProbe } = await import(pathToFileURL(path.join(ROOT, "memory.js")).href);
const { DatasetAdapter } = await import(pathToFileURL(path.join(ROOT, "adapters.js")).href);

function deps(family, version) {
  return {
    createWorker: () => shim, now: () => performance.timeOrigin + performance.now(), perfNow: () => performance.now(),
    sleep: (ms) => new Promise((r) => setTimeout(r, ms)), probe: new MemoryProbe(),
    environment: () => ({ browser: { family, version }, platform: "node", hardwareConcurrency: 4, crossOriginIsolated: false }),
    makeAdapter: (m) => new DatasetAdapter(m), longTasks: () => ({ stop: () => ({ status: "unsupported", reason: "node" }) }),
    visibility: () => ({ stop: () => false }), mainResources: () => [], fetchJson: async () => ({ onnxruntimeWeb: { version: "1.31.1" }, sileroVad: { version: "6.2.3", file: { sha256: "abc", bytes: 1024 } } }),
  };
}
const stub = pathToFileURL(path.join(ROOT, "tests/stub_ort.mjs")).href;
const cfg = (mode, extra = {}) => ({ mode, threads: 1, passes: mode === "paced" ? 1 : 3, maxRows: 3, manifest, manualPause: true, uaMemory: false,
  ortUrl: stub, mjsUrl: "x.mjs", wasmUrl: "http://wasm.test/x.wasm", modelUrl: "http://model.test/m.onnx", assetsManifestUrl: "a.json", ...extra });
const hooks = { log: () => {}, manualEntry: async (name) => ({ valueMB: 100 + name.length, source: "about:processes" }) };

const out = {};
for (const [fam, ver] of [["chromium", "130.0"], ["firefox", "131.0"]]) {
  for (const mode of ["offline", "paced"]) {
    const rep = await B.runBenchmark(cfg(mode), deps(fam, ver), hooks);
    JSON.parse(JSON.stringify(rep));
    out[`${fam}/${mode}`] = rep;
  }
}
fs.mkdirSync(path.join(ROOT, "tests/out"), { recursive: true });
for (const [k, v] of Object.entries(out)) fs.writeFileSync(path.join(ROOT, "tests/out", k.replace("/", "_") + ".json"), JSON.stringify(v));
const off = out["chromium/offline"], pac = out["chromium/paced"];
const assert = (c, m) => { if (!c) { console.error("FAIL:", m); process.exitCode = 1; } else console.log("ok:", m); };
assert(off.recordings.length === 3 && off.recordings.every((r) => r.idMatchesManifest), "3 recordings loaded, ids match manifest");
assert(off.recordings.every((r) => r.source.sampleRate === 8000 && r.samples === 16000 * SECS), "8 kHz WAV resampled to 16 kHz, correct length");
assert(off.recordings.every((r) => r.counts.tp + r.counts.fp + r.counts.tn + r.counts.fn === FRAMES), "TP+FP+TN+FN equals frame count");
assert(off.aggregate.accuracy.pooledRates.f1 > 0.9, `F1 sane on synthetic speech (${off.aggregate.accuracy.pooledRates.f1.toFixed(3)})`);
assert(off.recordings.every((r) => r.determinism.maxAbsProbDiffVsFirstPass === 0), "state reset: passes give identical probabilities");
assert(off.recordings.every((r) => r.passes.length === 3 && r.passes[0].chunks === Math.ceil(16000 * SECS / 512)), "chunk count per pass correct");
assert(off.aggregate.realtime.status === "not_applicable", "offline has no deadline metrics");
assert(pac.aggregate.realtime.missedDeadlines === 0 && Number.isFinite(pac.aggregate.realtime.chunkLatencyMs.p95), `paced: latency p95 ${pac.aggregate.realtime.chunkLatencyMs.p95.toFixed(2)} ms, 0 missed`);
assert(pac.aggregate.realtime.sendJitterMs.p95 < 15, `paced send jitter p95 ${pac.aggregate.realtime.sendJitterMs.p95.toFixed(2)} ms`);
assert(Math.abs(pac.recordings[0].passes[0].wallMs - SECS * 1000) < 400, `paced wall time about the audio length (${pac.recordings[0].passes[0].wallMs.toFixed(0)} ms)`);
assert(off.memory.checkpoints.map((c) => c.name).join() === "baseline,after_runtime_init,after_model_loading,after_dataset_decoding,post_inference,post_test", "6 memory checkpoints in order");
assert(off.memory.checkpoints.every((c) => c.metrics.manual_process_memory.status === "provided"), "manual memory entries recorded");
assert(off.memory.checkpoints[0].metrics.ua_specific_memory.status === "skipped" && off.unsupported.length > 0, "unsupported/skipped metrics marked, not fabricated");
assert(off.initialization.wasmInstantiationEstimateMs !== undefined && off.initialization.totalInitializationMs > 0, "initialization stages recorded");
assert(off.cpu.osCpuUtilisation.status === "unsupported", "OS CPU honestly unsupported");
const cmp = R.compareReports(Object.values(out), "offline");
assert(cmp.status === "ok" && cmp.identity.identicalPcmAndIds && cmp.identity.maxAbsProbabilityDifference === 0 && cmp.identity.identicalModelSha256, "Chromium vs Firefox comparison builds, identical inputs verified");
assert(R.compareReports([out["chromium/offline"]], "offline").status === "incomplete", "comparison reports missing browser");
console.log("fetch calls", fetchCount, "| chunk inference mean (stub)", off.aggregate.performance.chunkInferenceMs.mean.toFixed(4), "ms");
