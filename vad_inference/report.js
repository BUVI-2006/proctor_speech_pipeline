import { Scorer } from "./scorer.js";

export function describe(a) {
  const n = a ? a.length : 0;
  if (!n) return null;
  const s = Float64Array.from(a).sort();
  let sum = 0;
  for (let i = 0; i < n; i++) sum += s[i];
  const q = (p) => s[Math.min(n - 1, Math.max(0, Math.ceil(p * n) - 1))];
  return { n, min: s[0], max: s[n - 1], mean: sum / n, median: n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2, p95: q(0.95), p99: q(0.99), sum };
}

export function concat(arrays) {
  let n = 0;
  for (const a of arrays) n += a.length;
  const out = new Float64Array(n);
  let o = 0;
  for (const a of arrays) { out.set(a, o); o += a.length; }
  return out;
}

export function pooledCounts(list) {
  return list.reduce((t, c) => ({ tp: t.tp + c.tp, fp: t.fp + c.fp, tn: t.tn + c.tn, fn: t.fn + c.fn }), { tp: 0, fp: 0, tn: 0, fn: 0 });
}

/** Per-chunk delays for one pass. Worker timestamps are converted to the main-thread clock with offsetMs. */
export function pacedSeries(res, offsetMs, chunkMs) {
  const n = res.count;
  const queue = new Float64Array(n), latency = new Float64Array(n), sendJitter = new Float64Array(n), backlog = new Float64Array(n);
  let missed = 0, p = 0;
  for (let i = 0; i < n; i++) {
    const start = res.startAbs[i] - offsetMs;
    const end = res.endAbs[i] - offsetMs;
    queue[i] = start - res.arrivalAbs[i];
    latency[i] = end - res.scheduledAbs[i];
    sendJitter[i] = res.arrivalAbs[i] - res.scheduledAbs[i];
    if (latency[i] > chunkMs) missed++;
    while (p < i && res.endAbs[p] - offsetMs <= res.arrivalAbs[i]) p++;
    backlog[i] = i - p;
  }
  return { queue, latency, sendJitter, backlog, missed };
}

export function passTiming({ res, wallMs, chunkGenMs, audioSec, mode, chunkMs, offsetMs }) {
  const n = res.count, inf = describe(res.inferMs), audioMs = audioSec * 1000;
  const out = {
    chunks: n, audioMs, wallMs, chunkGenMs,
    rtf: wallMs / audioMs, rtfInference: inf.sum / audioMs,
    throughputChunksPerS: n / (wallMs / 1000), audioSecondsPerSecond: audioSec / (wallMs / 1000),
    inferenceMs: inf, workerBusyFraction: inf.sum / wallMs,
  };
  if (mode === "paced") {
    const s = pacedSeries(res, offsetMs, chunkMs);
    out.queueDelayMs = describe(s.queue);
    out.chunkLatencyMs = describe(s.latency);
    out.sendJitterMs = describe(s.sendJitter);
    out.maxBacklogChunks = describe(s.backlog).max;
    out.missedDeadlines = s.missed;
    out.missedDeadlineFraction = s.missed / n;
    out.completionLagMs = wallMs - audioMs;
    Object.defineProperty(out, "_raw", { value: { queue: s.queue, latency: s.latency, sendJitter: s.sendJitter }, enumerable: false });
  }
  return out;
}

export function aggregate(recs, ctx) {
  const scorer = ctx.scorer || new Scorer();
  const counts = pooledCounts(recs.map((r) => r.counts));
  const passes = recs.flatMap((r) => r.passes);
  const wall = passes.reduce((t, p) => t + p.wallMs, 0), audio = passes.reduce((t, p) => t + p.audioMs, 0);
  const infSum = passes.reduce((t, p) => t + p.inferenceMs.sum, 0), chunks = passes.reduce((t, p) => t + p.chunks, 0);
  const inf = describe(concat(ctx.rawInfer));
  const f1s = recs.map((r) => r.rates.f1).filter((v) => v !== null), aucs = recs.map((r) => r.auroc).filter((v) => v !== null);
  const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  const out = {
    mode: ctx.mode, recordings: recs.length, passesPerRecording: ctx.passes,
    accuracy: {
      pooledCounts: counts, pooledRates: scorer.rates(counts), macroF1: mean(f1s), macroAuroc: mean(aucs),
      pythonReferencePooled: ctx.pythonRef ? ctx.pythonRef.pooled : null,
      pythonReferenceRates: ctx.pythonRef ? scorer.rates(ctx.pythonRef.pooled) : null,
      deltaVsPython: ctx.pythonRef ? Object.fromEntries(Object.keys(counts).map((k) => [k, counts[k] - ctx.pythonRef.pooled[k]])) : null,
    },
    performance: {
      chunks, totalAudioMs: audio, totalWallMs: wall,
      rtf: wall / audio, rtfInference: infSum / audio, pythonReferenceRtf: ctx.pythonRef ? ctx.pythonRef.overallRtf : null,
      throughputChunksPerS: chunks / (wall / 1000), audioSecondsPerSecond: audio / wall,
      chunkInferenceMs: inf, chunkGenerationMsTotal: passes.reduce((t, p) => t + p.chunkGenMs, 0),
      workerBusyFraction: infSum / wall,
      rtfNote: ctx.mode === "paced"
        ? "In paced mode wall time is dominated by the audio duration, so rtf is about 1 by construction; use rtfInference, latency and deadline metrics."
        : "Wall time per recording runs from the first block sent to end() resolved.",
    },
  };
  if (ctx.mode === "paced") {
    const missed = passes.reduce((t, p) => t + p.missedDeadlines, 0);
    out.realtime = {
      queueDelayMs: describe(concat(ctx.rawQueue)), chunkLatencyMs: describe(concat(ctx.rawLatency)), sendJitterMs: describe(concat(ctx.rawJitter)),
      maxBacklogChunks: Math.max(...passes.map((p) => p.maxBacklogChunks)),
      missedDeadlines: missed, missedDeadlineFraction: missed / chunks, deadlineMs: ctx.chunkMs,
      deadlineDefinition: "chunk latency = result ready time minus the moment the chunk's last sample was available; missed if it exceeds one chunk duration",
    };
  } else {
    out.realtime = { status: "not_applicable", reason: "queue delays and deadlines are only meaningful in paced mode" };
  }
  return out;
}

export function memoryDerived(checkpoints, datasetBuffers) {
  const get = (name, metric) => {
    const c = checkpoints.find((x) => x.name === name);
    const m = c && c.metrics[metric];
    return m && m.status === "measured" ? m.bytes : null;
  };
  const diff = (a, b) => (a === null || b === null ? null : a - b);
  const out = {};
  for (const metric of ["ua_specific_memory", "js_heap_main", "js_heap_worker"]) {
    const base = get("baseline", metric);
    out[metric] = {
      runtimeInitBytes: diff(get("after_runtime_init", metric), base),
      modelLoadingBytes: diff(get("after_model_loading", metric), get("after_runtime_init", metric)),
      runtimePlusModelBytes: diff(get("after_model_loading", metric), base),
      datasetDecodingBytes: diff(get("after_dataset_decoding", metric), get("after_model_loading", metric)),
      inferenceBytes: diff(get("post_inference", metric), get("after_dataset_decoding", metric)),
      retainedAfterTestBytes: diff(get("post_test", metric), base),
    };
  }
  out.datasetBuffersExactBytes = datasetBuffers.retainedBytes;
  out.note = "Dataset buffer size is counted exactly from the arrays we hold. Measured deltas between checkpoints also include transient WAV buffers and garbage-collector timing, so treat them as estimates; null means the browser could not measure that metric.";
  return out;
}

export const pct = (v, d = 2) => (v === null || v === undefined ? "n/a" : (v * 100).toFixed(d) + "%");
export const num = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toFixed(d));
export const mb = (bytes, d = 1) => (bytes === null || bytes === undefined ? "n/a" : (bytes / 1048576).toFixed(d));

const g = (r, path) => path.split(".").reduce((o, k) => (o === null || o === undefined ? null : o[k]), r);
const cpMetric = (r, name, metric) => { const c = r.memory.checkpoints.find((x) => x.name === name); const m = c && c.metrics[metric]; return m && m.status === "measured" ? m.bytes / 1048576 : null; };

/** Compare the latest report per browser family for one mode. */
export function compareReports(reports, mode) {
  const latest = {};
  for (const r of reports.filter((x) => x.schema && x.config.mode === mode)) {
    const f = r.environment.browser.family;
    if (!latest[f] || r.createdAt > latest[f].createdAt) latest[f] = r;
  }
  const c = latest.chromium, f = latest.firefox;
  if (!c || !f) return { status: "incomplete", have: Object.keys(latest), mode };
  const def = [
    ["Browser version", "environment.browser.version"], ["ONNX Runtime Web", "assets.onnxruntimeWebVersion"], ["Execution provider", "config.executionProvider"], ["Threads requested", "config.threads"],
    ["Total initialization (ms)", "initialization.totalInitializationMs"], ["Runtime initialization (ms)", "initialization.runtimeInitializationMs"],
    ["Model retrieval (ms)", "initialization.modelRetrievalMs"], ["Session creation (ms)", "initialization.sessionCreationMs"], ["Warm-up (ms)", "initialization.warmupMs"],
    ["Chunk inference mean (ms)", "aggregate.performance.chunkInferenceMs.mean"], ["Chunk inference p95 (ms)", "aggregate.performance.chunkInferenceMs.p95"], ["Chunk inference max (ms)", "aggregate.performance.chunkInferenceMs.max"],
    ["RTF (wall / audio)", "aggregate.performance.rtf"], ["RTF (inference only)", "aggregate.performance.rtfInference"], ["Throughput (chunks/s)", "aggregate.performance.throughputChunksPerS"],
    ["Worker busy fraction", "aggregate.performance.workerBusyFraction"], ["Main-thread lag max (ms), inference", "cpu.mainThreadLagInference.max"],
    ["Missed deadlines (paced)", "aggregate.realtime.missedDeadlines"], ["Chunk latency p95 (ms, paced)", "aggregate.realtime.chunkLatencyMs.p95"], ["Max backlog (chunks, paced)", "aggregate.realtime.maxBacklogChunks"],
    ["TP", "aggregate.accuracy.pooledCounts.tp"], ["FP", "aggregate.accuracy.pooledCounts.fp"], ["TN", "aggregate.accuracy.pooledCounts.tn"], ["FN", "aggregate.accuracy.pooledCounts.fn"],
    ["Precision", "aggregate.accuracy.pooledRates.precision"], ["Recall", "aggregate.accuracy.pooledRates.recall"], ["F1", "aggregate.accuracy.pooledRates.f1"],
    ["Accuracy", "aggregate.accuracy.pooledRates.accuracy"], ["False positive rate", "aggregate.accuracy.pooledRates.falsePositiveRate"], ["False negative rate", "aggregate.accuracy.pooledRates.falseNegativeRate"],
  ];
  const rows = def.map(([label, p]) => [label, g(c, p), g(f, p)]);
  rows.push(["Page memory, runtime + model (MB, Chromium API)", g(c, "memory.derived.ua_specific_memory.runtimePlusModelBytes") === null ? null : g(c, "memory.derived.ua_specific_memory.runtimePlusModelBytes") / 1048576, g(f, "memory.derived.ua_specific_memory.runtimePlusModelBytes") === null ? null : g(f, "memory.derived.ua_specific_memory.runtimePlusModelBytes") / 1048576]);
  rows.push(["Worker JS heap after model (MB)", cpMetric(c, "after_model_loading", "js_heap_worker"), cpMetric(f, "after_model_loading", "js_heap_worker")]);
  const sameHashes = c.recordings.length === f.recordings.length && c.recordings.every((r, i) => r.pcmSha256 === f.recordings[i].pcmSha256 && r.id === f.recordings[i].id);
  let maxDiff = null;
  if (sameHashes) {
    maxDiff = 0;
    c.recordings.forEach((r, i) => {
      const a = r.probs, b = f.recordings[i].probs;
      if (maxDiff === null) return;
      if (a && b && a.length === b.length) for (let k = 0; k < a.length; k++) maxDiff = Math.max(maxDiff, Math.abs(a[k] - b[k]));
      else maxDiff = null;
    });
  }
  const same = (p) => JSON.stringify(g(c, p)) === JSON.stringify(g(f, p));
  return {
    status: "ok", mode, chromeRunAt: c.createdAt, firefoxRunAt: f.createdAt, rows,
    perRecording: c.recordings.map((r, i) => ({ n: r.n, id: r.id, chromeF1: r.rates.f1, firefoxF1: f.recordings[i].rates.f1, chromeMeanInferMs: r.passes[0].inferenceMs.mean, firefoxMeanInferMs: f.recordings[i].passes[0].inferenceMs.mean })),
    identity: { identicalPcmAndIds: sameHashes, identicalModelSha256: same("assets.silero.sha256"), identicalVadConfig: same("config.vad"), identicalOrtVersion: same("assets.onnxruntimeWebVersion"), maxAbsProbabilityDifference: maxDiff },
  };
}
