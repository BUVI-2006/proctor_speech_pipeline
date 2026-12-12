import { MicAdapter } from "./adapters.js";
import { SpeechTracker } from "./tracker.js";
import { encodeWav } from "./audio.js";

// Session State
let isRecording = false;
let sessionStartTime = 0;
let sessionTimerInterval = null;
let currentSessionId = "";
let sessionStartedAt = null;
let sessionEndedAt = null;

let sessionSegments = [];
let successfulTranscriptions = 0;
let failedTranscriptions = 0;

// Dependencies
const micAdapter = new MicAdapter();
let vadWorker = null;
let compressionWorker = null;
let compressionReady = false;
let compressionSeq = 0;
const pendingCompressions = new Map();
let tracker = null;
let chunkSeq = 0;
const pendingChunks = new Map();

// DOM Elements
const micStatus = document.getElementById("micStatus");
const sttStatus = document.getElementById("sttStatus");
const classifierStatus = document.getElementById("classifierStatus");
const compressionStatus = document.getElementById("compressionStatus");
const modelStatus = document.getElementById("modelStatus");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const downloadReportBtn = document.getElementById("downloadReportBtn");
const viewReportBtn = document.getElementById("viewReportBtn");
const clearStatsBtn = document.getElementById("clearStatsBtn");

const sessionTimer = document.getElementById("sessionTimer");
const vadStatePill = document.getElementById("vadStatePill");
const vadProbText = document.getElementById("vadProbText");
const probBarFill = document.getElementById("probBarFill");
const thresholdMarker = document.getElementById("thresholdMarker");
const thresholdLabel = document.getElementById("thresholdLabel");
const micRmsBar = document.getElementById("micRmsBar");
const micRmsText = document.getElementById("micRmsText");

const cfgThreshold = document.getElementById("cfgThreshold");
const cfgMinSpeech = document.getElementById("cfgMinSpeech");
const cfgMinSilence = document.getElementById("cfgMinSilence");
const cfgPreSpeech = document.getElementById("cfgPreSpeech");
const cfgPostSpeech = document.getElementById("cfgPostSpeech");
const cfgSttUrl = document.getElementById("cfgSttUrl");
const cfgClassifierUrl = document.getElementById("cfgClassifierUrl");
const cfgClassifierTopK = document.getElementById("cfgClassifierTopK");
const cfgClassifierThreshold = document.getElementById("cfgClassifierThreshold");
const cfgAudioFormat = document.getElementById("cfgAudioFormat");
const cfgMp3Bitrate = document.getElementById("cfgMp3Bitrate");

const statTotalAudio = document.getElementById("statTotalAudio");
const statSpeechDuration = document.getElementById("statSpeechDuration");
const statNonSpeechDuration = document.getElementById("statNonSpeechDuration");
const statSegmentsDetected = document.getElementById("statSegmentsDetected");
const statSentStt = document.getElementById("statSentStt");
const statSuccessStt = document.getElementById("statSuccessStt");
const statFailedStt = document.getElementById("statFailedStt");
const statRejectedChunks = document.getElementById("statRejectedChunks");
const statMissedSegments = document.getElementById("statMissedSegments");

const transcriptBody = document.getElementById("transcriptBody");
const emptyRow = document.getElementById("emptyRow");
const transcriptionCount = document.getElementById("transcriptionCount");

const reportModal = document.getElementById("reportModal");
const jsonReportCode = document.getElementById("jsonReportCode");
const closeModalBtn = document.getElementById("closeModalBtn");
const modalDownloadBtn = document.getElementById("modalDownloadBtn");

// Initialize Speech Tracker
function initTracker() {
  tracker = new SpeechTracker({
    threshold: parseFloat(cfgThreshold.value),
    minSpeechMs: parseInt(cfgMinSpeech.value, 10),
    minSilenceMs: parseInt(cfgMinSilence.value, 10),
    preSpeechMs: parseInt(cfgPreSpeech.value, 10),
    postSpeechMs: parseInt(cfgPostSpeech.value, 10),
  });

  // Only VAD-approved speech segments are sent to downstream models (STT & Classifier)
  tracker.onUtteranceEnd = handleSegment;
}

// Update Tracker configuration when inputs change
function updateTrackerConfig() {
  const thresh = parseFloat(cfgThreshold.value);
  tracker.updateConfig({
    threshold: thresh,
    minSpeechMs: parseInt(cfgMinSpeech.value, 10),
    minSilenceMs: parseInt(cfgMinSilence.value, 10),
    preSpeechMs: parseInt(cfgPreSpeech.value, 10),
    postSpeechMs: parseInt(cfgPostSpeech.value, 10),
  });

  thresholdMarker.style.left = `${(thresh * 100).toFixed(0)}%`;
  thresholdLabel.textContent = `Threshold: ${thresh.toFixed(2)}`;
}

[cfgThreshold, cfgMinSpeech, cfgMinSilence, cfgPreSpeech, cfgPostSpeech].forEach((el) => {
  el.addEventListener("input", updateTrackerConfig);
});

// Initialize VAD Worker
async function initVadWorker() {
  modelStatus.className = "badge yellow";
  modelStatus.innerHTML = '<span class="dot"></span> Silero VAD: Initializing...';

  try {
    vadWorker = new Worker(new URL("./vad_worker.js", import.meta.url), { type: "module" });

    vadWorker.onmessage = (e) => {
      const { id, type, ...res } = e.data;
      if (type === "init") {
        if (res.ok) {
          modelStatus.className = "badge green";
          modelStatus.innerHTML = '<span class="dot"></span> Silero VAD: Ready (WASM)';
          startBtn.disabled = false;
        } else {
          modelStatus.className = "badge red";
          modelStatus.innerHTML = `<span class="dot"></span> Silero VAD: Error (${res.error})`;
        }
      } else if (type === "processChunk") {
        const p = pendingChunks.get(id);
        if (p) {
          pendingChunks.delete(id);
          p(res);
        }
      }
    };

    vadWorker.onerror = (err) => {
      console.error("VAD Worker error:", err);
      modelStatus.className = "badge red";
      modelStatus.innerHTML = '<span class="dot"></span> Silero VAD: Worker Error';
    };

    const u = (p) => new URL(p.startsWith('/') ? p : '/' + p, location.origin).href;
    vadWorker.postMessage({
      id: "init",
      type: "init",
      ortUrl: u("vendor/ort/ort.wasm.min.mjs"),
      mjsUrl: u("vendor/ort/ort-wasm-simd-threaded.mjs"),
      wasmUrl: u("vendor/ort/ort-wasm-simd-threaded.wasm"),
      modelUrl: u("models/silero_vad.onnx"),
      threads: 1,
    });
  } catch (err) {
    console.error("Failed to spawn VAD worker:", err);
    modelStatus.className = "badge red";
    modelStatus.innerHTML = `<span class="dot"></span> Silero VAD: Load Failed (${err.message})`;
  }
}

function updateCompressionBadge() {
  if (!compressionStatus) return;
  const mode = cfgAudioFormat?.value || "mp3";
  if (mode === "wav") {
    compressionStatus.className = "badge slate";
    compressionStatus.innerHTML = '<span class="dot"></span> Encoder: WAV Fallback Selected';
    return;
  }
  if (compressionReady) {
    const kbps = cfgMp3Bitrate?.value || "64";
    compressionStatus.className = "badge green";
    compressionStatus.innerHTML = `<span class="dot"></span> Encoder: MP3 ${kbps}k (FFmpeg.wasm)`;
  } else {
    compressionStatus.className = "badge yellow";
    compressionStatus.innerHTML = '<span class="dot"></span> Encoder: Loading FFmpeg.wasm (WAV fallback active)';
  }
}

// Initialize FFmpeg.wasm Compression Web Worker
async function initCompressionWorker() {
  updateCompressionBadge();
  try {
    compressionWorker = new Worker(new URL("./compression_worker.js", import.meta.url), { type: "module" });

    compressionWorker.onmessage = (e) => {
      const { id, type, ...res } = e.data;
      if (type === "init") {
        if (res.ok) {
          compressionReady = true;
          updateCompressionBadge();
        } else {
          compressionReady = false;
          if (compressionStatus) {
            compressionStatus.className = "badge yellow";
            compressionStatus.innerHTML = `<span class="dot"></span> Encoder: Fallback WAV (${res.error})`;
          }
        }
      } else if (type === "compressWavToMp3") {
        const pending = pendingCompressions.get(id);
        if (pending) {
          pendingCompressions.delete(id);
          if (res.ok) pending.resolve(res);
          else pending.reject(new Error(res.error || "MP3 compression failed"));
        }
      }
    };

    compressionWorker.onerror = (err) => {
      console.warn("Compression worker error, WAV fallback will be used:", err);
      compressionReady = false;
      if (compressionStatus) {
        compressionStatus.className = "badge yellow";
        compressionStatus.innerHTML = '<span class="dot"></span> Encoder: Worker Error (WAV fallback)';
      }
    };

    const u = (p) => new URL(p.startsWith("/") ? p : "/" + p, location.origin).href;
    compressionWorker.postMessage({
      id: "init",
      type: "init",
      coreUrl: u("vendor/ffmpeg/ffmpeg-core.js"),
      wasmUrl: u("vendor/ffmpeg/ffmpeg-core.wasm"),
    });
  } catch (err) {
    console.warn("Failed to spawn compression worker, using WAV fallback:", err);
    compressionReady = false;
    updateCompressionBadge();
  }
}

async function compressWavToMp3InWorker(wavBlob, bitrateKbps = 64, sampleRate = 16000) {
  if (!compressionWorker || !compressionReady) {
    throw new Error("Compression worker not ready");
  }
  const wavBuffer = await wavBlob.arrayBuffer();
  return new Promise((resolve, reject) => {
    const id = ++compressionSeq;
    pendingCompressions.set(id, { resolve, reject });
    compressionWorker.postMessage(
      { id, type: "compressWavToMp3", wavBuffer, bitrateKbps, sampleRate },
      [wavBuffer]
    );
  });
}

if (cfgAudioFormat) cfgAudioFormat.addEventListener("change", updateCompressionBadge);
if (cfgMp3Bitrate) cfgMp3Bitrate.addEventListener("change", updateCompressionBadge);

// Process 512-sample chunk through VAD Worker
function runVadChunk(chunk) {
  return new Promise((resolve) => {
    const id = ++chunkSeq;
    pendingChunks.set(id, resolve);
    // Send a copy without neutering the source buffer
    vadWorker.postMessage({
      id,
      type: "processChunk",
      chunkId: id,
      chunk: new Float32Array(chunk),
    });
  });
}

function updateAudioMeter(rms) {
  if (!micRmsBar) return;
  // Scale RMS (speech is usually 0.01 to 0.25)
  const pct = Math.min(100, Math.round(rms * 400));
  micRmsBar.style.width = `${pct}%`;
  if (micRmsText) {
    micRmsText.textContent = (rms * 100).toFixed(1);
  }
}

// STT Server Health Monitoring (Port 8001)
async function checkSttHealth() {
  const url = cfgSttUrl.value.replace(/\/+$/, "");
  try {
    const res = await fetch(`${url}/health`, { method: "GET", mode: "cors" });
    if (res.ok) {
      const data = await res.json();
      sttStatus.className = "badge green";
      sttStatus.innerHTML = `<span class="dot"></span> STT: Connected (${data.stt_model || "Parakeet-TDT"})`;
    } else {
      sttStatus.className = "badge yellow";
      sttStatus.innerHTML = `<span class="dot"></span> STT: HTTP ${res.status}`;
    }
  } catch {
    sttStatus.className = "badge red";
    sttStatus.innerHTML = '<span class="dot"></span> STT: Disconnected (Port 8001)';
  }
}

// Audio Classifier Health Monitoring (Port 8002)
async function checkClassifierHealth() {
  if (!classifierStatus) return;
  const url = cfgClassifierUrl.value.replace(/\/+$/, "");
  try {
    const res = await fetch(`${url}/health`, { method: "GET", mode: "cors" });
    if (res.ok) {
      const data = await res.json();
      classifierStatus.className = "badge green";
      classifierStatus.innerHTML = `<span class="dot"></span> Classifier: Connected (${data.model || "EfficientAT (dymn10_as)"})`;
    } else {
      classifierStatus.className = "badge yellow";
      classifierStatus.innerHTML = `<span class="dot"></span> Classifier: HTTP ${res.status}`;
    }
  } catch {
    classifierStatus.className = "badge red";
    classifierStatus.innerHTML = '<span class="dot"></span> Classifier: Disconnected (Port 8002)';
  }
}

setInterval(() => {
  checkSttHealth();
  checkClassifierHealth();
}, 5000);

cfgSttUrl.addEventListener("change", checkSttHealth);
cfgClassifierUrl.addEventListener("change", checkClassifierHealth);

// Start Recording Session
async function startRecording() {
  if (isRecording) return;

  currentSessionId = "session-" + Date.now() + "-" + Math.random().toString(36).substring(2, 7);
  sessionStartedAt = new Date().toISOString();
  sessionEndedAt = null;
  sessionSegments = [];
  successfulTranscriptions = 0;
  failedTranscriptions = 0;

  tracker.reset();
  updateTrackerConfig();
  updateStatsDisplay();

  transcriptBody.innerHTML = "";
  transcriptBody.appendChild(emptyRow);
  emptyRow.style.display = "";
  transcriptionCount.textContent = "0 segments";

  micStatus.className = "badge yellow";
  micStatus.innerHTML = '<span class="dot"></span> Mic: Requesting...';

  try {
    const micInfo = await micAdapter.start(handleAudioChunk);
    isRecording = true;
    micStatus.className = "badge green";
    micStatus.innerHTML = `<span class="dot"></span> Mic: Active (${Math.round(micInfo.sampleRate / 1000)} kHz)`;
  } catch (err) {
    console.warn("Microphone hardware start failed (using simulated/audio input mode):", err);
    isRecording = true;
    micStatus.className = "badge yellow";
    micStatus.innerHTML = `<span class="dot"></span> Mic: Standby (${err.name || "simulated"})`;
  }

  startBtn.disabled = true;
  stopBtn.disabled = false;
  downloadReportBtn.disabled = true;
  viewReportBtn.disabled = true;

  sessionStartTime = performance.now();
  sessionTimerInterval = setInterval(updateTimerDisplay, 100);

  // Reset VAD state in worker
  vadWorker.postMessage({ id: "reset", type: "reset" });
}

// Audio Chunk Handler (512 Float32 samples at 16 kHz)
async function handleAudioChunk(chunk) {
  if (!isRecording) return;

  try {
    // 1. Calculate RMS energy for visual audio level meter
    let sumSq = 0;
    for (let i = 0; i < chunk.length; i++) {
      sumSq += chunk[i] * chunk[i];
    }
    const rms = Math.sqrt(sumSq / chunk.length);
    updateAudioMeter(rms);

    // 2. Run VAD inference
    const result = await runVadChunk(chunk);
    if (!result || typeof result.prob !== "number") return;
    const prob = result.prob;

    // 3. Live visual VAD meter
    const isSpeech = prob >= tracker.threshold;
    if (isSpeech) {
      vadStatePill.className = "vad-state-pill speech";
      vadStatePill.textContent = "SPEECH DETECTED";
    } else {
      vadStatePill.className = "vad-state-pill non-speech";
      vadStatePill.textContent = "NON-SPEECH";
    }

    vadProbText.textContent = prob.toFixed(2);
    probBarFill.style.width = `${Math.min(100, Math.round(prob * 100))}%`;

    // 4. Feed to streaming speech tracker
    tracker.processChunk(chunk, prob);

    // 5. Update session stats
    updateStatsDisplay();
  } catch (err) {
    console.error("Error in handleAudioChunk:", err);
  }
}

// Speech Segment Handler (receives ONLY VAD-approved SPEECH segments)
async function handleSegment(segment) {
  // Guard: Process strictly VAD-approved SPEECH segments
  if (segment.vad_decision !== "SPEECH") return;

  if (emptyRow.parentNode) {
    emptyRow.style.display = "none";
  }

  // Create WAV blob from speech segment Float32 PCM (used for playback, compression input, and WAV fallback)
  const wavBlob = encodeWav(segment.pcm, 16000);
  const audioUrl = URL.createObjectURL(wavBlob);
  const desiredMode = cfgAudioFormat?.value || "mp3";
  const bitrateKbps = parseInt(cfgMp3Bitrate?.value || "64", 10);

  const segmentRecord = {
    segment_id: segment.segment_id,
    start_time_seconds: segment.start_time_seconds,
    end_time_seconds: segment.end_time_seconds,
    duration_seconds: segment.duration_seconds,
    vad_decision: "SPEECH",
    audio_format: "wav",
    bitrate_kbps: null,
    wav_size_bytes: wavBlob.size,
    compressed_size_bytes: wavBlob.size,
    compression_ratio: 1.0,
    compression_time_ms: 0,
    compression_fallback: false,
    sent_to_stt: true,
    transcription_status: "TRANSCRIBING",
    stt_status: "TRANSCRIBING",
    transcript: "",
    stt_processing_time_ms: 0,
    stt_decode_time_ms: 0,
    stt_roundtrip_ms: 0,
    sent_to_classifier: true,
    classification_status: "CLASSIFYING",
    classifier_status: "CLASSIFYING",
    classification_model: "EfficientAT (dymn10_as)",
    classification_time_ms: 0,
    classifier_decode_time_ms: 0,
    classifier_roundtrip_ms: 0,
    top_class: null,
    top_score: 0.0,
    predictions: [],
    classification_predictions: [],
    audio_url: audioUrl,
  };

  sessionSegments.push(segmentRecord);
  renderTranscriptRow(segmentRecord);
  updateStatsDisplay();

  // Compress WAV -> MP3 in Web Worker (with transparent fallback to WAV)
  let payloadBlob = wavBlob;
  let payloadContentType = "audio/wav";

  if (desiredMode === "mp3" && compressionReady) {
    try {
      const compRes = await compressWavToMp3InWorker(wavBlob, bitrateKbps, 16000);
      payloadBlob = new Blob([compRes.mp3Bytes], { type: "audio/mpeg" });
      payloadContentType = "audio/mpeg";
      segmentRecord.audio_format = "mp3";
      segmentRecord.bitrate_kbps = bitrateKbps;
      segmentRecord.compressed_size_bytes = payloadBlob.size;
      segmentRecord.compression_ratio = Number((wavBlob.size / Math.max(1, payloadBlob.size)).toFixed(2));
      segmentRecord.compression_time_ms = Number(compRes.compressionTimeMs.toFixed(2));
    } catch (err) {
      console.warn(`Segment #${segment.segment_id} MP3 compression failed, falling back to WAV:`, err);
      segmentRecord.compression_fallback = true;
    }
  } else if (desiredMode === "mp3" && !compressionReady) {
    segmentRecord.compression_fallback = true;
  }

  updatePayloadInRow(segmentRecord);

  // 1. Dispatch Audio Event Classification (Port 8002) for this speech segment
  // Detects whether the speech segment contains background noise and classifies it
  const classificationPromise = (async () => {
    const classUrl = new URL(cfgClassifierUrl.value.replace(/\/+$/, "") + "/classify");
    classUrl.searchParams.set("segment_id", String(segment.segment_id));
    classUrl.searchParams.set("start_time", String(segment.start_time_seconds));
    classUrl.searchParams.set("end_time", String(segment.end_time_seconds));
    classUrl.searchParams.set("vad_decision", "SPEECH");
    classUrl.searchParams.set("top_k", cfgClassifierTopK.value || "5");
    classUrl.searchParams.set("score_threshold", cfgClassifierThreshold.value || "0.05");

    const tReqStart = performance.now();
    try {
      const res = await fetch(classUrl, {
        method: "POST",
        headers: {
          "Content-Type": payloadContentType,
          "X-Segment-Id": String(segment.segment_id),
          "X-Start-Time": String(segment.start_time_seconds),
          "X-End-Time": String(segment.end_time_seconds),
          "X-Vad-Decision": "SPEECH",
        },
        body: payloadBlob,
        mode: "cors",
      });
      segmentRecord.classifier_roundtrip_ms = Number((performance.now() - tReqStart).toFixed(2));

      if (res.ok) {
        const data = await res.json();
        if (data.status === "SUCCESS") {
          segmentRecord.classification_status = "SUCCESS";
          segmentRecord.classifier_status = "SUCCESS";
          segmentRecord.predictions = data.predictions || [];
          segmentRecord.classification_predictions = data.predictions || [];
          segmentRecord.top_class = data.top_class || "-";
          segmentRecord.top_score = data.top_score || 0.0;
          segmentRecord.classification_time_ms = data.classification_time_ms || 0;
          segmentRecord.classifier_decode_time_ms = data.decode_time_ms || 0;
          segmentRecord.classification_model = data.model || "EfficientAT (dymn10_as)";
        } else {
          segmentRecord.classification_status = "FAILED";
          segmentRecord.classifier_status = "FAILED";
          segmentRecord.classification_error = data.error || "Unknown classification error";
        }
      } else {
        segmentRecord.classification_status = "FAILED";
        segmentRecord.classifier_status = "FAILED";
        segmentRecord.classification_error = `HTTP ${res.status}`;
      }
    } catch (err) {
      console.error(`Classification request failed for speech segment ${segment.segment_id}:`, err);
      segmentRecord.classification_status = "FAILED";
      segmentRecord.classifier_status = "FAILED";
      segmentRecord.classification_error = err.message;
    }

    updateClassificationInRow(segmentRecord);
  })();

  // 2. Dispatch STT (Port 8001) for this speech segment
  const sttPromise = (async () => {
    const sttUrl = cfgSttUrl.value.replace(/\/+$/, "") + "/transcribe";
    const tReqStart = performance.now();

    try {
      const res = await fetch(sttUrl, {
        method: "POST",
        headers: {
          "Content-Type": payloadContentType,
          "X-Segment-Id": String(segment.segment_id),
        },
        body: payloadBlob,
        mode: "cors",
      });
      segmentRecord.stt_roundtrip_ms = Number((performance.now() - tReqStart).toFixed(2));

      if (res.ok) {
        const data = await res.json();
        if (data.status === "SUCCESS") {
          segmentRecord.transcription_status = "SUCCESS";
          segmentRecord.stt_status = "SUCCESS";
          segmentRecord.transcript = data.transcript || "(silence / no speech)";
          segmentRecord.stt_processing_time_ms = data.stt_processing_time_ms;
          segmentRecord.stt_decode_time_ms = data.decode_time_ms || 0;
          successfulTranscriptions++;
        } else {
          segmentRecord.transcription_status = "FAILED";
          segmentRecord.stt_status = "FAILED";
          segmentRecord.transcript = `Error: ${data.error || "Unknown STT error"}`;
          failedTranscriptions++;
        }
      } else {
        segmentRecord.transcription_status = "FAILED";
        segmentRecord.stt_status = "FAILED";
        segmentRecord.transcript = `HTTP ${res.status}: Transcription failed`;
        failedTranscriptions++;
      }
    } catch (err) {
      console.error(`Transcription request failed for speech segment ${segment.segment_id}:`, err);
      segmentRecord.transcription_status = "FAILED";
      segmentRecord.stt_status = "FAILED";
      segmentRecord.transcript = `Network Error: ${err.message}`;
      failedTranscriptions++;
    }

    updateSttInRow(segmentRecord);
    updateStatsDisplay();
  })();

  await Promise.allSettled([classificationPromise, sttPromise]);
}

// Stop Recording Session
async function stopRecording() {
  if (!isRecording) return;
  isRecording = false;

  clearInterval(sessionTimerInterval);
  await micAdapter.stop();
  tracker.stop();

  // Allow brief tick for in-flight segment requests to complete
  await new Promise((r) => setTimeout(r, 400));

  sessionEndedAt = new Date().toISOString();

  micStatus.className = "badge slate";
  micStatus.innerHTML = '<span class="dot"></span> Mic: Stopped';

  vadStatePill.className = "vad-state-pill non-speech";
  vadStatePill.textContent = "NON-SPEECH";
  vadProbText.textContent = "0.00";
  probBarFill.style.width = "0%";
  if (micRmsBar) micRmsBar.style.width = "0%";

  startBtn.disabled = false;
  stopBtn.disabled = true;
  downloadReportBtn.disabled = false;
  viewReportBtn.disabled = false;

  updateStatsDisplay();

  // Auto-save and download JSON report
  const report = buildSessionReport();
  saveReportToServer(report);
  downloadJsonReport(report);
}

// Build Session Report (preserves Section 6 schema and extends with audio classification)
function buildSessionReport() {
  const stats = tracker ? tracker.stats : { totalAudioSeconds: 0, speechDurationSeconds: 0, nonSpeechDurationSeconds: 0, rejectedNonSpeechChunks: 0 };
  const totalAudioSec = stats.totalAudioSeconds;
  const speechSec = stats.speechDurationSeconds;
  const nonSpeechSec = stats.nonSpeechDurationSeconds;

  const speechSegmentsCount = sessionSegments.length;

  const cleanSegments = sessionSegments.map((s) => ({
    segment_id: s.segment_id,
    start_time_seconds: s.start_time_seconds,
    end_time_seconds: s.end_time_seconds,
    duration_seconds: s.duration_seconds,
    vad_decision: "SPEECH",
    audio_format: s.audio_format,
    bitrate_kbps: s.bitrate_kbps,
    wav_size_bytes: s.wav_size_bytes,
    compressed_size_bytes: s.compressed_size_bytes,
    compression_ratio: s.compression_ratio,
    compression_time_ms: s.compression_time_ms,
    compression_fallback: s.compression_fallback,
    sent_to_stt: true,
    sent_to_classifier: true,
    transcription_status: s.transcription_status,
    stt_status: s.stt_status || s.transcription_status,
    transcript: s.transcript,
    stt_processing_time_ms: s.stt_processing_time_ms,
    stt_decode_time_ms: s.stt_decode_time_ms,
    stt_roundtrip_ms: s.stt_roundtrip_ms,
    classification_status: s.classification_status,
    classifier_status: s.classifier_status || s.classification_status,
    classification_model: s.classification_model,
    classification_time_ms: s.classification_time_ms,
    classifier_decode_time_ms: s.classifier_decode_time_ms,
    classifier_roundtrip_ms: s.classifier_roundtrip_ms,
    top_class: s.top_class,
    top_score: s.top_score,
    predictions: s.predictions,
    classification_predictions: s.classification_predictions || s.predictions,
  }));

  return {
    session: {
      session_id: currentSessionId || "session-" + Date.now(),
      started_at: sessionStartedAt || new Date().toISOString(),
      ended_at: sessionEndedAt || new Date().toISOString(),
      total_audio_duration_seconds: totalAudioSec,
    },
    configuration: {
      vad_model: "Silero VAD ONNX",
      vad_threshold: tracker.threshold,
      audio_transport_format: cfgAudioFormat?.value || "mp3",
      mp3_bitrate_kbps: parseInt(cfgMp3Bitrate?.value || "64", 10),
      ffmpeg_wasm_ready: compressionReady,
      stt_model: "Parakeet-TDT-0.6B-v3",
      stt_runtime: "onnx-asr",
      classifier_model: "EfficientAT (dymn10_as)",
      classifier_runtime: "PyTorch (32 kHz resampled)",
      sample_rate: 16000,
      channels: 1,
      min_speech_ms: tracker.minSpeechMs,
      min_silence_ms: tracker.minSilenceMs,
      pre_speech_ms: tracker.preSpeechMs,
      post_speech_ms: tracker.postSpeechMs,
    },
    statistics: {
      total_audio_duration_seconds: totalAudioSec,
      speech_duration_seconds: speechSec,
      non_speech_duration_seconds: nonSpeechSec,
      speech_segments_detected: speechSegmentsCount,
      speech_segments_sent_to_stt: speechSegmentsCount,
      speech_segments_sent_to_classifier: speechSegmentsCount,
      non_speech_segments_sent_to_classifier: 0,
      total_segments_processed: speechSegmentsCount,
      successful_transcriptions: successfulTranscriptions,
      failed_transcriptions: failedTranscriptions,
      rejected_non_speech_chunks: stats.rejectedNonSpeechChunks,
      rejected_vad_chunks: stats.rejectedNonSpeechChunks,
      missed_speech_segments: null,
    },
    segments: cleanSegments,
  };
}

// Download JSON Report file to user disk
function downloadJsonReport(report) {
  const doc = report || buildSessionReport();
  const jsonStr = JSON.stringify(doc, null, 2);
  const blob = new Blob([jsonStr], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `vad_stt_report_${doc.session.session_id}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// Send report to server.py backup endpoint
async function saveReportToServer(report) {
  try {
    await fetch("/api/save-report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(report),
    });
  } catch (err) {
    console.warn("Could not save report backup to server:", err);
  }
}

// UI Updating functions
function updateTimerDisplay() {
  const elapsedMs = performance.now() - sessionStartTime;
  const totalSec = Math.floor(elapsedMs / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  const tenths = Math.floor((elapsedMs % 1000) / 100);
  sessionTimer.textContent = `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

function updateStatsDisplay() {
  const stats = tracker ? tracker.stats : { totalAudioSeconds: 0, speechDurationSeconds: 0, nonSpeechDurationSeconds: 0, rejectedNonSpeechChunks: 0 };
  const speechSegmentsCount = sessionSegments.filter((s) => s.vad_decision === "SPEECH").length;

  statTotalAudio.textContent = `${stats.totalAudioSeconds.toFixed(1)} s`;
  statSpeechDuration.textContent = `${stats.speechDurationSeconds.toFixed(1)} s`;
  statNonSpeechDuration.textContent = `${stats.nonSpeechDurationSeconds.toFixed(1)} s`;
  statSegmentsDetected.textContent = speechSegmentsCount;
  statSentStt.textContent = speechSegmentsCount;
  statSuccessStt.textContent = successfulTranscriptions;
  statFailedStt.textContent = failedTranscriptions;
  statRejectedChunks.textContent = stats.rejectedNonSpeechChunks;
  transcriptionCount.textContent = `${sessionSegments.length} speech segment${sessionSegments.length === 1 ? "" : "s"}`;
}

function renderTranscriptRow(segment) {
  const tr = document.createElement("tr");
  tr.id = `row-${segment.segment_id}`;

  const vadBadge = '<span class="badge green">SPEECH</span>';
  const sttBadge = '<span class="badge yellow">TRANSCRIBING...</span>';
  const initialTranscript = '<span class="transcript-text" style="color:var(--text-muted); font-style:italic;">Transcribing speech...</span>';

  tr.innerHTML = `
    <td style="font-family:ui-monospace,monospace; font-weight:700;">#${segment.segment_id}</td>
    <td style="font-family:ui-monospace,monospace; color:var(--text-muted);">+${segment.start_time_seconds.toFixed(2)}s</td>
    <td style="font-family:ui-monospace,monospace;">${segment.duration_seconds.toFixed(2)}s</td>
    <td class="payload-cell" style="font-family:ui-monospace,monospace; font-size:0.75rem; color:var(--text-muted);">Encoding...</td>
    <td>${vadBadge}</td>
    <td class="cls-cell"><span class="badge yellow">CLASSIFYING...</span></td>
    <td class="cls-time-cell timing-badge">-</td>
    <td class="status-cell">${sttBadge}</td>
    <td class="time-cell timing-badge">-</td>
    <td class="transcript-cell">${initialTranscript}</td>
    <td>
      <button class="audio-btn" title="Listen to this audio segment" data-url="${segment.audio_url}">
        ▶ Play
      </button>
    </td>
  `;

  const playBtn = tr.querySelector(".audio-btn");
  playBtn.addEventListener("click", () => {
    const audio = new Audio(segment.audio_url);
    audio.play();
  });

  transcriptBody.appendChild(tr);
}

function updatePayloadInRow(segment) {
  const tr = document.getElementById(`row-${segment.segment_id}`);
  if (!tr) return;
  const cell = tr.querySelector(".payload-cell");
  if (!cell) return;

  const kb = (segment.compressed_size_bytes / 1024).toFixed(1);
  if (segment.audio_format === "mp3") {
    cell.innerHTML = `<span style="color:#34d399; font-weight:600;">MP3</span> ${kb} KB <span style="color:var(--text-muted);">(${segment.compression_ratio}x, ${segment.compression_time_ms.toFixed(0)}ms)</span>`;
  } else {
    const tag = segment.compression_fallback ? "WAV (fallback)" : "WAV";
    cell.innerHTML = `<span style="color:#94a3b8; font-weight:600;">${tag}</span> ${kb} KB`;
  }
}

function updateClassificationInRow(segment) {
  const tr = document.getElementById(`row-${segment.segment_id}`);
  if (!tr) return;

  const clsCell = tr.querySelector(".cls-cell");
  const clsTimeCell = tr.querySelector(".cls-time-cell");

  if (segment.classification_status === "SUCCESS") {
    if (segment.predictions && segment.predictions.length > 0) {
      const tagsHtml = segment.predictions
        .slice(0, 3)
        .map((p) => {
          const pct = Math.min(100, Math.round(p.score * 100));
          return `
            <div class="event-tag">
              <div class="event-header">
                <span class="event-name" title="${escapeHtml(p.label)}">${escapeHtml(p.label)}</span>
                <span class="event-score">${p.score.toFixed(2)}</span>
              </div>
              <div class="event-mini-bar">
                <div class="event-mini-bar-fill" style="width: ${pct}%;"></div>
              </div>
            </div>
          `;
        })
        .join("");
      clsCell.innerHTML = `<div class="event-labels-cell">${tagsHtml}</div>`;
    } else {
      clsCell.innerHTML = '<span style="color:var(--text-muted); font-size:0.75rem;">(no classes >= threshold)</span>';
    }
    clsTimeCell.textContent = `${segment.classification_time_ms.toFixed(0)} ms`;
  } else {
    clsCell.innerHTML = `<span class="badge red" title="${escapeHtml(segment.classification_error || '')}">FAILED</span>`;
    clsTimeCell.textContent = "-";
  }
}

function updateSttInRow(segment) {
  const tr = document.getElementById(`row-${segment.segment_id}`);
  if (!tr) return;

  const statusCell = tr.querySelector(".status-cell");
  const timeCell = tr.querySelector(".time-cell");
  const transcriptCell = tr.querySelector(".transcript-cell");

  if (segment.transcription_status === "SUCCESS") {
    statusCell.innerHTML = '<span class="badge green">SUCCESS</span>';
    timeCell.textContent = `${segment.stt_processing_time_ms.toFixed(0)} ms`;
    transcriptCell.innerHTML = `<span class="transcript-text">${escapeHtml(segment.transcript)}</span>`;
  } else if (segment.transcription_status === "FAILED") {
    statusCell.innerHTML = '<span class="badge red">FAILED</span>';
    timeCell.textContent = segment.stt_processing_time_ms ? `${segment.stt_processing_time_ms.toFixed(0)} ms` : "-";
    transcriptCell.innerHTML = `<span class="transcript-text" style="color:#f87171;">${escapeHtml(segment.transcript)}</span>`;
  }
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

// Modal View
viewReportBtn.addEventListener("click", () => {
  const report = buildSessionReport();
  jsonReportCode.textContent = JSON.stringify(report, null, 2);
  reportModal.showModal();
});

closeModalBtn.addEventListener("click", () => {
  reportModal.close();
});

modalDownloadBtn.addEventListener("click", () => {
  downloadJsonReport();
});

// Event Listeners
startBtn.addEventListener("click", startRecording);
stopBtn.addEventListener("click", stopRecording);
downloadReportBtn.addEventListener("click", () => downloadJsonReport());

clearStatsBtn.addEventListener("click", () => {
  if (isRecording) return;
  tracker.reset();
  sessionSegments = [];
  successfulTranscriptions = 0;
  failedTranscriptions = 0;
  transcriptBody.innerHTML = "";
  transcriptBody.appendChild(emptyRow);
  emptyRow.style.display = "";
  sessionTimer.textContent = "00:00.0";
  updateStatsDisplay();
});

// Initial Setup
initTracker();
initVadWorker();
initCompressionWorker();
checkSttHealth();
checkClassifierHealth();

// Expose hooks for testing and inspection
window.handleChunkTest = handleAudioChunk;
window.getLatestReport = buildSessionReport;
window.getSessionSegments = () => sessionSegments;
window.getCompressionStatus = () => ({
  ready: compressionReady,
  mode: cfgAudioFormat?.value || "mp3",
  bitrateKbps: parseInt(cfgMp3Bitrate?.value || "64", 10),
});
