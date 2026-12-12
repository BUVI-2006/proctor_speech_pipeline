import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpeechTracker } from "../frontend/js/tracker.js";
import { encodeWav } from "../frontend/js/audio.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wavPath = path.join(__dirname, "fixtures", "test_speech.wav");
const fileBuffer = fs.readFileSync(wavPath);

// Parse WAV header
const dataOffset = 44;
const pcmBytes = fileBuffer.subarray(dataOffset);
const int16 = new Int16Array(pcmBytes.buffer, pcmBytes.byteOffset, pcmBytes.byteLength / 2);
const float32 = new Float32Array(int16.length);
for (let i = 0; i < int16.length; i++) {
  float32[i] = int16[i] / 32768.0;
}

console.log(`Loaded test_speech.wav: ${float32.length} samples (${(float32.length / 16000).toFixed(2)}s)`);

const tracker = new SpeechTracker({
  threshold: 0.5,
  minSpeechMs: 250,
  minSilenceMs: 500,
  preSpeechMs: 250,
  postSpeechMs: 200,
});

const emittedSegments = [];
tracker.onUtteranceEnd = (seg) => {
  emittedSegments.push(seg);
};

// Simulate Silero VAD probabilities on the audio:
const CHUNK_SIZE = 512;
const numChunks = Math.floor(float32.length / CHUNK_SIZE);

// Add 10 silence chunks before speech
for (let i = 0; i < 10; i++) {
  tracker.processChunk(new Float32Array(CHUNK_SIZE).fill(0), 0.01);
}

// Speech chunks
for (let i = 0; i < numChunks; i++) {
  const chunk = float32.subarray(i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE);
  let sumSq = 0;
  for (let s of chunk) sumSq += s * s;
  const rms = Math.sqrt(sumSq / chunk.length);
  const prob = rms > 0.02 ? 0.95 : 0.05;
  tracker.processChunk(chunk, prob);
}

// Add 20 silence chunks after speech to trigger pause/utterance completion
for (let i = 0; i < 20; i++) {
  tracker.processChunk(new Float32Array(CHUNK_SIZE).fill(0), 0.01);
}

tracker.stop();

console.log("Emitted segments count:", emittedSegments.length);
for (const seg of emittedSegments) {
  console.log(`Segment #${seg.segment_id}: start=${seg.start_time_seconds}s, end=${seg.end_time_seconds}s, dur=${seg.duration_seconds}s, decision=${seg.vad_decision}`);
}

console.log("Tracker stats:", tracker.stats);

// Test STT transcription of the emitted segment
if (emittedSegments.length > 0) {
  const seg = emittedSegments[0];
  const wavBlob = encodeWav(seg.pcm, 16000);
  const arrayBuffer = await wavBlob.arrayBuffer();

  console.log(`Sending segment #${seg.segment_id} (${arrayBuffer.byteLength} bytes) to http://127.0.0.1:8001/transcribe...`);
  
  const res = await fetch("http://127.0.0.1:8001/transcribe", {
    method: "POST",
    headers: { "Content-Type": "audio/wav" },
    body: arrayBuffer,
  });

  const data = await res.json();
  console.log("STT Response:", data);
  if (data.status === "SUCCESS" && data.transcript.length > 0) {
    console.log("E2E PIPELINE INTEGRATION TEST: SUCCESS!");
  } else {
    console.error("E2E PIPELINE INTEGRATION TEST: FAILED", data);
    process.exit(1);
  }
} else {
  console.error("No segments emitted!");
  process.exit(1);
}
