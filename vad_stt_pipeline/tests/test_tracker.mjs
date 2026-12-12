import { SpeechTracker } from "../frontend/js/tracker.js";

const tracker = new SpeechTracker({
  threshold: 0.5,
  minSpeechMs: 200,
  minSilenceMs: 400,
  preSpeechMs: 100,
  postSpeechMs: 100,
});

const chunks = [];
const emissions = [];
tracker.onUtteranceEnd = (seg) => {
  emissions.push(seg);
};

// Feed 5 silence chunks (5 * 32 = 160ms)
for (let i = 0; i < 5; i++) {
  tracker.processChunk(new Float32Array(512).fill(0.01), 0.05);
}

// Feed 10 speech chunks (10 * 32 = 320ms)
for (let i = 0; i < 10; i++) {
  tracker.processChunk(new Float32Array(512).fill(0.5), 0.95);
}

// Feed 15 silence chunks (15 * 32 = 480ms > 400ms minSilenceMs)
for (let i = 0; i < 15; i++) {
  tracker.processChunk(new Float32Array(512).fill(0.01), 0.05);
}

console.log("Emissions count:", emissions.length);
if (emissions.length === 1) {
  const seg = emissions[0];
  console.log("Segment 1:", {
    id: seg.segment_id,
    start: seg.start_time_seconds,
    end: seg.end_time_seconds,
    duration: seg.duration_seconds,
    pcmSamples: seg.pcm.length,
    decision: seg.vad_decision,
  });
  console.log("Stats:", tracker.stats);
  console.log("TEST PASSED!");
} else {
  console.error("TEST FAILED: expected 1 segment, got", emissions.length);
  process.exit(1);
}
