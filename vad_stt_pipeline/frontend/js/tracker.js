import { SAMPLE_RATE, CHUNK, CHUNK_MS } from "./engine.js";

/**
 * Streaming Speech Tracker for real-time VAD.
 * Accumulates audio chunks, handles pre-speech and post-speech buffering,
 * handles within-sentence pauses (hangover), filters false detections via minSpeechMs,
 * and emits confirmed SPEECH segments only.
 * Non-speech audio is rejected by VAD and strictly not emitted as segments.
 */
export class SpeechTracker {
  constructor(options = {}) {
    this.threshold = options.threshold ?? 0.5;
    this.negThreshold = options.negThreshold ?? Math.max(this.threshold - 0.15, 0.05);
    this.minSpeechMs = options.minSpeechMs ?? 250;
    this.minSilenceMs = options.minSilenceMs ?? 500;
    this.preSpeechMs = options.preSpeechMs ?? 250;
    this.postSpeechMs = options.postSpeechMs ?? 200;
    this.maxSpeechS = options.maxSpeechS ?? 20;

    this.onUtteranceStart = options.onUtteranceStart || null;
    this.onUtteranceEnd = options.onUtteranceEnd || null;
    this.onUtteranceDiscarded = options.onUtteranceDiscarded || null;
    this.onChunkDecision = options.onChunkDecision || null;

    this.reset();
  }

  updateConfig(cfg = {}) {
    if (cfg.threshold !== undefined) {
      this.threshold = Number(cfg.threshold);
      this.negThreshold = cfg.negThreshold !== undefined ? Number(cfg.negThreshold) : Math.max(this.threshold - 0.15, 0.05);
    }
    if (cfg.minSpeechMs !== undefined) this.minSpeechMs = Number(cfg.minSpeechMs);
    if (cfg.minSilenceMs !== undefined) this.minSilenceMs = Number(cfg.minSilenceMs);
    if (cfg.preSpeechMs !== undefined) this.preSpeechMs = Number(cfg.preSpeechMs);
    if (cfg.postSpeechMs !== undefined) this.postSpeechMs = Number(cfg.postSpeechMs);
    if (cfg.maxSpeechS !== undefined) this.maxSpeechS = Number(cfg.maxSpeechS);
  }

  reset() {
    this.state = "IDLE"; // "IDLE" | "ACTIVE"
    this.segmentCounter = 0;
    this.totalChunks = 0;
    this.totalSpeechChunks = 0;
    this.rejectedNonSpeechChunks = 0;

    // Pre-roll ring buffer (stores Float32Array copies of recent chunks for speech onset)
    this.preRoll = [];

    // Active segment state
    this.currentChunks = [];
    this.activeSpeechChunks = 0;
    this.consecutiveSilenceChunks = 0;
    this.segmentStartSample = 0;
    this.activeSegmentId = 0;
  }

  get preRollLimit() {
    return Math.max(1, Math.ceil(this.preSpeechMs / CHUNK_MS));
  }

  get stats() {
    const totalAudioSeconds = (this.totalChunks * CHUNK) / SAMPLE_RATE;
    const speechSeconds = (this.totalSpeechChunks * CHUNK) / SAMPLE_RATE;
    const nonSpeechSeconds = Math.max(0, totalAudioSeconds - speechSeconds);

    return {
      totalChunks: this.totalChunks,
      totalAudioSeconds: +totalAudioSeconds.toFixed(3),
      speechDurationSeconds: +speechSeconds.toFixed(3),
      nonSpeechDurationSeconds: +nonSpeechSeconds.toFixed(3),
      rejectedNonSpeechChunks: this.rejectedNonSpeechChunks,
      speechSegmentsDetected: this.segmentCounter,
    };
  }

  /**
   * Process a single 512-sample Float32Array chunk with its Silero VAD probability.
   * @param {Float32Array} chunk
   * @param {number} prob - VAD speech probability (0.0 to 1.0)
   */
  processChunk(chunk, prob) {
    this.totalChunks++;
    const isSpeech = prob >= this.threshold;
    if (isSpeech) {
      this.totalSpeechChunks++;
    }

    if (this.onChunkDecision) {
      this.onChunkDecision({
        chunkIndex: this.totalChunks,
        prob,
        isSpeech,
        state: this.state,
      });
    }

    const chunkCopy = new Float32Array(chunk);

    if (this.state === "IDLE") {
      if (isSpeech) {
        // Transition IDLE -> ACTIVE
        this.state = "ACTIVE";
        this.activeSegmentId = ++this.segmentCounter;

        // Start sample timestamp includes the pre-roll duration
        const preRollSamples = this.preRoll.reduce((acc, c) => acc + c.length, 0);
        this.segmentStartSample = (this.totalChunks - 1) * CHUNK - preRollSamples;

        // Prepend pre-roll chunks for smooth onset
        this.currentChunks = [...this.preRoll, chunkCopy];
        this.preRoll = [];

        this.activeSpeechChunks = 1;
        this.consecutiveSilenceChunks = 0;

        if (this.onUtteranceStart) {
          const startTimeSeconds = Math.max(0, this.segmentStartSample / SAMPLE_RATE);
          this.onUtteranceStart({
            segmentId: this.activeSegmentId,
            startTimeSeconds: +startTimeSeconds.toFixed(3),
          });
        }
      } else {
        // Non-speech chunk in IDLE: rejected by VAD, not sent to STT or EfficientAT
        this.rejectedNonSpeechChunks++;

        // Keep in pre-roll ring buffer for smooth speech onset when speech begins
        this.preRoll.push(chunkCopy);
        while (this.preRoll.length > this.preRollLimit) {
          this.preRoll.shift();
        }
      }
    } else if (this.state === "ACTIVE") {
      this.currentChunks.push(chunkCopy);

      if (prob >= this.negThreshold) {
        // Active speech continues
        this.activeSpeechChunks++;
        this.consecutiveSilenceChunks = 0;
      } else {
        // Pause / silence during active utterance
        this.consecutiveSilenceChunks++;
      }

      const silenceDurationMs = this.consecutiveSilenceChunks * CHUNK_MS;
      const utteranceDurationS = (this.currentChunks.length * CHUNK) / SAMPLE_RATE;

      // Check termination conditions: pause reached or max duration reached
      const silenceTriggered = silenceDurationMs >= this.minSilenceMs;
      const maxDurationTriggered = utteranceDurationS >= this.maxSpeechS;

      if (silenceTriggered || maxDurationTriggered) {
        this._finalizeCurrentSegment(silenceTriggered);
      }
    }
  }

  _finalizeCurrentSegment(wasSilenceTriggered) {
    const speechDurationMs = this.activeSpeechChunks * CHUNK_MS;
    const isConfirmedSpeech = speechDurationMs >= this.minSpeechMs;

    if (isConfirmedSpeech) {
      // Calculate post-speech padding to keep
      let keepSilenceChunks = this.consecutiveSilenceChunks;
      if (wasSilenceTriggered) {
        keepSilenceChunks = Math.min(
          this.consecutiveSilenceChunks,
          Math.ceil(this.postSpeechMs / CHUNK_MS)
        );
      }
      const excessSilenceChunks = Math.max(0, this.consecutiveSilenceChunks - keepSilenceChunks);

      // Trim excessive silence chunks
      if (excessSilenceChunks > 0 && excessSilenceChunks < this.currentChunks.length) {
        this.currentChunks.splice(this.currentChunks.length - excessSilenceChunks, excessSilenceChunks);
        this.rejectedNonSpeechChunks += excessSilenceChunks;
      }

      // Concatenate all chunks into a single Float32Array PCM buffer
      const totalSamples = this.currentChunks.reduce((acc, c) => acc + c.length, 0);
      const pcm = new Float32Array(totalSamples);
      let offset = 0;
      for (const c of this.currentChunks) {
        pcm.set(c, offset);
        offset += c.length;
      }

      const startTimeSeconds = Math.max(0, this.segmentStartSample / SAMPLE_RATE);
      const durationSeconds = totalSamples / SAMPLE_RATE;
      const endTimeSeconds = startTimeSeconds + durationSeconds;

      const segment = {
        segment_id: this.activeSegmentId,
        start_time_seconds: +startTimeSeconds.toFixed(3),
        end_time_seconds: +endTimeSeconds.toFixed(3),
        duration_seconds: +durationSeconds.toFixed(3),
        vad_decision: "SPEECH",
        sent_to_stt: true,
        sent_to_classifier: true,
        transcription_status: "PENDING",
        transcript: "",
        stt_processing_time_ms: 0,
        pcm,
      };

      if (this.onUtteranceEnd) {
        this.onUtteranceEnd(segment);
      }
    } else {
      // Segment too short (below minSpeechMs) -> discard as false trigger / non-speech
      this.rejectedNonSpeechChunks += this.currentChunks.length;
      if (this.onUtteranceDiscarded) {
        this.onUtteranceDiscarded({
          segmentId: this.activeSegmentId,
          reason: "below_min_speech_duration",
          speechDurationMs,
          totalChunks: this.currentChunks.length,
        });
      }
    }

    // Reset back to IDLE
    this.state = "IDLE";
    this.currentChunks = [];
    this.preRoll = [];
    this.activeSpeechChunks = 0;
    this.consecutiveSilenceChunks = 0;
    this.activeSegmentId = 0;
  }

  /**
   * Finalize any active utterance when recording stops.
   */
  stop() {
    if (this.state === "ACTIVE") {
      this._finalizeCurrentSegment(false);
    }
    this.state = "IDLE";
    this.currentChunks = [];
    this.preRoll = [];
  }
}
