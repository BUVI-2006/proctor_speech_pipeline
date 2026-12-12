import { SAMPLE_RATE, CHUNK, ChunkAssembler } from "./engine.js";

/**
 * Microphone Adapter using Web Audio API and AudioWorklet.
 * Captures mono microphone stream, handles resampling to 16 kHz if necessary,
 * and feeds exact 512-sample chunks to the onChunk callback.
 */
export class MicAdapter {
  constructor() {
    this.ctx = null;
    this.stream = null;
    this.node = null;
    this.pos = 0;
    this.last = 0;
    this.ratio = 1;
    this.assembler = null;
  }

  async start(onChunk) {
    this.assembler = new ChunkAssembler(onChunk);

    // Request microphone access
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
    } catch {
      // Fallback to standard audio constraints
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    }

    // Attempt to open AudioContext at target 16 kHz
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    try {
      this.ctx = new AudioContextClass({ sampleRate: SAMPLE_RATE });
    } catch {
      this.ctx = new AudioContextClass();
    }

    this.ratio = this.ctx.sampleRate / SAMPLE_RATE;
    this.pos = 0;
    this.last = 0;

    // Load AudioWorklet module
    await this.ctx.audioWorklet.addModule(new URL("./mic_processor.js", import.meta.url).href);

    const source = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "mic-capture");

    this.node.port.onmessage = (e) => {
      const rawBlock = e.data;
      const resampled = this.toTarget(rawBlock);
      this.assembler.push(resampled);
    };

    // Mute gain node so microphone doesn't echo into speakers
    const mute = this.ctx.createGain();
    mute.gain.value = 0;
    source.connect(this.node);
    this.node.connect(mute);
    mute.connect(this.ctx.destination);

    // Resume context if suspended
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }

    return {
      sampleRate: this.ctx.sampleRate,
      targetRate: SAMPLE_RATE,
      ratio: this.ratio,
    };
  }

  toTarget(block) {
    if (this.ratio === 1) return block;
    const out = [];
    const n = block.length;
    let p = this.pos;
    while (p < n - 1) {
      const k = Math.floor(p);
      const f = p - k;
      const a = k < 0 ? this.last : block[k];
      out.push(a + (block[k + 1] - a) * f);
      p += this.ratio;
    }
    this.pos = p - n;
    this.last = block[n - 1];
    return Float32Array.from(out);
  }

  async stop() {
    if (this.node) {
      try {
        this.node.port.onmessage = null;
        this.node.disconnect();
      } catch {}
    }
    if (this.stream) {
      try {
        this.stream.getTracks().forEach((track) => track.stop());
      } catch {}
    }
    if (this.ctx && this.ctx.state !== "closed") {
      try {
        await this.ctx.close();
      } catch {}
    }
    if (this.assembler) {
      try {
        this.assembler.flush();
      } catch {}
    }
    this.ctx = null;
    this.stream = null;
    this.node = null;
    this.assembler = null;
  }
}
