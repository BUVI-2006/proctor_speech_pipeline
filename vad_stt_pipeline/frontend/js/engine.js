export const SAMPLE_RATE = 16000;
export const CHUNK = 512;
export const CONTEXT = 64;
export const CHUNK_MS = (CHUNK / SAMPLE_RATE) * 1000;

export class SileroVadEngine {
  constructor(ort) {
    this.ort = ort;
    this.session = null;
  }

  async create(modelBytes, options) {
    this.session = await this.ort.InferenceSession.create(modelBytes, options);
    this.input = new Float32Array(CONTEXT + CHUNK);
    this.state = new Float32Array(2 * 128);
    this.srData = new BigInt64Array([BigInt(SAMPLE_RATE)]);
    this.feeds = {
      input: new this.ort.Tensor("float32", this.input, [1, CONTEXT + CHUNK]),
      state: new this.ort.Tensor("float32", this.state, [2, 1, 128]),
      sr: new this.ort.Tensor("int64", this.srData, []),
    };
    this.reset();
  }

  reset() {
    this.input.fill(0);
    this.state.fill(0);
  }

  async process(chunk) {
    this.input.copyWithin(0, CHUNK, CHUNK + CONTEXT);
    this.input.set(chunk, CONTEXT);
    const out = await this.session.run(this.feeds);
    this.state.set(out.stateN.data);
    return out.output.data[0];
  }

  async release() {
    if (this.session) await this.session.release();
    this.session = null;
  }
}

export class ChunkAssembler {
  constructor(onChunk) {
    this.buffer = new Float32Array(CHUNK);
    this.fill = 0;
    this.total = 0;
    this.onChunk = onChunk;
  }

  reset() {
    this.fill = 0;
    this.total = 0;
  }

  push(samples) {
    let i = 0;
    while (i < samples.length) {
      const n = Math.min(CHUNK - this.fill, samples.length - i);
      for (let k = 0; k < n; k++) {
        const v = samples[i + k];
        this.buffer[this.fill + k] = v > 1 ? 1 : v < -1 ? -1 : v;
      }
      this.fill += n;
      i += n;
      this.total += n;
      if (this.fill === CHUNK) {
        this.fill = 0;
        const out = new Float32Array(this.buffer);
        this.onChunk(out);
      }
    }
  }

  flush() {
    if (this.fill === 0) return;
    this.buffer.fill(0, this.fill);
    this.fill = 0;
    const out = new Float32Array(this.buffer);
    this.onChunk(out);
  }
}

export class VadPipeline {
  constructor(engine, clock, live) {
    this.engine = engine;
    this.clock = clock;
    this.live = live || null;
    this.assembler = new ChunkAssembler((chunk) => this.onChunk(chunk));
    this.capacity = 0;
  }

  begin(expectedChunks) {
    this.capacity = expectedChunks + 8;
    this.probs = new Float32Array(this.capacity);
    this.inferMs = new Float32Array(this.capacity);
    this.startAbs = new Float64Array(this.capacity);
    this.endAbs = new Float64Array(this.capacity);
    this.arrivalAbs = new Float64Array(this.capacity);
    this.scheduledAbs = new Float64Array(this.capacity);
    this.count = 0;
    this.current = { sent: 0, scheduled: 0 };
    this.assembler.reset();
    this.engine.reset();
  }

  async push(samples, sentAbs, scheduledAbs) {
    this.current.sent = sentAbs;
    this.current.scheduled = scheduledAbs;
    await this.assembler.push(samples);
  }

  async onChunk(chunk) {
    const i = this.count;
    if (i >= this.capacity) return;
    const t0 = this.clock();
    const p = await this.engine.process(chunk);
    const t1 = this.clock();
    this.probs[i] = p;
    this.startAbs[i] = t0;
    this.endAbs[i] = t1;
    this.inferMs[i] = t1 - t0;
    this.arrivalAbs[i] = this.current.sent;
    this.scheduledAbs[i] = this.current.scheduled;
    this.count = i + 1;
    if (this.live) this.live(p);
  }

  async end() {
    await this.assembler.flush();
    const n = this.count;
    return {
      count: n,
      totalSamples: this.assembler.total,
      probs: this.probs.slice(0, n),
      inferMs: this.inferMs.slice(0, n),
      startAbs: this.startAbs.slice(0, n),
      endAbs: this.endAbs.slice(0, n),
      arrivalAbs: this.arrivalAbs.slice(0, n),
      scheduledAbs: this.scheduledAbs.slice(0, n),
    };
  }
}

export class SegmentBuilder {
  constructor(options) {
    this.threshold = options.threshold;
    this.minSpeechMs = options.minSpeechMs;
    this.minSilenceMs = options.minSilenceMs;
    this.padMs = options.padMs;
    this.maxSpeechS = options.maxSpeechS === undefined ? Infinity : options.maxSpeechS;
    this.minSilenceAtMaxSpeechMs = 98;
  }

  build(probs, audioLengthSamples) {
    const sr = SAMPLE_RATE;
    const win = CHUNK;
    const minSpeech = (sr * this.minSpeechMs) / 1000;
    const pad = (sr * this.padMs) / 1000;
    const maxSpeech = sr * this.maxSpeechS - win - 2 * pad;
    const minSilence = (sr * this.minSilenceMs) / 1000;
    const minSilenceAtMax = (sr * this.minSilenceAtMaxSpeechMs) / 1000;
    const negThreshold = Math.max(this.threshold - 0.15, 0.01);
    let triggered = false;
    const speeches = [];
    let current = null;
    let tempEnd = 0;
    let prevEnd = 0;
    let nextStart = 0;
    let possibleEnds = [];
    for (let i = 0; i < probs.length; i++) {
      const p = probs[i];
      const cur = win * i;
      if (p >= this.threshold && tempEnd) {
        const sil = cur - tempEnd;
        if (sil > minSilenceAtMax) possibleEnds.push([tempEnd, sil]);
        tempEnd = 0;
        if (nextStart < prevEnd) nextStart = cur;
      }
      if (p >= this.threshold && !triggered) {
        triggered = true;
        current = { start: cur };
        continue;
      }
      if (triggered && cur - current.start > maxSpeech) {
        if (possibleEnds.length) {
          let best = possibleEnds[0];
          for (const e of possibleEnds) if (e[1] > best[1]) best = e;
          prevEnd = best[0];
          current.end = prevEnd;
          speeches.push(current);
          current = null;
          nextStart = prevEnd + best[1];
          if (nextStart < prevEnd + cur) current = { start: nextStart };
          else triggered = false;
          prevEnd = nextStart = tempEnd = 0;
          possibleEnds = [];
        } else if (prevEnd) {
          current.end = prevEnd;
          speeches.push(current);
          current = null;
          if (nextStart < prevEnd) triggered = false;
          else current = { start: nextStart };
          prevEnd = nextStart = tempEnd = 0;
          possibleEnds = [];
        } else {
          current.end = cur;
          speeches.push(current);
          current = null;
          prevEnd = nextStart = tempEnd = 0;
          triggered = false;
          possibleEnds = [];
          continue;
        }
      }
      if (p < negThreshold && triggered) {
        if (!tempEnd) tempEnd = cur;
        const silNow = cur - tempEnd;
        if (silNow < minSilence) continue;
        current.end = tempEnd;
        if (current.end - current.start > minSpeech) speeches.push(current);
        current = null;
        prevEnd = nextStart = tempEnd = 0;
        triggered = false;
        possibleEnds = [];
        continue;
      }
    }
    if (current && audioLengthSamples - current.start > minSpeech) {
      current.end = audioLengthSamples;
      speeches.push(current);
    }
    for (let i = 0; i < speeches.length; i++) {
      const s = speeches[i];
      if (i === 0) s.start = Math.trunc(Math.max(0, s.start - pad));
      if (i !== speeches.length - 1) {
        const silence = speeches[i + 1].start - s.end;
        if (silence < 2 * pad) {
          s.end += Math.trunc(Math.floor(silence / 2));
          speeches[i + 1].start = Math.trunc(Math.max(0, speeches[i + 1].start - Math.floor(silence / 2)));
        } else {
          s.end = Math.trunc(Math.min(audioLengthSamples, s.end + pad));
          speeches[i + 1].start = Math.trunc(Math.max(0, speeches[i + 1].start - pad));
        }
      } else {
        s.end = Math.trunc(Math.min(audioLengthSamples, s.end + pad));
      }
    }
    return speeches;
  }
}
