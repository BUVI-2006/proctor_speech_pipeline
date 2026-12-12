import { SAMPLE_RATE } from "./engine.js";
import { Resampler, WavDecoder, sha256Hex } from "./audio.js";

export class DatasetAdapter {
  constructor(config) {
    this.rowsApi = config.rowsApi;
    this.dataset = config.dataset;
    this.split = config.split;
    this.decoder = new WavDecoder();
    this.resampler = new Resampler();
  }

  rowUrl(entry) {
    const q = new URLSearchParams({ dataset: this.dataset, config: entry.config, split: this.split, offset: String(entry.datasetIndex), length: "1" });
    return `${this.rowsApi}?${q}`;
  }

  async fetchRow(entry) {
    const res = await fetch(this.rowUrl(entry));
    if (!res.ok) throw new Error(`rows API ${res.status} for ${entry.config}@${entry.datasetIndex}`);
    const json = await res.json();
    if (!json.rows || !json.rows.length) throw new Error(`no row returned for ${entry.config}@${entry.datasetIndex}`);
    if (json.rows[0].truncated_cells && json.rows[0].truncated_cells.length) throw new Error(`truncated cells: ${json.rows[0].truncated_cells.join(",")}`);
    return json.rows[0].row;
  }

  audioSource(row) {
    const a = Array.isArray(row.audio) ? row.audio.find((x) => /wav/i.test(x.type || "")) || row.audio[0] : row.audio;
    if (!a || !a.src) throw new Error("row has no audio source");
    return a.src;
  }

  async load(entry) {
    let t = performance.now();
    const row = await this.fetchRow(entry);
    const rowsApiMs = performance.now() - t;
    t = performance.now();
    const wavRes = await fetch(this.audioSource(row));
    if (!wavRes.ok) throw new Error(`audio fetch ${wavRes.status}`);
    const wavBuffer = await wavRes.arrayBuffer();
    const wavFetchMs = performance.now() - t;
    t = performance.now();
    const decoded = this.decoder.decode(wavBuffer);
    const decodeMs = performance.now() - t;
    t = performance.now();
    const pcm = this.resampler.toTarget(decoded.pcm, decoded.sampleRate);
    const resampleMs = performance.now() - t;
    t = performance.now();
    const hash = await sha256Hex(pcm);
    const hashMs = performance.now() - t;
    const labels = Uint8Array.from(row.frame_labels, (v) => (Number(v) > 0.5 ? 1 : 0));
    return {
      entry,
      id: row.id,
      idMatchesManifest: row.id === entry.id,
      sourceSampleRate: decoded.sampleRate,
      sourceChannels: decoded.channels,
      sourceBits: decoded.bits,
      wavBytes: wavBuffer.byteLength,
      pcm,
      labels,
      pcmSha256: hash,
      timings: { rowsApiMs, wavFetchMs, decodeMs, resampleMs, hashMs },
    };
  }

  blockAt(pcm, offset, samples) {
    return pcm.slice(offset, Math.min(offset + samples, pcm.length));
  }
}

export class MicAdapter {
  constructor() {
    this.ctx = null;
    this.stream = null;
    this.node = null;
    this.pos = 0;
    this.last = 0;
    this.ratio = 1;
  }

  async start(onBlock) {
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    this.ctx = new AudioContext();
    this.ratio = this.ctx.sampleRate / SAMPLE_RATE;
    await this.ctx.audioWorklet.addModule(new URL("./mic_processor.js", import.meta.url).href);
    const source = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "mic-capture");
    this.node.port.onmessage = (e) => onBlock(this.toTarget(e.data));
    const mute = this.ctx.createGain();
    mute.gain.value = 0;
    source.connect(this.node).connect(mute).connect(this.ctx.destination);
    return { contextRate: this.ctx.sampleRate };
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
    if (this.node) this.node.port.onmessage = null;
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    if (this.ctx) await this.ctx.close();
    this.ctx = this.stream = this.node = null;
  }
}
