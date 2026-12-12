import { SAMPLE_RATE } from "./engine.js";

export class WavDecoder {
  decode(arrayBuffer) {
    const view = new DataView(arrayBuffer);
    const tag = (o) => String.fromCharCode(view.getUint8(o), view.getUint8(o + 1), view.getUint8(o + 2), view.getUint8(o + 3));
    if (arrayBuffer.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("not a RIFF/WAVE file");
    let pos = 12;
    let fmt = null;
    let dataStart = -1;
    let dataLen = 0;
    while (pos + 8 <= arrayBuffer.byteLength) {
      const id = tag(pos);
      let size = view.getUint32(pos + 4, true);
      const body = pos + 8;
      if (id === "fmt ") {
        let format = view.getUint16(body, true);
        if (format === 0xfffe && size >= 26) format = view.getUint16(body + 24, true);
        fmt = { format, channels: view.getUint16(body + 2, true), rate: view.getUint32(body + 4, true), bits: view.getUint16(body + 14, true) };
      } else if (id === "data") {
        dataStart = body;
        dataLen = Math.min(size, arrayBuffer.byteLength - body);
        break;
      }
      pos = body + size + (size % 2);
    }
    if (!fmt || dataStart < 0) throw new Error("missing fmt or data chunk");
    const bytes = fmt.bits / 8;
    const frames = Math.floor(dataLen / (bytes * fmt.channels));
    const out = new Float32Array(frames);
    for (let i = 0; i < frames; i++) {
      let sum = 0;
      for (let c = 0; c < fmt.channels; c++) sum += this.sample(view, dataStart + (i * fmt.channels + c) * bytes, fmt);
      out[i] = sum / fmt.channels;
    }
    return { pcm: out, sampleRate: fmt.rate, channels: fmt.channels, bits: fmt.bits, format: fmt.format };
  }

  sample(view, o, fmt) {
    if (fmt.format === 3) return fmt.bits === 32 ? view.getFloat32(o, true) : view.getFloat64(o, true);
    if (fmt.bits === 16) return view.getInt16(o, true) / 32768;
    if (fmt.bits === 24) {
      let v = view.getUint8(o) | (view.getUint8(o + 1) << 8) | (view.getUint8(o + 2) << 16);
      if (v & 0x800000) v -= 0x1000000;
      return v / 8388608;
    }
    if (fmt.bits === 32) return view.getInt32(o, true) / 2147483648;
    if (fmt.bits === 8) return (view.getUint8(o) - 128) / 128;
    throw new Error(`unsupported bit depth ${fmt.bits}`);
  }
}

export class Resampler {
  toTarget(pcm, rate) {
    if (rate === SAMPLE_RATE) return pcm;
    const n = Math.round((pcm.length * SAMPLE_RATE) / rate);
    const out = new Float32Array(n);
    const scale = n > 1 ? (pcm.length - 1) / (n - 1) : 0;
    for (let i = 0; i < n; i++) {
      const x = i * scale;
      const j = Math.floor(x);
      const f = x - j;
      out[i] = j + 1 < pcm.length ? pcm[j] * (1 - f) + pcm[j + 1] * f : pcm[j];
    }
    return out;
  }
}

export async function sha256Hex(float32) {
  const digest = await crypto.subtle.digest("SHA-256", float32.buffer.slice(float32.byteOffset, float32.byteOffset + float32.byteLength));
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

export function encodeWav(samples, sampleRate = SAMPLE_RATE) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  function writeString(offset, str) {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  }

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    let s = Math.max(-1, Math.min(1, samples[i]));
    let val = s < 0 ? s * 0x8000 : s * 0x7FFF;
    view.setInt16(offset, val, true);
  }

  return new Blob([view], { type: "audio/wav" });
}

