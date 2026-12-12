export const env = { wasm: {}, versions: { common: "stub-1.0" } };
export class Tensor { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } }
export const InferenceSession = {
  async create(bytes, opts) {
    return {
      inputNames: ["input", "state", "sr"], outputNames: ["output", "stateN"],
      async run(feeds) {
        const x = feeds.input.data; let e = 0;
        for (let i = 64; i < x.length; i++) e += x[i] * x[i];
        const rms = Math.sqrt(e / 512);
        return { output: { data: new Float32Array([rms > 0.05 ? 0.92 : 0.04]) }, stateN: { data: new Float32Array(256) } };
      },
      async release() {},
    };
  },
};
