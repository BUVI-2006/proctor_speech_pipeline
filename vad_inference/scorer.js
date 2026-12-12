import { CHUNK, SAMPLE_RATE } from "./engine.js";

export class Scorer {
  frameMask(segmentsSec, n, hop) {
    const mask = new Uint8Array(n);
    for (const [s, e] of segmentsSec) {
      for (let i = 0; i < n; i++) {
        const c = (i + 0.5) * hop;
        if (c >= s && c < e) mask[i] = 1;
      }
    }
    return mask;
  }

  counts(truth, pred) {
    const c = { tp: 0, fp: 0, tn: 0, fn: 0 };
    for (let i = 0; i < truth.length; i++) {
      if (truth[i] && pred[i]) c.tp++;
      else if (!truth[i] && pred[i]) c.fp++;
      else if (!truth[i] && !pred[i]) c.tn++;
      else c.fn++;
    }
    return c;
  }

  ratio(num, den) {
    return den ? num / den : null;
  }

  rates(c) {
    const precision = this.ratio(c.tp, c.tp + c.fp);
    const recall = this.ratio(c.tp, c.tp + c.fn);
    const f1 = precision && recall ? (2 * precision * recall) / (precision + recall) : null;
    return {
      accuracy: this.ratio(c.tp + c.tn, c.tp + c.fp + c.tn + c.fn),
      precision,
      recall,
      f1,
      falsePositiveRate: this.ratio(c.fp, c.fp + c.tn),
      falseNegativeRate: this.ratio(c.fn, c.fn + c.tp),
    };
  }

  frameScores(probs, n, hop) {
    const out = new Float64Array(n);
    const step = CHUNK / SAMPLE_RATE;
    const last = probs.length - 1;
    for (let i = 0; i < n; i++) {
      const x = ((i + 0.5) * hop) / step - 0.5;
      if (x <= 0) out[i] = probs[0];
      else if (x >= last) out[i] = probs[last];
      else {
        const j = Math.floor(x);
        out[i] = probs[j] + (probs[j + 1] - probs[j]) * (x - j);
      }
    }
    return out;
  }

  auroc(scores, truth) {
    let pos = 0;
    for (let i = 0; i < truth.length; i++) pos += truth[i] ? 1 : 0;
    const neg = truth.length - pos;
    if (pos === 0 || neg === 0) return null;
    const order = Array.from(scores.keys()).sort((a, b) => scores[a] - scores[b]);
    const ranks = new Float64Array(scores.length);
    let i = 0;
    while (i < order.length) {
      let j = i;
      while (j + 1 < order.length && scores[order[j + 1]] === scores[order[i]]) j++;
      const avg = (i + 1 + (j + 1)) / 2;
      for (let k = i; k <= j; k++) ranks[order[k]] = avg;
      i = j + 1;
    }
    let sum = 0;
    for (let k = 0; k < truth.length; k++) if (truth[k]) sum += ranks[k];
    return (sum - (pos * (pos + 1)) / 2) / (pos * neg);
  }
}
