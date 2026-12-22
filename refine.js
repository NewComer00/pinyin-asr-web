// Audio-envelope timestamp refinement for PinyinASR CTC spikes.
// CTC emits a 1-frame spike (20 ms) per syllable. This module uses the 16 kHz
// PCM signal to turn each spike into a plausible acoustic [start, end]:
//   - low-energy runs between spikes become real silence gaps;
//   - continuous syllable transitions snap to an RMS valley (with a fallback
//     near the next spike for shallow legato notes in onset-mode audio);
//   - first/last syllables use the energy-rise onset / energy-decay offset.
// All analysis frames are 10 ms (160 samples at 16 kHz), RMS window 25 ms.

export const ENERGY_HOP = 160;
export const ENERGY_DT = ENERGY_HOP / 16000;
export const ENERGY_WIN = 400;

export function percentileSorted(sorted, q) {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export function computeEnergyEnvelope(pcm, sampleRate = 16000) {
  const hop = Math.round((ENERGY_HOP * sampleRate) / 16000);
  const win = Math.round((ENERGY_WIN * sampleRate) / 16000);
  const n = pcm.length;
  const nf = Math.max(1, Math.ceil(n / hop));
  const prefix = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    const v = pcm[i];
    prefix[i + 1] = prefix[i] + v * v;
  }
  const rms = new Float32Array(nf);
  const half = win >> 1;
  for (let i = 0; i < nf; i++) {
    const c = i * hop;
    let a = Math.max(0, c - half);
    let b = Math.min(n, c + half);
    if (b <= a) b = Math.min(n, a + 1);
    rms[i] = Math.sqrt(Math.max(0, prefix[b] - prefix[a]) / Math.max(1, b - a));
  }
  // Gaussian smooth, sigma = 30 ms, reflect edges.
  const sigma = 3.0;
  const radius = Math.ceil(3 * sigma);
  const kernel = new Float32Array(radius * 2 + 1);
  let ksum = 0;
  for (let k = -radius; k <= radius; k++) {
    const w = Math.exp(-(k * k) / (2 * sigma * sigma));
    kernel[k + radius] = w;
    ksum += w;
  }
  for (let k = 0; k < kernel.length; k++) kernel[k] /= ksum;
  const env = new Float32Array(nf);
  for (let i = 0; i < nf; i++) {
    let acc = 0;
    for (let k = -radius; k <= radius; k++) {
      let idx = i + k;
      if (idx < 0) idx = -idx;
      if (idx >= nf) idx = nf === 1 ? 0 : 2 * nf - 2 - idx;
      if (idx < 0) idx = 0;
      if (idx >= nf) idx = nf - 1;
      acc += rms[idx] * kernel[k + radius];
    }
    env[i] = acc;
  }
  return env;
}

export function refineTokenBoundaries(pcm, raw, duration, opts = {}) {
  const ntok = raw.length;
  if (ntok === 0) return { starts: [], ends: [], onsetMode: false, activeThresh: 0, medianRatio: 1 };
  const dt = ENERGY_DT;
  const env = computeEnergyEnvelope(pcm, 16000);
  const nf = env.length;
  const sorted = Array.from(env).sort((a, b) => a - b);
  const peak = percentileSorted(sorted, 0.99);
  const noise = percentileSorted(sorted, 0.10);
  const activeFrac = opts.activeFrac ?? 0.035;
  const activeThresh = Math.max(noise + activeFrac * (peak - noise), 0.025 * peak, 1e-5);
  const onsetFrac = opts.onsetFrac ?? 0.075;
  const gapMin = opts.gapMin ?? 0.05;
  const fracMargin = opts.fracMargin ?? 0.40;
  const shallow = opts.shallow ?? 0.78;
  const fa = (t) => Math.max(0, Math.min(nf - 1, Math.round(t / dt)));
  const spikes = raw.map((t) => t.peakStart);

  // Detect whether spikes sit near rising onsets (singing) or energy peaks.
  const ratios = [];
  for (const t of spikes) {
    const i = fa(t);
    const a = Math.max(0, fa(t - 0.08));
    const b = Math.min(nf - 1, fa(t + 0.18));
    let lp = 0;
    for (let k = a; k <= b; k++) if (env[k] > lp) lp = env[k];
    if (lp > 1e-5) ratios.push(env[i] / lp);
  }
  ratios.sort((a, b) => a - b);
  const medianRatio = ratios.length ? ratios[ratios.length >> 1] : 1;
  const onsetMode = medianRatio < 0.72;

  const starts = new Array(ntok).fill(null);
  const ends = new Array(ntok).fill(null);

  // First token: energy-rise onset before the spike.
  {
    const t0 = spikes[0];
    const a = Math.max(0, fa(t0 - 0.45));
    const b = Math.min(nf - 1, fa(t0 + 0.18));
    let lp = 0;
    for (let k = a; k <= b; k++) if (env[k] > lp) lp = env[k];
    const thr = Math.max(activeThresh, onsetFrac * lp);
    let j = fa(t0);
    while (j > 0 && env[j] >= thr && t0 - j * dt < 0.6) j--;
    starts[0] = env[j] < thr ? (j + 1) * dt : 0;
  }

  const gaps = new Array(Math.max(0, ntok - 1)).fill(null);
  for (let k = 0; k < ntok - 1; k++) {
    const tL = spikes[k];
    const tR = spikes[k + 1];
    const gap = tR - tL;
    const sa = Math.max(0, fa(tL + 0.02));
    const sb = Math.min(nf - 1, fa(tR - 0.005));
    let best = null;
    let i = sa;
    while (i <= sb) {
      if (env[i] < activeThresh) {
        let j = i;
        while (j <= sb && env[j] < activeThresh) j++;
        const length = (j - i) * dt;
        if (length >= gapMin && (!best || length > best[0])) best = [length, i, j];
        i = j;
      } else {
        i++;
      }
    }
    if (best) {
      const gi = best[1];
      const gj = best[2];
      let p = Math.max(fa(tL), gi - 1);
      while (p > fa(tL) && env[p] < activeThresh * 0.5) p--;
      let q = Math.min(fa(tR), gj);
      while (q < fa(tR) && env[q] < activeThresh * 0.5) q++;
      const endL = Math.max(tL + 0.02, Math.min(tR, p * dt));
      const startR = Math.min(tR, Math.max(tL, q * dt));
      gaps[k] = [endL, startR, true, 0];
    } else {
      const a = fa(tL + fracMargin * gap);
      const b = Math.max(a, fa(tR));
      let idx = a;
      let mn = env[a];
      for (let f = a + 1; f <= b; f++) {
        if (env[f] < mn) { mn = env[f]; idx = f; }
      }
      const localPeak = (t) => {
        const aa = Math.max(0, fa(t - 0.10));
        const bb = Math.min(nf - 1, fa(t + 0.16));
        let lp = 0;
        for (let f = aa; f <= bb; f++) if (env[f] > lp) lp = env[f];
        return lp;
      };
      const ref = Math.min(localPeak(tL), localPeak(tR));
      const depth = mn / Math.max(1e-6, ref);
      let bt;
      if (depth > shallow) {
        bt = onsetMode ? tR : (tL + tR) / 2;
      } else {
        bt = idx * dt;
      }
      gaps[k] = [bt, bt, false, depth];
    }
  }

  for (let k = 0; k < ntok; k++) {
    if (k === 0) {
      starts[k] = starts[0];
    } else {
      const [, en] = gaps[k - 1];
      starts[k] = en;
    }
    if (k === ntok - 1) {
      const tL = spikes[ntok - 1];
      const a = Math.max(0, fa(tL - 0.25));
      const b = Math.min(nf - 1, fa(tL + 0.5));
      let lp = 0;
      for (let f = a; f <= b; f++) if (env[f] > lp) lp = env[f];
      const thr = Math.max(activeThresh, onsetFrac * lp);
      let j = fa(tL);
      while (j < nf - 1 && env[j] >= thr && j * dt - tL < 4.0) j++;
      ends[k] = Math.min(duration, j < nf - 1 ? j * dt : duration);
    } else {
      const [st] = gaps[k];
      ends[k] = st;
    }
  }

  for (let k = 0; k < ntok; k++) {
    let st = Math.max(0, Math.min(duration, starts[k]));
    let en = Math.max(0, Math.min(duration, ends[k]));
    if (en <= st + 0.02) en = Math.min(duration, st + 0.04);
    if (st > spikes[k] + 0.06) st = Math.max(0, Math.min(duration, spikes[k] + 0.06));
    if (en < spikes[k] - 0.02) en = Math.min(duration, spikes[k] + 0.02);
    if (k > 0 && st < starts[k - 1]) st = starts[k - 1];
    if (en < st + 0.02) en = Math.min(duration, st + 0.04);
    starts[k] = st;
    ends[k] = en;
  }
  return { starts, ends, onsetMode, activeThresh, medianRatio };
}
