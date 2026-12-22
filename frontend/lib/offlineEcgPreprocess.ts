/**
 * Pure-TypeScript port of ml/preprocessing.py, ml/features.py, and backend/app.py CSV/WFDB parsers
 * so ECG preprocessing & feature extraction run 100% offline in the browser / Android APK.
 */

export const TARGET_FS = 125;
export const BEAT_LENGTH = 187;
export const WINDOW_SECONDS = 10;
export const MIN_RR_SAMPLES = 30;
export const MAX_RR_SAMPLES = 187;
export const DEFAULT_RR_SAMPLES = 90;
export const RR_WINDOW_MULTIPLIER = 1.2;
export const MAX_SIGNAL_SAMPLES = 650_000;

export interface BeatSegmentationResult {
  beats: Float32Array[]; // each length 187 in [0, 1]
  rPeaks: number[]; // sample indices at 125 Hz
  nonzeroLengths: number[];
  windowTSamples: number[];
  rrFeatures: [number, number, number, number][]; // [pre_rr_s, post_rr_s, local_rr_s, global_rr_s]
  signal125Clean: Float64Array;
  fs: number;
}

export interface DspCoefficients {
  sos_lp_40: number[][];
  sos_bp_qrs: number[][];
  db4_dec_lo: number[];
  db4_dec_hi: number[];
}

function sanitize1D(signal: ArrayLike<number>): Float64Array {
  const n = signal.length;
  if (n === 0) throw new Error("ECG signal cannot be empty.");
  const out = new Float64Array(n);
  const finiteIdx: number[] = [];
  for (let i = 0; i < n; i++) {
    const v = Number(signal[i]);
    if (Number.isFinite(v)) {
      out[i] = v;
      finiteIdx.push(i);
    } else {
      out[i] = NaN;
    }
  }
  if (finiteIdx.length === 0) throw new Error("ECG signal contains no finite values.");
  if (finiteIdx.length < n) {
    let fPtr = 0;
    for (let i = 0; i < n; i++) {
      if (Number.isFinite(out[i])) {
        while (fPtr + 1 < finiteIdx.length && finiteIdx[fPtr] < i) fPtr++;
        continue;
      }
      if (i <= finiteIdx[0]) {
        out[i] = out[finiteIdx[0]];
      } else if (i >= finiteIdx[finiteIdx.length - 1]) {
        out[i] = out[finiteIdx[finiteIdx.length - 1]];
      } else {
        while (fPtr + 1 < finiteIdx.length && finiteIdx[fPtr + 1] < i) fPtr++;
        const i0 = finiteIdx[fPtr];
        const i1 = finiteIdx[fPtr + 1];
        const alpha = (i - i0) / Math.max(1, i1 - i0);
        out[i] = out[i0] * (1 - alpha) + out[i1] * alpha;
      }
    }
  }
  return out;
}

/** Resample 1D ECG signal from `fs` Hz to 125 Hz using windowed-sinc (Kaiser/Lanczos3) interpolation. */
export function resampleTo125Hz(signal: ArrayLike<number>, fs: number): Float64Array {
  if (!Number.isFinite(fs) || fs <= 0) {
    throw new Error(`Sampling rate fs must be positive, got ${fs}.`);
  }
  const arr = sanitize1D(signal);
  if (Math.abs(fs - TARGET_FS) < 1e-6) {
    return new Float64Array(arr);
  }
  const n = arr.length;
  const targetLen = Math.max(1, Math.round((n * TARGET_FS) / fs));
  const out = new Float64Array(targetLen);
  const ratio = fs / TARGET_FS;
  const a = 4; // Lanczos-4 kernel provides clean bandlimited resampling

  const sinc = (x: number) => (Math.abs(x) < 1e-9 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));

  for (let i = 0; i < targetLen; i++) {
    const center = i * ratio;
    const j0 = Math.floor(center) - a + 1;
    const j1 = Math.floor(center) + a;
    let sum = 0;
    let wSum = 0;
    for (let j = j0; j <= j1; j++) {
      const idx = j < 0 ? 0 : j >= n ? n - 1 : j;
      const dx = center - j;
      const w = Math.abs(dx) < a ? sinc(dx) * sinc(dx / a) : 0;
      sum += arr[idx] * w;
      wSum += w;
    }
    out[i] = wSum !== 0 ? sum / wSum : arr[Math.min(n - 1, Math.max(0, Math.round(center)))];
  }
  return out;
}

/** Direct Form II transposed SOS forward filter with optional initial states. */
function sosfilt(sos: number[][], x: Float64Array): Float64Array {
  const y = new Float64Array(x);
  for (let s = 0; s < sos.length; s++) {
    const [b0, b1, b2, , a1, a2] = sos[s]; // a0 == 1
    let z0 = 0;
    let z1 = 0;
    // Steady-state initialization proportional to x[0] reduces startup transient
    const initDen = 1 + a1 + a2;
    if (Math.abs(initDen) > 1e-9 && y.length > 0) {
      const x0 = y[0];
      const bSum = (b0 + b1 + b2) / initDen;
      z0 = (b1 + b2 - (a1 + a2) * bSum) * x0;
      z1 = (b2 - a2 * bSum) * x0;
    }
    for (let i = 0; i < y.length; i++) {
      const xi = y[i];
      const yi = b0 * xi + z0;
      z0 = b1 * xi - a1 * yi + z1;
      z1 = b2 * xi - a2 * yi;
      y[i] = yi;
    }
  }
  return y;
}

/** Zero-phase forward-backward SOS filter with odd reflection padding. */
export function sosfiltfilt(sos: number[][], x: Float64Array): Float64Array {
  const n = x.length;
  const padLen = Math.min(n - 1, 3 * (2 * sos.length + 1));
  if (padLen <= 0) return new Float64Array(x);

  const extLen = n + 2 * padLen;
  const ext = new Float64Array(extLen);
  for (let i = 0; i < padLen; i++) {
    ext[i] = 2 * x[0] - x[padLen - i];
  }
  ext.set(x, padLen);
  for (let i = 0; i < padLen; i++) {
    ext[padLen + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  }

  const fwd = sosfilt(sos, ext);
  fwd.reverse();
  const bwd = sosfilt(sos, fwd);
  bwd.reverse();
  return bwd.slice(padLen, padLen + n);
}

function medianFilterNearest(arr: Float64Array, kSize: number): Float64Array {
  const n = arr.length;
  const half = Math.floor(kSize / 2);
  const out = new Float64Array(n);
  const win = new Float64Array(kSize);
  const mid = Math.floor(kSize / 2);

  for (let i = 0; i < n; i++) {
    for (let k = 0; k < kSize; k++) {
      let idx = i - half + k;
      if (idx < 0) idx = 0;
      else if (idx >= n) idx = n - 1;
      win[k] = arr[idx];
    }
    win.sort();
    out[i] = win[mid];
  }
  return out;
}

function medianOfSorted(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function percentileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (q / 100) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

export function removeBaselineWanderAndNoise(
  sig125: Float64Array,
  dsp: DspCoefficients,
  fs: number = TARGET_FS
): Float64Array {
  const arr = sanitize1D(sig125);
  if (arr.length < 4) {
    const med = medianOfSorted(Array.from(arr));
    const out = new Float64Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = arr[i] - med;
    return out;
  }

  const k200 = Math.max(3, Math.round(0.2 * fs) | 1);
  const k600 = Math.max(5, Math.round(0.6 * fs) | 1);
  const b1 = medianFilterNearest(arr, k200);
  const baseline = medianFilterNearest(b1, k600);

  const detrended = new Float64Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    detrended[i] = arr[i] - baseline[i];
  }

  if (detrended.length > 18) {
    return sosfiltfilt(dsp.sos_lp_40, detrended);
  }
  return detrended;
}

export function detectRPeaks(
  clean125: Float64Array,
  dsp: DspCoefficients,
  fs: number = TARGET_FS,
  minRrSec: number = 0.2
): number[] {
  const n = clean125.length;
  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    if (clean125[i] < minV) minV = clean125[i];
    if (clean125[i] > maxV) maxV = clean125[i];
  }
  if (n < Math.max(20, Math.floor(0.5 * fs)) || maxV - minV < 1e-8) {
    return [];
  }

  const qrs = sosfiltfilt(dsp.sos_bp_qrs, clean125);
  const diffSq = new Float64Array(n);
  diffSq[0] = 0;
  for (let i = 1; i < n; i++) {
    const d = qrs[i] - qrs[i - 1];
    diffSq[i] = d * d;
  }

  const mwiLen = Math.max(3, Math.round(0.15 * fs));
  const mwi = new Float64Array(n);
  const halfMwi = Math.floor(mwiLen / 2);
  for (let i = 0; i < n; i++) {
    let s = 0;
    const lo = Math.max(0, i - halfMwi);
    const hi = Math.min(n - 1, i + (mwiLen - 1 - halfMwi));
    for (let j = lo; j <= hi; j++) s += diffSq[j];
    mwi[i] = s / mwiLen;
  }

  // Local 4-second max envelope
  const envWin = Math.max(mwiLen, Math.round(4.0 * fs));
  const halfEnv = Math.floor(envWin / 2);
  const localEnv = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let mx = 0;
    const lo = Math.max(0, i - halfEnv);
    const hi = Math.min(n - 1, i + halfEnv);
    for (let j = lo; j <= hi; j++) {
      if (mwi[j] > mx) mx = mwi[j];
    }
    localEnv[i] = mx;
  }

  const sortedEnv = Array.from(localEnv).sort((a, b) => a - b);
  let medEnv = sortedEnv[Math.floor(sortedEnv.length / 2)] ?? 0;
  if (medEnv <= 1e-12) {
    const sortedMwi = Array.from(mwi).sort((a, b) => a - b);
    medEnv = percentileSorted(sortedMwi, 95);
  }
  if (medEnv <= 1e-12) return [];

  const refractory = Math.max(1, Math.round(minRrSec * fs));

  // Local maxima matching scipy.signal.find_peaks(..., distance=refractory)
  const localMaxima: number[] = [];
  for (let i = 1; i < n - 1; i++) {
    if (mwi[i] > mwi[i - 1] && mwi[i] >= mwi[i + 1]) {
      localMaxima.push(i);
    }
  }
  // Greedy peak selection by descending height enforcing distance >= refractory
  const byHeight = [...localMaxima].sort((a, b) => mwi[b] - mwi[a]);
  const keptMask = new Uint8Array(n);
  const peaksDist: number[] = [];
  for (const idx of byHeight) {
    let blocked = false;
    const lo = Math.max(0, idx - refractory + 1);
    const hi = Math.min(n - 1, idx + refractory - 1);
    for (let j = lo; j <= hi; j++) {
      if (keptMask[j]) {
        blocked = true;
        break;
      }
    }
    if (!blocked) {
      keptMask[idx] = 1;
      peaksDist.push(idx);
    }
  }
  peaksDist.sort((a, b) => a - b);

  const cand = peaksDist.filter((c) => {
    const thr = Math.max(0.14 * Math.min(localEnv[c], 3.0 * medEnv), 0.04 * medEnv);
    return mwi[c] >= thr;
  });
  if (cand.length === 0) return [];

  const searchHalf = Math.max(2, Math.round(0.064 * fs));
  const refined: number[] = [];
  for (const c of cand) {
    const lo = Math.max(0, c - searchHalf);
    const hi = Math.min(n, c + searchHalf + 1);
    let bestIdx = lo;
    let bestAbs = -1;
    for (let j = lo; j < hi; j++) {
      const av = Math.abs(clean125[j]);
      if (av > bestAbs) {
        bestAbs = av;
        bestIdx = j;
      }
    }
    if (refined.length === 0 || bestIdx - refined[refined.length - 1] >= refractory) {
      refined.push(bestIdx);
    }
  }
  return refined;
}

function computeRrFeatures(
  rPeaks: number[],
  fs: number,
  fallbackTSamples: number
): [number, number, number, number][] {
  const n = rPeaks.length;
  if (n === 0) return [];
  const fallbackSec = fallbackTSamples / fs;
  if (n === 1) return [[fallbackSec, fallbackSec, fallbackSec, fallbackSec]];

  const diffsSec: number[] = [];
  for (let i = 1; i < n; i++) {
    diffsSec.push((rPeaks[i] - rPeaks[i - 1]) / fs);
  }
  const globalRr = medianOfSorted(diffsSec);

  const out: [number, number, number, number][] = [];
  for (let i = 0; i < n; i++) {
    const preRr = i > 0 ? diffsSec[i - 1] : diffsSec[0];
    const postRr = i < n - 1 ? diffsSec[i] : diffsSec[diffsSec.length - 1];
    const lo = Math.max(0, i - 5);
    const hi = Math.min(diffsSec.length, i + 5);
    let sum = 0;
    for (let k = lo; k < hi; k++) sum += diffsSec[k];
    const localRr = hi > lo ? sum / (hi - lo) : globalRr;
    out.push([preRr, postRr, localRr, globalRr]);
  }
  return out;
}

export function segmentAndScaleBeats(
  signal125Clean: Float64Array,
  rPeaks: number[],
  fs: number = TARGET_FS
): BeatSegmentationResult {
  const sig = signal125Clean;
  const peaks = [...rPeaks]
    .filter((p) => p >= 0 && p < sig.length)
    .sort((a, b) => a - b);

  if (peaks.length === 0) {
    return {
      beats: [],
      rPeaks: [],
      nonzeroLengths: [],
      windowTSamples: [],
      rrFeatures: [],
      signal125Clean: sig,
      fs,
    };
  }

  const diffs: number[] = [];
  for (let i = 1; i < peaks.length; i++) diffs.push(peaks[i] - peaks[i - 1]);
  let globalT = peaks.length >= 2 ? medianOfSorted(diffs) : DEFAULT_RR_SAMPLES;
  globalT = Math.max(MIN_RR_SAMPLES, Math.min(MAX_RR_SAMPLES, globalT));

  const winSamples = Math.max(1, Math.round(WINDOW_SECONDS * fs));
  const beats: Float32Array[] = [];
  const keptPeaks: number[] = [];
  const nzLengths: number[] = [];
  const tList: number[] = [];

  for (let winStart = 0; winStart < sig.length; winStart += winSamples) {
    const winEnd = Math.min(sig.length, winStart + winSamples);
    let wMin = Infinity;
    let wMax = -Infinity;
    for (let i = winStart; i < winEnd; i++) {
      if (sig[i] < wMin) wMin = sig[i];
      if (sig[i] > wMax) wMax = sig[i];
    }
    const span = wMax - wMin;
    if (span < 1e-8) continue;

    const winPeaks = peaks.filter((p) => p >= winStart && p < winEnd);
    if (winPeaks.length === 0) continue;

    let tWin = globalT;
    if (winPeaks.length >= 2) {
      const wd: number[] = [];
      for (let i = 1; i < winPeaks.length; i++) wd.push(winPeaks[i] - winPeaks[i - 1]);
      tWin = medianOfSorted(wd);
    }
    tWin = Math.max(MIN_RR_SAMPLES, Math.min(MAX_RR_SAMPLES, tWin));
    const beatSpan = Math.min(BEAT_LENGTH, Math.max(1, Math.round(RR_WINDOW_MULTIPLIER * tWin)));
    const minRequired = Math.min(30, Math.max(1, Math.floor(beatSpan / 2)));

    for (const rp of winPeaks) {
      const segEnd = Math.min(sig.length, rp + beatSpan);
      const segLen = segEnd - rp;
      if (segLen < minRequired) continue;

      const beat = new Float32Array(BEAT_LENGTH);
      for (let k = 0; k < segLen; k++) {
        const scaled = (sig[rp + k] - wMin) / span;
        beat[k] = scaled < 0 ? 0 : scaled > 1 ? 1 : scaled;
      }
      beats.push(beat);
      keptPeaks.push(rp);
      nzLengths.push(segLen);
      tList.push(tWin);
    }
  }

  return {
    beats,
    rPeaks: keptPeaks,
    nonzeroLengths: nzLengths,
    windowTSamples: tList,
    rrFeatures: computeRrFeatures(keptPeaks, fs, globalT),
    signal125Clean: sig,
    fs,
  };
}

export function preprocessEcgOffline(
  signal: ArrayLike<number>,
  fs: number,
  dsp: DspCoefficients
): BeatSegmentationResult {
  const sig125 = resampleTo125Hz(signal, fs);
  const clean125 = removeBaselineWanderAndNoise(sig125, dsp, TARGET_FS);
  const peaks125 = detectRPeaks(clean125, dsp, TARGET_FS);
  return segmentAndScaleBeats(clean125, peaks125, TARGET_FS);
}

export function validatePresegmentedBeats(beats: number[][]): Float32Array[] {
  if (!beats.length || beats.length > 5000) {
    throw new Error("Pre-segmented beats must contain between 1 and 5000 beats.");
  }
  return beats.map((row) => {
    if (row.length !== BEAT_LENGTH) {
      throw new Error(`Each pre-segmented beat must have length ${BEAT_LENGTH}.`);
    }
    let bMin = Infinity;
    let bMax = -Infinity;
    for (const v of row) {
      if (!Number.isFinite(v)) throw new Error("Beat contains non-finite values.");
      if (v < bMin) bMin = v;
      if (v > bMax) bMax = v;
    }
    const out = new Float32Array(BEAT_LENGTH);
    const needRescale = bMin < -1e-5 || bMax > 1.0 + 1e-5;
    const span = bMax - bMin;
    for (let i = 0; i < BEAT_LENGTH; i++) {
      let v = row[i];
      if (needRescale) v = span > 1e-8 ? (v - bMin) / span : 0;
      out[i] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
    return out;
  });
}

/** PyWavelets exact 1D single-level DWT with 'symmetric' boundary extension and downsampling by 2. */
function dwtSingle(x: ArrayLike<number>, decLo: number[], decHi: number[]): { cA: Float64Array; cD: Float64Array } {
  const n = x.length;
  const fLen = decLo.length; // 8 for db4
  const outLen = Math.floor((n + fLen - 1) / 2);
  const cA = new Float64Array(outLen);
  const cD = new Float64Array(outLen);

  // Symmetric half-point index reflection matching PyWavelets mode='symmetric'
  const symIdx = (i: number): number => {
    if (n === 1) return 0;
    let idx = i;
    while (idx < 0 || idx >= n) {
      if (idx < 0) idx = -idx - 1;
      if (idx >= n) idx = 2 * n - 1 - idx;
    }
    return idx;
  };

  for (let k = 0; k < outLen; k++) {
    // Matches pywt downsampling phase: output index k corresponds to convolution centered at 2*k + 1
    const base = 2 * k + 1;
    let a = 0;
    let d = 0;
    for (let m = 0; m < fLen; m++) {
      const sample = x[symIdx(base - m)];
      a += decLo[m] * sample;
      d += decHi[m] * sample;
    }
    cA[k] = a;
    cD[k] = d;
  }
  return { cA, cD };
}

function wavedec4Db4(beat: Float32Array, decLo: number[], decHi: number[]): ArrayLike<number>[] {
  let cur: ArrayLike<number> = beat;
  const details: ArrayLike<number>[] = [];
  for (let lvl = 0; lvl < 4; lvl++) {
    const { cA, cD } = dwtSingle(cur, decLo, decHi);
    details.push(cD);
    cur = cA;
  }
  // PyWavelets order: [cA4, cD4, cD3, cD2, cD1]
  return [cur, details[3], details[2], details[1], details[0]];
}

/** Exact 67-feature (with R-R) / 58-feature vector matching ml/features.py extract_tabular_features. */
export function extractTabularFeaturesOffline(
  beats: Float32Array[],
  rrFeatures: [number, number, number, number][] | null,
  dsp: DspCoefficients
): Float32Array[] {
  return beats.map((arr, bIdx) => {
    const len = arr.length; // 187
    let totalEnergy = 1e-12;
    for (let i = 0; i < len; i++) totalEnergy += arr[i] * arr[i];

    const feats: number[] = [];

    // 1. Wavelet DWT db4 level 4 (5 bands * 6 stats = 30)
    const coeffs = wavedec4Db4(arr, dsp.db4_dec_lo, dsp.db4_dec_hi);
    for (const c of coeffs) {
      let e = 0;
      let sum = 0;
      let maxAbs = 0;
      for (let i = 0; i < c.length; i++) {
        const v = c[i];
        e += v * v;
        sum += v;
        const av = Math.abs(v);
        if (av > maxAbs) maxAbs = av;
      }
      const mean = sum / c.length;
      let varSum = 0;
      for (let i = 0; i < c.length; i++) {
        const d = c[i] - mean;
        varSum += d * d;
      }
      const std = Math.sqrt(varSum / c.length);
      feats.push(e, Math.log1p(e), e / totalEnergy, mean, std, maxAbs);
    }

    // 2. Shape / Morphological (15)
    let nzLen = 0;
    for (let i = len - 1; i >= 0; i--) {
      if (arr[i] > 1e-6) {
        nzLen = i + 1;
        break;
      }
    }
    let qrsEnergy = 0;
    for (let i = 0; i < 15; i++) qrsEnergy += arr[i] * arr[i];
    let stTEnergy = 0;
    for (let i = 15; i < 65; i++) stTEnergy += arr[i] * arr[i];
    let tailEnergy = 0;
    for (let i = 65; i < len; i++) tailEnergy += arr[i] * arr[i];

    let max010 = -Infinity;
    for (let i = 0; i < 10; i++) if (arr[i] > max010) max010 = arr[i];
    let min015 = Infinity;
    for (let i = 0; i < 15; i++) if (arr[i] < min015) min015 = arr[i];

    let tPeakVal = -Infinity;
    let tPeakIdx = 15;
    for (let i = 15; i < 65; i++) {
      if (arr[i] > tPeakVal) {
        tPeakVal = arr[i];
        tPeakIdx = i;
      }
    }
    let nextPeakVal = -Infinity;
    for (let i = 65; i < 150; i++) {
      if (arr[i] > nextPeakVal) nextPeakVal = arr[i];
    }

    const sortedArr = Array.from(arr).sort((a, b) => a - b);
    const med = sortedArr[Math.floor(len / 2)];
    let zc = 0;
    for (let i = 0; i < len - 1; i++) {
      if ((arr[i] - med < 0) !== (arr[i + 1] - med < 0)) zc++;
    }

    let auc = 0;
    for (let i = 0; i < len - 1; i++) auc += 0.5 * (arr[i] + arr[i + 1]);

    let dxMax = -Infinity;
    let dxMin = Infinity;
    let dxSum = 0;
    for (let i = 0; i < len - 1; i++) {
      const d = arr[i + 1] - arr[i];
      if (d > dxMax) dxMax = d;
      if (d < dxMin) dxMin = d;
      dxSum += d;
    }
    const dxMean = dxSum / (len - 1);
    let dxVar = 0;
    for (let i = 0; i < len - 1; i++) {
      const d = arr[i + 1] - arr[i] - dxMean;
      dxVar += d * d;
    }
    const dxStd = Math.sqrt(dxVar / (len - 1));

    feats.push(
      nzLen,
      arr[0],
      max010,
      min015,
      tPeakVal,
      tPeakIdx,
      nextPeakVal,
      qrsEnergy / totalEnergy,
      stTEnergy / totalEnergy,
      tailEnergy / totalEnergy,
      dxMax,
      dxMin,
      dxStd,
      zc,
      auc
    );

    // 3. Statistical features (13)
    let sumV = 0;
    for (let i = 0; i < len; i++) sumV += arr[i];
    const meanV = sumV / len;
    let m2 = 0;
    let m3 = 0;
    let m4 = 0;
    for (let i = 0; i < len; i++) {
      const d = arr[i] - meanV;
      const d2 = d * d;
      m2 += d2;
      m3 += d2 * d;
      m4 += d2 * d2;
    }
    const varV = m2 / len;
    const stdV = Math.sqrt(varV);
    const skewV = stdV > 1e-8 ? m3 / len / Math.pow(stdV, 3) : 0;
    const kurtV = stdV > 1e-8 ? m4 / len / Math.pow(stdV, 4) - 3.0 : 0; // scipy fisher=True excess kurtosis
    const p5 = percentileSorted(sortedArr, 5);
    const p25 = percentileSorted(sortedArr, 25);
    const p50 = med;
    const p75 = percentileSorted(sortedArr, 75);
    const p95 = percentileSorted(sortedArr, 95);
    const rmsV = Math.sqrt(m2 / len + meanV * meanV);

    feats.push(
      meanV,
      stdV,
      varV,
      skewV,
      kurtV,
      sortedArr[0],
      sortedArr[len - 1],
      p50,
      p75 - p25,
      p5,
      p95,
      rmsV,
      totalEnergy
    );

    // 4. Optional R-R features (9)
    if (rrFeatures && rrFeatures[bIdx]) {
      const [pre, post, locRaw, globRaw] = rrFeatures[bIdx];
      const local = Math.max(locRaw, 1e-4);
      const glob = Math.max(globRaw, 1e-4);
      feats.push(
        pre,
        post,
        locRaw,
        globRaw,
        pre / local,
        post / local,
        pre / Math.max(post, 1e-4),
        post - pre,
        pre / glob
      );
    }

    const out = new Float32Array(feats.length);
    for (let i = 0; i < feats.length; i++) {
      out[i] = Number.isFinite(feats[i]) ? feats[i] : 0;
    }
    return out;
  });
}

/** Parse UTF-8 CSV waveform into float samples (mirrors backend/app.py _parse_csv_signal). */
export function parseCsvSignal(text: string, lead: string): number[] {
  const clean = text.replace(/^\uFEFF/, "");
  const lines = clean
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length === 0) throw new Error("CSV file is empty.");

  const firstTokens = lines[0].split(",").map((t) => t.trim());
  const hasHeader = firstTokens.some((tok) => tok === "" || !Number.isFinite(Number(tok)));

  const rows = (hasHeader ? lines.slice(1) : lines).map((line) =>
    line.split(",").map((t) => Number(t.trim()))
  );
  if (rows.length === 0) throw new Error("CSV contains no data rows.");

  let rawArr: number[];
  if (rows.length === 1 && rows[0].length >= 125) {
    rawArr = rows[0];
  } else {
    let colIdx = 0;
    if (hasHeader) {
      const lowerHeaders = firstTokens.map((h) => h.toLowerCase());
      const exactIdx = lowerHeaders.indexOf(lead.trim().toLowerCase());
      if (exactIdx >= 0) {
        colIdx = exactIdx;
      } else {
        const nonTime = lowerHeaders.findIndex(
          (h) => !["time", "t", "timestamp", "sample", "index"].includes(h)
        );
        colIdx = nonTime >= 0 ? nonTime : 0;
      }
    } else if (
      firstTokens.length === 2 &&
      rows.length >= 2 &&
      Number.isFinite(rows[0][0]) &&
      rows[rows.length - 1][0] > rows[0][0]
    ) {
      colIdx = 1;
    }
    rawArr = rows.map((r) => r[colIdx] ?? NaN);
  }

  const sanitized = Array.from(sanitize1D(rawArr));
  if (sanitized.length < 50) throw new Error("ECG CSV must contain at least 50 samples.");
  if (sanitized.length > MAX_SIGNAL_SAMPLES) {
    throw new Error(`ECG CSV exceeds ${MAX_SIGNAL_SAMPLES} sample limit.`);
  }
  return sanitized;
}

/** Parse standard MIT-BIH WFDB .hea + .dat (formats 212 & 16) purely on-device. */
export function parseWfdbPair(
  heaText: string,
  datBytes: Uint8Array,
  preferredLead: string
): { signal: number[]; fs: number; lead: string; availableLeads: string[] } {
  const lines = heaText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"));
  if (lines.length < 2) throw new Error("Invalid WFDB .hea header.");

  const recParts = lines[0].split(/\s+/);
  const nSig = parseInt(recParts[1], 10);
  const fs = recParts[2] ? parseFloat(recParts[2].split("/")[0]) : 360;
  if (!Number.isFinite(nSig) || nSig <= 0) throw new Error("Invalid channel count in .hea.");
  if (!Number.isFinite(fs) || fs < 50 || fs > 5000) {
    throw new Error(`Unsupported WFDB sampling rate: ${fs} Hz.`);
  }

  interface SigSpec {
    format: number;
    gain: number;
    baseline: number;
    name: string;
  }
  const specs: SigSpec[] = [];
  for (let ch = 0; ch < nSig; ch++) {
    const parts = (lines[1 + ch] ?? "").split(/\s+/);
    const format = parseInt((parts[1] ?? "16").split("x")[0], 10);
    const gainRaw = parts[2] ?? "200";
    let gain = 200;
    let baseline = 0;
    const parenMatch = gainRaw.match(/^([+-]?\d*\.?\d+)\(([+-]?\d+)\)/);
    if (parenMatch) {
      gain = parseFloat(parenMatch[1]) || 200;
      baseline = parseInt(parenMatch[2], 10) || 0;
    } else {
      const g = parseFloat(gainRaw.split("/")[0]);
      if (Number.isFinite(g) && g !== 0) gain = g;
    }
    // Check baseline field (index 4 if present)
    if (!parenMatch && parts[4] && Number.isFinite(Number(parts[4]))) {
      baseline = parseInt(parts[4], 10);
    }
    const name = parts[8] ?? parts[parts.length - 1] ?? `Ch${ch + 1}`;
    specs.push({ format, gain, baseline, name });
  }

  const availableLeads = specs.map((s) => s.name);
  let targetCh = specs.findIndex((s) => s.name.trim().toLowerCase() === preferredLead.trim().toLowerCase());
  if (targetCh < 0) targetCh = 0;
  const spec = specs[targetCh];

  const out: number[] = [];
  if (spec.format === 212) {
    // 2 samples packed across 3 bytes (requires nSig usually 2, handle pairs sequentially)
    if (nSig === 2) {
      const nFrames = Math.min(MAX_SIGNAL_SAMPLES, Math.floor(datBytes.length / 3));
      for (let i = 0; i < nFrames; i++) {
        const b0 = datBytes[3 * i];
        const b1 = datBytes[3 * i + 1];
        const b2 = datBytes[3 * i + 2];
        let s0 = b0 + ((b1 & 0x0f) << 8);
        if (s0 & 0x800) s0 -= 4096;
        let s1 = b2 + ((b1 & 0xf0) << 4);
        if (s1 & 0x800) s1 -= 4096;
        const raw = targetCh === 0 ? s0 : s1;
        out.push((raw - spec.baseline) / spec.gain);
      }
    } else {
      // Generalized 212 stream across arbitrary channels
      const totalSamples = Math.floor((datBytes.length * 2) / 3);
      for (let idx = targetCh; idx < totalSamples && out.length < MAX_SIGNAL_SAMPLES; idx += nSig) {
        const tri = Math.floor(idx / 2) * 3;
        const b0 = datBytes[tri];
        const b1 = datBytes[tri + 1];
        const b2 = datBytes[tri + 2];
        let raw = idx % 2 === 0 ? b0 + ((b1 & 0x0f) << 8) : b2 + ((b1 & 0xf0) << 4);
        if (raw & 0x800) raw -= 4096;
        out.push((raw - spec.baseline) / spec.gain);
      }
    }
  } else if (spec.format === 16) {
    const dv = new DataView(datBytes.buffer, datBytes.byteOffset, datBytes.byteLength);
    const nFrames = Math.min(MAX_SIGNAL_SAMPLES, Math.floor(datBytes.length / (2 * nSig)));
    for (let i = 0; i < nFrames; i++) {
      const raw = dv.getInt16((i * nSig + targetCh) * 2, true);
      out.push((raw - spec.baseline) / spec.gain);
    }
  } else {
    throw new Error(`Unsupported WFDB signal format ${spec.format}. Supported offline formats: 212 and 16.`);
  }

  return {
    signal: Array.from(sanitize1D(out)),
    fs,
    lead: spec.name,
    availableLeads,
  };
}
