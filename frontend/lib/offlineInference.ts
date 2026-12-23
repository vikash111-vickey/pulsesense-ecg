/**
 * Pure-TypeScript offline ECG classification + exact 1D Grad-CAM inference engine.
 * Loads pre-exported weights from /offline/metadata.json, dl_weights.bin, and rf_weights.bin.
 */

import type {
  AamiClass,
  AnalyzedBeat,
  ClassExplanation,
  EcgAnalysisResult,
  PredictedLabel,
  StatusTone,
  SymptomFormState,
} from "./types";
import {
  BEAT_LENGTH,
  type DspCoefficients,
  extractTabularFeaturesOffline,
  parseCsvSignal,
  parseWfdbPair,
  preprocessEcgOffline,
  TARGET_FS,
  validatePresegmentedBeats,
} from "./offlineEcgPreprocess";

interface TensorSpec {
  offset: number;
  length: number;
  shape: number[];
}

interface OfflineMetadata {
  aami_classes: AamiClass[];
  beat_length: number;
  target_fs: number;
  class_explanations: Record<AamiClass, ClassExplanation>;
  scope_limitation_note: string;
  models: {
    interpatient_rf: {
      name: string;
      dl_cam_name: string;
      temperature: number;
      uncertainty_threshold: number;
      n_trees: number;
      n_nodes: number;
      n_leaves: number;
    };
    interpatient_dl: {
      name: string;
      temperature: number;
      uncertainty_threshold: number;
      tensors: Record<string, TensorSpec>;
    };
    kaggle_dl: {
      name: string;
      temperature: number;
      uncertainty_threshold: number;
      tensors: Record<string, TensorSpec>;
    };
  };
  dsp: DspCoefficients;
}

interface RandomForestBinary {
  nTrees: number;
  nNodes: number;
  nLeaves: number;
  roots: Int32Array;
  childrenLeft: Int32Array;
  childrenRight: Int32Array;
  leafIndex: Int32Array;
  thresholds: Float32Array;
  leafProbs: Float32Array; // nLeaves * 5
  features: Int16Array;
}

export interface OfflineSampleLibrary {
  samples: Record<
    AamiClass,
    Array<{
      id: string;
      label: AamiClass;
      source: string;
      is_demo: boolean;
      fs_hz: number;
      beat: number[];
    }>
  >;
}

interface LoadedAssets {
  meta: OfflineMetadata;
  dlBuf: ArrayBuffer;
  dlTensors: {
    inter: Record<string, Float32Array>;
    kag: Record<string, Float32Array>;
  };
  rf: RandomForestBinary;
}

let cachedAssetsPromise: Promise<LoadedAssets> | null = null;
let cachedSamplesPromise: Promise<OfflineSampleLibrary> | null = null;
let cachedEvalPromise: Promise<Record<string, unknown>> | null = null;

function sliceFloat32(buf: ArrayBuffer, spec: TensorSpec): Float32Array {
  return new Float32Array(buf, spec.offset, spec.length);
}

function parseRfBinary(buf: ArrayBuffer): RandomForestBinary {
  const dv = new DataView(buf);
  const nTrees = dv.getUint32(0, true);
  const nNodes = dv.getUint32(4, true);
  const nLeaves = dv.getUint32(8, true);

  let byteOff = 12;
  const roots = new Int32Array(buf, byteOff, nTrees);
  byteOff += nTrees * 4;
  const childrenLeft = new Int32Array(buf, byteOff, nNodes);
  byteOff += nNodes * 4;
  const childrenRight = new Int32Array(buf, byteOff, nNodes);
  byteOff += nNodes * 4;
  const leafIndex = new Int32Array(buf, byteOff, nNodes);
  byteOff += nNodes * 4;
  const thresholds = new Float32Array(buf, byteOff, nNodes);
  byteOff += nNodes * 4;
  const leafProbs = new Float32Array(buf, byteOff, nLeaves * 5);
  byteOff += nLeaves * 5 * 4;
  const features = new Int16Array(buf, byteOff, nNodes);

  return {
    nTrees,
    nNodes,
    nLeaves,
    roots,
    childrenLeft,
    childrenRight,
    leafIndex,
    thresholds,
    leafProbs,
    features,
  };
}

function buildLoadedAssets(meta: OfflineMetadata, dlBuf: ArrayBuffer, rfBuf: ArrayBuffer): LoadedAssets {
  const inter: Record<string, Float32Array> = {};
  for (const [k, spec] of Object.entries(meta.models.interpatient_dl.tensors)) {
    inter[k] = sliceFloat32(dlBuf, spec);
  }
  const kag: Record<string, Float32Array> = {};
  for (const [k, spec] of Object.entries(meta.models.kaggle_dl.tensors)) {
    kag[k] = sliceFloat32(dlBuf, spec);
  }
  const rf = parseRfBinary(rfBuf);
  return { meta, dlBuf, dlTensors: { inter, kag }, rf };
}

export function seedOfflineAssetsFromBuffers(
  meta: unknown,
  dlBuf: ArrayBuffer,
  rfBuf: ArrayBuffer
): void {
  cachedAssetsPromise = Promise.resolve(
    buildLoadedAssets(meta as OfflineMetadata, dlBuf, rfBuf)
  );
}

export async function loadOfflineAssets(): Promise<LoadedAssets> {
  if (!cachedAssetsPromise) {
    cachedAssetsPromise = (async () => {
      const [metaRes, dlRes, rfRes] = await Promise.all([
        fetch("/offline/metadata.json"),
        fetch("/offline/dl_weights.bin"),
        fetch("/offline/rf_weights.bin"),
      ]);
      if (!metaRes.ok || !dlRes.ok || !rfRes.ok) {
        throw new Error("Could not load offline model assets from /offline/.");
      }
      const meta = (await metaRes.json()) as OfflineMetadata;
      const [dlBuf, rfBuf] = await Promise.all([dlRes.arrayBuffer(), rfRes.arrayBuffer()]);
      return buildLoadedAssets(meta, dlBuf, rfBuf);
    })();
  }
  return cachedAssetsPromise;
}

export async function loadOfflineSamples(): Promise<{
  is_demo: boolean;
  demo_label: string;
  samples: OfflineSampleLibrary["samples"];
  class_explanations: Record<AamiClass, ClassExplanation>;
  limitation_note: string;
}> {
  if (!cachedSamplesPromise) {
    cachedSamplesPromise = fetch("/offline/sample_library.json").then((r) => {
      if (!r.ok) throw new Error("Failed to load offline sample_library.json.");
      return r.json() as Promise<OfflineSampleLibrary>;
    });
  }
  const [{ meta }, lib] = await Promise.all([loadOfflineAssets(), cachedSamplesPromise]);
  return {
    is_demo: true,
    demo_label: "Demo",
    samples: lib.samples,
    class_explanations: meta.class_explanations,
    limitation_note: meta.scope_limitation_note,
  };
}

export async function loadOfflineEvaluation(): Promise<{
  evaluation: Record<string, unknown>;
  class_explanations: Record<AamiClass, ClassExplanation>;
  limitation_note: string;
}> {
  if (!cachedEvalPromise) {
    cachedEvalPromise = fetch("/offline/phase2_evaluation.json").then((r) => {
      if (!r.ok) throw new Error("Failed to load offline phase2_evaluation.json.");
      return r.json() as Promise<Record<string, unknown>>;
    });
  }
  const [{ meta }, evaluation] = await Promise.all([loadOfflineAssets(), cachedEvalPromise]);
  return {
    evaluation,
    class_explanations: meta.class_explanations,
    limitation_note: meta.scope_limitation_note,
  };
}

// ---------------------------------------------------------------------------
// Tensor primitives (Float32) matching Keras 1D Conv / MaxPool / BN / Dense / BiLSTM / Attention
// ---------------------------------------------------------------------------

function conv1dForward(
  x: Float32Array,
  inLen: number,
  cIn: number,
  w: Float32Array, // shape (kSize, cIn, cOut)
  b: Float32Array,
  kSize: number,
  cOut: number,
  padding: "valid" | "same",
  reluAfter: boolean
): { out: Float32Array; outLen: number } {
  const outLen = padding === "valid" ? inLen - kSize + 1 : inLen;
  const padLeft = padding === "valid" ? 0 : Math.floor((kSize - 1) / 2);
  const out = new Float32Array(outLen * cOut);

  for (let t = 0; t < outLen; t++) {
    const outBase = t * cOut;
    for (let co = 0; co < cOut; co++) {
      let acc = b[co];
      for (let k = 0; k < kSize; k++) {
        const ti = t + k - padLeft;
        if (ti < 0 || ti >= inLen) continue;
        const xBase = ti * cIn;
        const wKBase = (k * cIn) * cOut + co;
        for (let ci = 0; ci < cIn; ci++) {
          acc += x[xBase + ci] * w[wKBase + ci * cOut];
        }
      }
      out[outBase + co] = reluAfter && acc < 0 ? 0 : acc;
    }
  }
  return { out, outLen };
}

function batchNormForward(
  x: Float32Array,
  len: number,
  ch: number,
  scale: Float32Array,
  offset: Float32Array
): Float32Array {
  const out = new Float32Array(len * ch);
  for (let t = 0; t < len; t++) {
    const base = t * ch;
    for (let c = 0; c < ch; c++) {
      out[base + c] = x[base + c] * scale[c] + offset[c];
    }
  }
  return out;
}

function maxPool1dForward(
  x: Float32Array,
  inLen: number,
  ch: number,
  poolSize: number,
  stride: number
): { out: Float32Array; outLen: number; argmax: Int32Array } {
  const outLen = Math.ceil(inLen / stride);
  const padTotal = Math.max(0, (outLen - 1) * stride + poolSize - inLen);
  const padLeft = Math.floor(padTotal / 2);
  const out = new Float32Array(outLen * ch);
  const argmax = new Int32Array(outLen * ch);

  for (let t = 0; t < outLen; t++) {
    const start = t * stride - padLeft;
    const outBase = t * ch;
    for (let c = 0; c < ch; c++) {
      let best = -Infinity;
      let bestIdx = -1;
      for (let k = 0; k < poolSize; k++) {
        const ti = start + k;
        if (ti < 0 || ti >= inLen) continue;
        const val = x[ti * ch + c];
        if (val > best) {
          best = val;
          bestIdx = ti * ch + c;
        }
      }
      out[outBase + c] = bestIdx >= 0 ? best : 0;
      argmax[outBase + c] = bestIdx;
    }
  }
  return { out, outLen, argmax };
}

function denseForward(
  x: Float32Array,
  inDim: number,
  w: Float32Array, // (inDim, outDim)
  b: Float32Array,
  outDim: number,
  activation: "relu" | "none"
): Float32Array {
  const out = new Float32Array(outDim);
  for (let j = 0; j < outDim; j++) {
    let acc = b[j];
    for (let i = 0; i < inDim; i++) {
      acc += x[i] * w[i * outDim + j];
    }
    out[j] = activation === "relu" && acc < 0 ? 0 : acc;
  }
  return out;
}

function denseBackward(
  dOut: Float32Array,
  preAct: Float32Array,
  w: Float32Array,
  inDim: number,
  outDim: number,
  hadRelu: boolean
): Float32Array {
  const dAct = new Float32Array(outDim);
  for (let j = 0; j < outDim; j++) {
    dAct[j] = hadRelu && preAct[j] <= 0 ? 0 : dOut[j];
  }
  const dIn = new Float32Array(inDim);
  for (let i = 0; i < inDim; i++) {
    let acc = 0;
    const row = i * outDim;
    for (let j = 0; j < outDim; j++) {
      acc += w[row + j] * dAct[j];
    }
    dIn[i] = acc;
  }
  return dIn;
}

function softmaxArray(logits: Float32Array): Float32Array {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Math.exp(logits[i] - mx);
    exps[i] = v;
    sum += v;
  }
  for (let i = 0; i < logits.length; i++) exps[i] /= sum;
  return exps;
}

function reluAndInterpolateGradCam(
  dConvOut: Float32Array,
  convOut: Float32Array,
  lenConv: number,
  channels: number
): Float32Array {
  // weights[c] = mean_t dConvOut[t, c]
  const weights = new Float32Array(channels);
  for (let t = 0; t < lenConv; t++) {
    const base = t * channels;
    for (let c = 0; c < channels; c++) {
      weights[c] += dConvOut[base + c];
    }
  }
  for (let c = 0; c < channels; c++) weights[c] /= lenConv;

  const cam = new Float32Array(lenConv);
  let camMax = 0;
  for (let t = 0; t < lenConv; t++) {
    const base = t * channels;
    let s = 0;
    for (let c = 0; c < channels; c++) {
      s += weights[c] * convOut[base + c];
    }
    const v = s > 0 ? s : 0;
    cam[t] = v;
    if (v > camMax) camMax = v;
  }

  const out = new Float32Array(BEAT_LENGTH);
  if (lenConv === 0 || camMax <= 1e-12) return out;
  for (let i = 0; i < BEAT_LENGTH; i++) {
    const pos = lenConv === 1 ? 0 : (i / (BEAT_LENGTH - 1)) * (lenConv - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(lenConv - 1, lo + 1);
    const frac = pos - lo;
    const raw = (cam[lo] * (1 - frac) + cam[hi] * frac) / camMax;
    out[i] = raw < 0 ? 0 : raw > 1 ? 1 : raw;
  }
  return out;
}

// ---------------------------------------------------------------------------
// 1. Inter-patient Notebook CNN forward + exact Grad-CAM
// ---------------------------------------------------------------------------

function runNotebookCnn(
  beat: Float32Array,
  t: Record<string, Float32Array>,
  computeCam: boolean,
  camTargetClass?: number
): { probs: Float32Array; gradcam: Float32Array | null } {
  const c0 = conv1dForward(beat, 187, 1, t.conv0_w, t.conv0_b, 6, 64, "valid", true);
  const b0 = batchNormForward(c0.out, c0.outLen, 64, t.bn0_scale, t.bn0_offset);
  const p0 = maxPool1dForward(b0, c0.outLen, 64, 3, 2); // 91 x 64

  const c1 = conv1dForward(p0.out, p0.outLen, 64, t.conv1_w, t.conv1_b, 3, 64, "valid", true);
  const b1 = batchNormForward(c1.out, c1.outLen, 64, t.bn1_scale, t.bn1_offset);
  const p1 = maxPool1dForward(b1, c1.outLen, 64, 2, 2); // 45 x 64

  // gradcam_target_conv output (before BatchNorm2 & MaxPool2)
  const c2 = conv1dForward(p1.out, p1.outLen, 64, t.conv2_w, t.conv2_b, 3, 64, "valid", true); // 43 x 64
  const b2 = batchNormForward(c2.out, c2.outLen, 64, t.bn2_scale, t.bn2_offset);
  const p2 = maxPool1dForward(b2, c2.outLen, 64, 2, 2); // 22 x 64 = 1408

  const d0 = denseForward(p2.out, 1408, t.dense0_w, t.dense0_b, 64, "relu");
  const d1 = denseForward(d0, 64, t.dense1_w, t.dense1_b, 32, "relu");
  const logits = denseForward(d1, 32, t.dense2_w, t.dense2_b, 5, "none");
  const probs = softmaxArray(logits);

  if (!computeCam) return { probs, gradcam: null };

  const target =
    camTargetClass !== undefined
      ? camTargetClass
      : probs.reduce((best, val, idx, arr) => (val > arr[best] ? idx : best), 0);

  // Backprop from softmax prob[target]
  const dLogits = new Float32Array(5);
  const pt = probs[target];
  for (let j = 0; j < 5; j++) {
    dLogits[j] = pt * ((j === target ? 1 : 0) - probs[j]);
  }
  const dD1 = denseBackward(dLogits, logits, t.dense2_w, 32, 5, false);
  const dD0 = denseBackward(dD1, d1, t.dense1_w, 64, 32, true);
  const dP2 = denseBackward(dD0, d0, t.dense0_w, 1408, 64, true);

  const dB2 = new Float32Array(c2.outLen * 64);
  for (let i = 0; i < dP2.length; i++) {
    const idx = p2.argmax[i];
    if (idx >= 0) dB2[idx] += dP2[i];
  }
  const dC2 = new Float32Array(c2.outLen * 64);
  for (let step = 0; step < c2.outLen; step++) {
    const base = step * 64;
    for (let c = 0; c < 64; c++) {
      dC2[base + c] = dB2[base + c] * t.bn2_scale[c];
    }
  }

  return { probs, gradcam: reluAndInterpolateGradCam(dC2, c2.out, c2.outLen, 64) };
}

// ---------------------------------------------------------------------------
// 2. Kaggle CNN + BiLSTM + AttentionPooling1D forward + exact Grad-CAM
// ---------------------------------------------------------------------------

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

function lstmPass(
  x: Float32Array,
  T: number,
  inDim: number,
  H: number,
  w: Float32Array, // (inDim, 4*H)
  u: Float32Array, // (H, 4*H)
  b: Float32Array, // (4*H,)
  reverse: boolean
) {
  const H4 = 4 * H;
  const hSeq = new Float32Array(T * H);
  const cSeq = new Float32Array(T * H);
  const gatesSeq = new Float32Array(T * H4); // stored as [i, f, g, o] after nonlinearities
  const cTanhSeq = new Float32Array(T * H);
  const hPrev = new Float32Array(H);
  const cPrev = new Float32Array(H);

  for (let step = 0; step < T; step++) {
    const tIdx = reverse ? T - 1 - step : step;
    const xBase = tIdx * inDim;
    const gBase = tIdx * H4;
    const oBase = tIdx * H;

    for (let j = 0; j < H4; j++) {
      let acc = b[j];
      for (let i = 0; i < inDim; i++) acc += x[xBase + i] * w[i * H4 + j];
      for (let h = 0; h < H; h++) acc += hPrev[h] * u[h * H4 + j];
      gatesSeq[gBase + j] = acc;
    }

    for (let h = 0; h < H; h++) {
      const iG = sigmoid(gatesSeq[gBase + h]);
      const fG = sigmoid(gatesSeq[gBase + H + h]);
      const gG = Math.tanh(gatesSeq[gBase + 2 * H + h]);
      const oG = sigmoid(gatesSeq[gBase + 3 * H + h]);
      gatesSeq[gBase + h] = iG;
      gatesSeq[gBase + H + h] = fG;
      gatesSeq[gBase + 2 * H + h] = gG;
      gatesSeq[gBase + 3 * H + h] = oG;

      const cCur = fG * cPrev[h] + iG * gG;
      const cTanh = Math.tanh(cCur);
      const hCur = oG * cTanh;

      cSeq[oBase + h] = cCur;
      cTanhSeq[oBase + h] = cTanh;
      hSeq[oBase + h] = hCur;
      cPrev[h] = cCur;
      hPrev[h] = hCur;
    }
  }
  return { hSeq, cSeq, gatesSeq, cTanhSeq };
}

function lstmBackward(
  dHSeq: Float32Array,
  T: number,
  inDim: number,
  H: number,
  w: Float32Array,
  u: Float32Array,
  pass: ReturnType<typeof lstmPass>,
  reverse: boolean
): Float32Array {
  const H4 = 4 * H;
  const dX = new Float32Array(T * inDim);
  const dHNext = new Float32Array(H);
  const dCNext = new Float32Array(H);

  // Backprop in reverse of forward traversal
  for (let step = T - 1; step >= 0; step--) {
    const tIdx = reverse ? T - 1 - step : step;
    const prevT = reverse ? tIdx + 1 : tIdx - 1;
    const hasPrev = step > 0;
    const oBase = tIdx * H;
    const gBase = tIdx * H4;
    const xBase = tIdx * inDim;

    const dZ = new Float32Array(H4);
    for (let h = 0; h < H; h++) {
      const dh = dHSeq[oBase + h] + dHNext[h];
      const iG = pass.gatesSeq[gBase + h];
      const fG = pass.gatesSeq[gBase + H + h];
      const gG = pass.gatesSeq[gBase + 2 * H + h];
      const oG = pass.gatesSeq[gBase + 3 * H + h];
      const cTanh = pass.cTanhSeq[oBase + h];
      const cPrevVal = hasPrev ? pass.cSeq[prevT * H + h] : 0;

      const dO = dh * cTanh;
      const dc = dh * oG * (1 - cTanh * cTanh) + dCNext[h];
      const dF = dc * cPrevVal;
      const dI = dc * gG;
      const dG = dc * iG;

      dZ[h] = dI * iG * (1 - iG);
      dZ[H + h] = dF * fG * (1 - fG);
      dZ[2 * H + h] = dG * (1 - gG * gG);
      dZ[3 * H + h] = dO * oG * (1 - oG);
      dCNext[h] = dc * fG;
    }

    for (let i = 0; i < inDim; i++) {
      let acc = 0;
      const row = i * H4;
      for (let j = 0; j < H4; j++) acc += w[row + j] * dZ[j];
      dX[xBase + i] = acc;
    }
    for (let h = 0; h < H; h++) {
      let acc = 0;
      const row = h * H4;
      for (let j = 0; j < H4; j++) acc += u[row + j] * dZ[j];
      dHNext[h] = acc;
    }
  }
  return dX;
}

function runKaggleCnnBilstm(
  beat: Float32Array,
  t: Record<string, Float32Array>,
  computeCam: boolean,
  camTargetClass?: number
): { probs: Float32Array; gradcam: Float32Array | null } {
  const c0 = conv1dForward(beat, 187, 1, t.conv0_w, t.conv0_b, 5, 32, "same", true);
  const p0 = maxPool1dForward(c0.out, c0.outLen, 32, 2, 2); // 94 x 32

  const c1 = conv1dForward(p0.out, p0.outLen, 32, t.conv1_w, t.conv1_b, 5, 64, "same", true);
  const p1 = maxPool1dForward(c1.out, c1.outLen, 64, 2, 2); // 47 x 64

  // gradcam_target_conv
  const c2 = conv1dForward(p1.out, p1.outLen, 64, t.conv2_w, t.conv2_b, 3, 96, "same", true); // 47 x 96
  const b2 = batchNormForward(c2.out, c2.outLen, 96, t.bn2_scale, t.bn2_offset);
  const p2 = maxPool1dForward(b2, c2.outLen, 96, 2, 2); // 24 x 96

  const T = p2.outLen; // 24
  const H = 32;
  const fwd = lstmPass(p2.out, T, 96, H, t.lstm_fwd_w, t.lstm_fwd_u, t.lstm_fwd_b, false);
  const bwd = lstmPass(p2.out, T, 96, H, t.lstm_bwd_w, t.lstm_bwd_u, t.lstm_bwd_b, true);

  // Concatenate fwd & bwd -> (T, 64)
  const biSeq = new Float32Array(T * 64);
  for (let step = 0; step < T; step++) {
    biSeq.set(fwd.hSeq.subarray(step * H, (step + 1) * H), step * 64);
    biSeq.set(bwd.hSeq.subarray(step * H, (step + 1) * H), step * 64 + H);
  }

  // AttentionPooling1D(48)
  const U_attn = new Float32Array(T * 48);
  const attnLogits = new Float32Array(T);
  for (let step = 0; step < T; step++) {
    const sBase = step * 64;
    const uBase = step * 48;
    let score = 0;
    for (let k = 0; k < 48; k++) {
      let acc = t.attn_b[k];
      for (let d = 0; d < 64; d++) acc += biSeq[sBase + d] * t.attn_w[d * 48 + k];
      const th = Math.tanh(acc);
      U_attn[uBase + k] = th;
      score += th * t.attn_v[k];
    }
    attnLogits[step] = score;
  }
  const alpha = softmaxArray(attnLogits);
  const ctx = new Float32Array(64);
  for (let step = 0; step < T; step++) {
    const sBase = step * 64;
    const a = alpha[step];
    for (let d = 0; d < 64; d++) ctx[d] += a * biSeq[sBase + d];
  }

  const d0 = denseForward(ctx, 64, t.dense0_w, t.dense0_b, 64, "relu");
  const logits = denseForward(d0, 64, t.dense1_w, t.dense1_b, 5, "none");
  const probs = softmaxArray(logits);

  if (!computeCam) return { probs, gradcam: null };

  const target =
    camTargetClass !== undefined
      ? camTargetClass
      : probs.reduce((best, val, idx, arr) => (val > arr[best] ? idx : best), 0);

  const dLogits = new Float32Array(5);
  const pt = probs[target];
  for (let j = 0; j < 5; j++) dLogits[j] = pt * ((j === target ? 1 : 0) - probs[j]);

  const dD0 = denseBackward(dLogits, logits, t.dense1_w, 64, 5, false);
  const dCtx = denseBackward(dD0, d0, t.dense0_w, 64, 64, true);

  // Backprop through AttentionPooling1D
  const dAlpha = new Float32Array(T);
  let dotAlpha = 0;
  for (let step = 0; step < T; step++) {
    let s = 0;
    const sBase = step * 64;
    for (let d = 0; d < 64; d++) s += dCtx[d] * biSeq[sBase + d];
    dAlpha[step] = s;
    dotAlpha += alpha[step] * s;
  }

  const dFwdH = new Float32Array(T * H);
  const dBwdH = new Float32Array(T * H);
  for (let step = 0; step < T; step++) {
    const a = alpha[step];
    const dLogit = a * (dAlpha[step] - dotAlpha);
    const uBase = step * 48;
    const sBase = step * H;

    const dPre = new Float32Array(48);
    for (let k = 0; k < 48; k++) {
      const uVal = U_attn[uBase + k];
      dPre[k] = dLogit * t.attn_v[k] * (1 - uVal * uVal);
    }

    for (let d = 0; d < 64; d++) {
      let gradBi = a * dCtx[d];
      const wRow = d * 48;
      for (let k = 0; k < 48; k++) gradBi += t.attn_w[wRow + k] * dPre[k];
      if (d < H) dFwdH[sBase + d] = gradBi;
      else dBwdH[sBase + (d - H)] = gradBi;
    }
  }

  const dP2Fwd = lstmBackward(dFwdH, T, 96, H, t.lstm_fwd_w, t.lstm_fwd_u, fwd, false);
  const dP2Bwd = lstmBackward(dBwdH, T, 96, H, t.lstm_bwd_w, t.lstm_bwd_u, bwd, true);

  const dB2 = new Float32Array(c2.outLen * 96);
  for (let i = 0; i < T * 96; i++) {
    const idx = p2.argmax[i];
    if (idx >= 0) dB2[idx] += dP2Fwd[i] + dP2Bwd[i];
  }

  const dC2 = new Float32Array(c2.outLen * 96);
  for (let step = 0; step < c2.outLen; step++) {
    const base = step * 96;
    for (let c = 0; c < 96; c++) dC2[base + c] = dB2[base + c] * t.bn2_scale[c];
  }

  return { probs, gradcam: reluAndInterpolateGradCam(dC2, c2.out, c2.outLen, 96) };
}

// ---------------------------------------------------------------------------
// 3. Inter-patient RandomForest Classifier
// ---------------------------------------------------------------------------

function predictRandomForest(feats: Float32Array[], rf: RandomForestBinary): Float32Array[] {
  return feats.map((x) => {
    const probs = new Float32Array(5);
    for (let t = 0; t < rf.nTrees; t++) {
      let node = rf.roots[t];
      while (rf.childrenLeft[node] !== -1) {
        const fIdx = rf.features[node];
        node = x[fIdx] <= rf.thresholds[node] ? rf.childrenLeft[node] : rf.childrenRight[node];
      }
      const lpBase = rf.leafIndex[node] * 5;
      probs[0] += rf.leafProbs[lpBase];
      probs[1] += rf.leafProbs[lpBase + 1];
      probs[2] += rf.leafProbs[lpBase + 2];
      probs[3] += rf.leafProbs[lpBase + 3];
      probs[4] += rf.leafProbs[lpBase + 4];
    }
    const inv = 1 / rf.nTrees;
    probs[0] *= inv;
    probs[1] *= inv;
    probs[2] *= inv;
    probs[3] *= inv;
    probs[4] *= inv;
    return probs;
  });
}

// ---------------------------------------------------------------------------
// Temperature Calibration + Uncertainty + Full EcgAnalysisResult Construction
// ---------------------------------------------------------------------------

function calibrateAndPredict(
  rawProbs: Float32Array[],
  temperature: number,
  threshold: number,
  classes: AamiClass[]
) {
  const temp = Math.max(1e-3, temperature);
  return rawProbs.map((row) => {
    let sumP = 0;
    const clipped = new Float64Array(5);
    for (let i = 0; i < 5; i++) {
      const p = Math.min(1.0, Math.max(1e-7, row[i]));
      clipped[i] = p;
      sumP += p;
    }
    const scaledLogits = new Float32Array(5);
    for (let i = 0; i < 5; i++) {
      scaledLogits[i] = Math.log(clipped[i] / sumP) / temp;
    }
    const cal = softmaxArray(scaledLogits);
    let topIdx = 0;
    for (let i = 1; i < 5; i++) if (cal[i] > cal[topIdx]) topIdx = i;
    const conf = cal[topIdx];
    const isUncertain = conf < threshold;
    const topClass = classes[topIdx];
    const predictedClass: PredictedLabel = isUncertain ? "Uncertain" : topClass;
    const probabilities: Record<AamiClass, number> = {
      N: cal[0],
      S: cal[1],
      V: cal[2],
      F: cal[3],
      Q: cal[4],
    };
    return { predictedClass, topClass, confidence: conf, isUncertain, probabilities };
  });
}

export function evaluateSymptomUrgencyOffline(symptoms: SymptomFormState | null): {
  urgent_warning: boolean;
  triggered_symptoms: string[];
  message: string | null;
} {
  if (!symptoms) return { urgent_warning: false, triggered_symptoms: [], message: null };
  const triggered: string[] = [];
  if (symptoms.chest_pain) triggered.push("chest pain");
  if (symptoms.fainting) triggered.push("fainting");
  if (symptoms.severe_breathlessness) triggered.push("severe breathlessness");
  if (triggered.length === 0) {
    return { urgent_warning: false, triggered_symptoms: [], message: null };
  }
  return {
    urgent_warning: true,
    triggered_symptoms: triggered,
    message:
      "URGENT: You reported " +
      triggered.join(", ") +
      ". Call emergency services immediately (112 in India) or seek urgent medical care, regardless of any screening result shown by this educational prototype.",
  };
}

function roundNum(val: number, decimals: number): number {
  const m = Math.pow(10, decimals);
  return Math.round(val * m) / m;
}

function predictBeatsOffline(
  assets: LoadedAssets,
  beats: Float32Array[],
  rrFeatures: [number, number, number, number][] | null,
  modelChoice: "auto" | "interpatient" | "kaggle_dl",
  maxGradcamBeats = 300
) {
  const { meta, dlTensors, rf } = assets;
  const useInterpatient = modelChoice === "interpatient" || (modelChoice === "auto" && rrFeatures !== null);

  let rawProbs: Float32Array[];
  let temp: number;
  let thr: number;
  let usedModel: string;
  let camKind: "inter" | "kag";

  if (useInterpatient && rrFeatures !== null) {
    const feats = extractTabularFeaturesOffline(beats, rrFeatures, meta.dsp);
    rawProbs = predictRandomForest(feats, rf);
    temp = meta.models.interpatient_rf.temperature;
    thr = meta.models.interpatient_rf.uncertainty_threshold;
    usedModel = `interpatient:${meta.models.interpatient_rf.name} (+gradcam:${meta.models.interpatient_dl.name}) [offline]`;
    camKind = "inter";
  } else if (modelChoice === "interpatient") {
    rawProbs = beats.map((b) => runNotebookCnn(b, dlTensors.inter, false).probs);
    temp = meta.models.interpatient_dl.temperature;
    thr = meta.models.interpatient_dl.uncertainty_threshold;
    usedModel = `interpatient:${meta.models.interpatient_dl.name} [offline]`;
    camKind = "inter";
  } else {
    rawProbs = beats.map((b) => runKaggleCnnBilstm(b, dlTensors.kag, false).probs);
    temp = meta.models.kaggle_dl.temperature;
    thr = meta.models.kaggle_dl.uncertainty_threshold;
    usedModel = `kaggle:${meta.models.kaggle_dl.name} [offline]`;
    camKind = "kag";
  }

  const preds = calibrateAndPredict(rawProbs, temp, thr, meta.aami_classes);

  // Prioritize abnormal/uncertain beats up to maxGradcamBeats
  let camIndices = preds.map((_, i) => i);
  if (preds.length > maxGradcamBeats) {
    const priority = camIndices.filter((i) => preds[i].predictedClass !== "N");
    const normals = camIndices.filter((i) => preds[i].predictedClass === "N");
    camIndices = [...priority, ...normals].slice(0, maxGradcamBeats).sort((a, b) => a - b);
  }

  const heatmaps = new Map<number, Float32Array>();
  for (const idx of camIndices) {
    const clsIdx = meta.aami_classes.indexOf(preds[idx].topClass);
    const camRes =
      camKind === "inter"
        ? runNotebookCnn(beats[idx], dlTensors.inter, true, clsIdx)
        : runKaggleCnnBilstm(beats[idx], dlTensors.kag, true, clsIdx);
    if (camRes.gradcam) heatmaps.set(idx, camRes.gradcam);
  }

  return { usedModel, temp, thr, preds, heatmaps };
}

export async function analyzePresegmentedBeatsOffline(params: {
  beats: number[][];
  isDemo: boolean;
  sourceLabel: string;
  modelChoice: "auto" | "interpatient" | "kaggle_dl";
  symptoms: SymptomFormState | null;
}): Promise<EcgAnalysisResult> {
  const assets = await loadOfflineAssets();
  const arr = validatePresegmentedBeats(params.beats);
  const choice = params.modelChoice === "auto" ? "kaggle_dl" : params.modelChoice;
  const { usedModel, temp, thr, preds, heatmaps } = predictBeatsOffline(assets, arr, null, choice);

  const counts: Record<PredictedLabel, number> = { N: 0, S: 0, V: 0, F: 0, Q: 0, Uncertain: 0 };
  const beatItems: AnalyzedBeat[] = arr.map((b, i) => {
    const pr = preds[i];
    counts[pr.predictedClass] = (counts[pr.predictedClass] ?? 0) + 1;
    const hm = heatmaps.get(i);
    return {
      index: i,
      r_peak_sample_125hz: i * BEAT_LENGTH,
      time_s: roundNum(i * (BEAT_LENGTH / TARGET_FS), 3),
      predicted_class: pr.predictedClass,
      top_class: pr.topClass,
      confidence: roundNum(pr.confidence, 4),
      is_uncertain: pr.isUncertain,
      probabilities: {
        N: roundNum(pr.probabilities.N, 4),
        S: roundNum(pr.probabilities.S, 4),
        V: roundNum(pr.probabilities.V, 4),
        F: roundNum(pr.probabilities.F, 4),
        Q: roundNum(pr.probabilities.Q, 4),
      },
      waveform: Array.from(b, (v) => roundNum(v, 5)),
      gradcam: hm ? Array.from(hm, (v) => roundNum(v, 4)) : null,
      explanation:
        assets.meta.class_explanations[pr.topClass]?.plain_language ??
        assets.meta.class_explanations.Q.plain_language,
    };
  });

  const abnormalCnt = counts.S + counts.V + counts.F + counts.Q;
  const uncertainCnt = counts.Uncertain;
  const nBeats = arr.length;
  const abnormalPct = roundNum((100 * abnormalCnt) / Math.max(1, nBeats), 2);
  let overallStatus = "Regular (Normal beats only)";
  let tone: StatusTone = "teal";
  if (abnormalCnt > 0) {
    overallStatus = "Abnormal beats detected";
    tone = "red";
  } else if (uncertainCnt > 0) {
    overallStatus = "Uncertain beats present";
    tone = "amber";
  }

  return {
    mode: "ecg",
    session_id: null,
    source_label: params.sourceLabel,
    is_demo: params.isDemo,
    lead: "MLII (Demo Beat)",
    sampling_rate_hz: TARGET_FS,
    processed_fs_hz: TARGET_FS,
    duration_seconds: roundNum((nBeats * BEAT_LENGTH) / TARGET_FS, 2),
    beat_count: nBeats,
    bpm: null,
    overall_status: overallStatus,
    status_tone: tone,
    abnormal_beat_count: abnormalCnt,
    abnormal_percentage: abnormalPct,
    uncertain_count: uncertainCnt,
    class_counts: counts,
    model_used: usedModel,
    temperature: temp,
    uncertainty_threshold: thr,
    waveform_preview_125hz: Array.from(arr[0], (v) => roundNum(v, 5)),
    beats: beatItems,
    class_explanations: assets.meta.class_explanations,
    limitation_note: assets.meta.scope_limitation_note,
    symptom_urgency: evaluateSymptomUrgencyOffline(params.symptoms),
  };
}

export async function analyzeContinuousSignalOffline(params: {
  signal: ArrayLike<number>;
  fs: number;
  lead: string;
  modelChoice: "auto" | "interpatient" | "kaggle_dl";
  isDemo: boolean;
  sourceLabel: string;
  symptoms: SymptomFormState | null;
  availableLeads?: string[];
}): Promise<EcgAnalysisResult> {
  const assets = await loadOfflineAssets();
  const seg = preprocessEcgOffline(params.signal, params.fs, assets.meta.dsp);
  const durationS = roundNum(seg.signal125Clean.length / TARGET_FS, 2);
  const previewLen = Math.min(2500, seg.signal125Clean.length);
  const previewArr: number[] = [];
  for (let i = 0; i < previewLen; i++) previewArr.push(roundNum(seg.signal125Clean[i], 5));

  if (seg.beats.length === 0) {
    return {
      mode: "ecg",
      session_id: null,
      source_label: params.sourceLabel,
      is_demo: params.isDemo,
      lead: params.lead,
      sampling_rate_hz: params.fs,
      processed_fs_hz: TARGET_FS,
      duration_seconds: durationS,
      beat_count: 0,
      bpm: null,
      overall_status: "Could not read",
      status_tone: "amber",
      abnormal_beat_count: 0,
      abnormal_percentage: 0,
      uncertain_count: 0,
      class_counts: { N: 0, S: 0, V: 0, F: 0, Q: 0, Uncertain: 0 },
      model_used: null,
      waveform_preview_125hz: previewArr,
      beats: [],
      class_explanations: assets.meta.class_explanations,
      limitation_note: assets.meta.scope_limitation_note,
      symptom_urgency: evaluateSymptomUrgencyOffline(params.symptoms),
      available_leads: params.availableLeads,
    };
  }

  const { usedModel, temp, thr, preds, heatmaps } = predictBeatsOffline(
    assets,
    seg.beats,
    seg.rrFeatures,
    params.modelChoice
  );

  let bpm: number | null = null;
  if (seg.rPeaks.length >= 2) {
    const rrSec: number[] = [];
    for (let i = 1; i < seg.rPeaks.length; i++) rrSec.push((seg.rPeaks[i] - seg.rPeaks[i - 1]) / TARGET_FS);
    const valid = rrSec.filter((r) => r >= 0.25 && r <= 2.5);
    const use = valid.length ? valid : rrSec;
    const sorted = [...use].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    const medRr = sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
    bpm = roundNum(60 / Math.max(1e-3, medRr), 1);
  }

  const counts: Record<PredictedLabel, number> = { N: 0, S: 0, V: 0, F: 0, Q: 0, Uncertain: 0 };
  const beatItems: AnalyzedBeat[] = seg.beats.map((b, i) => {
    const pr = preds[i];
    counts[pr.predictedClass] = (counts[pr.predictedClass] ?? 0) + 1;
    const hm = heatmaps.get(i);
    return {
      index: i,
      r_peak_sample_125hz: seg.rPeaks[i],
      time_s: roundNum(seg.rPeaks[i] / TARGET_FS, 3),
      predicted_class: pr.predictedClass,
      top_class: pr.topClass,
      confidence: roundNum(pr.confidence, 4),
      is_uncertain: pr.isUncertain,
      probabilities: {
        N: roundNum(pr.probabilities.N, 4),
        S: roundNum(pr.probabilities.S, 4),
        V: roundNum(pr.probabilities.V, 4),
        F: roundNum(pr.probabilities.F, 4),
        Q: roundNum(pr.probabilities.Q, 4),
      },
      waveform: Array.from(b, (v) => roundNum(v, 5)),
      gradcam: hm ? Array.from(hm, (v) => roundNum(v, 4)) : null,
      explanation:
        assets.meta.class_explanations[pr.topClass]?.plain_language ??
        assets.meta.class_explanations.Q.plain_language,
    };
  });

  const abnormalCnt = counts.S + counts.V + counts.F + counts.Q;
  const uncertainCnt = counts.Uncertain;
  const nBeats = seg.beats.length;
  const abnormalPct = roundNum((100 * abnormalCnt) / Math.max(1, nBeats), 2);
  let overallStatus = "Regular (Normal beats only)";
  let tone: StatusTone = "teal";
  if (abnormalCnt > 0) {
    overallStatus = "Abnormal beats detected";
    tone = "red";
  } else if (uncertainCnt > Math.max(1, Math.floor(0.3 * nBeats))) {
    overallStatus = "Uncertain beats present";
    tone = "amber";
  }

  return {
    mode: "ecg",
    session_id: null,
    source_label: params.sourceLabel,
    is_demo: params.isDemo,
    lead: params.lead,
    sampling_rate_hz: params.fs,
    processed_fs_hz: TARGET_FS,
    duration_seconds: durationS,
    beat_count: nBeats,
    bpm,
    overall_status: overallStatus,
    status_tone: tone,
    abnormal_beat_count: abnormalCnt,
    abnormal_percentage: abnormalPct,
    uncertain_count: uncertainCnt,
    class_counts: counts,
    model_used: usedModel,
    temperature: temp,
    uncertainty_threshold: thr,
    waveform_preview_125hz: previewArr,
    beats: beatItems,
    class_explanations: assets.meta.class_explanations,
    limitation_note: assets.meta.scope_limitation_note,
    symptom_urgency: evaluateSymptomUrgencyOffline(params.symptoms),
    available_leads: params.availableLeads,
  };
}

export async function analyzeEcgFilesOffline(params: {
  files: File[];
  samplingRate: number | null;
  lead: string;
  modelChoice: "auto" | "interpatient" | "kaggle_dl";
  symptoms: SymptomFormState | null;
}): Promise<EcgAnalysisResult> {
  const MAX_FILE_BYTES = 150 * 1024 * 1024; // 150 MB to support large Kaggle CSVs & full MIT-BIH records
  if (!params.files.length) throw new Error("No file uploaded.");

  // Gracefully ignore WFDB .atr annotation files if user selected all 3 files (.dat + .hea + .atr)
  const usableFiles = params.files.filter((f) => !f.name.toLowerCase().endsWith(".atr"));
  if (!usableFiles.length) {
    throw new Error("WFDB .atr files only contain beat annotations. Please upload matching .dat + .hea files (or a .csv waveform).");
  }

  for (const f of usableFiles) {
    if (f.size === 0) throw new Error(`Uploaded file ${f.name} is empty.`);
    if (f.size > MAX_FILE_BYTES) {
      throw new Error(
        `Uploaded file ${f.name} (${(f.size / (1024 * 1024)).toFixed(1)} MB) exceeds the 150 MB upload limit.`
      );
    }
  }

  const names = usableFiles.map((f) => f.name);
  const exts = new Set(
    names.map((n) => (n.includes(".") ? n.slice(n.lastIndexOf(".")).toLowerCase() : ""))
  );

  if (exts.size === 1 && exts.has(".csv")) {
    if (usableFiles.length !== 1) throw new Error("Upload one CSV file at a time.");
    const csvFile = usableFiles[0];

    // Inspect first 512 KB slice quickly to check for multi-row Kaggle beat table (187/188 cols) without freezing on 100 MB strings
    const headChunk = await csvFile.slice(0, Math.min(csvFile.size, 512 * 1024)).text();
    const headLines = headChunk
      .replace(/^\uFEFF/, "")
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    if (headLines.length >= 1) {
      const firstRowVals = headLines[0].split(",").map((t) => Number(t.trim()));
      const isBeatTable =
        (firstRowVals.length === 187 || firstRowVals.length === 188) &&
        firstRowVals.every((v) => Number.isFinite(v));
      if (isBeatTable) {
        const beatSliceText =
          csvFile.size <= 2 * 1024 * 1024
            ? await csvFile.text()
            : await csvFile.slice(0, 2 * 1024 * 1024).text();
        const rawLines = beatSliceText
          .replace(/^\uFEFF/, "")
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter((l) => l.length > 0);
        // Drop potentially truncated trailing line if we sliced at 2 MB
        const safeLines = csvFile.size > 2 * 1024 * 1024 ? rawLines.slice(0, -1) : rawLines;
        const sliceRows = safeLines
          .map((ln) => ln.split(",").map((t) => Number(t.trim())))
          .filter((vals) => vals.length >= 187 && vals.slice(0, 187).every((v) => Number.isFinite(v)))
          .slice(0, 200)
          .map((vals) => vals.slice(0, 187));
        if (sliceRows.length > 0) {
          return analyzePresegmentedBeatsOffline({
            beats: sliceRows,
            isDemo: false,
            sourceLabel: `csv:${names[0]}`,
            modelChoice: params.modelChoice,
            symptoms: params.symptoms,
          });
        }
      }
    }

    const text = await csvFile.text();
    const fs = params.samplingRate;
    if (fs === null || !Number.isFinite(fs) || fs < 50 || fs > 5000) {
      throw new Error("Please specify a valid sampling rate between 50 and 5000 Hz for CSV files.");
    }
    const signal = parseCsvSignal(text, params.lead);
    if (signal.length < Math.floor(fs)) {
      throw new Error("CSV ECG recording must be at least 1 second long at the specified sampling rate.");
    }
    return analyzeContinuousSignalOffline({
      signal,
      fs,
      lead: params.lead,
      modelChoice: params.modelChoice,
      isDemo: false,
      sourceLabel: `csv:${names[0]}`,
      symptoms: params.symptoms,
    });
  }

  if (exts.size === 1 && exts.has(".dat")) {
    const stem = names[0].slice(0, names[0].lastIndexOf("."));
    throw new Error(
      `Selected ${names[0]} alone. WFDB uploads need both files — please also add ${stem}.hea.`
    );
  }
  if (exts.size === 1 && exts.has(".hea")) {
    const stem = names[0].slice(0, names[0].lastIndexOf("."));
    throw new Error(
      `Selected ${names[0]} alone. WFDB uploads need both files — please also add ${stem}.dat.`
    );
  }

  if (exts.size === 2 && exts.has(".dat") && exts.has(".hea") && usableFiles.length === 2) {
    const stems = new Set(names.map((n) => n.slice(0, n.lastIndexOf("."))));
    if (stems.size !== 1) {
      throw new Error("WFDB .dat and .hea files must share the same record basename (e.g. 200.dat and 200.hea).");
    }
    const stem = Array.from(stems)[0];
    const heaFile = usableFiles.find((f) => f.name.toLowerCase().endsWith(".hea"))!;
    const datFile = usableFiles.find((f) => f.name.toLowerCase().endsWith(".dat"))!;
    const [heaText, datBuf] = await Promise.all([heaFile.text(), datFile.arrayBuffer()]);
    const parsed = parseWfdbPair(heaText, new Uint8Array(datBuf), params.lead);
    return analyzeContinuousSignalOffline({
      signal: parsed.signal,
      fs: parsed.fs,
      lead: parsed.lead,
      modelChoice: params.modelChoice,
      isDemo: false,
      sourceLabel: `wfdb:${stem}`,
      symptoms: params.symptoms,
      availableLeads: parsed.availableLeads,
    });
  }

  throw new Error("Unsupported file selection. Choose a single .csv or a matching WFDB (.dat + .hea) pair.");
}
