export type RhythmStatus =
  | "Regular"
  | "Possibly irregular, record an ECG"
  | "Could not read";

export interface RhythmSummary {
  bpm: number | null;
  rmssdMs: number | null;
  irregularityScore: number | null;
  status: RhythmStatus;
  rrIntervalsSec: number[];
}

export const REQUIRED_CLEAN_SECONDS = 30;

/**
 * Evaluate whether a 20-200 Hz heart-sound frame is clean (neither silent nor
 * dominated by speech / room noise >350 Hz).
 */
export function classifyAudioFrame(heartRms: number, noiseRms: number): {
  isSilent: boolean;
  isSpeechOrNoise: boolean;
  isClean: boolean;
  snr: number;
  quality: number;
} {
  const snr = heartRms / Math.max(1e-5, noiseRms + 0.0015);
  const isSilent = heartRms < 0.0012;
  const isSpeechOrNoise = noiseRms > 0.015 && snr < 1.75;
  const isClean = !isSilent && !isSpeechOrNoise;

  const quality = isSilent
    ? 0.05
    : isSpeechOrNoise
      ? 0.15
      : Math.min(1, Math.max(0.35, snr / 4.5));

  return { isSilent, isSpeechOrNoise, isClean, snr, quality };
}

/**
 * Compute BPM, RMSSD, irregularity score, and rhythm status from detected
 * beat timestamps (seconds). Requires >= 30s of clean signal before reporting
 * Regular / Possibly irregular; otherwise returns "Could not read".
 */
export function computeRhythmSummary(
  beatTimestampsSec: number[],
  cleanSeconds: number,
  requiredCleanSeconds: number = REQUIRED_CLEAN_SECONDS
): RhythmSummary {
  const recent = beatTimestampsSec.slice(-45);
  const rrList: number[] = [];
  for (let i = 1; i < recent.length; i++) {
    const rr = recent[i] - recent[i - 1];
    if (rr >= 0.35 && rr <= 1.8) {
      rrList.push(rr);
    }
  }

  if (rrList.length < 4) {
    return {
      bpm: null,
      rmssdMs: null,
      irregularityScore: null,
      status: "Could not read",
      rrIntervalsSec: rrList,
    };
  }

  const sorted = [...rrList].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const medRr = sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
  const bpm = Number((60 / medRr).toFixed(1));

  let sumSqDiff = 0;
  for (let i = 1; i < rrList.length; i++) {
    const diffMs = (rrList[i] - rrList[i - 1]) * 1000;
    sumSqDiff += diffMs * diffMs;
  }
  const rmssdMs = Number(Math.sqrt(sumSqDiff / (rrList.length - 1)).toFixed(1));

  const meanRr = rrList.reduce((a, b) => a + b, 0) / rrList.length;
  const sdRr = Math.sqrt(
    rrList.reduce((a, b) => a + (b - meanRr) ** 2, 0) / rrList.length
  );
  const cv = sdRr / Math.max(0.2, meanRr);

  // Combine CV and normalized RMSSD into [0, 1] irregularity score
  const rmssdNorm = Math.min(1, rmssdMs / 140);
  const cvNorm = Math.min(1, cv / 0.22);
  const irregularityScore = Number(Math.min(1, 0.55 * cvNorm + 0.45 * rmssdNorm).toFixed(2));

  let status: RhythmStatus = "Could not read";
  if (cleanSeconds >= requiredCleanSeconds) {
    status =
      irregularityScore >= 0.42
        ? "Possibly irregular, record an ECG"
        : "Regular";
  }

  return {
    bpm,
    rmssdMs,
    irregularityScore,
    status,
    rrIntervalsSec: rrList,
  };
}

/**
 * Offline S1 envelope beat detector over a 20-200 Hz band-passed buffer and
 * >350 Hz noise buffer (also used for automated silence/speech/noise tests).
 */
export function analyzeHeartSoundBuffers(
  heartSamples: Float32Array,
  noiseSamples: Float32Array,
  sampleRateHz: number,
  requiredCleanSeconds: number = REQUIRED_CLEAN_SECONDS
): RhythmSummary & { cleanSeconds: number; beatTimestampsSec: number[] } {
  const frameLen = Math.max(16, Math.round(sampleRateHz * 0.025)); // 25 ms frames
  const beatTimes: number[] = [];
  let cleanSeconds = 0;
  let baselineEnv = 0.002;
  let peakAvgEnv = 0.01;
  let prevEnv = 0;
  let lastBeatSec = -10;

  for (let start = 0; start + frameLen <= heartSamples.length; start += frameLen) {
    let hSq = 0;
    let nSq = 0;
    for (let i = 0; i < frameLen; i++) {
      const hv = heartSamples[start + i];
      const nv = noiseSamples[start + i] ?? 0;
      hSq += hv * hv;
      nSq += nv * nv;
    }
    const hRms = Math.sqrt(hSq / frameLen);
    const nRms = Math.sqrt(nSq / frameLen);
    const env = 0.65 * prevEnv + 0.35 * hRms;
    prevEnv = env;

    const gate = classifyAudioFrame(env, nRms);
    const dt = frameLen / sampleRateHz;
    if (gate.isClean) {
      cleanSeconds += dt;
    }
    baselineEnv =
      0.96 * baselineEnv + 0.04 * Math.min(env, baselineEnv * 2.5 + 0.001);
    const thr = Math.max(baselineEnv * 2.2, peakAvgEnv * 0.45, 0.0045);
    const tSec = start / sampleRateHz;
    if (gate.isClean && env > thr && tSec - lastBeatSec > 0.38) {
      lastBeatSec = tSec;
      peakAvgEnv = 0.75 * peakAvgEnv + 0.25 * env;
      beatTimes.push(Number(tSec.toFixed(3)));
    }
  }

  const summary = computeRhythmSummary(
    beatTimes,
    cleanSeconds,
    requiredCleanSeconds
  );
  return {
    ...summary,
    cleanSeconds: Number(cleanSeconds.toFixed(2)),
    beatTimestampsSec: beatTimes,
  };
}

/**
 * Encodes normalized 16-bit mono PCM into a standard RIFF WAVE buffer (>= 8000 Hz)
 * so Chromium/Android/Safari <audio> elements decode duration & play reliably.
 */
export function encodeWavBuffer(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const safeRate = Math.max(8000, Math.round(sampleRate));
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, safeRate, true);
  view.setUint32(28, safeRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let peak = 0.005;
  for (let i = 0; i < numSamples; i++) {
    const a = Math.abs(samples[i]);
    if (Number.isFinite(a) && a > peak) peak = a;
  }
  const gain = Math.min(25, 0.85 / peak);

  for (let i = 0; i < numSamples; i++) {
    const raw = Number.isFinite(samples[i]) ? samples[i] : 0;
    const clamped = Math.max(-1, Math.min(1, raw * gain));
    view.setInt16(44 + i * 2, Math.round(clamped * 32767), true);
  }
  return buffer;
}
