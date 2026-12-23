import test from "node:test";
import assert from "node:assert/strict";
import { analyzeHeartSoundBuffers, encodeWavBuffer } from "../lib/rhythmDsp.ts";

const FS = 1000; // 1 kHz test envelope sampling rate

function makeCleanS1Train(durationSec: number, intervalsSec: number[]): {
  heart: Float32Array;
  noise: Float32Array;
} {
  const n = Math.round(durationSec * FS);
  const heart = new Float32Array(n);
  const noise = new Float32Array(n);

  // Subtle steady ambient floor (~0.0025 in heart band so clean frames count)
  for (let i = 0; i < n; i++) {
    heart[i] = 0.0025 * Math.sin(2 * Math.PI * 60 * (i / FS));
    noise[i] = 0.0005 * Math.sin(2 * Math.PI * 500 * (i / FS));
  }

  // Add S1 bursts (~45 ms Gaussian-windowed 55 Hz pulses)
  let t = 0.6;
  let k = 0;
  while (t < durationSec - 0.5) {
    const center = Math.round(t * FS);
    for (let d = -35; d <= 35; d++) {
      const idx = center + d;
      if (idx >= 0 && idx < n) {
        const env = Math.exp(-0.5 * (d / 12) ** 2);
        heart[idx] += 0.09 * env * Math.sin(2 * Math.PI * 55 * (d / FS) + 0.4);
      }
    }
    t += intervalsSec[k % intervalsSec.length];
    k++;
  }
  return { heart, noise };
}

test("rejects silence as Could not read", () => {
  const n = 35 * FS;
  const heart = new Float32Array(n).fill(0.0001);
  const noise = new Float32Array(n).fill(0.0001);
  const res = analyzeHeartSoundBuffers(heart, noise, FS);
  assert.equal(res.status, "Could not read");
  assert.equal(res.bpm, null);
  assert.equal(res.cleanSeconds, 0);
});

test("rejects speech and room noise as Could not read", () => {
  const { heart } = makeCleanS1Train(35, [60 / 72]);
  const noise = new Float32Array(heart.length);
  // Loud >350 Hz speech/room noise drowning out heart sounds
  for (let i = 0; i < noise.length; i++) {
    noise[i] = 0.14 * Math.sin(2 * Math.PI * 650 * (i / FS));
  }
  const res = analyzeHeartSoundBuffers(heart, noise, FS);
  assert.equal(res.status, "Could not read");
  assert.ok(res.cleanSeconds < 1, `Expected <1s clean, got ${res.cleanSeconds}`);
});

test("detects regular 72 BPM heart sound after 30s clean gate", () => {
  const { heart, noise } = makeCleanS1Train(35, [60 / 72]);
  const res = analyzeHeartSoundBuffers(heart, noise, FS);
  assert.ok(res.cleanSeconds >= 30, `Expected >=30s clean, got ${res.cleanSeconds}`);
  assert.ok(res.bpm !== null && Math.abs(res.bpm - 72) <= 2.5, `Expected ~72 BPM, got ${res.bpm}`);
  assert.equal(res.status, "Regular");
});

test("flags irregular beat intervals as Possibly irregular, record an ECG", () => {
  const { heart, noise } = makeCleanS1Train(35, [0.55, 1.15, 0.62, 1.08]);
  const res = analyzeHeartSoundBuffers(heart, noise, FS);
  assert.ok(res.cleanSeconds >= 30);
  assert.ok(
    res.irregularityScore !== null && res.irregularityScore >= 0.42,
    `Expected irregularity >= 0.42, got ${res.irregularityScore}`
  );
  assert.equal(res.status, "Possibly irregular, record an ECG");
});

test("enforces 30-second clean signal gate strictly", () => {
  const { heart, noise } = makeCleanS1Train(18, [60 / 72]);
  const res = analyzeHeartSoundBuffers(heart, noise, FS);
  assert.ok(res.cleanSeconds < 30);
  assert.equal(res.status, "Could not read");
});

test("encodes valid >= 8000 Hz PCM RIFF WAV header for audio playback", () => {
  const samples = new Float32Array(8000);
  for (let i = 0; i < samples.length; i++) {
    samples[i] = 0.05 * Math.sin(2 * Math.PI * 55 * (i / 8000));
  }
  // Even if caller passes sub-8k rate, header clamps to >= 8000 Hz so browsers decode duration > 0
  const buf = encodeWavBuffer(samples, 800);
  assert.equal(buf.byteLength, 44 + 8000 * 2);
  const view = new DataView(buf);
  const riff = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  const wave = String.fromCharCode(view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11));
  assert.equal(riff, "RIFF");
  assert.equal(wave, "WAVE");
  assert.equal(view.getUint32(24, true), 8000);
  assert.equal(view.getUint32(40, true), 16000);
});
