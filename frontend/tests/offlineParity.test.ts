import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  extractTabularFeaturesOffline,
  parseCsvSignal,
  parseWfdbPair,
  preprocessEcgOffline,
  validatePresegmentedBeats,
} from "../lib/offlineEcgPreprocess.ts";
import {
  analyzeContinuousSignalOffline,
  analyzePresegmentedBeatsOffline,
  seedOfflineAssetsFromBuffers,
} from "../lib/offlineInference.ts";
import { generateOfflinePdfBytes } from "../lib/offlinePdf.ts";

const OFFLINE_DIR = path.resolve(process.cwd(), "frontend", "public", "offline");

test("offline assets exist and parse cleanly", () => {
  const meta = JSON.parse(fs.readFileSync(path.join(OFFLINE_DIR, "metadata.json"), "utf8"));
  const lib = JSON.parse(fs.readFileSync(path.join(OFFLINE_DIR, "sample_library.json"), "utf8"));
  assert.equal(meta.beat_length, 187);
  assert.equal(meta.target_fs, 125);
  assert.equal(lib.samples.N.length > 0, true);
  assert.equal(lib.samples.V.length > 0, true);
});

test("offline CSV parser, 125 Hz preprocessor, and 67-feature extractor handle synthetic 250 Hz ECG", () => {
  const meta = JSON.parse(fs.readFileSync(path.join(OFFLINE_DIR, "metadata.json"), "utf8"));
  // Generate 8 seconds of clean 250 Hz QRS complexes (~75 BPM = 0.8s spacing)
  const fsHz = 250;
  const rows = ["MLII"];
  for (let i = 0; i < 8 * fsHz; i++) {
    const phase = (i % Math.round(0.8 * fsHz)) / fsHz;
    const rWave = Math.exp(-Math.pow((phase - 0.2) / 0.015, 2)) * 1.4;
    const tWave = Math.exp(-Math.pow((phase - 0.42) / 0.05, 2)) * 0.3;
    rows.push((rWave + tWave).toFixed(5));
  }
  const sig = parseCsvSignal(rows.join("\n"), "MLII");
  assert.equal(sig.length, 2000);

  const seg = preprocessEcgOffline(sig, fsHz, meta.dsp);
  assert.equal(seg.beats.length >= 6, true);
  assert.equal(seg.beats[0].length, 187);

  const feats = extractTabularFeaturesOffline(seg.beats, seg.rrFeatures, meta.dsp);
  assert.equal(feats[0].length, 67);
  for (const val of feats[0]) {
    assert.equal(Number.isFinite(val), true);
  }
});

test("offline sample beats validate and offline PDF produces valid %PDF-1.4 bytes", () => {
  const lib = JSON.parse(fs.readFileSync(path.join(OFFLINE_DIR, "sample_library.json"), "utf8"));
  const validated = validatePresegmentedBeats([lib.samples.N[0].beat, lib.samples.V[0].beat]);
  assert.equal(validated.length, 2);

  const pdfBytes = generateOfflinePdfBytes({
    id: "test-session-1234",
    created_at: new Date().toISOString(),
    mode: "ecg",
    source_label: "Demo N + V",
    is_demo: true,
    status_label: "Abnormal beats detected",
    bpm: 72,
    abnormal_pct: 50,
    beat_count: 2,
    urgent_warning: true,
    symptoms: {
      age: 45,
      chest_pain: true,
      fainting: false,
      severe_breathlessness: false,
      palpitations: true,
      dizziness: false,
      fatigue: false,
      medicines: "None",
      known_conditions: "None",
      notes: "",
    },
    payload: {
      lead: "MLII",
      sampling_rate_hz: 125,
      model_used: "kaggle:cnn_bilstm_attention [offline]",
      waveform_preview_125hz: lib.samples.V[0].beat,
      class_counts: { N: 1, S: 0, V: 1, F: 0, Q: 0, Uncertain: 0 },
      limitation_note: "Educational screening prototype.",
    },
  });
  const header = Buffer.from(pdfBytes.slice(0, 8)).toString("ascii");
  assert.equal(header, "%PDF-1.4");
});

test("offline TypeScript DL & Grad-CAM inference matches Python backend on 5-class MIT-BIH sample strip", async () => {
  const meta = JSON.parse(fs.readFileSync(path.join(OFFLINE_DIR, "metadata.json"), "utf8"));
  const lib = JSON.parse(fs.readFileSync(path.join(OFFLINE_DIR, "sample_library.json"), "utf8"));
  const dlNodeBuf = fs.readFileSync(path.join(OFFLINE_DIR, "dl_weights.bin"));
  const rfNodeBuf = fs.readFileSync(path.join(OFFLINE_DIR, "rf_weights.bin"));
  const dlBuf = dlNodeBuf.buffer.slice(dlNodeBuf.byteOffset, dlNodeBuf.byteOffset + dlNodeBuf.byteLength);
  const rfBuf = rfNodeBuf.buffer.slice(rfNodeBuf.byteOffset, rfNodeBuf.byteOffset + rfNodeBuf.byteLength);

  seedOfflineAssetsFromBuffers(meta, dlBuf, rfBuf);

  const beats = ["N", "S", "V", "F", "Q"].map((c) => lib.samples[c][0].beat);
  const kag = await analyzePresegmentedBeatsOffline({
    beats,
    isDemo: true,
    sourceLabel: "Demo 5-Class Strip",
    modelChoice: "kaggle_dl",
    symptoms: null,
  });

  const expectedKag: Array<[string, number, number[]]> = [
    ["N", 0.9918, [0.1013, 0.1021, 0.1029, 0.1037, 0.1045]],
    ["S", 0.9947, [0.2062, 0.2259, 0.2455, 0.2651, 0.2848]],
    ["V", 0.7142, [1.0, 0.7527, 0.5054, 0.2581, 0.0108]],
    ["V", 0.9315, [0.0, 0.0, 0.0, 0.0, 0.0]],
    ["Q", 1.0, [0.0882, 0.0664, 0.0446, 0.0228, 0.0009]],
  ];

  for (let i = 0; i < 5; i++) {
    assert.equal(kag.beats[i].predicted_class, expectedKag[i][0]);
    assert.ok(
      Math.abs(kag.beats[i].confidence - expectedKag[i][1]) < 0.003,
      `KAG conf mismatch at beat ${i}: got ${kag.beats[i].confidence} expected ${expectedKag[i][1]}`
    );
    for (let j = 0; j < 5; j++) {
      assert.ok(
        Math.abs((kag.beats[i].gradcam?.[j] ?? 0) - expectedKag[i][2][j]) < 0.01,
        `KAG gradcam mismatch at beat ${i}[${j}]: got ${kag.beats[i].gradcam?.[j]} expected ${expectedKag[i][2][j]}`
      );
    }
  }

  const inter = await analyzePresegmentedBeatsOffline({
    beats,
    isDemo: true,
    sourceLabel: "Demo 5-Class Strip",
    modelChoice: "interpatient",
    symptoms: null,
  });

  const expectedInter: Array<[string, number, number[]]> = [
    ["N", 0.9951, [1.0, 0.8368, 0.6737, 0.5105, 0.3473]],
    ["V", 0.5305, [0.6128, 0.695, 0.7772, 0.8594, 0.9416]],
    ["V", 0.6253, [0.0, 0.0, 0.0, 0.0, 0.0]],
    ["V", 0.9081, [0.0, 0.0, 0.0, 0.0, 0.0]],
    ["N", 0.7126, [1.0, 0.846, 0.692, 0.538, 0.3839]],
  ];

  for (let i = 0; i < 5; i++) {
    assert.equal(inter.beats[i].predicted_class, expectedInter[i][0]);
    assert.ok(
      Math.abs(inter.beats[i].confidence - expectedInter[i][1]) < 0.003,
      `INT conf mismatch at beat ${i}: got ${inter.beats[i].confidence} expected ${expectedInter[i][1]}`
    );
    for (let j = 0; j < 5; j++) {
      assert.ok(
        Math.abs((inter.beats[i].gradcam?.[j] ?? 0) - expectedInter[i][2][j]) < 0.01,
        `INT gradcam mismatch at beat ${i}[${j}]: got ${inter.beats[i].gradcam?.[j]} expected ${expectedInter[i][2][j]}`
      );
    }
  }
});

test("offline WFDB parser + 125 Hz preprocessing + RandomForest matches Python on MIT-BIH record 200", async () => {
  const mitdbHea = path.resolve(process.cwd(), "data", "mitdb_raw", "200.hea");
  const mitdbDat = path.resolve(process.cwd(), "data", "mitdb_raw", "200.dat");
  if (!fs.existsSync(mitdbHea) || !fs.existsSync(mitdbDat)) return;

  const heaText = fs.readFileSync(mitdbHea, "utf8");
  const datBytesFull = fs.readFileSync(mitdbDat);
  // First 3600 2-channel format-212 frames = 3600 * 3 bytes = 10800 bytes
  const datSlice = new Uint8Array(
    datBytesFull.buffer,
    datBytesFull.byteOffset,
    Math.min(datBytesFull.byteLength, 10800)
  );
  const parsed = parseWfdbPair(heaText, datSlice, "MLII");
  assert.equal(parsed.fs, 360);
  assert.equal(parsed.lead, "MLII");
  assert.equal(parsed.signal.length, 3600);

  const res = await analyzeContinuousSignalOffline({
    signal: parsed.signal,
    fs: parsed.fs,
    lead: parsed.lead,
    modelChoice: "interpatient",
    isDemo: false,
    sourceLabel: "wfdb:200",
    symptoms: null,
  });

  // Python reference: 15 beats, 93.2 BPM, N:8, V:7, first 6 ['N', 'N', 'V', 'N', 'V', 'N']
  assert.ok(Math.abs(res.beat_count - 15) <= 1, `Expected ~15 beats, got ${res.beat_count}`);
  assert.ok(res.bpm !== null && Math.abs(res.bpm - 93.2) < 3.0, `Expected ~93.2 BPM, got ${res.bpm}`);
  assert.ok(res.class_counts.V >= 5, `Expected ventricular V beats >=5, got ${JSON.stringify(res.class_counts)}`);
  assert.equal(res.beats[0].predicted_class, "N");
  assert.equal(res.beats[2].predicted_class, "V");
  assert.equal(res.beats[4].predicted_class, "V");
});
