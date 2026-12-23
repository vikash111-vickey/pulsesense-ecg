"use client";

import React, { Suspense, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import {
  Activity,
  AlertCircle,
  Bluetooth,
  Camera,
  CheckCircle2,
  Download,
  FileUp,
  Flashlight,
  FlashlightOff,
  Info,
  Loader2,
  Lock,
  Mic,
  Save,
  Square,
  Upload,
} from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { EmergencySosCard } from "@/components/EmergencySosCard";
import { LiveHeartResultsPanel } from "@/components/LiveHeartResultsPanel";
import { ResultsPanel } from "@/components/ResultsPanel";
import { EMPTY_SYMPTOMS, hasUrgentSymptoms, SymptomForm } from "@/components/SymptomForm";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { VoicePoweredOrb } from "@/components/ui/voice-powered-orb";
import { Soundwave } from "@/components/ui/panel-soundwave";
import { useBleEcg } from "@/hooks/useBleEcg";
import { useCameraPpg } from "@/hooks/useCameraPpg";
import { useHeartAudio } from "@/hooks/useHeartAudio";
import {
  analyzeDemoBeats,
  analyzeEcgFiles,
  downloadSessionPdf,
  fetchSamples,
  loadSymptomDraftFromBrowser,
  mergeEcgFileSelection,
  saveLastResultToBrowser,
  saveRhythmSession,
  saveSymptomDraftToBrowser,
  updateSessionSymptoms,
} from "@/lib/api";
import { REQUIRED_CLEAN_SECONDS } from "@/lib/rhythmDsp";
import type {
  AamiClass,
  EcgAnalysisResult,
  SamplesResponse,
  StatusTone,
  SymptomFormState,
} from "@/lib/types";
import { cn } from "@/lib/utils";

type MainSection = "live" | "manual";
type LiveInputMode = "mic" | "camera" | "ble";

function HomeContent() {
  const searchParams = useSearchParams();
  const initialSection: MainSection =
    searchParams.get("section") === "manual" ? "manual" : "live";
  const reduce = useReducedMotion();

  // Default to Live Record Heartbeat as requested ("press a button -> record -> waveform -> analyse")
  const [section, setSection] = useState<MainSection>(initialSection);
  useEffect(() => {
    const param = searchParams.get("section");
    if (param === "manual" || param === "live") {
      setSection(param);
    }
  }, [searchParams]);
  const [liveMode, setLiveMode] = useState<LiveInputMode>("mic");

  const [symptoms, setSymptoms] = useState<SymptomFormState>(EMPTY_SYMPTOMS);
  const [diarySavedMsg, setDiarySavedMsg] = useState<string | null>(null);
  const [saveConsent, setSaveConsent] = useState(true);
  const [beatNonce, setBeatNonce] = useState(0);

  // Manual ECG Input state
  const [files, setFiles] = useState<File[]>([]);
  const [fileHint, setFileHint] = useState<string | null>(null);
  const [samplingRate, setSamplingRate] = useState("360");
  const [lead, setLead] = useState("MLII");
  const [samplesData, setSamplesData] = useState<SamplesResponse | null>(null);
  const [manualLoading, setManualLoading] = useState(false);
  const [manualError, setManualError] = useState<string | null>(null);
  const [ecgResult, setEcgResult] = useState<EcgAnalysisResult | null>(null);

  // Live Record Heartbeat state
  const [recordConsent, setRecordConsent] = useState(true);
  const [batteryConfirmed, setBatteryConfirmed] = useState(false);
  const [savingRhythm, setSavingRhythm] = useState(false);
  const [savedRhythmId, setSavedRhythmId] = useState<string | null>(null);
  const [rhythmSaveError, setRhythmSaveError] = useState<string | null>(null);

  const symptomsRef = useRef(symptoms);
  symptomsRef.current = symptoms;
  const recordConsentRef = useRef(recordConsent);
  recordConsentRef.current = recordConsent;

  const liveResultsRef = useRef<HTMLDivElement | null>(null);
  const manualResultsRef = useRef<HTMLDivElement | null>(null);

  const autoSaveRecordedSession = async (params: {
    mode: "live_listen" | "camera_ppg";
    status: "Regular" | "Possibly irregular, record an ECG" | "Could not read";
    bpm: number | null;
    rmssd_ms: number | null;
    irregularity_score: number | null;
    signal_quality: number;
    duration_seconds: number;
    beat_timestamps_s: number[];
  }) => {
    if (!recordConsentRef.current || params.duration_seconds < 0.5) return;
    setRhythmSaveError(null);
    setSavingRhythm(true);
    try {
      const saved = await saveRhythmSession({
        ...params,
        consent_given: true,
        symptoms: symptomsRef.current,
      });
      setSavedRhythmId(saved.session_id);
    } catch (err) {
      setRhythmSaveError(err instanceof Error ? err.message : "Could not auto-save session.");
    } finally {
      setSavingRhythm(false);
    }
  };

  const audio = useHeartAudio({
    onBeat: () => setBeatNonce((n) => n + 1),
    onComplete: (analysis) => {
      void autoSaveRecordedSession({
        mode: "live_listen",
        status: analysis.status,
        bpm: analysis.bpm,
        rmssd_ms: analysis.rmssdMs,
        irregularity_score: analysis.irregularityScore,
        signal_quality: analysis.signalQuality,
        duration_seconds: analysis.elapsedSeconds,
        beat_timestamps_s: analysis.beatTimestampsSec,
      });
      setTimeout(() => {
        liveResultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 150);
    },
  });
  const camera = useCameraPpg({
    onBeat: () => setBeatNonce((n) => n + 1),
    onComplete: (summary) => {
      void autoSaveRecordedSession({
        mode: "camera_ppg",
        status: summary.rhythmStatus,
        bpm: summary.bpm,
        rmssd_ms: summary.rmssdMs,
        irregularity_score: summary.irregularityScore,
        signal_quality: summary.signalQuality,
        duration_seconds: summary.elapsedSeconds,
        beat_timestamps_s: summary.beatTimestampsSec,
      });
      setTimeout(() => {
        liveResultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 150);
    },
  });
  const ble = useBleEcg({ onBeatPulse: () => setBeatNonce((n) => n + 1) });

  useEffect(() => {
    const draft = loadSymptomDraftFromBrowser();
    if (draft) setSymptoms(draft);
    fetchSamples()
      .then(setSamplesData)
      .catch(() => undefined);
  }, []);

  const handleSymptomsChange = (next: SymptomFormState) => {
    setSymptoms(next);
    saveSymptomDraftToBrowser(next);
    setDiarySavedMsg(null);
    if (savedRhythmId) {
      void updateSessionSymptoms(savedRhythmId, next);
    }
    if (ecgResult?.session_id) {
      void updateSessionSymptoms(ecgResult.session_id, next).then((updated) => {
        setEcgResult((prev) =>
          prev ? { ...prev, symptom_urgency: updated.symptom_urgency } : prev
        );
      });
    }
  };

  const handleSaveDiary = async () => {
    saveSymptomDraftToBrowser(symptoms);
    if (section === "live" && savedRhythmId) {
      await updateSessionSymptoms(savedRhythmId, symptoms);
      setDiarySavedMsg("Attached to saved Heartbeat session & Doctor PDF.");
      return;
    }
    if (section === "live" && audio.metrics.analysis) {
      if (recordConsent) {
        await handleSaveRhythm();
        setDiarySavedMsg("Saved Heartbeat session with Symptom Diary & enabled PDF.");
      } else {
        setDiarySavedMsg("Diary saved locally. Check microphone consent above to save session to History/PDF.");
      }
      return;
    }
    if (section === "manual" && ecgResult?.session_id) {
      const updated = await updateSessionSymptoms(ecgResult.session_id, symptoms);
      setEcgResult((prev) =>
        prev ? { ...prev, symptom_urgency: updated.symptom_urgency } : prev
      );
      setDiarySavedMsg("Attached to current ECG session & Doctor PDF.");
      return;
    }
    setDiarySavedMsg("Diary saved — will attach automatically to your next recording or ECG analysis.");
  };

  const isWfdbPair =
    files.length === 2 &&
    files.some((f) => f.name.toLowerCase().endsWith(".dat")) &&
    files.some((f) => f.name.toLowerCase().endsWith(".hea"));

  const scrollToManualResults = () => {
    setTimeout(() => {
      manualResultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 100);
  };

  const handleAnalyzeManualFile = async (e: React.FormEvent) => {
    e.preventDefault();
    setManualError(null);
    if (files.length === 0) {
      setManualError("Choose a .csv file or a matching .dat + .hea WFDB pair first.");
      return;
    }
    const fsNum = Number(samplingRate);
    if (!isWfdbPair && (!Number.isFinite(fsNum) || fsNum < 50 || fsNum > 5000)) {
      setManualError("Enter a valid CSV sampling rate between 50 and 5000 Hz.");
      return;
    }
    setManualLoading(true);
    try {
      const res = await analyzeEcgFiles({
        files,
        samplingRate: isWfdbPair ? null : fsNum,
        lead: lead.trim() || "MLII",
        modelChoice: "auto",
        consentGiven: saveConsent,
        saveToHistory: saveConsent,
        symptoms,
      });
      setEcgResult(res);
      saveLastResultToBrowser(res);
      setBeatNonce((n) => n + 1);
      scrollToManualResults();
    } catch (err) {
      setManualError(err instanceof Error ? err.message : "Could not analyze ECG file.");
    } finally {
      setManualLoading(false);
    }
  };

  const handleAnalyzeDemoClass = async (cls: AamiClass | "ALL") => {
    if (!samplesData) return;
    setManualError(null);
    setManualLoading(true);
    try {
      const beats =
        cls === "ALL"
          ? (["N", "S", "V", "F", "Q"] as AamiClass[])
              .map((c) => samplesData.samples[c]?.[0]?.beat)
              .filter((b): b is number[] => Array.isArray(b))
          : [samplesData.samples[cls]?.[0]?.beat].filter((b): b is number[] => Array.isArray(b));

      const res = await analyzeDemoBeats({
        beats,
        sourceLabel: cls === "ALL" ? "Demo 5-Class Strip" : `Demo ${cls} Beat`,
        modelChoice: "auto",
        consentGiven: saveConsent,
        saveToHistory: saveConsent,
        symptoms,
      });
      setEcgResult(res);
      saveLastResultToBrowser(res);
      setBeatNonce((n) => n + 1);
      scrollToManualResults();
    } catch (err) {
      setManualError(err instanceof Error ? err.message : "Could not analyze demo beat.");
    } finally {
      setManualLoading(false);
    }
  };

  const activeRhythm = liveMode === "camera" ? camera.metrics : audio.metrics;
  const isRhythmIdle =
    activeRhythm.elapsedSeconds === 0 &&
    !(liveMode === "mic" ? audio.metrics.isListening : camera.metrics.isRunning) &&
    !(liveMode === "mic" && audio.metrics.analysis !== null);

  const liveStatusText =
    liveMode === "mic" && audio.metrics.analysis
      ? audio.metrics.analysis.status
      : activeRhythm.rhythmStatus;

  const liveRhythmTone: StatusTone = isRhythmIdle
    ? "teal"
    : liveStatusText === "Possibly irregular, record an ECG"
      ? "red"
      : liveStatusText === "Regular"
        ? "teal"
        : "amber";

  const activeTone: StatusTone =
    section === "manual"
      ? ecgResult?.status_tone ?? "teal"
      : liveMode === "ble"
        ? ble.state.latestAnalysis?.status_tone ?? "teal"
        : liveRhythmTone;

  const activeOrbLabel =
    section === "manual"
      ? ecgResult
        ? ecgResult.overall_status
        : "Ready for ECG"
      : liveMode === "ble"
        ? ble.state.latestAnalysis?.overall_status ??
          (ble.state.connected ? "Streaming ECG" : "BLE Ready")
        : isRhythmIdle
          ? "Ready to Record"
          : liveStatusText;

  const handleSaveRhythm = async () => {
    const modeKey = liveMode === "camera" ? "camera_ppg" : "live_listen";
    const statusToSave =
      liveMode === "mic" && audio.metrics.analysis
        ? audio.metrics.analysis.status
        : activeRhythm.rhythmStatus;
    const bpmToSave =
      liveMode === "mic" && audio.metrics.analysis
        ? audio.metrics.analysis.bpm
        : activeRhythm.bpm;
    const rmssdToSave =
      liveMode === "mic" && audio.metrics.analysis
        ? audio.metrics.analysis.rmssdMs
        : activeRhythm.rmssdMs;
    const irrToSave =
      liveMode === "mic" && audio.metrics.analysis
        ? audio.metrics.analysis.irregularityScore
        : activeRhythm.irregularityScore;
    const qualityToSave =
      liveMode === "mic" && audio.metrics.analysis
        ? audio.metrics.analysis.signalQuality
        : activeRhythm.signalQuality;
    const durToSave =
      liveMode === "mic" && audio.metrics.analysis
        ? audio.metrics.analysis.elapsedSeconds
        : activeRhythm.elapsedSeconds;
    const beatsToSave =
      liveMode === "mic" && audio.metrics.analysis
        ? audio.metrics.analysis.beatTimestampsSec
        : activeRhythm.beatTimestampsSec;

    setRhythmSaveError(null);
    setSavingRhythm(true);
    try {
      const res = await saveRhythmSession({
        mode: modeKey,
        status: statusToSave,
        bpm: bpmToSave,
        rmssd_ms: rmssdToSave,
        irregularity_score: irrToSave,
        signal_quality: qualityToSave,
        duration_seconds: durToSave,
        beat_timestamps_s: beatsToSave,
        consent_given: recordConsent,
        symptoms,
      });
      setSavedRhythmId(res.session_id);
    } catch (err) {
      setRhythmSaveError(err instanceof Error ? err.message : "Could not save summary.");
    } finally {
      setSavingRhythm(false);
    }
  };

  // Live scrolling waveform SVG points
  const waveVals = liveMode === "ble" ? ble.state.liveWaveform : activeRhythm.waveformPreview;
  const wMin = waveVals.length ? Math.min(...waveVals) : -0.05;
  const wMax = waveVals.length ? Math.max(...waveVals) : 0.05;
  const wSpan = Math.max(0.01, wMax - wMin);
  const liveWavePts = waveVals
    .map((v, i) => {
      const x = (i / Math.max(1, waveVals.length - 1)) * 680;
      const y = 86 - ((v - wMin) / wSpan) * 72;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const gatePct = Math.min(
    100,
    Math.round((activeRhythm.cleanSeconds / REQUIRED_CLEAN_SECONDS) * 100)
  );

  const isRecordingLive =
    liveMode === "mic"
      ? audio.metrics.isListening
      : liveMode === "camera"
        ? camera.metrics.isRunning
        : ble.state.connected;

  const hasLiveResult =
    liveMode === "ble"
      ? Boolean(ble.state.latestAnalysis)
      : liveMode === "mic"
        ? Boolean(audio.metrics.analysis)
        : !camera.metrics.isRunning && camera.metrics.elapsedSeconds > 0;

  const hasActiveOrResult = section === "manual" ? Boolean(ecgResult) : isRecordingLive || hasLiveResult;

  return (
    <AppShell
      tone={activeTone}
      beatNonce={beatNonce}
      activeHomeSection={section}
      onSelectHomeSection={setSection}
    >
      <div className="space-y-6">
        {/* Compact Hero — Orb activates once user records or provides ECG input */}
        <section className="flex flex-col sm:flex-row items-center justify-between gap-4 rounded-2xl border border-[#997E67]/30 bg-[#FFF8F2]/92 p-5 backdrop-blur-md shadow-[0_8px_30px_rgba(102,73,48,0.10)]">
          <div className="space-y-1.5 text-center sm:text-left">
            <h1 className="text-2xl sm:text-3xl font-bold text-[#3D2918] tracking-tight">
              PulseSense Heart Screening
            </h1>
            <p className="text-sm text-[#664930] max-w-xl">
              Provide a live recording or upload an ECG file below — analysis and problem regions
              on the graph appear only after you give input.
            </p>
          </div>
          {hasActiveOrResult ? (
            <div className="h-32 w-32 shrink-0">
              <VoicePoweredOrb
                tone={activeTone}
                statusLabel={activeOrbLabel}
                showStatusPill
                beatNonce={beatNonce}
                lastBeatTimeMsRef={
                  section === "live" && liveMode === "mic"
                    ? audio.lastBeatTimeMsRef
                    : section === "live" && liveMode === "camera"
                      ? camera.lastBeatTimeMsRef
                      : undefined
                }
                audioEnergyRef={
                  section === "live" && liveMode === "mic"
                    ? audio.audioEnergyRef
                    : section === "live" && liveMode === "camera"
                      ? camera.ppgEnergyRef
                      : undefined
                }
                className="h-full w-full"
              />
            </div>
          ) : (
            <div className="shrink-0 rounded-full border border-[#997E67]/35 bg-[#FFDBBB]/45 px-4 py-2 text-xs font-medium text-[#664930]">
              {activeOrbLabel}
            </div>
          )}
        </section>

        {/* ONLY 2 MAIN SECTIONS */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <button
            type="button"
            onClick={() => setSection("live")}
            className={cn(
              "flex items-center gap-3.5 rounded-2xl border p-4 text-left transition-all min-h-[76px]",
              section === "live"
                ? "border-[#664930] bg-[#FFF8F2] text-[#3D2918] shadow-md ring-1 ring-[#997E67]/40"
                : "border-[#997E67]/30 bg-[#FFF8F2]/75 text-[#664930] hover:border-[#997E67]/60 hover:bg-[#FFF8F2]"
            )}
          >
            <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-teal-600/12 text-teal-800 shrink-0">
              <Mic className="h-5 w-5" />
            </span>
            <div>
              <div className="text-base font-semibold text-[#3D2918]">1. Live Record Heartbeat</div>
              <div className="text-xs text-[#664930]">
                Press record on phone mic (or camera / BLE) → waveform → rhythm analysis
              </div>
            </div>
          </button>

          <button
            type="button"
            onClick={() => setSection("manual")}
            className={cn(
              "flex items-center gap-3.5 rounded-2xl border p-4 text-left transition-all min-h-[76px]",
              section === "manual"
                ? "border-[#664930] bg-[#FFF8F2] text-[#3D2918] shadow-md ring-1 ring-[#997E67]/40"
                : "border-[#997E67]/30 bg-[#FFF8F2]/75 text-[#664930] hover:border-[#997E67]/60 hover:bg-[#FFF8F2]"
            )}
          >
            <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-sky-600/12 text-sky-800 shrink-0">
              <FileUp className="h-5 w-5" />
            </span>
            <div>
              <div className="text-base font-semibold text-[#3D2918]">2. Manual ECG Input</div>
              <div className="text-xs text-[#664930]">
                Upload CSV / WFDB ECG file or Demo beat → N, S, V, F, Q + Grad-CAM
              </div>
            </div>
          </button>
        </div>

        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={section}
            initial={reduce ? false : { opacity: 0, y: 14, filter: "blur(6px)" }}
            animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
            exit={reduce ? undefined : { opacity: 0, y: -8, filter: "blur(6px)" }}
            transition={{ duration: 0.4, ease: [0.16, 0.84, 0.28, 1] }}
          >
            {/* ================================================================ */}
            {/* SECTION 1: LIVE RECORD HEARTBEAT -> WAVEFORM -> ANALYSIS         */}
            {/* ================================================================ */}
            {section === "live" && (
          <div className="space-y-5">
            <Card>
              <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <CardTitle>Record Heartbeat &amp; Convert to Waveform</CardTitle>
                    <CardDescription>
                      {liveMode === "ble"
                        ? "Live AD8232 + ESP32 ECG over Web Bluetooth."
                        : "Place phone mic over lower-left chest. Records 20–200 Hz heart-sound waveform, detects S1 beats, and analyzes rhythm."}
                    </CardDescription>
                  </div>

                  <div className="flex rounded-xl border border-slate-200 bg-slate-100/90 p-1 gap-1">
                    <button
                      type="button"
                      onClick={() => setLiveMode("mic")}
                      className={cn(
                        "inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium min-h-[38px]",
                        liveMode === "mic"
                          ? "bg-white text-teal-800 font-semibold shadow-sm"
                          : "text-slate-600 hover:text-slate-900"
                      )}
                    >
                      <Mic className="h-3.5 w-3.5" /> Mic (Chest)
                    </button>
                    <button
                      type="button"
                      onClick={() => setLiveMode("camera")}
                      className={cn(
                        "inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium min-h-[38px]",
                        liveMode === "camera"
                          ? "bg-white text-teal-800 font-semibold shadow-sm"
                          : "text-slate-600 hover:text-slate-900"
                      )}
                    >
                      <Camera className="h-3.5 w-3.5" /> Camera
                    </button>
                    <button
                      type="button"
                      onClick={() => setLiveMode("ble")}
                      className={cn(
                        "inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium min-h-[38px]",
                        liveMode === "ble"
                          ? "bg-white text-teal-800 font-semibold shadow-sm"
                          : "text-slate-600 hover:text-slate-900"
                      )}
                    >
                      <Bluetooth className="h-3.5 w-3.5" /> ECG Sensor
                    </button>
                  </div>
                </div>
              </CardHeader>

              <CardContent className="space-y-5">
                {liveMode !== "ble" ? (
                  <>
                    <label className="flex items-start gap-2.5 rounded-xl border border-teal-200 bg-teal-50/70 p-3 text-xs text-slate-800 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={recordConsent}
                        onChange={(e) => setRecordConsent(e.target.checked)}
                        className="h-4 w-4 mt-0.5 accent-teal-600"
                      />
                      <span>
                        <strong>Consent &amp; Auto-Save:</strong> Allow local{" "}
                        {liveMode === "mic" ? "microphone" : "camera"} recording and automatically save
                        summary results to History &amp; Doctor PDF.{" "}
                        <span className="text-teal-700 font-medium inline-flex items-center gap-1">
                          <Lock className="h-3 w-3" /> Raw audio/video stays strictly on your device.
                        </span>
                      </span>
                    </label>

                    {liveMode === "camera" && camera.metrics.torchSupported === false && (
                      <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 flex items-start gap-2.5">
                        <FlashlightOff className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
                        <span>
                          Torch control is unsupported on this browser. Cover the rear lens under a
                          bright lamp, or use <strong>Mic (Chest)</strong>.
                        </span>
                      </div>
                    )}

                    {/* Simple Input-Only Record Button when idle; Live Waveforms appear ONLY while recording */}
                    {!isRecordingLive ? (
                      <div className="flex flex-col items-center gap-3 rounded-2xl border border-[#997E67]/25 bg-white/75 p-6 text-center">
                        <Button
                          size="lg"
                          disabled={!recordConsent}
                          onClick={() => {
                            setSavedRhythmId(null);
                            if (liveMode === "mic") void audio.start();
                            else void camera.start();
                          }}
                          className="min-w-[230px] rounded-full"
                        >
                          {liveMode === "mic" ? <Mic className="h-5 w-5" /> : <Camera className="h-5 w-5" />}
                          {liveMode === "mic"
                            ? hasLiveResult
                              ? "Record Heartbeat Again"
                              : "Record Heartbeat"
                            : hasLiveResult
                              ? "Record Camera Pulse Again"
                              : "Record Camera Pulse"}
                        </Button>
                        <p className="text-xs text-[#664930]">
                          {!recordConsent
                            ? "Tick the consent box above to start recording."
                            : liveMode === "mic"
                              ? "Hold phone mic gently over lower-left chest for 30s. Analysis runs & saves automatically."
                              : "Place fingertip lightly over rear camera lens for 30s. Flashlight turns on automatically if supported."}
                        </p>
                      </div>
                    ) : (
                      <div className="space-y-4">
                        <div className="flex flex-col items-center gap-4 rounded-2xl border border-[#997E67]/25 bg-white/80 p-5 text-center">
                          <Soundwave
                            variant="radial"
                            height={180}
                            state="listening"
                            color={
                              liveRhythmTone === "red"
                                ? "destructive"
                                : liveRhythmTone === "amber"
                                  ? "warning"
                                  : "primary"
                            }
                            level={liveMode === "mic" ? audio.audioEnergyRef : camera.ppgEnergyRef}
                            label="Heartbeat listener soundwave"
                          >
                            <Soundwave.Center>
                              <button
                                type="button"
                                onClick={() => {
                                  if (liveMode === "mic") audio.stop();
                                  else camera.stop();
                                  setTimeout(() => {
                                    liveResultsRef.current?.scrollIntoView({
                                      behavior: "smooth",
                                      block: "start",
                                    });
                                  }, 150);
                                }}
                                aria-label="Stop and analyze heartbeat"
                                className="flex h-full w-full flex-col items-center justify-center rounded-full bg-rose-600 text-white border border-rose-400 hover:bg-rose-500 shadow-lg shadow-rose-500/25 cursor-pointer"
                              >
                                <Square className="h-5 w-5" />
                                <span className="text-[11px] font-bold mt-1">Stop</span>
                              </button>
                            </Soundwave.Center>
                          </Soundwave>

                          <div className="space-y-1 max-w-md">
                            <div className="text-sm font-medium text-[#3D2918]">
                              {activeRhythm.coachTip}
                            </div>
                            <div className="text-xs text-[#664930]">
                              {liveMode === "mic"
                                ? `Heart level: ${Math.round(audio.metrics.heartLevel * 100)}% · Noise: ${Math.round(audio.metrics.noiseLevel * 100)}% · Live BPM: ${activeRhythm.bpm ?? "—"}`
                                : `Fingertip contact: ${camera.metrics.fingerDetected ? "Locked" : "Waiting"} · Live BPM: ${activeRhythm.bpm ?? "—"}`}
                            </div>
                          </div>

                          <div className="w-full pt-1">
                            <Soundwave
                              variant="dots"
                              mode="scrolling"
                              color="info"
                              height={56}
                              fadeEdges
                              state="listening"
                              level={liveMode === "mic" ? audio.audioEnergyRef : camera.ppgEnergyRef}
                            />
                          </div>
                        </div>

                        {liveMode === "camera" && (
                          <div className="flex flex-wrap items-center justify-between gap-3">
                            <div className="flex items-center gap-3">
                              <video
                                ref={camera.videoRef}
                                playsInline
                                muted
                                className="h-16 w-24 rounded-lg border border-slate-300 object-cover bg-slate-100"
                              />
                              <span className="text-xs text-[#664930]">
                                {camera.metrics.fingerDetected
                                  ? "Fingertip contact locked"
                                  : "Place fingertip over rear camera lens"}
                              </span>
                            </div>
                            <Badge
                              className={
                                camera.metrics.torchEnabled
                                  ? "border-amber-300 bg-amber-100 text-amber-900"
                                  : "border-slate-200 bg-slate-100 text-slate-700"
                              }
                            >
                              {camera.metrics.torchEnabled ? (
                                <>
                                  <Flashlight className="h-3.5 w-3.5" /> Flashlight ON
                                </>
                              ) : (
                                <>
                                  <FlashlightOff className="h-3.5 w-3.5" />{" "}
                                  {camera.metrics.torchSupported === false
                                    ? "Torch unsupported (use bright light)"
                                    : "Starting torch..."}
                                </>
                              )}
                            </Badge>
                          </div>
                        )}

                        {/* 30s Clean Signal Gate */}
                        <div className="space-y-1.5">
                          <div className="flex justify-between text-xs text-[#664930]">
                            <span>30-Second Clean Signal Gate (auto-analyzes at 100%)</span>
                            <span>
                              {activeRhythm.cleanSeconds.toFixed(1)}s / {REQUIRED_CLEAN_SECONDS}s (
                              {gatePct}%)
                            </span>
                          </div>
                          <div className="h-2.5 w-full rounded-full bg-[#CCBEB1]/50 overflow-hidden">
                            <div
                              className="h-full bg-teal-600 transition-all duration-200"
                              style={{ width: `${gatePct}%` }}
                            />
                          </div>
                        </div>

                        {/* Live Oscillating Waveform */}
                        <div className="rounded-xl border border-[#997E67]/25 bg-white p-3">
                          <div className="flex justify-between text-xs text-[#664930] mb-1">
                            <span>
                              {liveMode === "mic"
                                ? "Live 20–200 Hz Heart-Sound Waveform (PCG)"
                                : "Live Fingertip Optical Pulse (PPG)"}
                            </span>
                            <span>{activeRhythm.beatTimestampsSec.length} beats detected</span>
                          </div>
                          <svg viewBox="0 0 680 96" className="w-full h-24">
                            <line x1={0} y1={48} x2={680} y2={48} stroke="#f1e9df" strokeWidth="1" />
                            {liveWavePts && (
                              <polyline
                                fill="none"
                                stroke="#0f766e"
                                strokeWidth="1.8"
                                points={liveWavePts}
                              />
                            )}
                          </svg>
                        </div>
                      </div>
                    )}

                    {activeRhythm.error && (
                      <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                        {activeRhythm.error}
                      </div>
                    )}
                  </>
                ) : (
                  /* BLE Sensor Live ECG */
                  <div className="space-y-4">
                    <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900 space-y-2">
                      <p className="font-semibold">
                        Battery Power ONLY while electrodes are attached to skin (no wall charger /
                        mains USB).
                      </p>
                      <label className="flex items-center gap-2 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={batteryConfirmed}
                          onChange={(e) => setBatteryConfirmed(e.target.checked)}
                          className="h-4 w-4 accent-rose-600"
                        />
                        I confirm my ESP32 + AD8232 is powered solely by an isolated battery.
                      </label>
                    </div>

                    {!ble.state.supported && (
                      <p className="text-xs text-amber-900 rounded-xl border border-amber-200 bg-amber-50 p-3">
                        Web Bluetooth is unavailable on this browser (e.g., iPhone Safari). Use
                        Chrome/Edge on Android/desktop or upload a file in Section 2.
                      </p>
                    )}

                    <div className="flex flex-wrap items-center gap-3">
                      {!ble.state.connected ? (
                        <Button
                          size="lg"
                          disabled={!ble.state.supported || !batteryConfirmed}
                          onClick={() => void ble.connectBle()}
                        >
                          <Bluetooth className="h-4 w-4" />
                          Connect ESP32 ECG
                        </Button>
                      ) : (
                        <Button
                          size="lg"
                          variant="destructive"
                          onClick={() => {
                            void ble.disconnect();
                            liveResultsRef.current?.scrollIntoView({
                              behavior: "smooth",
                              block: "start",
                            });
                          }}
                        >
                          Disconnect &amp; Show Results
                        </Button>
                      )}
                      <Link href="/sensor" className="text-xs text-teal-700 font-medium underline">
                        View AD8232 Wiring Diagram &amp; Firmware
                      </Link>
                    </div>

                    {ble.state.error && <p className="text-xs text-rose-600">{ble.state.error}</p>}

                    {(ble.state.connected || ble.state.samplesReceived > 0) && (
                      <div className="rounded-xl border border-[#997E67]/25 bg-white p-3">
                        <div className="flex justify-between text-xs text-[#664930] mb-1">
                          <span>Live AD8232 ECG Stream ({ble.state.samplesReceived} samples)</span>
                          <span>
                            {ble.state.latestAnalysis?.overall_status ?? "Waiting for 4s window"}
                          </span>
                        </div>
                        <svg viewBox="0 0 680 96" className="w-full h-24">
                          {liveWavePts && (
                            <polyline
                              fill="none"
                              stroke="#0f766e"
                              strokeWidth="2"
                              points={liveWavePts}
                            />
                          )}
                        </svg>
                      </div>
                    )}
                  </div>
                )}
              </CardContent>
            </Card>

            <SymptomForm
              value={symptoms}
              onChange={handleSymptomsChange}
              onSave={() => void handleSaveDiary()}
              savedMessage={diarySavedMsg}
            />

            {/* Post-Recording Analysis Results */}
            <div ref={liveResultsRef} className="space-y-4">
              {liveMode === "ble" ? (
                ble.state.latestAnalysis && (
                  <>
                    <h2 className="text-lg font-bold text-[#1a1420]">Live ECG Analysis Results</h2>
                    <ResultsPanel
                      result={ble.state.latestAnalysis}
                      onBeatPulse={() => setBeatNonce((n) => n + 1)}
                    />
                  </>
                )
              ) : liveMode === "mic" && audio.metrics.analysis ? (
                <>
                  <h2 className="text-lg font-bold text-[#1a1420]">
                    Heartbeat Waveform &amp; Rhythm Analysis Results
                  </h2>
                  <LiveHeartResultsPanel
                    analysis={audio.metrics.analysis}
                    symptoms={symptoms}
                    recordConsent={recordConsent}
                    savingRhythm={savingRhythm}
                    savedRhythmId={savedRhythmId}
                    rhythmSaveError={rhythmSaveError}
                    onSave={() => void handleSaveRhythm()}
                    onBeatPulse={() => setBeatNonce((n) => n + 1)}
                    onSwitchToManualEcg={() => setSection("manual")}
                  />
                </>
              ) : (
                liveMode === "camera" &&
                !camera.metrics.isRunning &&
                camera.metrics.elapsedSeconds > 0 && (
                  <Card>
                    <CardHeader>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <CardTitle className="text-lg">
                            Camera Pulse Results: {camera.metrics.rhythmStatus}
                          </CardTitle>
                          <CardDescription>
                            Recorded {camera.metrics.elapsedSeconds}s ({camera.metrics.cleanSeconds}s
                            clean finger contact) · {camera.metrics.beatTimestampsSec.length} beats detected.
                          </CardDescription>
                        </div>
                        {savedRhythmId && (
                          <Badge className="border-teal-200 bg-teal-50 text-teal-800">
                            <CheckCircle2 className="h-3.5 w-3.5" /> Saved to History
                          </Badge>
                        )}
                      </div>
                    </CardHeader>
                    <CardContent className="space-y-4">
                      {hasUrgentSymptoms(symptoms) && (
                        <EmergencySosCard
                          title="URGENT WARNING — CALL 112 (INDIA)"
                          reasons={["Reported chest pain, fainting, or severe breathlessness"]}
                        />
                      )}
                      <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 flex items-start gap-2.5 text-xs text-slate-700 leading-relaxed">
                        <Info className="h-4 w-4 text-teal-600 shrink-0 mt-0.5" />
                        <span>
                          <strong>In Simple Words:</strong>{" "}
                          {camera.metrics.rhythmStatus === "Regular"
                            ? `Your fingertip pulse showed regular timing around ${camera.metrics.bpm ?? "—"} BPM. Camera pulse measures timing only — not electrical ECG waves.`
                            : camera.metrics.rhythmStatus === "Possibly irregular, record an ECG"
                              ? `Beat spacing looked irregular (average ${camera.metrics.bpm ?? "—"} BPM). Record or upload a real ECG in Section 2 or consult a doctor.`
                              : `Captured ${camera.metrics.cleanSeconds}s of clean fingertip contact (30s needed for a reliable verdict). Retry with your fingertip covering the rear camera + flashlight.`}
                        </span>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                          <div className="text-xs text-slate-500">Pulse Rate</div>
                          <div className="text-xl font-bold text-[#1a1420]">
                            {camera.metrics.bpm ? `${camera.metrics.bpm} BPM` : "—"}
                          </div>
                        </div>
                        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                          <div className="text-xs text-slate-500">RMSSD</div>
                          <div className="text-xl font-bold text-[#1a1420]">
                            {camera.metrics.rmssdMs !== null
                              ? `${camera.metrics.rmssdMs} ms`
                              : "—"}
                          </div>
                        </div>
                        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                          <div className="text-xs text-slate-500">Irregularity</div>
                          <div className="text-xl font-bold text-[#1a1420]">
                            {camera.metrics.irregularityScore !== null
                              ? camera.metrics.irregularityScore.toFixed(2)
                              : "—"}
                          </div>
                        </div>
                        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                          <div className="text-xs text-slate-500">Signal Quality</div>
                          <div className="text-xl font-bold text-[#1a1420]">
                            {Math.round(camera.metrics.signalQuality * 100)}%
                          </div>
                        </div>
                      </div>
                      <div className="flex flex-wrap gap-3">
                        <Button
                          variant="secondary"
                          disabled={savingRhythm || !recordConsent}
                          onClick={() => void handleSaveRhythm()}
                        >
                          <Save className="h-4 w-4" />
                          {savingRhythm ? "Saving..." : savedRhythmId ? "Saved to History" : "Save Result"}
                        </Button>
                        {savedRhythmId && (
                          <Button
                            variant="outline"
                            onClick={() => downloadSessionPdf(savedRhythmId)}
                          >
                            <Download className="h-4 w-4" />
                            PDF Report
                          </Button>
                        )}
                      </div>
                      {rhythmSaveError && <p className="text-xs text-rose-600">{rhythmSaveError}</p>}
                    </CardContent>
                  </Card>
                )
              )}
            </div>
          </div>
        )}

        {/* ================================================================ */}
        {/* SECTION 2: MANUAL ECG INPUT                                      */}
        {/* ================================================================ */}
        {section === "manual" && (
          <div className="space-y-5">
            <Card>
              <CardHeader>
                <CardTitle>Upload ECG Recording (.csv or WFDB .dat + .hea)</CardTitle>
                <CardDescription>
                  Preprocessed at 125 Hz and classified into AAMI classes (N, S, V, F, Q) with
                  Grad-CAM highlights (max 150 MB; every analysis saves to History automatically).
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-5">
                {manualError && (
                  <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
                    <AlertCircle className="h-5 w-5 text-rose-600 shrink-0 mt-0.5" />
                    <span>{manualError}</span>
                  </div>
                )}

                <form onSubmit={handleAnalyzeManualFile} className="space-y-4">
                  <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50/90 p-4 text-center space-y-2">
                    <Upload className="h-6 w-6 text-teal-600 mx-auto" />
                    <Label htmlFor="home-ecg-file" className="block cursor-pointer text-sm">
                      Choose <code>.csv</code> or matching <code>.dat</code> + <code>.hea</code>{" "}
                      files
                    </Label>
                    <input
                      id="home-ecg-file"
                      type="file"
                      multiple
                      onChange={(e) => {
                        const incoming = Array.from(e.target.files ?? []);
                        const merged = mergeEcgFileSelection(files, incoming);
                        setFiles(merged.files);
                        setManualError(null);
                        const notes: string[] = [];
                        if (merged.ignoredAtr.length) {
                          notes.push(`Skipped ${merged.ignoredAtr.join(", ")} (annotations not needed).`);
                        }
                        if (merged.missingCounterpart) {
                          notes.push(merged.missingCounterpart);
                        }
                        setFileHint(notes.length ? notes.join(" ") : null);
                        e.target.value = "";
                      }}
                      className="block w-full text-xs text-slate-500 file:mr-4 file:rounded-lg file:border-0 file:bg-teal-100 file:px-4 file:py-2 file:text-xs file:font-semibold file:text-teal-800"
                    />
                    {files.length > 0 && (
                      <div className="flex flex-wrap items-center justify-center gap-2 text-xs">
                        <span className="text-teal-700 font-medium">
                          Selected: {files.map((f) => f.name).join(", ")}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            setFiles([]);
                            setFileHint(null);
                            setManualError(null);
                          }}
                          className="text-slate-500 underline hover:text-slate-800"
                        >
                          Clear
                        </button>
                      </div>
                    )}
                    {fileHint && (
                      <p className="text-xs text-amber-800 font-medium">{fileHint}</p>
                    )}
                  </div>

                  {files.length > 0 && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <div className="space-y-1">
                        <Label htmlFor="home-fs">
                          Sampling Rate (Hz) {isWfdbPair && "(auto from .hea)"}
                        </Label>
                        <Input
                          id="home-fs"
                          type="number"
                          min={50}
                          max={5000}
                          disabled={isWfdbPair}
                          value={samplingRate}
                          onChange={(e) => setSamplingRate(e.target.value)}
                        />
                      </div>
                      <div className="space-y-1">
                        <Label htmlFor="home-lead">Lead</Label>
                        <Input
                          id="home-lead"
                          value={lead}
                          onChange={(e) => setLead(e.target.value)}
                        />
                      </div>
                    </div>
                  )}

                  {files.length > 0 && (
                    <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={saveConsent}
                        onChange={(e) => setSaveConsent(e.target.checked)}
                        className="h-4 w-4 accent-teal-600"
                      />
                      Save results locally to History (enables Doctor PDF report)
                    </label>
                  )}

                  <Button type="submit" size="lg" disabled={manualLoading || files.length === 0}>
                    {manualLoading ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Activity className="h-4 w-4" />
                    )}
                    Analyze Uploaded ECG
                  </Button>
                </form>

                <div className="border-t border-slate-200 pt-4 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-700">
                      No file handy? Try real MIT-BIH test beats:
                    </span>
                    <Badge className="border-amber-200 bg-amber-100 text-amber-900">
                      Demo
                    </Badge>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {(["N", "S", "V", "F", "Q"] as AamiClass[]).map((cls) => (
                      <Button
                        key={cls}
                        type="button"
                        size="sm"
                        variant="secondary"
                        disabled={manualLoading || !samplesData}
                        onClick={() => void handleAnalyzeDemoClass(cls)}
                      >
                        Demo {cls}
                      </Button>
                    ))}
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      disabled={manualLoading || !samplesData}
                      onClick={() => void handleAnalyzeDemoClass("ALL")}
                    >
                      Demo 5-Class Strip
                    </Button>
                  </div>
                </div>
              </CardContent>
            </Card>

            <SymptomForm
              value={symptoms}
              onChange={handleSymptomsChange}
              onSave={() => void handleSaveDiary()}
              savedMessage={diarySavedMsg}
            />

            {ecgResult && (
              <div ref={manualResultsRef} className="pt-2 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-lg font-bold text-[#3D2918]">ECG Analysis Results</h2>
                  <Button size="sm" variant="ghost" onClick={() => setEcgResult(null)}>
                    Clear Result
                  </Button>
                </div>
                <ResultsPanel
                  result={ecgResult}
                  onBeatPulse={() => setBeatNonce((n) => n + 1)}
                />
              </div>
            )}
          </div>
        )}
          </motion.div>
        </AnimatePresence>
      </div>
    </AppShell>
  );
}

export default function HomePage() {
  return (
    <Suspense fallback={<div className="p-8 text-sm text-slate-500">Loading PulseSense...</div>}>
      <HomeContent />
    </Suspense>
  );
}
