"use client";

import React, { useRef, useState } from "react";
import {
  CheckCircle2,
  Download,
  Lock,
  Mic,
  Save,
  ShieldAlert,
  Square,
  Volume2,
} from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { EMPTY_SYMPTOMS, SymptomForm } from "@/components/SymptomForm";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { VoicePoweredOrb } from "@/components/ui/voice-powered-orb";
import { useHeartAudio } from "@/hooks/useHeartAudio";
import { downloadSessionPdf, saveRhythmSession } from "@/lib/api";
import { REQUIRED_CLEAN_SECONDS } from "@/lib/rhythmDsp";
import type { StatusTone, SymptomFormState } from "@/lib/types";
import { cn } from "@/lib/utils";

export default function LiveListenPage() {
  const [consent, setConsent] = useState(true);
  const [symptoms, setSymptoms] = useState<SymptomFormState>(EMPTY_SYMPTOMS);
  const [saving, setSaving] = useState(false);
  const [savedSessionId, setSavedSessionId] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const consentRef = useRef(consent);
  consentRef.current = consent;
  const symptomsRef = useRef(symptoms);
  symptomsRef.current = symptoms;

  const { metrics, start, stop, lastBeatTimeMsRef, audioEnergyRef } = useHeartAudio({
    onComplete: (analysis) => {
      if (!consentRef.current || analysis.elapsedSeconds < 0.5) return;
      setSaveError(null);
      setSaving(true);
      void saveRhythmSession({
        mode: "live_listen",
        status: analysis.status,
        bpm: analysis.bpm,
        rmssd_ms: analysis.rmssdMs,
        irregularity_score: analysis.irregularityScore,
        signal_quality: analysis.signalQuality,
        duration_seconds: analysis.elapsedSeconds,
        beat_timestamps_s: analysis.beatTimestampsSec,
        consent_given: true,
        symptoms: symptomsRef.current,
      })
        .then((res) => setSavedSessionId(res.session_id))
        .catch((err) => setSaveError(err instanceof Error ? err.message : "Could not save session."))
        .finally(() => setSaving(false));
    },
  });

  const tone: StatusTone =
    metrics.rhythmStatus === "Possibly irregular, record an ECG"
      ? "red"
      : metrics.rhythmStatus === "Regular"
        ? "teal"
        : "amber";

  const gatePct = Math.min(100, Math.round((metrics.cleanSeconds / REQUIRED_CLEAN_SECONDS) * 100));

  const handleSave = async () => {
    setSaveError(null);
    setSaving(true);
    try {
      const res = await saveRhythmSession({
        mode: "live_listen",
        status: metrics.rhythmStatus,
        bpm: metrics.bpm,
        rmssd_ms: metrics.rmssdMs,
        irregularity_score: metrics.irregularityScore,
        signal_quality: metrics.signalQuality,
        duration_seconds: metrics.elapsedSeconds,
        beat_timestamps_s: metrics.beatTimestampsSec,
        consent_given: consent,
        symptoms,
      });
      setSavedSessionId(res.session_id);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : "Could not save session.");
    } finally {
      setSaving(false);
    }
  };

  // Live oscillating waveform SVG points
  const wVals = metrics.waveformPreview;
  const wMin = wVals.length ? Math.min(...wVals) : -0.05;
  const wMax = wVals.length ? Math.max(...wVals) : 0.05;
  const wSpan = Math.max(0.01, wMax - wMin);
  const wavePts = wVals
    .map((v, i) => {
      const x = (i / Math.max(1, wVals.length - 1)) * 680;
      const y = 90 - ((v - wMin) / wSpan) * 76;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <AppShell tone={tone}>
      <div className="page-enter space-y-6">
        {/* Header & Scientific Rule */}
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h1 className="text-2xl font-bold text-[#1a1420] flex items-center gap-2">
              <Mic className="h-6 w-6 text-teal-600" />
              Live Listen (Phone on Chest)
            </h1>
            <Badge className="border-sky-200 bg-sky-50 text-sky-800">
              Heart Sounds Only · Never ECG
            </Badge>
          </div>
          <p className="text-sm text-[#5d5470]">
            Band-passes 20–200 Hz, detects S1 heart sounds, rejects silence/speech/room noise, and
            requires 30 seconds of clean signal before reporting Regular or Possibly irregular.
          </p>
        </div>

        {/* Consent & Privacy Gate */}
        <Card className="border-teal-200 bg-teal-50/40">
          <CardContent className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <label className="flex items-start gap-3 cursor-pointer text-sm text-slate-800">
              <input
                type="checkbox"
                checked={consent}
                onChange={(e) => setConsent(e.target.checked)}
                className="h-4 w-4 mt-0.5 accent-teal-600"
              />
              <span>
                <strong>Consent:</strong> I consent to opening the phone microphone for local heart
                sound rhythm screening.{" "}
                <span className="text-teal-700 inline-flex items-center gap-1">
                  <Lock className="h-3.5 w-3.5" /> Raw audio stays on your device and is never uploaded.
                </span>
              </span>
            </label>
          </CardContent>
        </Card>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left: Orb + Controls + Quality Gate */}
          <Card className="lg:col-span-7">
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="text-base">Rhythm & S1 Beat Monitor</CardTitle>
                <Badge
                  className={cn(
                    tone === "red"
                      ? "border-rose-200 bg-rose-50 text-rose-800"
                      : tone === "teal"
                        ? "border-teal-200 bg-teal-50 text-teal-800"
                        : "border-amber-200 bg-amber-50 text-amber-800"
                  )}
                >
                  {metrics.rhythmStatus}
                </Badge>
              </div>
              <CardDescription>{metrics.coachTip}</CardDescription>
            </CardHeader>

            <CardContent className="space-y-5">
              <div className="flex flex-col items-center gap-4">
                <div className="h-56 w-56">
                  <VoicePoweredOrb
                    tone={tone}
                    statusLabel={metrics.rhythmStatus}
                    showStatusPill
                    lastBeatTimeMsRef={lastBeatTimeMsRef}
                    audioEnergyRef={audioEnergyRef}
                    className="h-full w-full"
                  />
                </div>

                {metrics.error && (
                  <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800 w-full">
                    {metrics.error}
                  </div>
                )}

                <div className="flex flex-wrap gap-3">
                  {!metrics.isListening ? (
                    <Button
                      size="lg"
                      disabled={!consent}
                      onClick={() => {
                        setSavedSessionId(null);
                        void start();
                      }}
                    >
                      <Mic className="h-4 w-4" />
                      {consent ? "Start 30s Live Listen" : "Confirm Consent Above to Start"}
                    </Button>
                  ) : (
                    <Button size="lg" variant="destructive" onClick={stop}>
                      <Square className="h-4 w-4" />
                      Stop Listening
                    </Button>
                  )}
                </div>
              </div>

              {/* 30s Clean Signal Quality Gate */}
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs text-slate-600">
                  <span>30-Second Clean Signal Gate</span>
                  <span>
                    {metrics.cleanSeconds.toFixed(1)}s / {REQUIRED_CLEAN_SECONDS}s ({gatePct}%)
                  </span>
                </div>
                <div className="h-2.5 w-full rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className={cn(
                      "h-full transition-all duration-200",
                      metrics.gateMet ? "bg-teal-600" : "bg-sky-500"
                    )}
                    style={{ width: `${gatePct}%` }}
                  />
                </div>
              </div>

              {/* Noise Meter vs Heart Band */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-1.5">
                  <div className="flex justify-between text-xs text-slate-500">
                    <span>Heart Band (20–200 Hz)</span>
                    <span>{Math.round(metrics.heartLevel * 100)}%</span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-200 overflow-hidden">
                    <div
                      className="h-full bg-teal-600 transition-all duration-150"
                      style={{ width: `${Math.round(metrics.heartLevel * 100)}%` }}
                    />
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-1.5">
                  <div className="flex justify-between text-xs text-slate-500">
                    <span className="inline-flex items-center gap-1">
                      <Volume2 className="h-3.5 w-3.5" /> Room / Speech Noise (&gt;350 Hz)
                    </span>
                    <span>{Math.round(metrics.noiseLevel * 100)}%</span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-200 overflow-hidden">
                    <div
                      className={cn(
                        "h-full transition-all duration-150",
                        metrics.noiseLevel > 0.35 ? "bg-rose-500" : "bg-amber-500"
                      )}
                      style={{ width: `${Math.round(metrics.noiseLevel * 100)}%` }}
                    />
                  </div>
                </div>
              </div>

              {/* Live Scrolling Envelope */}
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                <div className="flex justify-between text-xs text-slate-500 mb-1">
                  <span>Live 20–200 Hz Heart-Sound Energy Envelope</span>
                  <span>{metrics.beatTimestampsSec.length} S1 beats detected</span>
                </div>
                <svg viewBox="0 0 680 100" className="w-full h-24">
                  {wavePts && (
                    <polyline fill="none" stroke="#0f766e" strokeWidth="2" points={wavePts} />
                  )}
                </svg>
              </div>

              {/* Rhythm KPIs */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-center">
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Heart Rate</div>
                  <div className="text-lg font-bold text-[#1a1420]">{metrics.bpm ?? "—"} BPM</div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">RMSSD</div>
                  <div className="text-lg font-bold text-[#1a1420]">
                    {metrics.rmssdMs !== null ? `${metrics.rmssdMs} ms` : "—"}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Irregularity</div>
                  <div className="text-lg font-bold text-[#1a1420]">
                    {metrics.irregularityScore !== null ? metrics.irregularityScore.toFixed(2) : "—"}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Signal Quality</div>
                  <div className="text-lg font-bold text-[#1a1420]">{Math.round(metrics.signalQuality * 100)}%</div>
                </div>
              </div>

              {/* Save summary */}
              {metrics.elapsedSeconds >= 5 && !metrics.isListening && (
                <div className="flex flex-wrap items-center gap-3 pt-1">
                  <Button
                    variant="secondary"
                    disabled={saving || !consent}
                    onClick={() => void handleSave()}
                  >
                    <Save className="h-4 w-4" />
                    {saving ? "Saving..." : "Save Rhythm Summary"}
                  </Button>
                  {savedSessionId && (
                    <Button
                      variant="outline"
                      onClick={() => downloadSessionPdf(savedSessionId)}
                    >
                      <Download className="h-4 w-4" />
                      Download PDF Summary
                    </Button>
                  )}
                  {saveError && <span className="text-xs text-rose-600">{saveError}</span>}
                </div>
              )}
            </CardContent>
          </Card>

          {/* Right: Visual Chest Placement Guide + Rules */}
          <div className="lg:col-span-5 space-y-4">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Chest Placement Guide</CardTitle>
                <CardDescription>
                  Place the phone&apos;s bottom microphone gently against bare skin just below and
                  left of the center of your chest.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-3">
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 flex justify-center">
                  <svg viewBox="0 0 220 190" className="w-48 h-40">
                    {/* Torso outline */}
                    <path
                      d="M55,20 C75,10 145,10 165,20 L195,55 L178,175 L42,175 L25,55 Z"
                      fill="#e2e8f0"
                      stroke="#94a3b8"
                      strokeWidth="2"
                    />
                    {/* Sternum reference line */}
                    <line x1="110" y1="28" x2="110" y2="145" stroke="#64748b" strokeDasharray="4 4" />
                    {/* Lower-left mitral/apex target */}
                    <circle cx="136" cy="108" r="22" fill="rgba(13,148,136,0.16)" stroke="#0f766e" strokeWidth="2" />
                    <circle cx="136" cy="108" r="6" fill="#0f766e" />
                    <text x="136" y="148" textAnchor="middle" fill="#0f766e" fontSize="10" fontWeight="bold">
                      Lower-left chest (Mic)
                    </text>
                  </svg>
                </div>
                <ul className="text-xs text-slate-700 space-y-1.5">
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="h-4 w-4 text-teal-600 shrink-0 mt-0.5" />
                    Sit quietly, hold your breath lightly if needed, and avoid sliding the phone.
                  </li>
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="h-4 w-4 text-teal-600 shrink-0 mt-0.5" />
                    Remove thick sweaters/cases that rub against the microphone.
                  </li>
                  <li className="flex items-start gap-2">
                    <ShieldAlert className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
                    If Live Listen says &ldquo;Possibly irregular, record an ECG&rdquo;, record a
                    real ECG (file or sensor) or consult a doctor.
                  </li>
                </ul>
              </CardContent>
            </Card>
          </div>
        </div>

        <SymptomForm value={symptoms} onChange={setSymptoms} />
      </div>
    </AppShell>
  );
}
