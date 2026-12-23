"use client";

import React, { useRef, useState } from "react";
import {
  Camera,
  Download,
  Flashlight,
  FlashlightOff,
  Lock,
  Save,
  Square,
} from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { EMPTY_SYMPTOMS, SymptomForm } from "@/components/SymptomForm";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { VoicePoweredOrb } from "@/components/ui/voice-powered-orb";
import { useCameraPpg } from "@/hooks/useCameraPpg";
import { downloadSessionPdf, saveRhythmSession } from "@/lib/api";
import { REQUIRED_CLEAN_SECONDS } from "@/lib/rhythmDsp";
import type { StatusTone, SymptomFormState } from "@/lib/types";
import { cn } from "@/lib/utils";

export default function CameraPpgPage() {
  const [consent, setConsent] = useState(true);
  const [symptoms, setSymptoms] = useState<SymptomFormState>(EMPTY_SYMPTOMS);
  const [saving, setSaving] = useState(false);
  const [savedSessionId, setSavedSessionId] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const consentRef = useRef(consent);
  consentRef.current = consent;
  const symptomsRef = useRef(symptoms);
  symptomsRef.current = symptoms;

  const { metrics, videoRef, start, stop, lastBeatTimeMsRef, ppgEnergyRef } = useCameraPpg({
    onComplete: (summary) => {
      if (!consentRef.current || summary.elapsedSeconds < 0.5) return;
      setSaveError(null);
      setSaving(true);
      void saveRhythmSession({
        mode: "camera_ppg",
        status: summary.rhythmStatus,
        bpm: summary.bpm,
        rmssd_ms: summary.rmssdMs,
        irregularity_score: summary.irregularityScore,
        signal_quality: summary.signalQuality,
        duration_seconds: summary.elapsedSeconds,
        beat_timestamps_s: summary.beatTimestampsSec,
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

  const wavePts = metrics.waveformPreview
    .map((v, i) => {
      const x = (i / Math.max(1, metrics.waveformPreview.length - 1)) * 680;
      const y = 50 - v * 38;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const handleSave = async () => {
    setSaveError(null);
    setSaving(true);
    try {
      const res = await saveRhythmSession({
        mode: "camera_ppg",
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

  return (
    <AppShell tone={tone}>
      <div className="page-enter space-y-6">
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h1 className="text-2xl font-bold text-[#1a1420] flex items-center gap-2">
              <Camera className="h-6 w-6 text-teal-600" />
              Finger on Camera (PPG Pulse)
            </h1>
            <Badge className="border-sky-200 bg-sky-50 text-sky-800">
              Pulse Waveform Only · Never ECG
            </Badge>
          </div>
          <p className="text-sm text-[#5d5470]">
            Reads optical pulse volume changes from your fingertip using the rear camera and flash.
            Reports BPM, RMSSD, and regularity only — never ECG arrhythmia classes.
          </p>
        </div>

        {/* Consent banner */}
        <Card className="border-teal-200 bg-teal-50/40">
          <CardContent className="p-4">
            <label className="flex items-start gap-3 cursor-pointer text-sm text-slate-800">
              <input
                type="checkbox"
                checked={consent}
                onChange={(e) => setConsent(e.target.checked)}
                className="h-4 w-4 mt-0.5 accent-teal-600"
              />
              <span>
                <strong>Consent:</strong> I consent to opening the rear camera for local fingertip
                pulse screening.{" "}
                <span className="text-teal-700 inline-flex items-center gap-1">
                  <Lock className="h-3.5 w-3.5" /> Video frames are processed in memory and never uploaded.
                </span>
              </span>
            </label>
          </CardContent>
        </Card>

        {/* Torch fallback notice when unsupported */}
        {metrics.torchSupported === false && (
          <div className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-amber-950 flex items-start gap-3">
            <FlashlightOff className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
            <div className="space-y-1 text-sm">
              <p className="font-semibold">Camera Torch Control Unsupported on This Browser</p>
              <p className="text-xs text-amber-800 leading-relaxed">
                This browser or device (for example iPhone Safari or desktop webcams) does not allow
                web apps to switch on the camera LED torch automatically.{" "}
                <strong>Fallback:</strong> hold your fingertip over the rear camera lens under a
                bright steady lamp or separate flashlight so red light passes through your finger, or
                use <strong>Live Listen</strong> / <strong>ECG File Upload</strong> instead.
              </p>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <Card className="lg:col-span-8">
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="text-base">PPG Pulse Monitor</CardTitle>
                <div className="flex items-center gap-2">
                  {metrics.torchEnabled && (
                    <Badge className="border-amber-200 bg-amber-50 text-amber-800">
                      <Flashlight className="h-3 w-3" /> Torch On
                    </Badge>
                  )}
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
              </div>
              <CardDescription>{metrics.coachTip}</CardDescription>
            </CardHeader>

            <CardContent className="space-y-5">
              <div className="flex flex-col sm:flex-row items-center justify-center gap-6">
                <div className="h-52 w-52">
                  <VoicePoweredOrb
                    tone={tone}
                    statusLabel={metrics.rhythmStatus}
                    showStatusPill
                    lastBeatTimeMsRef={lastBeatTimeMsRef}
                    audioEnergyRef={ppgEnergyRef}
                    className="h-full w-full"
                  />
                </div>

                <div className="flex flex-col items-center gap-3">
                  <video
                    ref={videoRef}
                    playsInline
                    muted
                    className={cn(
                      "h-28 w-36 rounded-xl border object-cover bg-slate-100",
                      metrics.fingerDetected ? "border-teal-500" : "border-slate-300"
                    )}
                  />
                  <span className="text-xs text-slate-600">
                    {metrics.fingerDetected ? "Fingertip contact detected" : "Waiting for fingertip"}
                  </span>
                </div>
              </div>

              {metrics.error && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                  {metrics.error}
                </div>
              )}

              <div className="flex justify-center">
                {!metrics.isRunning ? (
                  <Button
                    size="lg"
                    disabled={!consent}
                    onClick={() => {
                      setSavedSessionId(null);
                      void start();
                    }}
                  >
                    <Camera className="h-4 w-4" />
                    {consent ? "Start Camera PPG" : "Confirm Consent Above to Start"}
                  </Button>
                ) : (
                  <Button size="lg" variant="destructive" onClick={stop}>
                    <Square className="h-4 w-4" />
                    Stop Camera
                  </Button>
                )}
              </div>

              {/* 30s Clean Signal Gate */}
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs text-slate-600">
                  <span>30-Second Clean Pulse Gate</span>
                  <span>
                    {metrics.cleanSeconds.toFixed(1)}s / {REQUIRED_CLEAN_SECONDS}s ({gatePct}%)
                  </span>
                </div>
                <div className="h-2.5 w-full rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className="h-full bg-teal-600 transition-all duration-200"
                    style={{ width: `${gatePct}%` }}
                  />
                </div>
              </div>

              {/* Live PPG pulse waveform */}
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                <div className="flex justify-between text-xs text-slate-500 mb-1">
                  <span>Live Optical Pulse Waveform (PPG)</span>
                  <span>{metrics.beatTimestampsSec.length} pulse peaks</span>
                </div>
                <svg viewBox="0 0 680 100" className="w-full h-24">
                  {wavePts && (
                    <polyline fill="none" stroke="#e11d48" strokeWidth="2" points={wavePts} />
                  )}
                </svg>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-center">
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Pulse Rate</div>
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

              {metrics.elapsedSeconds >= 5 && !metrics.isRunning && (
                <div className="flex flex-wrap items-center gap-3">
                  <Button
                    variant="secondary"
                    disabled={saving || !consent}
                    onClick={() => void handleSave()}
                  >
                    <Save className="h-4 w-4" />
                    {saving ? "Saving..." : "Save Pulse Summary"}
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

          <Card className="lg:col-span-4 h-fit">
            <CardHeader>
              <CardTitle className="text-base">How Camera PPG Works</CardTitle>
            </CardHeader>
            <CardContent className="text-xs text-slate-700 space-y-2.5 leading-relaxed">
              <p>
                1. Place the pad of your index finger lightly over the rear camera lens (and flash if
                supported). Do not press hard enough to blanch blood flow.
              </p>
              <p>
                2. Each heartbeat pushes blood into fingertip capillaries, subtly absorbing red
                light.
              </p>
              <p>
                3. After 30 seconds of clean pulse contact, PulseSense checks spacing regularity
                (RMSSD &amp; variability). Irregular readings prompt recording a real ECG.
              </p>
            </CardContent>
          </Card>
        </div>

        <SymptomForm value={symptoms} onChange={setSymptoms} />
      </div>
    </AppShell>
  );
}
