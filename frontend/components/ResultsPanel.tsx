"use client";

import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, Download, HeartPulse, Info } from "lucide-react";
import { EcgWaveformViewer } from "@/components/EcgWaveformViewer";
import { EmergencySosCard } from "@/components/EmergencySosCard";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { VoicePoweredOrb } from "@/components/ui/voice-powered-orb";
import { downloadSessionPdf } from "@/lib/api";
import { AAMI_CLASS_COLORS, type EcgAnalysisResult, type PredictedLabel } from "@/lib/types";
import { cn } from "@/lib/utils";

export function ResultsPanel({
  result,
  onBeatPulse,
}: {
  result: EcgAnalysisResult;
  onBeatPulse?: () => void;
}) {
  const [selectedIndex, setSelectedIndex] = useState<number>(() => {
    const firstAbn = result.beats.findIndex((b) => b.predicted_class !== "N");
    return firstAbn >= 0 ? firstAbn : 0;
  });
  const [localBeatNonce, setLocalBeatNonce] = useState(0);

  const tone = result.status_tone;
  const toneBannerStyle =
    tone === "red"
      ? "border-rose-200 bg-rose-50 text-rose-950"
      : tone === "amber"
        ? "border-amber-200 bg-amber-50 text-amber-950"
        : "border-teal-200 bg-teal-50 text-teal-950";

  const abnormalBeats = result.beats.filter((b) => b.predicted_class !== "N");
  const hasUrgentSymptomsFlag = Boolean(result.symptom_urgency?.urgent_warning);
  const highAbnormalLoad =
    (result.beat_count >= 5 && result.abnormal_percentage >= 20) ||
    (result.class_counts.V ?? 0) >= 5;
  const showEmergencySos = hasUrgentSymptomsFlag || highAbnormalLoad;

  const emergencyReasons: string[] = [];
  if (hasUrgentSymptomsFlag && result.symptom_urgency?.triggered_symptoms?.length) {
    emergencyReasons.push(
      `Reported red-flag symptoms (${result.symptom_urgency.triggered_symptoms.join(", ")})`
    );
  } else if (hasUrgentSymptomsFlag) {
    emergencyReasons.push("Reported chest pain, fainting, or severe breathlessness");
  }
  if (highAbnormalLoad) {
    emergencyReasons.push(
      `${result.abnormal_beat_count} abnormal beat(s) (${result.abnormal_percentage}%) detected`
    );
  }

  let simpleSummary = "We could not read enough clean beats to interpret this recording. Try recording again or check lead placement.";
  if (result.beat_count > 0) {
    if (result.abnormal_beat_count === 0 && result.uncertain_count === 0) {
      simpleSummary = `All ${result.beat_count} detected heartbeats matched normal rhythm (N).${result.bpm ? ` Measured heart rate: ${result.bpm} BPM.` : ""} Share routine checks with your doctor if you notice symptoms.`;
    } else if (result.abnormal_beat_count === 0) {
      simpleSummary = `No clear abnormal beats found, though ${result.uncertain_count} beat(s) were unclear ("Uncertain"). Recording a cleaner signal or checking with a doctor can confirm.`;
    } else {
      const abnormalParts: string[] = [];
      if (result.class_counts.S > 0) abnormalParts.push(`${result.class_counts.S} early upper-chamber (S)`);
      if (result.class_counts.V > 0) abnormalParts.push(`${result.class_counts.V} early lower-chamber (V)`);
      if (result.class_counts.F > 0) abnormalParts.push(`${result.class_counts.F} fusion (F)`);
      if (result.class_counts.Q > 0) abnormalParts.push(`${result.class_counts.Q} paced/unclassified (Q)`);
      simpleSummary = `Out of ${result.beat_count} heartbeats, ${result.class_counts.N} looked normal (N) and ${result.abnormal_beat_count} (${result.abnormal_percentage}%) showed unusual shapes: ${abnormalParts.join(", ")}. Tap any red/amber shaded beat on the graph below to see why, and share your Doctor PDF with a qualified clinician.`;
    }
  }

  return (
    <div className="space-y-5">
      {showEmergencySos && (
        <EmergencySosCard
          title={
            hasUrgentSymptomsFlag
              ? "URGENT WARNING — CALL 112 (INDIA)"
              : "High Abnormal Beat Share — Urgent Medical Review Advised"
          }
          reasons={emergencyReasons}
        />
      )}

      {/* Top status summary */}
      <div
        className={cn(
          "rounded-2xl border p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4",
          toneBannerStyle
        )}
      >
        <div className="flex items-center gap-4">
          <div className="h-16 w-16 shrink-0">
            <VoicePoweredOrb tone={tone} beatNonce={localBeatNonce} className="h-full w-full" />
          </div>
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-xl font-bold">{result.overall_status}</h2>
              {result.is_demo && (
                <Badge className="border-amber-300 bg-amber-100 text-amber-900">
                  Demo
                </Badge>
              )}
            </div>
            <p className="text-xs opacity-85">
              {result.source_label} · Lead {result.lead} · {result.sampling_rate_hz} Hz →{" "}
              {result.processed_fs_hz} Hz
            </p>
            {result.model_used && (
              <p className="text-xs opacity-75">
                Model: <code>{result.model_used}</code> (Temp {result.temperature}, Uncertain &lt;{" "}
                {result.uncertainty_threshold})
              </p>
            )}
          </div>
        </div>

        {result.session_id && (
          <Button
            variant="secondary"
            onClick={() => downloadSessionPdf(result.session_id!)}
          >
            <Download className="h-4 w-4" />
            Download PDF Report
          </Button>
        )}
      </div>

      {/* Simple Plain-Language Summary Card */}
      <Card className="border-slate-200 bg-white/95">
        <CardContent className="p-4 flex items-start gap-3">
          {result.abnormal_beat_count === 0 && result.uncertain_count === 0 && result.beat_count > 0 ? (
            <CheckCircle2 className="h-5 w-5 text-teal-600 shrink-0 mt-0.5" />
          ) : (
            <Info className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
          )}
          <div className="space-y-1">
            <div className="text-sm font-semibold text-[#1a1420]">
              In Simple Words — What Your Result Means
            </div>
            <p className="text-xs text-slate-700 leading-relaxed">{simpleSummary}</p>
          </div>
        </CardContent>
      </Card>

      {/* Key metrics */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Heart Rate</CardDescription>
            <CardTitle className="text-2xl flex items-center gap-2">
              <HeartPulse className="h-5 w-5 text-teal-600" />
              {result.bpm !== null ? `${result.bpm} BPM` : "Single-beat"}
            </CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Beats Analyzed</CardDescription>
            <CardTitle className="text-2xl">{result.beat_count}</CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Abnormal Beats</CardDescription>
            <CardTitle
              className={cn(
                "text-2xl",
                result.abnormal_beat_count > 0 ? "text-rose-700" : "text-teal-700"
              )}
            >
              {result.abnormal_beat_count} ({result.abnormal_percentage}%)
            </CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Uncertain Beats</CardDescription>
            <CardTitle className="text-2xl text-amber-700">{result.uncertain_count}</CardTitle>
          </CardHeader>
        </Card>
      </div>

      {/* Class counts */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-base">Beat Classification Breakdown (AAMI EC57)</CardTitle>
        </CardHeader>
        <CardContent className="grid grid-cols-3 sm:grid-cols-6 gap-2.5">
          {(["N", "S", "V", "F", "Q", "Uncertain"] as PredictedLabel[]).map((cls) => (
            <div
              key={cls}
              className={cn("rounded-xl border p-3 text-center", AAMI_CLASS_COLORS[cls].badge)}
            >
              <div className="text-xs font-semibold">{cls}</div>
              <div className="text-xl font-bold mt-0.5">{result.class_counts[cls] ?? 0}</div>
            </div>
          ))}
        </CardContent>
      </Card>

      {/* Waveform timeline + Beat Replay + Grad-CAM */}
      <EcgWaveformViewer
        waveformPreview={result.waveform_preview_125hz}
        beats={result.beats}
        selectedIndex={selectedIndex}
        onSelectBeat={(idx) => setSelectedIndex(idx)}
        onReplayBeatPulse={() => {
          setLocalBeatNonce((n) => n + 1);
          onBeatPulse?.();
        }}
      />

      {abnormalBeats.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-amber-600" />
              Non-Normal / Uncertain Beats ({abnormalBeats.length})
            </CardTitle>
            <CardDescription>Tap any beat to highlight its Grad-CAM explanation above.</CardDescription>
          </CardHeader>
          <CardContent className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {abnormalBeats.slice(0, 24).map((b) => (
              <button
                key={b.index}
                type="button"
                onClick={() => setSelectedIndex(b.index)}
                className={cn(
                  "text-left rounded-xl border p-3 transition-all min-h-[56px]",
                  AAMI_CLASS_COLORS[b.predicted_class].badge,
                  selectedIndex === b.index && "ring-2 ring-slate-900/40"
                )}
              >
                <div className="flex items-center justify-between text-xs font-semibold">
                  <span>
                    Beat #{b.index + 1} · {b.predicted_class}
                  </span>
                  <span>{(b.confidence * 100).toFixed(1)}%</span>
                </div>
                <p className="text-xs opacity-85 mt-1 line-clamp-2">{b.explanation}</p>
              </button>
            ))}
          </CardContent>
        </Card>
      )}

      <p className="text-xs text-slate-600 border border-slate-200 rounded-xl bg-white/80 p-3.5 leading-relaxed">
        {result.limitation_note}
      </p>
    </div>
  );
}
