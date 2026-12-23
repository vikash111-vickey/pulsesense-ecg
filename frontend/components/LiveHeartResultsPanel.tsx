"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Download,
  HeartPulse,
  Info,
  Pause,
  Play,
  RotateCcw,
  Save,
} from "lucide-react";
import { EmergencySosCard } from "@/components/EmergencySosCard";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Soundwave } from "@/components/ui/panel-soundwave";
import { hasUrgentSymptoms } from "@/components/SymptomForm";
import type { RecordedHeartAnalysis } from "@/hooks/useHeartAudio";
import { downloadSessionPdf } from "@/lib/api";
import type { StatusTone, SymptomFormState } from "@/lib/types";
import { cn } from "@/lib/utils";

export function LiveHeartResultsPanel({
  analysis,
  symptoms,
  recordConsent,
  savingRhythm,
  savedRhythmId,
  rhythmSaveError,
  onSave,
  onBeatPulse,
  onSwitchToManualEcg,
}: {
  analysis: RecordedHeartAnalysis;
  symptoms: SymptomFormState;
  recordConsent: boolean;
  savingRhythm: boolean;
  savedRhythmId: string | null;
  rhythmSaveError: string | null;
  onSave: () => void;
  onBeatPulse?: () => void;
  onSwitchToManualEcg: () => void;
}) {
  const [selectedBeatIdx, setSelectedBeatIdx] = useState(0);
  const [replaying, setReplaying] = useState(false);

  const onPulseRef = React.useRef(onBeatPulse);
  onPulseRef.current = onBeatPulse;

  useEffect(() => {
    if (!replaying || analysis.beatTimestampsSec.length === 0) return;
    const id = window.setInterval(() => {
      onPulseRef.current?.();
      setSelectedBeatIdx((i) => (i + 1) % analysis.beatTimestampsSec.length);
    }, 700);
    return () => window.clearInterval(id);
  }, [replaying, analysis.beatTimestampsSec.length]);

  const tone: StatusTone =
    analysis.status === "Possibly irregular, record an ECG"
      ? "red"
      : analysis.status === "Regular"
        ? "teal"
        : "amber";

  const bannerStyle =
    tone === "red"
      ? "border-rose-200 bg-rose-50 text-rose-950"
      : tone === "teal"
        ? "border-teal-200 bg-teal-50 text-teal-950"
        : "border-amber-200 bg-amber-50 text-amber-950";

  // Build SVG path for recorded 20-200 Hz PCG waveform (downsample cleanly to <= 900 pts for crisp SVG)
  const rawWave = analysis.recordedWaveform;
  const maxPts = 900;
  const step = Math.max(1, Math.floor(rawWave.length / maxPts));
  const sampled: { idx: number; val: number }[] = [];
  for (let i = 0; i < rawWave.length; i += step) {
    sampled.push({ idx: i, val: rawWave[i] });
  }
  const vals = sampled.map((s) => s.val);
  const minV = vals.length ? Math.min(...vals) : -0.1;
  const maxV = vals.length ? Math.max(...vals) : 0.1;
  const spanV = Math.max(0.01, maxV - minV);
  const svgW = 860;
  const svgH = 160;
  const totalSamples = Math.max(1, rawWave.length - 1);

  const pcgPath = sampled
    .map((s) => {
      const x = (s.idx / totalSamples) * svgW;
      const y = svgH - 16 - ((s.val - minV) / spanV) * (svgH - 32);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const totalDurSec = Math.max(
    0.1,
    rawWave.length / Math.max(1, analysis.waveformSampleRateHz)
  );

  // Flag irregular beat-to-beat intervals directly on the PCG graph (>16% off median spacing)
  const sortedRr = [...analysis.rrIntervalsMs].sort((a, b) => a - b);
  const midRr = Math.floor(sortedRr.length / 2);
  const medRrMs = sortedRr.length
    ? sortedRr.length % 2 === 1
      ? sortedRr[midRr]
      : Math.round(0.5 * (sortedRr[midRr - 1] + sortedRr[midRr]))
    : 0;
  const irregularZones = React.useMemo(() => {
    if (!medRrMs || analysis.beatTimestampsSec.length < 2) return [];
    const zones: Array<{
      i: number;
      tStart: number;
      tEnd: number;
      rrMs: number;
      deltaMs: number;
    }> = [];
    for (let i = 1; i < analysis.beatTimestampsSec.length; i++) {
      const rrMs = Math.round(
        (analysis.beatTimestampsSec[i] - analysis.beatTimestampsSec[i - 1]) * 1000
      );
      const dev = Math.abs(rrMs - medRrMs) / Math.max(1, medRrMs);
      if (dev > 0.16) {
        zones.push({
          i,
          tStart: analysis.beatTimestampsSec[i - 1],
          tEnd: analysis.beatTimestampsSec[i],
          rrMs,
          deltaMs: rrMs - medRrMs,
        });
      }
    }
    return zones;
  }, [analysis.beatTimestampsSec, medRrMs]);

  // Energy envelope profile (0..1) for Soundwave replay bar visualization
  const envelopeLevels = React.useMemo(() => {
    const numBars = 64;
    if (rawWave.length === 0) return [];
    const chunk = Math.max(1, Math.floor(rawWave.length / numBars));
    const maxAbs = Math.max(0.01, ...rawWave.map((v) => Math.abs(v)));
    const out: number[] = [];
    for (let i = 0; i < numBars; i++) {
      let peak = 0;
      const start = i * chunk;
      const end = Math.min(rawWave.length, start + chunk);
      for (let j = start; j < end; j++) {
        const a = Math.abs(rawWave[j]);
        if (a > peak) peak = a;
      }
      out.push(Math.min(1, peak / maxAbs));
    }
    return out;
  }, [rawWave]);

  const replayProgress =
    analysis.beatTimestampsSec.length > 0
      ? (selectedBeatIdx + 1) / analysis.beatTimestampsSec.length
      : 1;

  const urgentSym = hasUrgentSymptoms(symptoms);
  const urgentReasons: string[] = [];
  if (urgentSym) urgentReasons.push("Reported chest pain, fainting, or severe breathlessness");
  if (analysis.status === "Possibly irregular, record an ECG") {
    urgentReasons.push("Irregular heartbeat timing detected");
  }

  let simpleExplanation = "";
  if (analysis.status === "Regular") {
    simpleExplanation = `Your heart sounds kept steady timing around ${analysis.bpm ?? "—"} BPM across ${analysis.cleanSeconds}s of clean chest recording. This checks timing rhythm only — it does not scan electrical ECG waves.`;
  } else if (analysis.status === "Possibly irregular, record an ECG") {
    simpleExplanation = `Beat-to-beat gaps varied noticeably (average ${analysis.bpm ?? "—"} BPM). Because chest sound recordings only check timing, please record or upload a real ECG in Section 2 or share your Doctor PDF with a physician.`;
  } else {
    simpleExplanation = `Only ${analysis.cleanSeconds}s of clear chest sound was captured (30s is needed for a reliable rhythm verdict). Move to a quiet room, rest the phone mic lightly over the lower-left chest, and record for 30s.`;
  }

  return (
    <div className="space-y-4">
      {urgentSym && (
        <EmergencySosCard
          title="URGENT WARNING — CALL 112 (INDIA)"
          reasons={urgentReasons}
        />
      )}

      {/* Verdict banner */}
      <div
        className={cn(
          "rounded-2xl border p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4",
          bannerStyle
        )}
      >
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-xl font-bold">{analysis.status}</h3>
            <Badge className="border-sky-200 bg-sky-100 text-sky-900">
              Heart Sound (PCG) · Rhythm Only
            </Badge>
          </div>
          <p className="text-xs opacity-85">
            Recorded {analysis.elapsedSeconds}s total ({analysis.cleanSeconds}s clean signal) ·{" "}
            {analysis.beatTimestampsSec.length} S1 heartbeats detected
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <Button
            variant="secondary"
            disabled={savingRhythm || !recordConsent}
            onClick={onSave}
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
      </div>

      {rhythmSaveError && <p className="text-xs text-rose-600">{rhythmSaveError}</p>}

      {/* Plain-language meaning */}
      <Card className="border-slate-200 bg-white/95">
        <CardContent className="p-4 flex items-start gap-3">
          {analysis.status === "Regular" ? (
            <CheckCircle2 className="h-5 w-5 text-teal-600 shrink-0 mt-0.5" />
          ) : (
            <Info className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
          )}
          <div className="space-y-1">
            <div className="text-sm font-semibold text-[#1a1420]">
              In Simple Words — What This Means
            </div>
            <p className="text-xs text-slate-700 leading-relaxed">{simpleExplanation}</p>
          </div>
        </CardContent>
      </Card>

      {/* KPIs */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-center">
        <Card>
          <CardHeader className="p-3">
            <CardDescription className="text-[11px]">Heart Rate</CardDescription>
            <CardTitle className="text-xl flex items-center justify-center gap-1.5">
              <HeartPulse className="h-4 w-4 text-teal-600" />
              {analysis.bpm !== null ? `${analysis.bpm}` : "—"}
            </CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="p-3">
            <CardDescription className="text-[11px]">Beats Detected</CardDescription>
            <CardTitle className="text-xl">{analysis.beatTimestampsSec.length}</CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="p-3">
            <CardDescription className="text-[11px]">RMSSD</CardDescription>
            <CardTitle className="text-xl">
              {analysis.rmssdMs !== null ? `${analysis.rmssdMs} ms` : "—"}
            </CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="p-3">
            <CardDescription className="text-[11px]">Irregularity</CardDescription>
            <CardTitle className="text-xl">
              {analysis.irregularityScore !== null ? analysis.irregularityScore.toFixed(2) : "—"}
            </CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="p-3">
            <CardDescription className="text-[11px]">Signal Quality</CardDescription>
            <CardTitle className="text-xl">{Math.round(analysis.signalQuality * 100)}%</CardTitle>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader className="p-3">
            <CardDescription className="text-[11px]">Clean Signal</CardDescription>
            <CardTitle className="text-xl">{analysis.cleanSeconds}s</CardTitle>
          </CardHeader>
        </Card>
      </div>

      {/* Recorded PCG Waveform + S1 Beat Markers + On-Device Audio Replay */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle className="text-base">
                Heart-Sound Analysis Graph — Timing &amp; Problem Intervals
              </CardTitle>
              <CardDescription>
                {irregularZones.length > 0
                  ? `${irregularZones.length} irregular beat gap(s) shaded in red directly on the waveform (>16% off median ${medRrMs} ms).`
                  : "Vertical markers show detected S1 heartbeats. Raw audio stays strictly on your device."}
              </CardDescription>
            </div>
            {analysis.beatTimestampsSec.length > 0 && (
              <div className="flex items-center gap-2">
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => setReplaying((r) => !r)}
                >
                  {replaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {replaying ? "Pause Beat Replay" : "Beat Replay"}
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    setReplaying(false);
                    setSelectedBeatIdx(0);
                  }}
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </Button>
              </div>
            )}
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="overflow-x-auto">
            <svg
              viewBox={`0 0 ${svgW} ${svgH}`}
              className="w-full min-w-[560px] h-44 rounded-xl bg-white border border-[#997E67]/25"
            >
              {[40, 80, 120].map((y) => (
                <line key={y} x1={0} y1={y} x2={svgW} y2={y} stroke="#f1e9df" strokeWidth="1" />
              ))}
              {irregularZones.map((z) => {
                const x1 = Math.min(svgW, Math.max(0, (z.tStart / totalDurSec) * svgW));
                const x2 = Math.min(svgW, Math.max(0, (z.tEnd / totalDurSec) * svgW));
                const midX = Math.min(svgW - 44, Math.max(44, (x1 + x2) / 2));
                const tag = z.deltaMs > 0 ? `+${z.deltaMs} ms gap` : `${z.deltaMs} ms early`;
                return (
                  <g key={`irr-${z.i}`}>
                    <rect
                      x={x1}
                      y={22}
                      width={Math.max(8, x2 - x1)}
                      height={svgH - 30}
                      fill="rgba(220, 38, 38, 0.13)"
                      stroke="rgba(220, 38, 38, 0.35)"
                      strokeWidth={1}
                    />
                    <rect x={midX - 38} y={3} width={76} height={15} rx={7} fill="#dc2626" />
                    <text
                      x={midX}
                      y={13.5}
                      textAnchor="middle"
                      fill="#ffffff"
                      fontSize="9"
                      fontWeight="bold"
                    >
                      {tag}
                    </text>
                  </g>
                );
              })}
              {pcgPath && (
                <polyline fill="none" stroke="#0f766e" strokeWidth="1.6" points={pcgPath} />
              )}
              {analysis.beatTimestampsSec.map((tSec, i) => {
                const x = Math.min(svgW, Math.max(0, (tSec / totalDurSec) * svgW));
                const active = i === selectedBeatIdx;
                const isIrregBeat = irregularZones.some((z) => z.i === i);
                return (
                  <g
                    key={`${tSec}-${i}`}
                    className="cursor-pointer"
                    onClick={() => setSelectedBeatIdx(i)}
                  >
                    <line
                      x1={x}
                      y1={20}
                      x2={x}
                      y2={svgH - 8}
                      stroke={active ? "#d97706" : isIrregBeat ? "#dc2626" : "#0284c7"}
                      strokeWidth={active || isIrregBeat ? 2 : 1}
                      strokeDasharray={active || isIrregBeat ? undefined : "3 3"}
                      opacity={active || isIrregBeat ? 0.95 : 0.45}
                    />
                    <circle
                      cx={x}
                      cy={24}
                      r={active ? 5 : isIrregBeat ? 4.2 : 3.2}
                      fill={active ? "#d97706" : isIrregBeat ? "#dc2626" : "#0284c7"}
                    />
                  </g>
                );
              })}
            </svg>
          </div>

          {envelopeLevels.length > 0 && (
            <div className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2">
              <div className="text-[11px] text-slate-500 mb-1">
                Recorded Soundwave Envelope Profile (synced with Beat Replay)
              </div>
              <Soundwave
                variant="bars"
                color="primary"
                height={52}
                bars={64}
                levels={envelopeLevels}
                progress={replayProgress}
              />
            </div>
          )}

          {analysis.audioPlaybackUrl ? (
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
              <div className="space-y-0.5">
                <div className="text-xs font-medium text-slate-800">
                  Listen to filtered 20–200 Hz recording (stored in local browser memory only):
                </div>
                <div className="text-[11px] text-slate-500">
                  8000 Hz normalized PCM WAV · Use headphones/speaker or download locally.
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <audio
                  key={analysis.audioPlaybackUrl}
                  controls
                  preload="metadata"
                  src={analysis.audioPlaybackUrl}
                  className="h-10 w-full sm:w-64"
                />
                <a
                  href={analysis.audioPlaybackUrl}
                  download="pulsesense-heart-sound-20-200hz.wav"
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
                >
                  <Download className="h-3.5 w-3.5" />
                  WAV
                </a>
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
              Audio clip unavailable — record at least 0.5 seconds of microphone audio to enable filtered 20–200 Hz playback.
            </div>
          )}

          {/* Beat-to-beat interval chart */}
          {analysis.rrIntervalsMs.length > 0 && (
            <div className="space-y-2">
              <div className="flex justify-between text-xs text-slate-500">
                <span>Beat-to-Beat Intervals (S1–S1 spacing in ms)</span>
                <span>
                  Min {Math.min(...analysis.rrIntervalsMs)} ms · Max{" "}
                  {Math.max(...analysis.rrIntervalsMs)} ms
                </span>
              </div>
              <div className="flex items-end gap-1 h-20 rounded-xl border border-slate-200 bg-slate-50 p-2.5 overflow-x-auto">
                {analysis.rrIntervalsMs.map((ms, idx) => {
                  const pct = Math.min(100, Math.max(15, ((ms - 300) / 1100) * 100));
                  return (
                    <div
                      key={idx}
                      title={`Beat ${idx + 1}→${idx + 2}: ${ms} ms`}
                      className="flex-1 min-w-[10px] max-w-[26px] rounded-t bg-teal-600/80 hover:bg-amber-500 transition-colors"
                      style={{ height: `${pct}%` }}
                    />
                  );
                })}
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Scientific scope & transition to ECG */}
      <div className="rounded-xl border border-slate-200 bg-white/85 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <p className="text-xs text-slate-600 leading-relaxed">
          Microphone heart-sound recordings measure heart rate and beat-timing regularity only—never
          electrical ECG arrhythmia classes (N, S, V, F, Q).{" "}
          {analysis.status === "Possibly irregular, record an ECG" &&
            "Because spacing appeared irregular, consider recording or uploading a real ECG."}
        </p>
        <Button variant="outline" size="sm" onClick={onSwitchToManualEcg}>
          <Activity className="h-3.5 w-3.5" />
          Go to Manual ECG Input
        </Button>
      </div>
    </div>
  );
}
