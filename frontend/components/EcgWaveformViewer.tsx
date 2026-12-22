"use client";

import React, { useEffect, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { AAMI_CLASS_COLORS, type AnalyzedBeat } from "@/lib/types";
import { cn } from "@/lib/utils";

/**
 * Interactive continuous ECG timeline with beat markers, Beat Replay scrubber,
 * and 1D Grad-CAM waveform heatmap overlay for any tapped beat.
 */
export function EcgWaveformViewer({
  waveformPreview,
  beats,
  selectedIndex,
  onSelectBeat,
  onReplayBeatPulse,
}: {
  waveformPreview: number[];
  beats: AnalyzedBeat[];
  selectedIndex: number;
  onSelectBeat: (idx: number) => void;
  onReplayBeatPulse?: () => void;
}) {
  const [isPlaying, setIsPlaying] = useState(false);

  const onPulseRef = React.useRef(onReplayBeatPulse);
  onPulseRef.current = onReplayBeatPulse;

  useEffect(() => {
    if (!isPlaying || beats.length === 0) return;
    const timer = window.setInterval(() => {
      onPulseRef.current?.();
      onSelectBeat((selectedIndex + 1) % beats.length);
    }, 750);
    return () => window.clearInterval(timer);
  }, [isPlaying, selectedIndex, beats.length, onSelectBeat]);

  const selectedBeat = beats[selectedIndex] ?? beats[0];

  // If preview only holds 1 demo beat while multiple beats were analyzed, stitch all beats so every problem beat is visible on the main graph
  const continuousWave =
    waveformPreview.length <= 200 && beats.length > 1
      ? beats.flatMap((b) => b.waveform)
      : waveformPreview;

  // Build SVG polyline for continuous 125 Hz preview (up to 1500 samples = 12 s)
  const previewSlice = continuousWave.slice(0, 1500);
  const pMin = previewSlice.length ? Math.min(...previewSlice) : 0;
  const pMax = previewSlice.length ? Math.max(...previewSlice) : 1;
  const pSpan = Math.max(1e-5, pMax - pMin);
  const svgW = 860;
  const svgH = 186;
  const padTop = 36;
  const padBot = 20;
  const plotH = svgH - padTop - padBot;

  const toXY = (v: number, i: number, len: number) => {
    const x = (i / Math.max(1, len - 1)) * svgW;
    const y = svgH - padBot - ((v - pMin) / pSpan) * plotH;
    return [x, y] as const;
  };

  const previewPath = previewSlice
    .map((v, i) => {
      const [x, y] = toXY(v, i, previewSlice.length);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const problemBeats = beats.filter(
    (b) => b.predicted_class !== "N" && b.r_peak_sample_125hz < previewSlice.length
  );

  return (
    <div className="space-y-5">
      {/* Continuous ECG preview + Beat Replay controls */}
      <div className="rounded-2xl border border-[#997E67]/30 bg-[#FFF8F2]/92 p-4 space-y-3 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h4 className="text-sm font-semibold text-[#3D2918]">
              ECG Analysis Graph — Problem Regions Highlighted (125 Hz)
            </h4>
            <p className="text-xs text-[#664930]">
              {problemBeats.length > 0
                ? `${problemBeats.length} non-normal/uncertain beat(s) shaded in red/amber directly on the waveform. Tap any highlighted beat to inspect.`
                : "All detected beats follow normal (N) waveform shape—no abnormal beat zones highlighted."}
            </p>
          </div>
          {beats.length > 1 && (
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="secondary"
                onClick={() => setIsPlaying((p) => !p)}
              >
                {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                {isPlaying ? "Pause Replay" : "Beat Replay"}
              </Button>
              <Button
                size="sm"
                variant="ghost"
                onClick={() => {
                  setIsPlaying(false);
                  onSelectBeat(0);
                }}
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </Button>
            </div>
          )}
        </div>

        <div className="overflow-x-auto">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="w-full min-w-[560px] h-48 rounded-xl bg-white border border-[#997E67]/25"
          >
            {/* Subtle ECG grid */}
            {[50, 86, 122, 158].map((y) => (
              <line
                key={y}
                x1={0}
                y1={y}
                x2={svgW}
                y2={y}
                stroke="#f1e9df"
                strokeWidth="1"
              />
            ))}

            {/* Shaded Problem Zones directly behind non-Normal beats */}
            {problemBeats.map((b) => {
              const winStart = Math.max(0, b.r_peak_sample_125hz - 18);
              const winEnd = Math.min(previewSlice.length - 1, b.r_peak_sample_125hz + 65);
              const x1 = (winStart / Math.max(1, previewSlice.length - 1)) * svgW;
              const x2 = (winEnd / Math.max(1, previewSlice.length - 1)) * svgW;
              const isUnc = b.predicted_class === "Uncertain";
              return (
                <rect
                  key={`zone-${b.index}`}
                  x={x1}
                  y={padTop - 4}
                  width={Math.max(10, x2 - x1)}
                  height={plotH + 10}
                  rx={4}
                  fill={isUnc ? "rgba(217, 119, 6, 0.14)" : "rgba(220, 38, 38, 0.13)"}
                  stroke={isUnc ? "rgba(217, 119, 6, 0.4)" : "rgba(220, 38, 38, 0.4)"}
                  strokeWidth={1}
                  className="cursor-pointer"
                  onClick={() => onSelectBeat(b.index)}
                />
              );
            })}

            {/* Normal baseline ECG trace */}
            {previewPath && (
              <polyline
                fill="none"
                stroke="#0f766e"
                strokeWidth="1.9"
                points={previewPath}
              />
            )}

            {/* Overdraw problem waveform segments in bright red/amber directly on trace */}
            {problemBeats.map((b) => {
              const winStart = Math.max(0, b.r_peak_sample_125hz - 14);
              const winEnd = Math.min(previewSlice.length - 1, b.r_peak_sample_125hz + 62);
              const pts: string[] = [];
              for (let idx = winStart; idx <= winEnd; idx++) {
                const [x, y] = toXY(previewSlice[idx], idx, previewSlice.length);
                pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
              }
              if (pts.length < 2) return null;
              const col = AAMI_CLASS_COLORS[b.predicted_class].stroke;
              return (
                <polyline
                  key={`seg-${b.index}`}
                  fill="none"
                  stroke={col}
                  strokeWidth="2.8"
                  points={pts.join(" ")}
                  className="cursor-pointer"
                  onClick={() => onSelectBeat(b.index)}
                />
              );
            })}

            {/* Beat markers & Problem Callouts */}
            {beats
              .filter((b) => b.r_peak_sample_125hz < previewSlice.length)
              .map((b) => {
                const x =
                  (b.r_peak_sample_125hz / Math.max(1, previewSlice.length - 1)) * svgW;
                const col = AAMI_CLASS_COLORS[b.predicted_class].stroke;
                const active = b.index === selectedIndex;
                const isProblem = b.predicted_class !== "N";
                return (
                  <g
                    key={b.index}
                    className="cursor-pointer"
                    onClick={() => onSelectBeat(b.index)}
                  >
                    <line
                      x1={x}
                      y1={padTop - 8}
                      x2={x}
                      y2={svgH - 8}
                      stroke={col}
                      strokeWidth={active ? 2.2 : isProblem ? 1.5 : 1}
                      strokeDasharray={active || isProblem ? undefined : "3 3"}
                      opacity={active ? 0.95 : isProblem ? 0.85 : 0.45}
                    />
                    <circle cx={x} cy={20} r={active ? 6 : 4.2} fill={col} />
                    {isProblem ? (
                      <g transform={`translate(${Math.min(svgW - 44, Math.max(44, x))}, 11)`}>
                        <rect
                          x={-36}
                          y={-9}
                          width={72}
                          height={15}
                          rx={7}
                          fill={col}
                        />
                        <text
                          x={0}
                          y={2}
                          textAnchor="middle"
                          fill="#ffffff"
                          fontSize="9.5"
                          fontWeight="bold"
                        >
                          {b.predicted_class} · {Math.round(b.confidence * 100)}%
                        </text>
                      </g>
                    ) : (
                      <text
                        x={x}
                        y={12}
                        textAnchor="middle"
                        fill={col}
                        fontSize="9.5"
                        fontWeight="bold"
                      >
                        N
                      </text>
                    )}
                  </g>
                );
              })}
          </svg>
        </div>

        {/* Scrollable beat pill strip */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
          {beats.slice(0, 120).map((b) => {
            const active = b.index === selectedIndex;
            return (
              <button
                key={b.index}
                type="button"
                onClick={() => onSelectBeat(b.index)}
                className={cn(
                  "shrink-0 rounded-lg border px-2.5 py-1.5 text-xs font-medium min-h-[38px] transition-all",
                  AAMI_CLASS_COLORS[b.predicted_class].badge,
                  active && "ring-2 ring-slate-900/40 scale-[1.03]"
                )}
              >
                #{b.index + 1} · {b.predicted_class} ({Math.round(b.confidence * 100)}%)
              </button>
            );
          })}
        </div>
      </div>

      {/* Selected beat + 1D Grad-CAM importance overlay */}
      {selectedBeat && (
        <div className="rounded-2xl border border-slate-200 bg-white/90 p-4 space-y-4 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <Badge className={AAMI_CLASS_COLORS[selectedBeat.predicted_class].badge}>
                Beat #{selectedBeat.index + 1}: {selectedBeat.predicted_class}
              </Badge>
              <span className="text-sm text-slate-700">
                Calibrated confidence:{" "}
                <strong>{(selectedBeat.confidence * 100).toFixed(1)}%</strong>
              </span>
              {selectedBeat.is_uncertain && (
                <span className="text-xs text-amber-700">
                  (Below uncertainty threshold — top candidate: {selectedBeat.top_class})
                </span>
              )}
            </div>
            <span className="text-xs text-slate-500">
              Time: {selectedBeat.time_s.toFixed(2)}s · 187 samples @ 125 Hz
            </span>
          </div>

          <GradCamBeatChart beat={selectedBeat} />

          <p className="text-sm text-slate-700 leading-relaxed">
            {selectedBeat.explanation}
          </p>

          <div className="grid grid-cols-5 gap-2">
            {(["N", "S", "V", "F", "Q"] as const).map((cls) => (
              <div
                key={cls}
                className="rounded-xl border border-slate-200 bg-slate-50 p-2 text-center"
              >
                <div className={cn("text-xs font-semibold", AAMI_CLASS_COLORS[cls].text)}>
                  {cls}
                </div>
                <div className="text-sm font-mono text-slate-800 mt-0.5">
                  {((selectedBeat.probabilities[cls] ?? 0) * 100).toFixed(1)}%
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function GradCamBeatChart({ beat }: { beat: AnalyzedBeat }) {
  const w = 748;
  const h = 176;
  const vals = beat.waveform;
  const cam = beat.gradcam;

  const linePts = vals
    .map((v, i) => {
      const x = (i / Math.max(1, vals.length - 1)) * w;
      const y = h - 20 - v * (h - 46);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  // Find peak Grad-CAM problem region (>= 0.45 attention) to annotate directly on the beat graph
  let focusStart = -1;
  let focusEnd = -1;
  let peakIdx = -1;
  let peakVal = 0;
  if (cam && cam.length === vals.length) {
    for (let i = 0; i < cam.length; i++) {
      if (cam[i] > peakVal) {
        peakVal = cam[i];
        peakIdx = i;
      }
      if (cam[i] >= 0.45) {
        if (focusStart === -1) focusStart = i;
        focusEnd = i;
      }
    }
  }
  const hasFocus = peakIdx >= 0 && peakVal >= 0.35;
  const startMs = focusStart >= 0 ? Math.round((focusStart / 125) * 1000) : 0;
  const endMs = focusEnd >= 0 ? Math.round((focusEnd / 125) * 1000) : 0;
  const isAbnormal = beat.predicted_class !== "N";

  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#664930]">
        <span>
          Single Beat Waveform (187 samples @ 125 Hz) ·{" "}
          <strong>
            {hasFocus
              ? isAbnormal
                ? `Problem focus highlighted at ${startMs}–${endMs} ms`
                : `Normal reference focus at ${startMs}–${endMs} ms`
              : "Full beat inspected"}
          </strong>
        </span>
        <span className="flex items-center gap-2">
          <span className="inline-block h-2.5 w-2.5 rounded-sm bg-rose-500/45" />
          Model attention zone
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-44 rounded-xl bg-white border border-[#997E67]/25"
      >
        {cam &&
          cam.map((score, i) => {
            if (score < 0.08) return null;
            const x = (i / vals.length) * w;
            const bw = w / vals.length + 0.6;
            const color = isAbnormal
              ? `rgba(220, 38, 38, ${(score * 0.36).toFixed(3)})`
              : `rgba(245, 158, 11, ${(score * 0.32).toFixed(3)})`;
            return (
              <rect
                key={i}
                x={x}
                y={0}
                width={bw}
                height={h}
                fill={color}
              />
            );
          })}
        <polyline
          fill="none"
          stroke={AAMI_CLASS_COLORS[beat.predicted_class].stroke}
          strokeWidth="2.4"
          points={linePts}
        />
        {hasFocus && (
          <g>
            {(() => {
              const px = (peakIdx / Math.max(1, vals.length - 1)) * w;
              const py = h - 20 - (vals[peakIdx] ?? 0.5) * (h - 46);
              const badgeX = Math.min(w - 86, Math.max(86, px));
              return (
                <>
                  <circle
                    cx={px}
                    cy={py}
                    r={5.5}
                    fill={isAbnormal ? "#dc2626" : "#d97706"}
                    stroke="#ffffff"
                    strokeWidth={1.5}
                  />
                  <rect
                    x={badgeX - 82}
                    y={6}
                    width={164}
                    height={18}
                    rx={9}
                    fill={isAbnormal ? "#dc2626" : "#b45309"}
                  />
                  <text
                    x={badgeX}
                    y={18}
                    textAnchor="middle"
                    fill="#ffffff"
                    fontSize="10"
                    fontWeight="bold"
                  >
                    {isAbnormal
                      ? `Problem Focus (${startMs}–${endMs} ms)`
                      : `QRS/Wave Focus (${startMs}–${endMs} ms)`}
                  </text>
                </>
              );
            })()}
          </g>
        )}
      </svg>
    </div>
  );
}
