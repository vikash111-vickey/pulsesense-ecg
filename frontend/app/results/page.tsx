"use client";

import React, { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowLeft, Download, HeartPulse, Info } from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { EmergencySosCard } from "@/components/EmergencySosCard";
import { ResultsPanel } from "@/components/ResultsPanel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { downloadSessionPdf, fetchHistoryItem, loadLastResultFromBrowser } from "@/lib/api";
import type { EcgAnalysisResult, StatusTone, SymptomFormState } from "@/lib/types";

interface SavedRhythmPayload {
  status?: string;
  bpm?: number | null;
  rmssd_ms?: number | null;
  irregularity_score?: number | null;
  signal_quality?: number;
  duration_seconds?: number;
  beat_timestamps_s?: number[];
  scientific_note?: string;
  symptom_urgency?: { urgent_warning: boolean; triggered_symptoms: string[]; message: string | null };
}

function ResultsContent() {
  const searchParams = useSearchParams();
  const sessionId = searchParams.get("sessionId");

  const [result, setResult] = useState<EcgAnalysisResult | null>(null);
  const [rhythmSession, setRhythmSession] = useState<{
    id: string;
    mode: string;
    created_at: string;
    symptoms: SymptomFormState | null;
    urgent_warning: boolean;
    payload: SavedRhythmPayload;
  } | null>(null);
  const [beatNonce, setBeatNonce] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      try {
        if (sessionId) {
          const item = await fetchHistoryItem(sessionId);
          if (!active) return;
          if (item.mode === "ecg") {
            const payload = item.payload;
            payload.session_id = item.id;
            setResult(payload);
            setRhythmSession(null);
          } else {
            setRhythmSession({
              id: item.id,
              mode: item.mode,
              created_at: item.created_at,
              symptoms: item.symptoms,
              urgent_warning: item.urgent_warning,
              payload: item.payload as unknown as SavedRhythmPayload,
            });
            setResult(null);
          }
        } else {
          const cached = loadLastResultFromBrowser();
          if (active) setResult(cached);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Could not load results.");
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, [sessionId]);

  if (loading) {
    return (
      <AppShell>
        <div className="p-8 text-sm text-slate-500">Loading screening results...</div>
      </AppShell>
    );
  }

  if (rhythmSession) {
    const p = rhythmSession.payload;
    const st = p.status ?? "Could not read";
    const tone: StatusTone =
      st === "Possibly irregular, record an ECG"
        ? "red"
        : st === "Regular"
          ? "teal"
          : "amber";
    const urgent = Boolean(rhythmSession.urgent_warning || p.symptom_urgency?.urgent_warning);
    const simpleMsg =
      st === "Regular"
        ? `Steady beat timing observed around ${p.bpm ?? "—"} BPM. Microphone/camera checks measure rhythm timing only, never electrical ECG waves.`
        : st === "Possibly irregular, record an ECG"
          ? `Noticeable spacing irregularity detected (average ${p.bpm ?? "—"} BPM). Record or upload a real ECG in Manual ECG Input to classify beats.`
          : "Not enough clean 30-second signal was captured for a reliable rhythm verdict. Retry in a quiet room or bright light.";

    return (
      <AppShell tone={tone}>
        <div className="page-enter space-y-5">
          <div className="flex flex-wrap justify-between items-center gap-2">
            <h1 className="text-xl font-bold text-[#1a1420]">
              Saved {rhythmSession.mode === "camera_ppg" ? "Camera Pulse" : "Live Listen"} Screening
            </h1>
            <div className="flex gap-2">
              <Button variant="secondary" size="sm" onClick={() => downloadSessionPdf(rhythmSession.id)}>
                <Download className="h-4 w-4" />
                Download PDF
              </Button>
              <Link href="/">
                <Button variant="outline" size="sm">
                  <ArrowLeft className="h-4 w-4" />
                  New Screening
                </Button>
              </Link>
            </div>
          </div>

          {urgent && (
            <EmergencySosCard
              title="URGENT WARNING — CALL 112 (INDIA)"
              reasons={["Red-flag symptoms recorded during this screening"]}
            />
          )}

          <Card>
            <CardHeader>
              <div className="flex flex-wrap items-center gap-2">
                <CardTitle>{st}</CardTitle>
                <Badge className="border-sky-200 bg-sky-100 text-sky-900">
                  {rhythmSession.mode === "camera_ppg" ? "Camera PPG · Rhythm Only" : "Heart Sound · Rhythm Only"}
                </Badge>
              </div>
              <CardDescription>
                Recorded {new Date(rhythmSession.created_at).toLocaleString()} · Duration {p.duration_seconds ?? "—"}s
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 flex items-start gap-2.5 text-xs text-slate-700 leading-relaxed">
                <Info className="h-4 w-4 text-teal-600 shrink-0 mt-0.5" />
                <span>{simpleMsg}</span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-xs text-slate-500">Heart Rate</div>
                  <div className="text-xl font-bold flex items-center justify-center gap-1.5 text-[#1a1420]">
                    <HeartPulse className="h-4 w-4 text-teal-600" />
                    {p.bpm ? `${p.bpm} BPM` : "—"}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-xs text-slate-500">RMSSD</div>
                  <div className="text-xl font-bold text-[#1a1420]">
                    {p.rmssd_ms !== null && p.rmssd_ms !== undefined ? `${p.rmssd_ms} ms` : "—"}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-xs text-slate-500">Irregularity</div>
                  <div className="text-xl font-bold text-[#1a1420]">
                    {p.irregularity_score !== null && p.irregularity_score !== undefined
                      ? p.irregularity_score.toFixed(2)
                      : "—"}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <div className="text-xs text-slate-500">Signal Quality</div>
                  <div className="text-xl font-bold text-[#1a1420]">
                    {p.signal_quality !== undefined ? `${Math.round(p.signal_quality * 100)}%` : "—"}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      </AppShell>
    );
  }

  if (error || !result) {
    return (
      <AppShell>
        <Card className="max-w-xl mx-auto">
          <CardHeader>
            <CardTitle>No Screening Result Selected</CardTitle>
            <CardDescription>
              {error ?? "Run Manual Input or Live Record from the main screen first."}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Link href="/">
              <Button>
                <ArrowLeft className="h-4 w-4" />
                Back to PulseSense
              </Button>
            </Link>
          </CardContent>
        </Card>
      </AppShell>
    );
  }

  return (
    <AppShell tone={result.status_tone} beatNonce={beatNonce}>
      <div className="page-enter space-y-4">
        <div className="flex justify-between items-center">
          <h1 className="text-xl font-bold text-[#1a1420]">Saved ECG Analysis</h1>
          <Link href="/">
            <Button variant="outline" size="sm">
              <ArrowLeft className="h-4 w-4" />
              New Screening
            </Button>
          </Link>
        </div>
        <ResultsPanel result={result} onBeatPulse={() => setBeatNonce((n) => n + 1)} />
      </div>
    </AppShell>
  );
}

export default function ResultsPage() {
  return (
    <Suspense fallback={<div className="p-8 text-sm text-slate-400">Loading results...</div>}>
      <ResultsContent />
    </Suspense>
  );
}
