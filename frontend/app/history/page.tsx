"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Download, History, ShieldAlert, Trash2, TrendingUp } from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { deleteAllHistory, deleteHistoryItem, downloadSessionPdf, fetchHistory } from "@/lib/api";
import type { HistorySummary, SymptomFormState } from "@/lib/types";

function summarizeSymptoms(sym: SymptomFormState | null): string {
  if (!sym) return "No symptom diary attached";
  const flags: string[] = [];
  if (sym.chest_pain) flags.push("Chest pain");
  if (sym.fainting) flags.push("Fainting");
  if (sym.severe_breathlessness) flags.push("Severe breathlessness");
  if (sym.palpitations) flags.push("Palpitations");
  if (sym.dizziness) flags.push("Dizziness");
  if (sym.fatigue) flags.push("Fatigue");
  const parts: string[] = [];
  if (sym.age) parts.push(`Age ${sym.age}`);
  parts.push(flags.length ? flags.join(", ") : "No active symptoms");
  if (sym.medicines) parts.push(`Meds: ${sym.medicines}`);
  if (sym.known_conditions) parts.push(`Conditions: ${sym.known_conditions}`);
  return parts.join(" · ");
}

export default function HistoryPage() {
  const [sessions, setSessions] = useState<HistorySummary[]>([]);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const res = await fetchHistory();
      setSessions(res.sessions);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const handleDeleteOne = async (id: string) => {
    await deleteHistoryItem(id);
    await load();
  };

  const handleDeleteAll = async () => {
    await deleteAllHistory();
    await load();
  };

  // Chronological order (oldest -> newest) for BPM & abnormal % trends
  const chrono = [...sessions].reverse();
  const bpmPoints = chrono.filter((s) => s.bpm !== null);
  const ecgPoints = chrono.filter((s) => s.mode === "ecg" && s.abnormal_pct !== null);

  const buildSvgPoints = (values: number[], minY: number, maxY: number) => {
    if (values.length < 2) return "";
    const span = Math.max(1, maxY - minY);
    return values
      .map((v, i) => {
        const x = 18 + (i / (values.length - 1)) * 324;
        const y = 84 - ((v - minY) / span) * 68;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };

  return (
    <AppShell tone="teal">
      <div className="page-enter space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-2xl font-bold text-[#1a1420] flex items-center gap-2">
              <History className="h-6 w-6 text-teal-600" />
              History, Trends &amp; Symptom Diary
            </h1>
            <p className="text-sm text-[#5d5470]">
              Stored locally in SQLite with your consent. Delete individual entries or wipe all data
              anytime.
            </p>
          </div>
          {sessions.length > 0 && (
            <Button variant="destructive" onClick={() => void handleDeleteAll()}>
              <Trash2 className="h-4 w-4" />
              Delete All Data
            </Button>
          )}
        </div>

        {/* Trends Charts */}
        {sessions.length >= 2 && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-sm flex items-center gap-2">
                  <TrendingUp className="h-4 w-4 text-teal-600" />
                  Heart Rate Trend (BPM across sessions)
                </CardTitle>
              </CardHeader>
              <CardContent>
                {bpmPoints.length >= 2 ? (
                  <svg viewBox="0 0 360 100" className="w-full h-28 rounded-xl bg-slate-50 border border-slate-200">
                    <polyline
                      fill="none"
                      stroke="#0f766e"
                      strokeWidth="2.2"
                      points={buildSvgPoints(
                        bpmPoints.map((p) => p.bpm ?? 70),
                        40,
                        160
                      )}
                    />
                    {bpmPoints.map((p, i) => {
                      const x = 18 + (i / (bpmPoints.length - 1)) * 324;
                      const y = 84 - (((p.bpm ?? 70) - 40) / 120) * 68;
                      return <circle key={p.id} cx={x} cy={y} r="3.5" fill="#0d9488" />;
                    })}
                  </svg>
                ) : (
                  <p className="text-xs text-slate-500 py-4">
                    Need at least 2 sessions with BPM readings to plot trend.
                  </p>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-sm flex items-center gap-2">
                  <TrendingUp className="h-4 w-4 text-rose-600" />
                  Abnormal ECG Beat % Trend (ECG Mode Only)
                </CardTitle>
              </CardHeader>
              <CardContent>
                {ecgPoints.length >= 2 ? (
                  <svg viewBox="0 0 360 100" className="w-full h-28 rounded-xl bg-slate-50 border border-slate-200">
                    <polyline
                      fill="none"
                      stroke="#e11d48"
                      strokeWidth="2.2"
                      points={buildSvgPoints(
                        ecgPoints.map((p) => p.abnormal_pct ?? 0),
                        0,
                        100
                      )}
                    />
                    {ecgPoints.map((p, i) => {
                      const x = 18 + (i / (ecgPoints.length - 1)) * 324;
                      const y = 84 - ((p.abnormal_pct ?? 0) / 100) * 68;
                      return <circle key={p.id} cx={x} cy={y} r="3.5" fill="#e11d48" />;
                    })}
                  </svg>
                ) : (
                  <p className="text-xs text-slate-500 py-4">
                    Need at least 2 ECG sessions to plot abnormal beat percentage trend.
                  </p>
                )}
              </CardContent>
            </Card>
          </div>
        )}

        {loading ? (
          <p className="text-sm text-slate-500">Loading history...</p>
        ) : sessions.length === 0 ? (
          <Card>
            <CardHeader>
              <CardTitle className="text-base">No saved sessions yet</CardTitle>
              <CardDescription>
                Analyze an ECG sample/file or complete a 30s Live Listen / Camera session to record
                trends and symptom diary notes here.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <Link href="/">
                <Button>Go to Screening</Button>
              </Link>
            </CardContent>
          </Card>
        ) : (
          <div className="space-y-3">
            {sessions.map((s) => (
              <Card key={s.id}>
                <CardContent className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-[#1a1420]">{s.status_label}</span>
                      <Badge className="border-slate-200 bg-slate-100 text-slate-700">
                        {s.mode === "ecg" ? "ECG" : s.mode === "live_listen" ? "Live Listen" : "Camera PPG"}
                      </Badge>
                      {s.is_demo && (
                        <Badge className="border-amber-200 bg-amber-100 text-amber-900">
                          Demo
                        </Badge>
                      )}
                      {s.urgent_warning && (
                        <Badge className="border-rose-200 bg-rose-100 text-rose-800">
                          <ShieldAlert className="h-3 w-3" /> 112 Warning
                        </Badge>
                      )}
                    </div>
                    <p className="text-xs text-slate-500">
                      {new Date(s.created_at).toLocaleString()} · {s.source_label} ·{" "}
                      {s.bpm !== null ? `${s.bpm} BPM` : `${s.beat_count ?? 0} beat(s)`}
                      {s.abnormal_pct !== null && ` · ${s.abnormal_pct}% abnormal`}
                    </p>
                    <p className="text-xs text-slate-700">{summarizeSymptoms(s.symptoms)}</p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {s.mode === "ecg" && (
                      <Link href={`/results?sessionId=${s.id}`}>
                        <Button size="sm" variant="secondary">
                          View Results
                        </Button>
                      </Link>
                    )}
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => downloadSessionPdf(s.id)}
                    >
                      <Download className="h-3.5 w-3.5" />
                      PDF
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      aria-label="Delete session"
                      onClick={() => void handleDeleteOne(s.id)}
                    >
                      <Trash2 className="h-3.5 w-3.5 text-rose-600" />
                    </Button>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        )}
      </div>
    </AppShell>
  );
}
