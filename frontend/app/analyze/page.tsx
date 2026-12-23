"use client";

import React, { Suspense, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import {
  Activity,
  AlertCircle,
  FileUp,
  FlaskConical,
  Loader2,
  Upload,
} from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { EMPTY_SYMPTOMS, SymptomForm } from "@/components/SymptomForm";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  analyzeDemoBeats,
  analyzeEcgFiles,
  fetchSamples,
  mergeEcgFileSelection,
  saveLastResultToBrowser,
} from "@/lib/api";
import type {
  AamiClass,
  SampleBeatItem,
  SamplesResponse,
  SymptomFormState,
} from "@/lib/types";
import { cn } from "@/lib/utils";

function AnalyzeContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const initialTab = searchParams.get("tab") === "upload" ? "upload" : "demo";

  const [tab, setTab] = useState<"demo" | "upload">(initialTab);
  const [samplesData, setSamplesData] = useState<SamplesResponse | null>(null);
  const [selectedClass, setSelectedClass] = useState<AamiClass>("V");
  const [selectedSampleId, setSelectedSampleId] = useState<string>("");
  const [multiBeatDemo, setMultiBeatDemo] = useState(false);

  // File upload state
  const [files, setFiles] = useState<File[]>([]);
  const [fileHint, setFileHint] = useState<string | null>(null);
  const [samplingRate, setSamplingRate] = useState<string>("360");
  const [lead, setLead] = useState<string>("MLII");

  // Shared analysis options
  const [modelChoice, setModelChoice] = useState<"auto" | "interpatient" | "kaggle_dl">("auto");
  const [consentGiven, setConsentGiven] = useState<boolean>(true);
  const [saveToHistory, setSaveToHistory] = useState<boolean>(true);
  const [symptoms, setSymptoms] = useState<SymptomFormState>(EMPTY_SYMPTOMS);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchSamples()
      .then((res) => {
        setSamplesData(res);
        const first = res.samples.V?.[0] ?? res.samples.N?.[0];
        if (first) setSelectedSampleId(first.id);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Could not load sample library.");
      });
  }, []);

  const classSamples: SampleBeatItem[] = samplesData?.samples[selectedClass] ?? [];
  const activeSample =
    classSamples.find((s) => s.id === selectedSampleId) ?? classSamples[0] ?? null;

  const isWfdbPair =
    files.length === 2 &&
    files.some((f) => f.name.toLowerCase().endsWith(".dat")) &&
    files.some((f) => f.name.toLowerCase().endsWith(".hea"));

  const handleAnalyzeDemo = async () => {
    if (!samplesData || !activeSample) return;
    setError(null);
    setLoading(true);
    try {
      const beatsToSend = multiBeatDemo
        ? (["N", "S", "V", "F", "Q"] as AamiClass[])
            .map((c) => samplesData.samples[c]?.[0]?.beat)
            .filter((b): b is number[] => Array.isArray(b))
        : [activeSample.beat];

      const res = await analyzeDemoBeats({
        beats: beatsToSend,
        sourceLabel: multiBeatDemo
          ? "Demo 5-Class Strip (MIT-BIH Test)"
          : `Demo ${activeSample.label} (${activeSample.source})`,
        modelChoice,
        consentGiven,
        saveToHistory: saveToHistory && consentGiven,
        symptoms,
      });
      saveLastResultToBrowser(res);
      router.push(res.session_id ? `/results?sessionId=${res.session_id}` : "/results");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleAnalyzeFile = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (files.length === 0) {
      setError("Please select a .csv file or a WFDB (.dat + .hea) pair.");
      return;
    }

    const fsNum = Number(samplingRate);
    if (!isWfdbPair && (!Number.isFinite(fsNum) || fsNum < 50 || fsNum > 5000)) {
      setError("Enter a valid CSV sampling rate between 50 and 5000 Hz.");
      return;
    }

    setLoading(true);
    try {
      const res = await analyzeEcgFiles({
        files,
        samplingRate: isWfdbPair ? null : fsNum,
        lead: lead.trim() || "MLII",
        modelChoice,
        consentGiven,
        saveToHistory: saveToHistory && consentGiven,
        symptoms,
      });
      saveLastResultToBrowser(res);
      router.push(res.session_id ? `/results?sessionId=${res.session_id}` : "/results");
    } catch (err) {
      setError(err instanceof Error ? err.message : "File analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-enter space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-[#1a1420]">ECG Analysis</h1>
          <p className="text-sm text-[#5d5470]">
            Analyze real test-set Demo beats or upload your own CSV / WFDB (.dat + .hea) ECG recording.
          </p>
        </div>

        <div className="flex rounded-xl border border-slate-200 bg-slate-100/90 p-1">
          <button
            type="button"
            onClick={() => setTab("demo")}
            className={cn(
              "inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium min-h-[44px]",
              tab === "demo"
                ? "bg-white text-teal-800 font-semibold shadow-sm"
                : "text-slate-600 hover:text-slate-900"
            )}
          >
            <FlaskConical className="h-4 w-4" />
            Sample Library (Demo)
          </button>
          <button
            type="button"
            onClick={() => setTab("upload")}
            className={cn(
              "inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium min-h-[44px]",
              tab === "upload"
                ? "bg-white text-teal-800 font-semibold shadow-sm"
                : "text-slate-600 hover:text-slate-900"
            )}
          >
            <FileUp className="h-4 w-4" />
            Upload ECG File
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="h-5 w-5 text-rose-600 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {tab === "demo" ? (
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle>Sample Library (Real MIT-BIH Test Beats)</CardTitle>
                <CardDescription>
                  No hardware needed. Every beat below is a genuine held-out test beat labeled Demo.
                </CardDescription>
              </div>
              <Badge className="border-amber-200 bg-amber-100 text-amber-900">
                Demo Data
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-5">
            {/* Class selector */}
            <div className="grid grid-cols-5 gap-2">
              {(["N", "S", "V", "F", "Q"] as AamiClass[]).map((cls) => (
                <button
                  key={cls}
                  type="button"
                  onClick={() => {
                    setSelectedClass(cls);
                    const first = samplesData?.samples[cls]?.[0];
                    if (first) setSelectedSampleId(first.id);
                    setMultiBeatDemo(false);
                  }}
                  className={cn(
                    "rounded-xl border py-3 px-2 text-center min-h-[52px] transition-colors",
                    selectedClass === cls && !multiBeatDemo
                      ? "border-teal-500 bg-teal-50 text-teal-800 font-semibold"
                      : "border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300"
                  )}
                >
                  <div className="text-base font-bold">{cls}</div>
                  <div className="text-[11px] text-slate-500">
                    {samplesData?.samples[cls]?.length ?? 0} beats
                  </div>
                </button>
              ))}
            </div>

            {/* Individual sample buttons */}
            <div className="flex flex-wrap gap-2">
              {classSamples.map((s, idx) => (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => {
                    setSelectedSampleId(s.id);
                    setMultiBeatDemo(false);
                  }}
                  className={cn(
                    "rounded-lg border px-3 py-2 text-xs font-medium min-h-[40px]",
                    activeSample?.id === s.id && !multiBeatDemo
                      ? "border-teal-500 bg-teal-50 text-teal-800"
                      : "border-slate-200 bg-slate-50 text-slate-700"
                  )}
                >
                  Demo {s.label} #{idx + 1}
                </button>
              ))}
              <button
                type="button"
                onClick={() => setMultiBeatDemo(true)}
                className={cn(
                  "rounded-lg border px-3 py-2 text-xs font-medium min-h-[40px]",
                  multiBeatDemo
                    ? "border-amber-500 bg-amber-50 text-amber-900"
                    : "border-slate-200 bg-slate-50 text-slate-700"
                )}
              >
                All 5 Classes Together (Demo Strip)
              </button>
            </div>

            {/* Waveform preview of active sample */}
            {activeSample && !multiBeatDemo && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                <div className="flex justify-between text-xs text-slate-500 mb-1.5">
                  <span>
                    Preview: <strong>Demo {activeSample.label}</strong> ({activeSample.source})
                  </span>
                  <span>187 samples · 125 Hz</span>
                </div>
                <svg viewBox="0 0 748 110" className="w-full h-28">
                  <polyline
                    fill="none"
                    stroke="#0f766e"
                    strokeWidth="2"
                    points={activeSample.beat
                      .map((v, i) => {
                        const x = (i / 186) * 748;
                        const y = 98 - v * 84;
                        return `${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(" ")}
                  />
                </svg>
              </div>
            )}

            <Button
              size="lg"
              className="w-full sm:w-auto"
              disabled={loading || !activeSample}
              onClick={handleAnalyzeDemo}
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Activity className="h-4 w-4" />}
              Run ECG Classification & Grad-CAM
            </Button>
          </CardContent>
        </Card>
      ) : (
        <Card>
          <CardHeader>
            <CardTitle>Upload ECG File (.csv or WFDB .dat + .hea)</CardTitle>
            <CardDescription>
              Files are validated for size (max 150 MB), format, and sampling rate, then processed
              by the exact shared 125 Hz training pipeline.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleAnalyzeFile} className="space-y-4">
              <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50/90 p-5 text-center space-y-2">
                <Upload className="h-7 w-7 text-teal-600 mx-auto" />
                <Label htmlFor="ecg-file-input" className="block cursor-pointer text-sm text-slate-700">
                  Choose one <code>.csv</code> file or both <code>.dat</code> and <code>.hea</code> files
                </Label>
                <input
                  id="ecg-file-input"
                  type="file"
                  multiple
                  onChange={(e) => {
                    const incoming = Array.from(e.target.files ?? []);
                    const merged = mergeEcgFileSelection(files, incoming);
                    setFiles(merged.files);
                    setError(null);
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
                  className="block w-full text-xs text-slate-500 file:mr-4 file:rounded-lg file:border-0 file:bg-teal-100 file:px-4 file:py-2 file:text-xs file:font-semibold file:text-teal-800 hover:file:bg-teal-200"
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
                        setError(null);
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

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="space-y-1.5">
                  <Label htmlFor="fs-input">
                    Sampling Rate (Hz) {isWfdbPair && "(auto-read from .hea)"}
                  </Label>
                  <Input
                    id="fs-input"
                    type="number"
                    min={50}
                    max={5000}
                    disabled={isWfdbPair}
                    value={samplingRate}
                    onChange={(e) => setSamplingRate(e.target.value)}
                  />
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="lead-input">ECG Lead</Label>
                  <Input
                    id="lead-input"
                    value={lead}
                    onChange={(e) => setLead(e.target.value)}
                    placeholder="MLII"
                  />
                </div>
              </div>

              <Button type="submit" size="lg" disabled={loading || files.length === 0}>
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Activity className="h-4 w-4" />}
                Validate & Analyze ECG File
              </Button>
            </form>
          </CardContent>
        </Card>
      )}

      {/* Model choice & Privacy Consent */}
      <Card>
        <CardContent className="pt-5 space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 items-center">
            <div className="space-y-1.5">
              <Label htmlFor="model-select">Model Pipeline</Label>
              <select
                id="model-select"
                value={modelChoice}
                onChange={(e) =>
                  setModelChoice(e.target.value as "auto" | "interpatient" | "kaggle_dl")
                }
                className="flex min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
              >
                <option value="auto">Auto (Inter-patient for continuous ECG · Kaggle DL for isolated demo beat)</option>
                <option value="interpatient">Inter-patient DS1/DS2 (Patient-disjoint trained)</option>
                <option value="kaggle_dl">Kaggle Split CNN+BiLSTM+Attention</option>
              </select>
            </div>

            <div className="space-y-2 pt-2">
              <label className="flex items-center gap-2.5 text-sm text-slate-800 cursor-pointer">
                <input
                  type="checkbox"
                  checked={saveToHistory}
                  onChange={(e) => setSaveToHistory(e.target.checked)}
                  className="h-4 w-4 accent-teal-600"
                />
                Save screening summary to local SQLite history (enables PDF report)
              </label>
              {saveToHistory && (
                <label className="flex items-center gap-2.5 text-xs text-slate-600 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={consentGiven}
                    onChange={(e) => setConsentGiven(e.target.checked)}
                    className="h-4 w-4 accent-teal-600"
                  />
                  I consent to storing this session locally (you can delete all data anytime in History).
                </label>
              )}
            </div>
          </div>
        </CardContent>
      </Card>

      <SymptomForm value={symptoms} onChange={setSymptoms} />
    </div>
  );
}

export default function AnalyzePage() {
  return (
    <AppShell tone="teal">
      <Suspense fallback={<div className="text-sm text-slate-500 p-6">Loading ECG analyzer...</div>}>
        <AnalyzeContent />
      </Suspense>
    </AppShell>
  );
}
