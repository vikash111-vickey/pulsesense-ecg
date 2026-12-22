"use client";

import React, { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowLeft } from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { ResultsPanel } from "@/components/ResultsPanel";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { fetchHistoryItem, loadLastResultFromBrowser } from "@/lib/api";
import type { EcgAnalysisResult } from "@/lib/types";

function ResultsContent() {
  const searchParams = useSearchParams();
  const sessionId = searchParams.get("sessionId");

  const [result, setResult] = useState<EcgAnalysisResult | null>(null);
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
          if (active) {
            const payload = item.payload;
            payload.session_id = item.id;
            setResult(payload);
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
        <div className="p-8 text-sm text-slate-500">Loading ECG analysis results...</div>
      </AppShell>
    );
  }

  if (error || !result) {
    return (
      <AppShell>
        <Card className="max-w-xl mx-auto">
          <CardHeader>
            <CardTitle>No ECG Result Selected</CardTitle>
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
