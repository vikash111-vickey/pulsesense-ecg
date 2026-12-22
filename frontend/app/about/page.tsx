"use client";

import React from "react";
import { Info, Lock, ShieldAlert } from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export default function AboutPage() {
  return (
    <AppShell tone="teal">
      <div className="page-enter space-y-5">
        <div>
          <h1 className="text-2xl font-bold text-[#1a1420] flex items-center gap-2">
            <Info className="h-6 w-6 text-teal-600" />
            About & Limitations
          </h1>
          <p className="text-sm text-[#5d5470] mt-1">
            PulseSense is an educational ECG arrhythmia screening prototype, not a medical device.
          </p>
        </div>

        <Card>
          <CardHeader>
            <CardTitle className="text-base flex items-center gap-2">
              <ShieldAlert className="h-5 w-5 text-rose-600" />
              Emergency & Clinical Limitations
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-slate-700 space-y-2 leading-relaxed">
            <p>
              If you experience <strong>chest pain, fainting, or severe breathlessness</strong>,
              call emergency services immediately (<strong>112 in India</strong>) regardless of any
              screening output shown by PulseSense.
            </p>
            <p>
              Even our best inter-patient models have modest recall on rare classes like{" "}
              <code>S</code> (supraventricular) and <code>F</code> (fusion) across unseen
              patients, and low-confidence predictions are intentionally surfaced as{" "}
              <code>Uncertain</code>.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base flex items-center gap-2">
              <Lock className="h-5 w-5 text-teal-600" />
              Privacy & On-Device Principles
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-slate-700 space-y-2 leading-relaxed">
            <p>
              • Consent is asked before saving any session summary to local SQLite history.
            </p>
            <p>
              • Raw microphone audio never leaves your device (only summary BPM/RMSSD metrics can
              optionally be saved).
            </p>
            <p>• You can wipe all stored sessions and symptom diary entries in History anytime.</p>
          </CardContent>
        </Card>
      </div>
    </AppShell>
  );
}
