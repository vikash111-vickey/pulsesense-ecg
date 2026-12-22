"use client";

import React from "react";
import { BookOpen } from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { getDictionary } from "@/lib/i18n";

const dict = getDictionary("en");

export default function LearnPage() {
  return (
    <AppShell tone="teal">
      <div className="page-enter space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-[#1a1420] flex items-center gap-2">
            <BookOpen className="h-6 w-6 text-teal-600" />
            Learn: Heartbeat Classes & ECG Basics
          </h1>
          <p className="text-sm text-[#5d5470] mt-1">
            Plain-language guide to the 5 AAMI EC57 heartbeat categories used in PulseSense.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {(["N", "S", "V", "F", "Q"] as const).map((cls) => (
            <Card key={cls}>
              <CardHeader>
                <CardTitle className="text-base text-teal-700">
                  {dict.classes[cls].title}
                </CardTitle>
                <CardDescription>{dict.classes[cls].summary}</CardDescription>
              </CardHeader>
              <CardContent className="text-sm text-slate-700 leading-relaxed">
                {cls === "N" &&
                  "Normal sinus beats plus certain baseline conduction variants grouped by AAMI. Consistent spacing (R-R intervals) and narrow QRS complexes are typical."}
                {cls === "S" &&
                  "Supraventricular ectopic beats fire earlier than expected from the atria. Their QRS shape often looks nearly identical to N, which is why R-R timing features help detect them."}
                {cls === "V" &&
                  "Ventricular ectopic beats originate in the lower chambers and typically show a wider, taller, or inverted QRS complex followed by a compensatory pause."}
                {cls === "F" &&
                  "Fusion beats are rare hybrid waveforms created when a normal beat and a ventricular beat depolarize the ventricles together."}
                {cls === "Q" &&
                  "Unclassifiable beats or artificial pacemaker spikes. In the MIT-BIH dataset, nearly all Q beats come from paced recordings."}
              </CardContent>
            </Card>
          ))}
        </div>

        <Card className="border-amber-200 bg-amber-50/60">
          <CardHeader>
            <CardTitle className="text-base text-amber-800">
              What PulseSense Does NOT Detect
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-amber-950 space-y-2 leading-relaxed">
            <p>
              • <strong>Not heart attacks (myocardial infarction)</strong> or ischemia — single-beat
              125 Hz morphology is not diagnostic for acute coronary syndromes.
            </p>
            <p>
              • <strong>Not atrial fibrillation (AFib)</strong> — AFib is a rhythm-level diagnosis
              not included in the 5 AAMI classes (N, S, V, F, Q).
            </p>
            <p>
              • <strong>Phone microphone & camera modes</strong> record heart sounds or pulse
              waves, NEVER ECG, and can only estimate heart rate and regularity.
            </p>
          </CardContent>
        </Card>
      </div>
    </AppShell>
  );
}
