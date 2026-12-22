"use client";

import React, { useEffect, useState } from "react";
import { BarChart3, CheckCircle2 } from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { fetchModelComparison } from "@/lib/api";

interface ModelEvalMetrics {
  accuracy: number;
  macro_f1: number;
  macro_f1_major_classes: number;
  macro_roc_auc: number | null;
  ece: number;
  model_size_mb: number | null;
  inference_ms_per_beat: number | null;
}

interface ModelEntry {
  kind: string;
  temperature: number;
  uncertainty_threshold: number;
  val_metrics: ModelEvalMetrics;
  test_metrics: ModelEvalMetrics;
}

interface SplitSection {
  selected_by_val_macro_f1: string;
  selected_dl_by_val_macro_f1: string;
  models: Record<string, ModelEntry>;
}

interface AblationRow {
  strategy: string;
  epochs_ran: number;
  val_accuracy: number;
  val_macro_f1: number;
  val_macro_f1_major_classes: number;
  val_macro_roc_auc: number | null;
}

export default function ModelLabPage() {
  const [evalData, setEvalData] = useState<{
    imbalance_ablation?: { selected_strategy: string; rows: AblationRow[] };
    interpatient_ds1_ds2?: SplitSection;
    kaggle_split?: SplitSection;
  } | null>(null);
  const [limitation, setLimitation] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchModelComparison()
      .then((res) => {
        setEvalData(res.evaluation as typeof evalData);
        setLimitation(res.limitation_note);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load metrics."));
  }, []);

  return (
    <AppShell tone="teal">
      <div className="page-enter space-y-6">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold text-[#1a1420] flex items-center gap-2">
            <BarChart3 className="h-6 w-6 text-teal-600" />
            Model Lab — Measured Evaluation
          </h1>
          <p className="text-sm text-[#5d5470]">
            Real measured metrics from Phase 2 checkpoints. Models were selected strictly on
            validation patients (<code>DS1_VAL</code>), never test scores.
          </p>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
            {error}
          </div>
        )}

        {evalData?.imbalance_ablation && (
          <Card>
            <CardHeader>
              <CardTitle className="text-base">
                1. Imbalance Strategy Ablation (DS1 Validation Patients, Notebook CNN)
              </CardTitle>
              <CardDescription>
                Oversampling + waveform augmentation (noise, scaling, shifts) applied to training
                split only. Selected:{" "}
                <strong className="text-teal-700">
                  {evalData.imbalance_ablation.selected_strategy}
                </strong>
              </CardDescription>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-xs text-slate-500 border-b border-slate-200">
                  <tr>
                    <th className="py-2 pr-4">Strategy</th>
                    <th className="py-2 pr-4">Val Acc</th>
                    <th className="py-2 pr-4">Val Macro F1 (N,S,V,F)</th>
                    <th className="py-2 pr-4">Val Macro F1 (All 5)</th>
                    <th className="py-2">Val ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {evalData.imbalance_ablation.rows.map((r) => (
                    <tr key={r.strategy}>
                      <td className="py-2.5 pr-4 font-mono text-xs text-slate-800">
                        {r.strategy}
                      </td>
                      <td className="py-2.5 pr-4">{r.val_accuracy.toFixed(4)}</td>
                      <td className="py-2.5 pr-4 font-semibold text-teal-700">
                        {r.val_macro_f1_major_classes.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-4">{r.val_macro_f1.toFixed(4)}</td>
                      <td className="py-2.5">{(r.val_macro_roc_auc ?? 0).toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>
        )}

        {[
          {
            key: "interpatient_ds1_ds2" as const,
            title: "2. Inter-Patient Split (DS1 Train/Val → DS2 Unseen Test Patients)",
            subtitle:
              "Zero patient overlap between train/val and test. Classical ML uses wavelet + shape + stats + R-R interval features.",
          },
          {
            key: "kaggle_split" as const,
            title: "3. Kaggle Beat-Level Split (mitbih_train → mitbih_test)",
            subtitle:
              "Waveform-only features (no continuous R-R context). Beat-level splits overstate generalization across new patients.",
          },
        ].map((sec) => {
          const data = evalData?.[sec.key];
          if (!data) return null;
          return (
            <Card key={sec.key}>
              <CardHeader>
                <CardTitle className="text-base">{sec.title}</CardTitle>
                <CardDescription>{sec.subtitle}</CardDescription>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="text-xs text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="py-2 pr-3">Model</th>
                      <th className="py-2 pr-3">Val Macro F1</th>
                      <th className="py-2 pr-3">Test Acc</th>
                      <th className="py-2 pr-3">Test Macro F1 (Major)</th>
                      <th className="py-2 pr-3">Test ROC-AUC</th>
                      <th className="py-2 pr-3">ECE</th>
                      <th className="py-2 pr-3">Size (MB)</th>
                      <th className="py-2">ms/beat</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {Object.entries(data.models).map(([name, m]) => {
                      const isWinner = name === data.selected_by_val_macro_f1;
                      const isDlWinner = name === data.selected_dl_by_val_macro_f1;
                      return (
                        <tr key={name}>
                          <td className="py-2.5 pr-3 font-mono text-xs flex items-center gap-2 text-slate-800">
                            {name}
                            {isWinner && (
                              <Badge className="border-teal-200 bg-teal-50 text-teal-800">
                                <CheckCircle2 className="h-3 w-3" /> Selected
                              </Badge>
                            )}
                            {isDlWinner && (
                              <Badge className="border-amber-200 bg-amber-50 text-amber-800">
                                Grad-CAM DL
                              </Badge>
                            )}
                          </td>
                          <td className="py-2.5 pr-3">
                            {m.val_metrics.macro_f1_major_classes.toFixed(4)}
                          </td>
                          <td className="py-2.5 pr-3">{m.test_metrics.accuracy.toFixed(4)}</td>
                          <td className="py-2.5 pr-3 font-semibold text-teal-700">
                            {m.test_metrics.macro_f1_major_classes.toFixed(4)}
                          </td>
                          <td className="py-2.5 pr-3">
                            {(m.test_metrics.macro_roc_auc ?? 0).toFixed(4)}
                          </td>
                          <td className="py-2.5 pr-3">{m.test_metrics.ece.toFixed(4)}</td>
                          <td className="py-2.5 pr-3">
                            {(m.test_metrics.model_size_mb ?? 0).toFixed(2)}
                          </td>
                          <td className="py-2.5">
                            {(m.test_metrics.inference_ms_per_beat ?? 0).toFixed(4)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </CardContent>
            </Card>
          );
        })}

        {limitation && (
          <p className="text-xs text-slate-600 border border-slate-200 rounded-xl bg-white/80 p-3.5">
            {limitation}
          </p>
        )}
      </div>
    </AppShell>
  );
}
