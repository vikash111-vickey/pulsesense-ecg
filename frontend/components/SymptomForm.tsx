"use client";

import React from "react";
import { AlertTriangle, ChevronDown, ChevronUp } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { getDictionary } from "@/lib/i18n";
import type { SymptomFormState } from "@/lib/types";
import { cn } from "@/lib/utils";

const dict = getDictionary("en");

export const EMPTY_SYMPTOMS: SymptomFormState = {
  age: null,
  chest_pain: false,
  fainting: false,
  severe_breathlessness: false,
  palpitations: false,
  dizziness: false,
  fatigue: false,
  medicines: "",
  known_conditions: "",
  notes: "",
};

const SYMPTOM_CHECKBOXES: Array<{
  key: keyof Pick<
    SymptomFormState,
    | "chest_pain"
    | "fainting"
    | "severe_breathlessness"
    | "palpitations"
    | "dizziness"
    | "fatigue"
  >;
  label: string;
  redFlag?: boolean;
}> = [
  { key: "chest_pain", label: "Chest pain or pressure", redFlag: true },
  { key: "fainting", label: "Fainting / loss of consciousness", redFlag: true },
  { key: "severe_breathlessness", label: "Severe breathlessness", redFlag: true },
  { key: "palpitations", label: "Racing or fluttering heartbeat" },
  { key: "dizziness", label: "Lightheadedness / dizziness" },
  { key: "fatigue", label: "Unusual fatigue" },
];

export function hasUrgentSymptoms(s: SymptomFormState): boolean {
  return s.chest_pain || s.fainting || s.severe_breathlessness;
}

export function SymptomForm({
  value,
  onChange,
}: {
  value: SymptomFormState;
  onChange: (next: SymptomFormState) => void;
}) {
  const [open, setOpen] = React.useState(false);
  const urgent = hasUrgentSymptoms(value);

  return (
    <Card className={cn(urgent && "border-rose-500/60")}>
      <CardHeader className="pb-3">
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          className="flex w-full items-center justify-between text-left min-h-[44px]"
        >
          <div>
            <CardTitle className="text-base">{dict.symptoms.title}</CardTitle>
            <p className="text-xs text-slate-500 mt-1">{dict.symptoms.helper}</p>
          </div>
          {open ? <ChevronUp className="h-5 w-5 text-slate-500" /> : <ChevronDown className="h-5 w-5 text-slate-500" />}
        </button>
      </CardHeader>

      {urgent && (
        <div className="mx-5 mb-4 rounded-xl border border-rose-300 bg-rose-50 p-3.5 text-rose-950">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="h-5 w-5 text-rose-600 shrink-0 mt-0.5" />
            <div>
              <p className="text-sm font-semibold">{dict.symptoms.urgentTitle}</p>
              <p className="text-xs leading-relaxed text-rose-800 mt-0.5">
                {dict.symptoms.urgentBody}
              </p>
            </div>
          </div>
        </div>
      )}

      {open && (
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {SYMPTOM_CHECKBOXES.map((item) => {
              const checked = value[item.key];
              return (
                <label
                  key={item.key}
                  className={cn(
                    "flex items-center gap-3 rounded-xl border px-3.5 py-2.5 cursor-pointer min-h-[48px] transition-colors",
                    checked
                      ? item.redFlag
                        ? "border-rose-300 bg-rose-50 text-rose-900"
                        : "border-teal-300 bg-teal-50 text-teal-900"
                      : "border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300"
                  )}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(e) => onChange({ ...value, [item.key]: e.target.checked })}
                    className="h-4 w-4 accent-teal-600"
                  />
                  <span className="text-sm">{item.label}</span>
                </label>
              );
            })}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="space-y-1.5">
              <Label htmlFor="sym-age">Age</Label>
              <Input
                id="sym-age"
                type="number"
                min={1}
                max={120}
                placeholder="e.g. 42"
                value={value.age ?? ""}
                onChange={(e) =>
                  onChange({
                    ...value,
                    age: e.target.value ? Number(e.target.value) : null,
                  })
                }
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="sym-meds">Current Medicines</Label>
              <Input
                id="sym-meds"
                placeholder="e.g. Metoprolol"
                value={value.medicines}
                onChange={(e) => onChange({ ...value, medicines: e.target.value })}
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="sym-cond">Known Heart Conditions</Label>
              <Input
                id="sym-cond"
                placeholder="e.g. None / PACs"
                value={value.known_conditions}
                onChange={(e) => onChange({ ...value, known_conditions: e.target.value })}
              />
            </div>
          </div>
        </CardContent>
      )}
    </Card>
  );
}
