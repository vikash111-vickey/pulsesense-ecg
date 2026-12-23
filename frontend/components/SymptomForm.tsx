"use client";

import React from "react";
import { CheckCircle2, ChevronDown, ChevronUp, HeartHandshake, RotateCcw, Save } from "lucide-react";
import { EmergencySosCard } from "@/components/EmergencySosCard";
import { Button } from "@/components/ui/button";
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
  onSave,
  savedMessage,
}: {
  value: SymptomFormState;
  onChange: (next: SymptomFormState) => void;
  onSave?: () => void;
  savedMessage?: string | null;
}) {
  const [open, setOpen] = React.useState(false);
  const [localSaved, setLocalSaved] = React.useState(false);
  const urgent = hasUrgentSymptoms(value);
  const activeCount = SYMPTOM_CHECKBOXES.filter((item) => value[item.key]).length;
  const hasDetails =
    activeCount > 0 ||
    value.age !== null ||
    value.medicines.trim().length > 0 ||
    value.known_conditions.trim().length > 0 ||
    value.notes.trim().length > 0;

  const urgentReasons: string[] = [];
  if (value.chest_pain) urgentReasons.push("Chest pain or pressure");
  if (value.fainting) urgentReasons.push("Fainting / loss of consciousness");
  if (value.severe_breathlessness) urgentReasons.push("Severe breathlessness");

  const guidancePoints: string[] = [];
  if (value.palpitations) {
    guidancePoints.push(
      "Racing / fluttering heartbeat: Sit down quietly, breathe slowly, avoid caffeine/energy drinks, and record a rhythm check or real ECG."
    );
  }
  if (value.dizziness) {
    guidancePoints.push(
      "Dizziness / lightheadedness: Sit or lie down right away to prevent falls and hydrate slowly."
    );
  }
  if (value.fatigue) {
    guidancePoints.push(
      "Unusual fatigue: Rest and avoid heavy exertion until you review these symptoms with a healthcare provider."
    );
  }
  if (value.medicines.trim()) {
    guidancePoints.push(
      `Current medicines (${value.medicines.trim()}): Do not stop or change prescribed doses without medical advice. Attached for your doctor PDF.`
    );
  }
  if (value.known_conditions.trim() || value.age !== null) {
    const profileParts = [
      value.age !== null ? `Age ${value.age}` : null,
      value.known_conditions.trim() ? `Conditions: ${value.known_conditions.trim()}` : null,
    ].filter(Boolean);
    guidancePoints.push(
      `Profile noted (${profileParts.join(" · ")}): Ready to include in your downloadable Doctor PDF report.`
    );
  }
  if (guidancePoints.length === 0 && value.notes.trim()) {
    guidancePoints.push(
      "Your symptom note is attached locally for your clinician summary and Doctor PDF report."
    );
  }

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
        <div className="mx-5 mb-4">
          <EmergencySosCard
            compact
            title="Urgent Symptom Alert — Call 112 (India)"
            reasons={urgentReasons}
          />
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

          <div className="space-y-1.5">
            <Label htmlFor="sym-notes">Notes (Optional)</Label>
            <Input
              id="sym-notes"
              placeholder="e.g. Felt palpitations after walking upstairs"
              value={value.notes}
              onChange={(e) => onChange({ ...value, notes: e.target.value })}
            />
          </div>

          {!urgent && guidancePoints.length > 0 && (
            <div className="rounded-xl border border-teal-200 bg-teal-50/75 p-3.5 space-y-2 text-teal-950">
              <div className="flex items-center gap-2 text-xs font-bold text-teal-900">
                <HeartHandshake className="h-4 w-4 text-teal-700" />
                Recommended Next Steps (Based on What You Selected)
              </div>
              <ul className="list-disc list-inside space-y-1 text-xs text-teal-900 leading-relaxed">
                {guidancePoints.map((pt, idx) => (
                  <li key={idx}>{pt}</li>
                ))}
              </ul>
              <p className="text-[11px] text-teal-800/90">
                Educational guidance only — record a real ECG below or consult a clinician if symptoms persist or worsen.
              </p>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-200">
            <div className="flex items-center gap-2 text-xs text-slate-600">
              {(savedMessage || localSaved) ? (
                <span className="inline-flex items-center gap-1.5 font-medium text-teal-800">
                  <CheckCircle2 className="h-4 w-4 text-teal-600" />
                  {savedMessage || "Saved locally · included in session & Doctor PDF"}
                </span>
              ) : (
                <span>
                  {hasDetails
                    ? "Entries attach automatically to your saved session & Doctor PDF."
                    : "Optional context for your Doctor PDF report."}
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {hasDetails && (
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    onChange({ ...EMPTY_SYMPTOMS });
                    setLocalSaved(false);
                  }}
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Clear
                </Button>
              )}
              <Button
                type="button"
                size="sm"
                variant="secondary"
                onClick={() => {
                  onSave?.();
                  setLocalSaved(true);
                  window.setTimeout(() => setLocalSaved(false), 3000);
                }}
              >
                <Save className="h-3.5 w-3.5" />
                Save &amp; Attach Diary
              </Button>
            </div>
          </div>
        </CardContent>
      )}
    </Card>
  );
}
