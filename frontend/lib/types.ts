export type AamiClass = "N" | "S" | "V" | "F" | "Q";
export type PredictedLabel = AamiClass | "Uncertain";
export type StatusTone = "teal" | "amber" | "red";

export interface ClassExplanation {
  name: string;
  short: string;
  plain_language: string;
  severity: "normal" | "abnormal" | "uncertain";
}

export interface SymptomFormState {
  age: number | null;
  chest_pain: boolean;
  fainting: boolean;
  severe_breathlessness: boolean;
  palpitations: boolean;
  dizziness: boolean;
  fatigue: boolean;
  medicines: string;
  known_conditions: string;
  notes: string;
}

export interface SymptomUrgency {
  urgent_warning: boolean;
  triggered_symptoms: string[];
  message: string | null;
}

export interface AnalyzedBeat {
  index: number;
  r_peak_sample_125hz: number;
  time_s: number;
  predicted_class: PredictedLabel;
  top_class: AamiClass;
  confidence: number;
  is_uncertain: boolean;
  probabilities: Record<AamiClass, number>;
  waveform: number[];
  gradcam: number[] | null;
  explanation: string;
}

export interface EcgAnalysisResult {
  mode: "ecg";
  session_id: string | null;
  source_label: string;
  is_demo: boolean;
  lead: string;
  sampling_rate_hz: number;
  processed_fs_hz: number;
  duration_seconds: number;
  beat_count: number;
  bpm: number | null;
  overall_status: string;
  status_tone: StatusTone;
  abnormal_beat_count: number;
  abnormal_percentage: number;
  uncertain_count: number;
  class_counts: Record<PredictedLabel, number>;
  model_used: string | null;
  temperature?: number;
  uncertainty_threshold?: number;
  waveform_preview_125hz: number[];
  beats: AnalyzedBeat[];
  class_explanations: Record<AamiClass, ClassExplanation>;
  limitation_note: string;
  symptom_urgency?: SymptomUrgency;
  available_leads?: string[];
}

export interface SampleBeatItem {
  id: string;
  label: AamiClass;
  source: string;
  is_demo: boolean;
  fs_hz: number;
  beat: number[];
}

export interface SamplesResponse {
  is_demo: boolean;
  demo_label: string;
  samples: Record<AamiClass, SampleBeatItem[]>;
  class_explanations: Record<AamiClass, ClassExplanation>;
  limitation_note: string;
}

export interface HistorySummary {
  id: string;
  created_at: string;
  mode: string;
  source_label: string;
  is_demo: boolean;
  status_label: string;
  bpm: number | null;
  abnormal_pct: number | null;
  beat_count: number | null;
  urgent_warning: boolean;
  symptoms: SymptomFormState | null;
}

export const AAMI_CLASS_COLORS: Record<PredictedLabel, { badge: string; stroke: string; text: string }> = {
  N: {
    badge: "bg-teal-50 text-teal-800 border-teal-200",
    stroke: "#0f766e",
    text: "text-teal-700",
  },
  S: {
    badge: "bg-amber-50 text-amber-800 border-amber-200",
    stroke: "#d97706",
    text: "text-amber-700",
  },
  V: {
    badge: "bg-rose-50 text-rose-800 border-rose-200",
    stroke: "#dc2626",
    text: "text-rose-700",
  },
  F: {
    badge: "bg-orange-50 text-orange-800 border-orange-200",
    stroke: "#ea580c",
    text: "text-orange-700",
  },
  Q: {
    badge: "bg-violet-50 text-violet-800 border-violet-200",
    stroke: "#7c3aed",
    text: "text-violet-700",
  },
  Uncertain: {
    badge: "bg-amber-50 text-amber-800 border-amber-200",
    stroke: "#d97706",
    text: "text-amber-700",
  },
};
