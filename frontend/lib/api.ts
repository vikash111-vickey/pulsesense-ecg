import type {
  EcgAnalysisResult,
  HistorySummary,
  SamplesResponse,
  SymptomFormState,
} from "./types";
import {
  analyzeEcgFilesOffline,
  analyzePresegmentedBeatsOffline,
  evaluateSymptomUrgencyOffline,
  loadOfflineEvaluation,
  loadOfflineSamples,
} from "./offlineInference";
import {
  deleteAllOfflineHistory,
  deleteOfflineHistoryItem,
  downloadOfflineSessionPdf,
  getOfflineHistoryItem,
  listOfflineHistory,
  saveOfflineEcgSession,
  saveOfflineRhythmSession,
} from "./offlineStorage";

const LAST_RESULT_KEY = "pulsesense_last_ecg_result_v1";

export function isOfflineStandaloneMode(): boolean {
  if (process.env.NEXT_PUBLIC_OFFLINE_STANDALONE === "1") return true;
  if (typeof navigator !== "undefined" && !navigator.onLine) return true;
  return false;
}

export function saveLastResultToBrowser(result: EcgAnalysisResult): void {
  if (typeof window === "undefined") return;
  try {
    sessionStorage.setItem(LAST_RESULT_KEY, JSON.stringify(result));
  } catch {
    // Ignore storage quota errors on huge recordings
  }
}

export function loadLastResultFromBrowser(): EcgAnalysisResult | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = sessionStorage.getItem(LAST_RESULT_KEY);
    return raw ? (JSON.parse(raw) as EcgAnalysisResult) : null;
  } catch {
    return null;
  }
}

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export async function fetchSamples(): Promise<SamplesResponse> {
  if (isOfflineStandaloneMode()) {
    return loadOfflineSamples();
  }
  try {
    const res = await fetch("/api/samples", { cache: "no-store" });
    if (!res.ok && res.status === 404) return loadOfflineSamples();
    return await parseJsonOrThrow<SamplesResponse>(res);
  } catch {
    return loadOfflineSamples();
  }
}

export async function fetchModelComparison(): Promise<{
  evaluation: Record<string, unknown>;
  class_explanations: Record<string, unknown>;
  limitation_note: string;
}> {
  if (isOfflineStandaloneMode()) {
    return loadOfflineEvaluation();
  }
  try {
    const res = await fetch("/api/models/comparison", { cache: "no-store" });
    if (!res.ok && res.status === 404) return loadOfflineEvaluation();
    return await parseJsonOrThrow(res);
  } catch {
    return loadOfflineEvaluation();
  }
}

async function analyzeDemoBeatsOfflineFlow(params: {
  beats: number[][];
  sourceLabel: string;
  modelChoice: "auto" | "interpatient" | "kaggle_dl";
  consentGiven: boolean;
  saveToHistory: boolean;
  symptoms: SymptomFormState | null;
}): Promise<EcgAnalysisResult> {
  const result = await analyzePresegmentedBeatsOffline({
    beats: params.beats,
    isDemo: true,
    sourceLabel: params.sourceLabel,
    modelChoice: params.modelChoice,
    symptoms: params.symptoms,
  });
  if (params.saveToHistory) {
    if (!params.consentGiven) {
      throw new Error("User consent is required before saving screening history.");
    }
    result.session_id = saveOfflineEcgSession(result, params.symptoms);
  }
  return result;
}

export async function analyzeDemoBeats(params: {
  beats: number[][];
  sourceLabel: string;
  modelChoice: "auto" | "interpatient" | "kaggle_dl";
  consentGiven: boolean;
  saveToHistory: boolean;
  symptoms: SymptomFormState | null;
}): Promise<EcgAnalysisResult> {
  if (isOfflineStandaloneMode()) {
    return analyzeDemoBeatsOfflineFlow(params);
  }
  try {
    const res = await fetch("/api/ecg/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        beats: params.beats,
        is_demo: true,
        source_label: params.sourceLabel,
        model_choice: params.modelChoice,
        consent_given: params.consentGiven,
        save_to_history: params.saveToHistory,
        symptoms: params.symptoms,
      }),
    });
    if (res.status === 404) return analyzeDemoBeatsOfflineFlow(params);
    return await parseJsonOrThrow<EcgAnalysisResult>(res);
  } catch (err) {
    if (err instanceof TypeError) {
      return analyzeDemoBeatsOfflineFlow(params);
    }
    throw err;
  }
}

async function analyzeEcgFilesOfflineFlow(params: {
  files: File[];
  samplingRate: number | null;
  lead: string;
  modelChoice: "auto" | "interpatient" | "kaggle_dl";
  consentGiven: boolean;
  saveToHistory: boolean;
  symptoms: SymptomFormState | null;
}): Promise<EcgAnalysisResult> {
  const result = await analyzeEcgFilesOffline({
    files: params.files,
    samplingRate: params.samplingRate,
    lead: params.lead,
    modelChoice: params.modelChoice,
    symptoms: params.symptoms,
  });
  if (params.saveToHistory) {
    if (!params.consentGiven) {
      throw new Error("User consent is required before saving screening history.");
    }
    result.session_id = saveOfflineEcgSession(result, params.symptoms);
  }
  return result;
}

export async function analyzeEcgFiles(params: {
  files: File[];
  samplingRate: number | null;
  lead: string;
  modelChoice: "auto" | "interpatient" | "kaggle_dl";
  consentGiven: boolean;
  saveToHistory: boolean;
  symptoms: SymptomFormState | null;
}): Promise<EcgAnalysisResult> {
  if (isOfflineStandaloneMode()) {
    return analyzeEcgFilesOfflineFlow(params);
  }

  const form = new FormData();
  for (const f of params.files) {
    form.append("files", f);
  }
  if (params.samplingRate !== null) {
    form.append("sampling_rate", String(params.samplingRate));
  }
  form.append("lead", params.lead);
  form.append("model_choice", params.modelChoice);
  form.append("consent_given", String(params.consentGiven));
  form.append("save_to_history", String(params.saveToHistory));
  if (params.symptoms) {
    form.append("symptoms_json", JSON.stringify(params.symptoms));
  }

  try {
    const res = await fetch("/api/ecg/analyze-file", {
      method: "POST",
      body: form,
    });
    if (res.status === 404) return analyzeEcgFilesOfflineFlow(params);
    return await parseJsonOrThrow<EcgAnalysisResult>(res);
  } catch (err) {
    if (err instanceof TypeError) {
      return analyzeEcgFilesOfflineFlow(params);
    }
    throw err;
  }
}

export async function fetchHistory(): Promise<{ sessions: HistorySummary[] }> {
  if (isOfflineStandaloneMode()) {
    return { sessions: listOfflineHistory() };
  }
  try {
    const res = await fetch("/api/history", { cache: "no-store" });
    if (res.status === 404) return { sessions: listOfflineHistory() };
    return await parseJsonOrThrow(res);
  } catch {
    return { sessions: listOfflineHistory() };
  }
}

export async function fetchHistoryItem(sessionId: string): Promise<{
  id: string;
  created_at: string;
  mode: string;
  payload: EcgAnalysisResult;
  symptoms: SymptomFormState | null;
  urgent_warning: boolean;
}> {
  const localItem = getOfflineHistoryItem(sessionId);
  if (isOfflineStandaloneMode() && localItem) {
    return {
      id: localItem.id,
      created_at: localItem.created_at,
      mode: localItem.mode,
      payload: localItem.payload as unknown as EcgAnalysisResult,
      symptoms: localItem.symptoms,
      urgent_warning: localItem.urgent_warning,
    };
  }
  try {
    const res = await fetch(`/api/history/${sessionId}`, { cache: "no-store" });
    if (!res.ok && localItem) {
      return {
        id: localItem.id,
        created_at: localItem.created_at,
        mode: localItem.mode,
        payload: localItem.payload as unknown as EcgAnalysisResult,
        symptoms: localItem.symptoms,
        urgent_warning: localItem.urgent_warning,
      };
    }
    return await parseJsonOrThrow(res);
  } catch (err) {
    if (localItem) {
      return {
        id: localItem.id,
        created_at: localItem.created_at,
        mode: localItem.mode,
        payload: localItem.payload as unknown as EcgAnalysisResult,
        symptoms: localItem.symptoms,
        urgent_warning: localItem.urgent_warning,
      };
    }
    throw err;
  }
}

export async function deleteHistoryItem(sessionId: string): Promise<{ deleted: boolean; session_id: string }> {
  if (isOfflineStandaloneMode()) {
    return { deleted: deleteOfflineHistoryItem(sessionId), session_id: sessionId };
  }
  try {
    const res = await fetch(`/api/history/${sessionId}`, { method: "DELETE" });
    if (res.status === 404) {
      return { deleted: deleteOfflineHistoryItem(sessionId), session_id: sessionId };
    }
    return await parseJsonOrThrow(res);
  } catch {
    return { deleted: deleteOfflineHistoryItem(sessionId), session_id: sessionId };
  }
}

export async function deleteAllHistory(): Promise<{ deleted_all: boolean; removed_count: number }> {
  if (isOfflineStandaloneMode()) {
    return { deleted_all: true, removed_count: deleteAllOfflineHistory() };
  }
  try {
    const res = await fetch("/api/history", { method: "DELETE" });
    if (res.status === 404) {
      return { deleted_all: true, removed_count: deleteAllOfflineHistory() };
    }
    return await parseJsonOrThrow(res);
  } catch {
    return { deleted_all: true, removed_count: deleteAllOfflineHistory() };
  }
}

export async function saveRhythmSession(params: {
  mode: "live_listen" | "camera_ppg";
  status: "Regular" | "Possibly irregular, record an ECG" | "Could not read";
  bpm: number | null;
  rmssd_ms: number | null;
  irregularity_score: number | null;
  signal_quality: number;
  duration_seconds: number;
  beat_timestamps_s: number[];
  consent_given: boolean;
  symptoms: SymptomFormState | null;
  notes?: string;
}): Promise<{
  session_id: string;
  status: string;
  bpm: number | null;
  rmssd_ms: number | null;
  irregularity_score: number | null;
  symptom_urgency: { urgent_warning: boolean; triggered_symptoms: string[]; message: string | null };
}> {
  const saveOffline = () => {
    if (!params.consent_given) {
      throw new Error("User consent is required before saving rhythm session history.");
    }
    const urgency = evaluateSymptomUrgencyOffline(params.symptoms);
    const id = saveOfflineRhythmSession({
      mode: params.mode,
      status: params.status,
      bpm: params.bpm,
      rmssd_ms: params.rmssd_ms,
      irregularity_score: params.irregularity_score,
      signal_quality: params.signal_quality,
      duration_seconds: params.duration_seconds,
      beat_timestamps_s: params.beat_timestamps_s,
      symptoms: params.symptoms,
      urgent_warning: urgency.urgent_warning,
      urgency_message: urgency.message,
    });
    return {
      session_id: id,
      status: params.status,
      bpm: params.bpm,
      rmssd_ms: params.rmssd_ms,
      irregularity_score: params.irregularity_score,
      symptom_urgency: urgency,
    };
  };

  if (isOfflineStandaloneMode()) return saveOffline();

  try {
    const res = await fetch("/api/rhythm/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    if (res.status === 404) return saveOffline();
    return await parseJsonOrThrow(res);
  } catch (err) {
    if (err instanceof TypeError) return saveOffline();
    throw err;
  }
}

export function downloadSessionPdf(sessionId: string): void {
  if (isOfflineStandaloneMode() || getOfflineHistoryItem(sessionId)) {
    const ok = downloadOfflineSessionPdf(sessionId);
    if (ok) return;
  }
  if (typeof window !== "undefined") {
    window.open(`/api/reports/${sessionId}/pdf`, "_blank", "noopener,noreferrer");
  }
}
