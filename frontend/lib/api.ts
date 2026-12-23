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
  updateOfflineSessionSymptoms,
} from "./offlineStorage";

const LAST_RESULT_KEY = "pulsesense_last_ecg_result_v1";
const SYMPTOM_DRAFT_KEY = "pulsesense_symptom_draft_v1";

export function saveSymptomDraftToBrowser(symptoms: SymptomFormState): void {
  if (typeof window === "undefined") return;
  try {
    sessionStorage.setItem(SYMPTOM_DRAFT_KEY, JSON.stringify(symptoms));
  } catch {
    // ignore
  }
}

export function loadSymptomDraftFromBrowser(): SymptomFormState | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = sessionStorage.getItem(SYMPTOM_DRAFT_KEY);
    return raw ? (JSON.parse(raw) as SymptomFormState) : null;
  } catch {
    return null;
  }
}

export function mergeEcgFileSelection(
  prevFiles: File[],
  incomingFiles: File[]
): {
  files: File[];
  ignoredAtr: string[];
  missingCounterpart: string | null;
} {
  if (incomingFiles.length === 0) {
    return { files: prevFiles, ignoredAtr: [], missingCounterpart: null };
  }
  const ignoredAtr = incomingFiles
    .filter((f) => f.name.toLowerCase().endsWith(".atr"))
    .map((f) => f.name);
  const usable = incomingFiles.filter((f) => !f.name.toLowerCase().endsWith(".atr"));
  if (usable.length === 0) {
    return { files: prevFiles, ignoredAtr, missingCounterpart: null };
  }

  // Picking a CSV replaces prior WFDB selection
  const csvFile = usable.find((f) => f.name.toLowerCase().endsWith(".csv"));
  if (csvFile) {
    return { files: [csvFile], ignoredAtr, missingCounterpart: null };
  }

  // Merge .dat + .hea across sequential single-file pickers (e.g. Android/iOS file chooser)
  const incomingWfdb = usable.filter((f) => {
    const low = f.name.toLowerCase();
    return low.endsWith(".dat") || low.endsWith(".hea");
  });
  if (incomingWfdb.length === 0) {
    return { files: usable, ignoredAtr, missingCounterpart: null };
  }

  const stemOf = (name: string) =>
    name.includes(".") ? name.slice(0, name.lastIndexOf(".")).toLowerCase() : name.toLowerCase();
  const targetStem = stemOf(incomingWfdb[0].name);
  const mergedMap = new Map<string, File>();

  for (const f of prevFiles) {
    const low = f.name.toLowerCase();
    if ((low.endsWith(".dat") || low.endsWith(".hea")) && stemOf(f.name) === targetStem) {
      mergedMap.set(low.endsWith(".dat") ? ".dat" : ".hea", f);
    }
  }
  for (const f of incomingWfdb) {
    if (stemOf(f.name) === targetStem) {
      const low = f.name.toLowerCase();
      mergedMap.set(low.endsWith(".dat") ? ".dat" : ".hea", f);
    }
  }

  const merged = Array.from(mergedMap.values());
  const hasDat = mergedMap.has(".dat");
  const hasHea = mergedMap.has(".hea");
  const baseName = incomingWfdb[0].name.slice(0, incomingWfdb[0].name.lastIndexOf("."));
  const missingCounterpart =
    hasDat && !hasHea
      ? `Add matching ${baseName}.hea header file to complete the WFDB pair.`
      : hasHea && !hasDat
        ? `Add matching ${baseName}.dat signal file to complete the WFDB pair.`
        : null;

  return { files: merged, ignoredAtr, missingCounterpart };
}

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

async function isBackendUnavailable(res: Response): Promise<boolean> {
  if (res.status === 404 || res.status === 502 || res.status === 503 || res.status === 504) {
    return true;
  }
  if (res.status >= 500) {
    try {
      const txt = await res.clone().text();
      if (!txt || !txt.includes('"detail"')) return true;
    } catch {
      return true;
    }
  }
  return false;
}

export async function fetchSamples(): Promise<SamplesResponse> {
  if (isOfflineStandaloneMode()) {
    return loadOfflineSamples();
  }
  try {
    const res = await fetch("/api/samples", { cache: "no-store" });
    if (await isBackendUnavailable(res)) return loadOfflineSamples();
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
    if (await isBackendUnavailable(res)) return loadOfflineEvaluation();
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
    if (await isBackendUnavailable(res)) return analyzeDemoBeatsOfflineFlow(params);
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
    if (await isBackendUnavailable(res)) return analyzeEcgFilesOfflineFlow(params);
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
    if (await isBackendUnavailable(res)) return { sessions: listOfflineHistory() };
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
    if (await isBackendUnavailable(res)) {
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
    if (await isBackendUnavailable(res)) {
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
    if (await isBackendUnavailable(res)) return saveOffline();
    return await parseJsonOrThrow(res);
  } catch (err) {
    if (err instanceof TypeError) return saveOffline();
    throw err;
  }
}

export async function updateSessionSymptoms(
  sessionId: string,
  symptoms: SymptomFormState | null
): Promise<{
  updated: boolean;
  symptom_urgency: { urgent_warning: boolean; triggered_symptoms: string[]; message: string | null };
}> {
  const urgency = evaluateSymptomUrgencyOffline(symptoms);
  const localUpdated = updateOfflineSessionSymptoms(
    sessionId,
    symptoms,
    urgency.urgent_warning,
    urgency.message
  );
  if (isOfflineStandaloneMode() || !symptoms) {
    return { updated: localUpdated, symptom_urgency: urgency };
  }
  try {
    const res = await fetch(`/api/history/${sessionId}/symptoms`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(symptoms),
    });
    if (res.ok) {
      return (await res.json()) as {
        updated: boolean;
        symptom_urgency: { urgent_warning: boolean; triggered_symptoms: string[]; message: string | null };
      };
    }
  } catch {
    // Fallback cleanly to local result
  }
  return { updated: localUpdated, symptom_urgency: urgency };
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
