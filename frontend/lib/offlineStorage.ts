/**
 * On-device session & symptom diary persistence via localStorage so the standalone
 * Android APK works 100% offline with zero external database dependency.
 */

import type { EcgAnalysisResult, HistorySummary, SymptomFormState } from "./types";
import {
  generateOfflinePdfBytes,
  type StoredOfflineSession,
  toHistorySummary,
  triggerPdfDownload,
} from "./offlinePdf";

const STORAGE_KEY = "pulsesense_offline_sessions_v1";

function readAllRaw(): StoredOfflineSession[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as StoredOfflineSession[]) : [];
  } catch {
    return [];
  }
}

function writeAllRaw(list: StoredOfflineSession[]): void {
  if (typeof window === "undefined") return;
  const trimmed = [...list];
  while (trimmed.length > 0) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
      return;
    } catch {
      if (trimmed.length === 1) {
        // Last resort: strip detailed beat waveform/gradcam arrays on single huge session
        const only = trimmed[0];
        const p = { ...only.payload } as Record<string, unknown>;
        if (Array.isArray(p.beats)) {
          p.beats = (p.beats as Array<Record<string, unknown>>).slice(0, 60).map((b) => ({
            ...b,
            waveform: [],
            gradcam: null,
          }));
        }
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify([{ ...only, payload: p }]));
        } catch {
          // ignore
        }
        return;
      }
      trimmed.pop(); // drop oldest entry and retry
    }
  }
}

function compactPayloadForStorage(result: EcgAnalysisResult, id: string): Record<string, unknown> {
  const MAX_FULL_BEATS = 120;
  const compactBeats =
    result.beats.length <= MAX_FULL_BEATS
      ? result.beats
      : result.beats.map((b, idx) =>
          idx < MAX_FULL_BEATS
            ? b
            : {
                ...b,
                // Keep class/confidence/timestamp for abnormal summary, drop redundant 187-float arrays so 30-min uploads fit inside 5 MB localStorage
                waveform: [],
                gradcam: null,
              }
        );
  const payloadWithId: EcgAnalysisResult = {
    ...result,
    session_id: id,
    beats: compactBeats,
  };
  return payloadWithId as unknown as Record<string, unknown>;
}

function newSessionId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return "ps-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
}

export function saveOfflineEcgSession(
  result: EcgAnalysisResult,
  symptoms: SymptomFormState | null
): string {
  const id = newSessionId();
  const payload = compactPayloadForStorage(result, id);
  const entry: StoredOfflineSession = {
    id,
    created_at: new Date().toISOString(),
    mode: "ecg",
    source_label: result.source_label,
    is_demo: result.is_demo,
    status_label: result.overall_status,
    bpm: result.bpm,
    abnormal_pct: result.abnormal_percentage,
    beat_count: result.beat_count,
    urgent_warning: Boolean(result.symptom_urgency?.urgent_warning),
    symptoms,
    payload,
  };
  const all = readAllRaw();
  all.unshift(entry);
  writeAllRaw(all.slice(0, 60));
  return id;
}

export function saveOfflineRhythmSession(params: {
  mode: "live_listen" | "camera_ppg";
  status: string;
  bpm: number | null;
  rmssd_ms: number | null;
  irregularity_score: number | null;
  signal_quality: number;
  duration_seconds: number;
  beat_timestamps_s: number[];
  symptoms: SymptomFormState | null;
  urgent_warning: boolean;
  urgency_message: string | null;
}): string {
  const id = newSessionId();
  const entry: StoredOfflineSession = {
    id,
    created_at: new Date().toISOString(),
    mode: params.mode,
    source_label: params.mode,
    is_demo: false,
    status_label: params.status,
    bpm: params.bpm,
    abnormal_pct: null,
    beat_count: params.beat_timestamps_s.length,
    urgent_warning: params.urgent_warning,
    symptoms: params.symptoms,
    payload: {
      ...params,
      symptom_urgency: {
        urgent_warning: params.urgent_warning,
        triggered_symptoms: [],
        message: params.urgency_message,
      },
    },
  };
  const all = readAllRaw();
  all.unshift(entry);
  writeAllRaw(all.slice(0, 100));
  return id;
}

export function updateOfflineSessionSymptoms(
  sessionId: string,
  symptoms: SymptomFormState | null,
  urgentWarning: boolean,
  urgencyMessage: string | null
): boolean {
  const all = readAllRaw();
  const idx = all.findIndex((s) => s.id === sessionId);
  if (idx === -1) return false;
  const existing = all[idx];
  const updatedPayload: Record<string, unknown> = {
    ...existing.payload,
    symptom_urgency: {
      urgent_warning: urgentWarning,
      triggered_symptoms: [],
      message: urgencyMessage,
    },
  };
  all[idx] = {
    ...existing,
    symptoms,
    urgent_warning: urgentWarning,
    payload: updatedPayload,
  };
  writeAllRaw(all);
  return true;
}

export function listOfflineHistory(): HistorySummary[] {
  return readAllRaw().map(toHistorySummary);
}

export function getOfflineHistoryItem(sessionId: string): StoredOfflineSession | null {
  return readAllRaw().find((s) => s.id === sessionId) ?? null;
}

export function deleteOfflineHistoryItem(sessionId: string): boolean {
  const all = readAllRaw();
  const next = all.filter((s) => s.id !== sessionId);
  if (next.length === all.length) return false;
  writeAllRaw(next);
  return true;
}

export function deleteAllOfflineHistory(): number {
  const all = readAllRaw();
  const cnt = all.length;
  if (typeof window !== "undefined") {
    localStorage.removeItem(STORAGE_KEY);
  }
  return cnt;
}

export function downloadOfflineSessionPdf(sessionId: string): boolean {
  const item = getOfflineHistoryItem(sessionId);
  if (!item) return false;
  const pdfBytes = generateOfflinePdfBytes(item);
  triggerPdfDownload(pdfBytes, `pulsesense-${sessionId.slice(0, 8)}.pdf`);
  return true;
}
