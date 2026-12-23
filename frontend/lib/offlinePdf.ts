/**
 * Minimal dependency-free PDF 1.4 generator for PulseSense Doctor Screening Reports.
 * Renders header, 112 urgent alert (when applicable), summary table, vector ECG waveform
 * polyline, AAMI class counts, symptom context, and clinical limitations offline on device.
 */

import type { EcgAnalysisResult, HistorySummary, SymptomFormState } from "./types";

export interface StoredOfflineSession {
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
  payload: Record<string, unknown>;
}

function pdfEscape(s: string): string {
  return s
    .replace(/[^\x20-\x7e]/g, " ")
    .replace(/\\/g, "\\\\")
    .replace(/\(/g, "\\(")
    .replace(/\)/g, "\\)");
}

function wrapText(text: string, maxChars: number): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  const lines: string[] = [];
  let cur = "";
  for (const w of words) {
    if (!cur) cur = w;
    else if (cur.length + 1 + w.length <= maxChars) cur += " " + w;
    else {
      lines.push(cur);
      cur = w;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

export function generateOfflinePdfBytes(session: StoredOfflineSession): Uint8Array {
  // A4: 595 x 842 pt
  const ops: string[] = [];
  let y = 795;

  const textLine = (txt: string, size: number, bold = false, r = 0.06, g = 0.09, b = 0.16, x = 48) => {
    const font = bold ? "/F2" : "/F1";
    ops.push(`BT ${font} ${size} Tf ${r.toFixed(3)} ${g.toFixed(3)} ${b.toFixed(3)} rg ${x.toFixed(1)} ${y.toFixed(1)} Td (${pdfEscape(txt)}) Tj ET`);
  };

  const demoTag = session.is_demo ? " [DEMO DATA]" : "";
  textLine(`PulseSense: ECG & Rhythm Screening Report${demoTag}`, 16, true, 0.06, 0.09, 0.16);
  y -= 18;
  textLine(
    `Session: ${session.id.slice(0, 12)} | UTC: ${session.created_at} | Mode: ${session.mode}`,
    9,
    false,
    0.35,
    0.38,
    0.45
  );
  y -= 18;

  if (session.urgent_warning) {
    ops.push("0.996 0.886 0.886 rg 48 " + (y - 30).toFixed(1) + " 499 36 re f");
    ops.push("0.863 0.149 0.149 RG 1 w 48 " + (y - 30).toFixed(1) + " 499 36 re S");
    y -= 12;
    textLine("URGENT WARNING: Red-flag symptoms reported. Call emergency services (112 in India)", 9.5, true, 0.6, 0.1, 0.1, 56);
    y -= 13;
    textLine("immediately regardless of any prototype finding shown in this report.", 9.5, true, 0.6, 0.1, 0.1, 56);
    y -= 20;
  }

  // Summary Header
  textLine("Screening Summary", 12, true, 0.06, 0.46, 0.43);
  y -= 16;

  const payload = session.payload as Partial<EcgAnalysisResult> & {
    rmssd_ms?: number | null;
    irregularity_score?: number | null;
    signal_quality?: number | null;
  };

  const rows: [string, string][] = [
    ["Status", session.status_label],
    ["Source", `${session.source_label}${demoTag}`],
    ["Heart Rate (BPM)", session.bpm !== null ? `${session.bpm}` : "N/A"],
  ];
  if (session.mode === "ecg") {
    rows.push(
      ["Lead / Fs", `${payload.lead ?? "N/A"} @ ${payload.sampling_rate_hz ?? "N/A"} Hz`],
      ["Total Beats", `${session.beat_count ?? 0}`],
      ["Abnormal %", `${session.abnormal_pct ?? 0}%`],
      ["Model Used", String(payload.model_used ?? "N/A")]
    );
  } else {
    rows.push(
      ["RMSSD (ms)", payload.rmssd_ms !== undefined && payload.rmssd_ms !== null ? `${payload.rmssd_ms}` : "N/A"],
      ["Irregularity", payload.irregularity_score !== undefined && payload.irregularity_score !== null ? `${payload.irregularity_score}` : "N/A"],
      ["Signal Quality", payload.signal_quality !== undefined && payload.signal_quality !== null ? `${Math.round(payload.signal_quality * 100)}%` : "N/A"],
      ["Scope", "Audio/Camera assess rhythm regularity only, never ECG arrhythmia classes."]
    );
  }

  for (const [k, v] of rows) {
    textLine(`${k}:`, 9.5, true, 0.2, 0.25, 0.33, 50);
    for (const line of wrapText(v, 72)) {
      textLine(line, 9.5, false, 0.1, 0.1, 0.15, 165);
      y -= 13;
    }
  }
  y -= 8;

  // Vector Waveform Preview for ECG sessions
  if (session.mode === "ecg" && Array.isArray(payload.waveform_preview_125hz) && payload.waveform_preview_125hz.length >= 2) {
    const wave = payload.waveform_preview_125hz.slice(0, 625);
    textLine("Waveform Preview (125 Hz Cleaned Signal)", 12, true, 0.06, 0.46, 0.43);
    y -= 10;
    const boxX = 48;
    const boxW = 499;
    const boxH = 88;
    const boxBottom = y - boxH;
    ops.push(`0.973 0.980 0.988 rg ${boxX} ${boxBottom.toFixed(1)} ${boxW} ${boxH} re f`);
    ops.push(`0.886 0.910 0.941 RG 0.8 w ${boxX} ${boxBottom.toFixed(1)} ${boxW} ${boxH} re S`);

    let minV = Infinity;
    let maxV = -Infinity;
    for (const v of wave) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const span = Math.max(1e-5, maxV - minV);
    ops.push("0.059 0.463 0.431 RG 1.2 w");
    const pts: string[] = [];
    for (let i = 0; i < wave.length; i++) {
      const px = boxX + 6 + (i / Math.max(1, wave.length - 1)) * (boxW - 12);
      const py = boxBottom + 8 + ((wave[i] - minV) / span) * (boxH - 16);
      pts.push(`${px.toFixed(1)} ${py.toFixed(1)} ${i === 0 ? "m" : "l"}`);
    }
    ops.push(pts.join(" ") + " S");
    y = boxBottom - 18;
  }

  // Class Breakdown for ECG
  if (session.mode === "ecg" && payload.class_counts) {
    textLine("AAMI EC57 Beat Classification Breakdown", 12, true, 0.06, 0.46, 0.43);
    y -= 15;
    const counts = payload.class_counts as Record<string, number>;
    const summaryStr = ["N", "S", "V", "F", "Q", "Uncertain"]
      .map((c) => `${c}: ${counts[c] ?? 0}`)
      .join("   |   ");
    textLine(summaryStr, 10, true, 0.1, 0.14, 0.2, 52);
    y -= 18;
  }

  // Symptoms Context
  if (session.symptoms) {
    const sym = session.symptoms;
    const flags = (
      ["chest_pain", "fainting", "severe_breathlessness", "palpitations", "dizziness", "fatigue"] as const
    )
      .filter((k) => sym[k])
      .map((k) => k.replace("_", " "));
    textLine("Symptom & Context Form (Not Fed to Model)", 12, true, 0.06, 0.46, 0.43);
    y -= 14;
    textLine(
      `Age: ${sym.age ?? "N/A"} | Reported: ${flags.length ? flags.join(", ") : "None"}`,
      9.5,
      false,
      0.1,
      0.1,
      0.15,
      50
    );
    y -= 13;
    textLine(
      `Medicines: ${sym.medicines || "None listed"} | Conditions: ${sym.known_conditions || "None listed"}`,
      9.5,
      false,
      0.1,
      0.1,
      0.15,
      50
    );
    y -= 13;
    if (sym.notes && sym.notes.trim()) {
      for (const line of wrapText(`Notes: ${sym.notes.trim()}`, 88)) {
        textLine(line, 9, false, 0.15, 0.18, 0.24, 50);
        y -= 12;
      }
    }
    y -= 5;
  }

  // Limitations Notice
  textLine("Important Limitations & Educational Prototype Notice", 11.5, true, 0.06, 0.46, 0.43);
  y -= 14;
  const note =
    (typeof payload.limitation_note === "string" && payload.limitation_note
      ? payload.limitation_note + " "
      : "") +
    "Educational screening prototype, not a medical device. Share full recordings with a qualified physician.";
  for (const line of wrapText(note, 92)) {
    if (y < 42) break;
    textLine(line, 8.8, false, 0.3, 0.33, 0.4, 50);
    y -= 12;
  }

  const streamContent = ops.join("\n");
  const objects: string[] = [
    "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
    "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
    "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >> endobj\n",
    `4 0 obj << /Length ${streamContent.length} >>\nstream\n${streamContent}\nendstream\nendobj\n`,
    "5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    "6 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
  ];

  let pdf = "%PDF-1.4\n";
  const offsets: number[] = [0];
  for (const obj of objects) {
    offsets.push(pdf.length);
    pdf += obj;
  }
  const xrefStart = pdf.length;
  pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (let i = 1; i <= objects.length; i++) {
    pdf += String(offsets[i]).padStart(10, "0") + " 00000 n \n";
  }
  pdf += `trailer << /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF\n`;

  const bytes = new Uint8Array(pdf.length);
  for (let i = 0; i < pdf.length; i++) bytes[i] = pdf.charCodeAt(i) & 0xff;
  return bytes;
}

export function triggerPdfDownload(bytes: Uint8Array, filename: string): void {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: "application/pdf" });
  if (typeof navigator !== "undefined" && typeof navigator.share === "function" && typeof File !== "undefined") {
    const file = new File([copy.buffer], filename, { type: "application/pdf" });
    if (typeof navigator.canShare === "function" && navigator.canShare({ files: [file] })) {
      void navigator.share({ title: "PulseSense Screening Report", files: [file] }).catch(() => {
        // Fallback to standard download if share sheet dismissed/unsupported
      });
    }
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export function toHistorySummary(s: StoredOfflineSession): HistorySummary {
  return {
    id: s.id,
    created_at: s.created_at,
    mode: s.mode,
    source_label: s.source_label,
    is_demo: s.is_demo,
    status_label: s.status_label,
    bpm: s.bpm,
    abnormal_pct: s.abnormal_pct,
    beat_count: s.beat_count,
    urgent_warning: s.urgent_warning,
    symptoms: s.symptoms,
  };
}
