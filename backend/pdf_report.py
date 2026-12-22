"""Doctor-ready PDF report generation with waveform plot, findings, and limitations."""

from __future__ import annotations

from io import BytesIO

from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ml.constants import AAMI_CLASSES, CLASS_EXPLANATIONS, SCOPE_LIMITATION_NOTE


def _build_waveform_drawing(samples: list[float], title: str = "ECG Waveform Preview") -> Drawing:
    drawing = Drawing(480, 120)
    if len(samples) < 2:
        return drawing
    pts = [(i / 125.0, float(v)) for i, v in enumerate(samples[:625])]  # up to 5 s preview
    lp = LinePlot()
    lp.x = 30
    lp.y = 15
    lp.height = 90
    lp.width = 435
    lp.data = [pts]
    lp.lines[0].strokeColor = colors.HexColor("#0d9488")
    lp.lines[0].strokeWidth = 1.2
    lp.xValueAxis.valueMin = 0
    lp.xValueAxis.valueMax = max(1.0, pts[-1][0])
    lp.xValueAxis.labels.fontSize = 7
    lp.yValueAxis.labels.fontSize = 7
    drawing.add(lp)
    return drawing


def generate_session_pdf(session: dict) -> bytes:
    """Render a structured clinical-summary PDF for a stored PulseSense session."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="PulseSense Screening Report",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("PS_H1", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0f172a"))
    h2 = ParagraphStyle("PS_H2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0f766e"))
    body = ParagraphStyle("PS_Body", parent=styles["BodyText"], fontSize=9.5, leading=13)
    warn_style = ParagraphStyle(
        "PS_Warn",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#991b1b"),
        backColor=colors.HexColor("#fee2e2"),
        borderPadding=6,
    )

    payload = session.get("payload", {})
    symptoms = session.get("symptoms") or {}
    story: list = []

    demo_tag = " [DEMO DATA]" if session.get("is_demo") else ""
    story.append(Paragraph(f"PulseSense: ECG & Rhythm Screening Report{demo_tag}", h1))
    story.append(
        Paragraph(
            f"Session ID: {session.get('id')} &nbsp;|&nbsp; Recorded (UTC): {session.get('created_at')} "
            f"&nbsp;|&nbsp; Mode: {session.get('mode')}",
            body,
        )
    )
    story.append(Spacer(1, 8))

    if session.get("urgent_warning"):
        story.append(
            Paragraph(
                "URGENT WARNING: Red-flag symptoms (chest pain, fainting, or severe breathlessness) were "
                "reported. Call emergency services immediately (112 in India) regardless of prototype findings.",
                warn_style,
            )
        )
        story.append(Spacer(1, 8))

    # Summary table
    story.append(Paragraph("Screening Summary", h2))
    rows = [
        ["Status", str(session.get("status_label", "Unknown"))],
        ["Source", str(session.get("source_label", "")) + demo_tag],
        ["Heart Rate (BPM)", str(session.get("bpm")) if session.get("bpm") is not None else "N/A"],
    ]
    if session.get("mode") == "ecg":
        rows.extend(
            [
                ["Lead / Sampling Rate", f"{payload.get('lead', 'N/A')} @ {payload.get('sampling_rate_hz', 'N/A')} Hz"],
                ["Total Beats Analyzed", str(session.get("beat_count", 0))],
                ["Abnormal Beat %", f"{session.get('abnormal_pct', 0.0)}%"],
                ["Model Used", str(payload.get("model_used", "N/A"))],
            ]
        )
    else:
        rows.extend(
            [
                ["RMSSD (ms)", str(payload.get("rmssd_ms", "N/A"))],
                ["Irregularity Score", str(payload.get("irregularity_score", "N/A"))],
                ["Signal Quality", str(payload.get("signal_quality", "N/A"))],
                ["Note", "Audio/Camera modes assess rhythm regularity only, never ECG arrhythmia classes."],
            ]
        )

    tbl = Table(rows, colWidths=[48 * mm, 122 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 10))

    # ECG class counts & waveform
    if session.get("mode") == "ecg":
        preview = payload.get("waveform_preview_125hz") or []
        if len(preview) >= 2:
            story.append(Paragraph("Waveform Preview (125 Hz Cleaned Signal)", h2))
            story.append(_build_waveform_drawing(preview))
            story.append(Spacer(1, 8))

        counts = payload.get("class_counts") or {}
        story.append(Paragraph("Beat Classification Breakdown", h2))
        cls_rows = [["Class", "Description", "Count"]]
        for cls in (*AAMI_CLASSES, "Uncertain"):
            desc = (
                CLASS_EXPLANATIONS[cls]["short"]
                if cls in CLASS_EXPLANATIONS
                else "Below calibrated confidence threshold"
            )
            cls_rows.append([cls, desc, str(counts.get(cls, 0))])
        cls_tbl = Table(cls_rows, colWidths=[22 * mm, 120 * mm, 28 * mm])
        cls_tbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(cls_tbl)
        story.append(Spacer(1, 10))

    # Symptom diary
    if symptoms:
        story.append(Paragraph("Symptom & Context Form (Not Fed to Model)", h2))
        sym_flags = [
            k.replace("_", " ")
            for k in ("chest_pain", "fainting", "severe_breathlessness", "palpitations", "dizziness", "fatigue")
            if symptoms.get(k)
        ]
        story.append(
            Paragraph(
                f"Age: {symptoms.get('age') or 'N/A'} | Reported symptoms: "
                f"{', '.join(sym_flags) if sym_flags else 'None'}<br/>"
                f"Medicines: {symptoms.get('medicines') or 'None listed'} | "
                f"Known conditions: {symptoms.get('known_conditions') or 'None listed'}",
                body,
            )
        )
        story.append(Spacer(1, 10))

    story.append(Paragraph("Important Limitations & Educational Prototype Notice", h2))
    story.append(
        Paragraph(
            SCOPE_LIMITATION_NOTE
            + " This report is not a medical diagnosis. Always share full recordings with a qualified physician.",
            body,
        )
    )

    doc.build(story)
    return buf.getvalue()
