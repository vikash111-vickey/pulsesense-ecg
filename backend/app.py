"""FastAPI application for PulseSense: ECG analysis, sensor WebSocket, history, and PDF reports."""

from __future__ import annotations

from contextlib import asynccontextmanager
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.database import (
    delete_all_sessions,
    delete_session,
    get_session,
    init_db,
    list_sessions,
    save_session,
    update_session_symptoms,
)
from backend.inference import (
    get_inference_service,
    load_model_comparison,
    load_sample_library,
)
from backend.pdf_report import generate_session_pdf
from backend.schemas import (
    EcgSignalAnalyzeRequest,
    RhythmSessionRequest,
    SymptomForm,
    evaluate_symptom_urgency,
)
from ml.constants import CLASS_EXPLANATIONS, SCOPE_LIMITATION_NOTE, TARGET_FS

MAX_FILE_BYTES = 150 * 1024 * 1024  # 150 MB per uploaded file
MAX_SIGNAL_SAMPLES = 650_000         # ~30 min at 360 Hz

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    get_inference_service()
    yield


app = FastAPI(
    title="PulseSense API",
    description="Educational ECG arrhythmia classification & rhythm screening API (not a medical device).",
    version="0.1.0",
    lifespan=lifespan,
)

cors_origins = os.environ.get(
    "PULSESENSE_CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,https://localhost:3000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    """Health check reporting database and model readiness."""
    svc = get_inference_service()
    return {
        "status": "ok",
        "educational_prototype_only": True,
        "interpatient_model": svc.inter_name,
        "interpatient_dl_model": svc.inter_dl_name,
        "kaggle_dl_model": svc.kag_dl_name,
        "target_fs_hz": TARGET_FS,
    }


@app.get("/api/models/comparison")
def get_model_comparison() -> dict:
    """Return real measured Phase 2 model evaluation metrics and class definitions."""
    return {
        "evaluation": load_model_comparison(),
        "class_explanations": CLASS_EXPLANATIONS,
        "limitation_note": SCOPE_LIMITATION_NOTE,
    }


@app.get("/api/samples")
def get_samples() -> dict:
    """Return real MIT-BIH test-set sample beats per class, explicitly marked Demo."""
    data = load_sample_library()
    return {
        "is_demo": True,
        "demo_label": "Demo",
        "class_explanations": CLASS_EXPLANATIONS,
        "limitation_note": SCOPE_LIMITATION_NOTE,
        **data,
    }


def _maybe_save_ecg_session(
    result: dict,
    *,
    symptoms: SymptomForm | None,
    save_flag: bool,
    consent_given: bool,
) -> tuple[str | None, dict]:
    urgency = evaluate_symptom_urgency(symptoms)
    result["symptom_urgency"] = urgency
    if not save_flag:
        return None, urgency
    if not consent_given:
        raise HTTPException(
            status_code=400,
            detail="User consent is required before saving screening history.",
        )

    session_id = save_session(
        mode="ecg",
        source_label=result.get("source_label", "ecg"),
        is_demo=bool(result.get("is_demo", False)),
        status_label=result["overall_status"],
        bpm=result.get("bpm"),
        abnormal_pct=result.get("abnormal_percentage"),
        beat_count=result.get("beat_count"),
        urgent_warning=bool(urgency["urgent_warning"]),
        symptoms=symptoms.model_dump() if symptoms else None,
        payload=result,
    )
    return session_id, urgency


@app.post("/api/ecg/analyze")
def analyze_ecg_json(req: EcgSignalAnalyzeRequest) -> dict:
    """Analyze a JSON continuous ECG array or pre-segmented Demo beats."""
    svc = get_inference_service()

    if req.beats is not None:
        result = svc.analyze_presegmented_beats(
            req.beats,
            is_demo=req.is_demo,
            source_label=req.source_label,
            model_choice=req.model_choice,
        )
    elif req.signal is not None:
        if req.sampling_rate is None or req.sampling_rate < 50 or req.sampling_rate > 5000:
            raise HTTPException(
                status_code=422,
                detail="Valid sampling_rate between 50 and 5000 Hz is required for continuous ECG.",
            )
        if len(req.signal) < int(req.sampling_rate):
            raise HTTPException(
                status_code=422,
                detail="Continuous ECG signal must be at least 1 second long.",
            )
        if len(req.signal) > MAX_SIGNAL_SAMPLES:
            raise HTTPException(
                status_code=413,
                detail=f"ECG signal exceeds maximum length ({MAX_SIGNAL_SAMPLES} samples).",
            )
        sig = np.asarray(req.signal, dtype=np.float64)
        if not np.all(np.isfinite(sig)):
            raise HTTPException(status_code=422, detail="ECG signal contains NaN or Inf values.")

        result = svc.analyze_continuous_signal(
            sig,
            fs=float(req.sampling_rate),
            lead=req.lead,
            model_choice=req.model_choice,
            is_demo=req.is_demo,
            source_label=req.source_label,
        )
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide either `signal` + `sampling_rate` or pre-segmented `beats`.",
        )

    session_id, _ = _maybe_save_ecg_session(
        result,
        symptoms=req.symptoms,
        save_flag=req.save_to_history,
        consent_given=req.consent_given,
    )
    result["session_id"] = session_id
    return result


def _parse_csv_signal(raw_bytes: bytes, lead: str) -> np.ndarray:
    """Parse 1-column or multi-column ECG CSV safely."""
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="CSV file must be UTF-8 text.") from exc

    stripped = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not stripped:
        raise HTTPException(status_code=422, detail="CSV file is empty.")

    # Detect header vs purely numeric first line
    first_tokens = [t.strip() for t in stripped[0].split(",")]
    has_header = False
    for tok in first_tokens:
        try:
            float(tok)
        except ValueError:
            has_header = True
            break

    try:
        df = pd.read_csv(io.StringIO(text), header=0 if has_header else None)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=422, detail="CSV contains no rows.")

    # Single-row wide waveform (e.g. 1xN samples)
    if df.shape[0] == 1 and df.shape[1] >= 125:
        arr = pd.to_numeric(df.iloc[0], errors="coerce").to_numpy(dtype=np.float64)
    else:
        col_name = None
        if has_header:
            for c in df.columns:
                if str(c).strip().lower() == lead.strip().lower():
                    col_name = c
                    break
            if col_name is None:
                # Pick first non-time numeric column
                for c in df.columns:
                    if str(c).strip().lower() not in ("time", "t", "timestamp", "sample", "index"):
                        col_name = c
                        break
            if col_name is None:
                col_name = df.columns[0]
        else:
            col_name = df.columns[1] if df.shape[1] >= 2 and str(df.iloc[0, 0]).replace(".", "", 1).isdigit() and df.iloc[-1, 0] > df.iloc[0, 0] and df.shape[1] == 2 else df.columns[0]

        series = pd.to_numeric(df[col_name], errors="coerce")
        if series.isna().all():
            raise HTTPException(status_code=422, detail="Selected ECG CSV column has no numeric values.")
        arr = series.interpolate(limit_direction="both").to_numpy(dtype=np.float64)

    if arr.size < 50:
        raise HTTPException(status_code=422, detail="ECG CSV must contain at least 50 samples.")
    if arr.size > MAX_SIGNAL_SAMPLES:
        raise HTTPException(
            status_code=413,
            detail=f"ECG CSV exceeds {MAX_SIGNAL_SAMPLES} sample limit.",
        )
    if not np.all(np.isfinite(arr)):
        raise HTTPException(status_code=422, detail="ECG CSV contains invalid non-finite values.")
    return arr


async def _read_bounded_upload(upload: UploadFile) -> bytes:
    data = await upload.read()
    if len(data) == 0:
        raise HTTPException(status_code=422, detail=f"Uploaded file {upload.filename} is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file {upload.filename} exceeds 150 MB size limit.",
        )
    return data


@app.post("/api/ecg/analyze-file")
async def analyze_ecg_file(
    files: list[UploadFile] = File(...),
    sampling_rate: float | None = Form(default=None),
    lead: str = Form(default="MLII"),
    model_choice: str = Form(default="auto"),
    consent_given: bool = Form(default=False),
    save_to_history: bool = Form(default=False),
    symptoms_json: str | None = Form(default=None),
) -> dict:
    """Upload and analyze a CSV file or a WFDB (.dat + .hea) file pair."""
    if not files:
        raise HTTPException(status_code=422, detail="No file uploaded.")
    if model_choice not in ("auto", "interpatient", "kaggle_dl"):
        raise HTTPException(status_code=422, detail="Invalid model_choice.")

    symptoms = None
    if symptoms_json:
        try:
            symptoms = SymptomForm.model_validate_json(symptoms_json)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid symptoms_json: {exc}") from exc

    usable_files = [f for f in files if Path(f.filename or "").suffix.lower() != ".atr"]
    if not usable_files:
        raise HTTPException(
            status_code=422,
            detail="WFDB .atr files contain beat annotations only. Upload matching .dat + .hea files.",
        )

    names = [Path(f.filename or "").name for f in usable_files]
    exts = {Path(n).suffix.lower() for n in names}
    svc = get_inference_service()

    if exts == {".csv"}:
        if len(usable_files) != 1:
            raise HTTPException(status_code=422, detail="Upload one CSV file at a time.")
        raw = await _read_bounded_upload(usable_files[0])
        # Support 187/188-column Kaggle pre-segmented beat CSVs cleanly (first 200 rows)
        head_lines = [ln.strip() for ln in raw[:512 * 1024].decode("utf-8-sig", errors="ignore").splitlines() if ln.strip()]
        is_beat_table = False
        if head_lines:
            first_toks = [t.strip() for t in head_lines[0].split(",")]
            if len(first_toks) in (187, 188):
                try:
                    _ = [float(t) for t in first_toks]
                    is_beat_table = True
                except ValueError:
                    is_beat_table = False
        if is_beat_table:
            parsed_beats: list[list[float]] = []
            for ln in raw[:2 * 1024 * 1024].decode("utf-8-sig", errors="ignore").splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                toks = [t.strip() for t in ln_s.split(",")]
                if len(toks) < 187:
                    continue
                try:
                    parsed_beats.append([float(t) for t in toks[:187]])
                except ValueError:
                    continue
                if len(parsed_beats) >= 200:
                    break
            if parsed_beats:
                result = svc.analyze_presegmented_beats(
                    parsed_beats,
                    is_demo=False,
                    source_label=f"csv:{names[0]}",
                    model_choice=model_choice,
                )
            else:
                raise HTTPException(status_code=422, detail="No valid 187-sample beat rows found in CSV.")
        else:
            if sampling_rate is None or sampling_rate < 50 or sampling_rate > 5000:
                raise HTTPException(
                    status_code=422,
                    detail="Please specify a valid sampling_rate between 50 and 5000 Hz for CSV files.",
                )
            sig = _parse_csv_signal(raw, lead=lead)
            if sig.size < int(sampling_rate):
                raise HTTPException(
                    status_code=422,
                    detail="CSV ECG recording must be at least 1 second long at the specified sampling rate.",
                )
            result = svc.analyze_continuous_signal(
                sig,
                fs=float(sampling_rate),
                lead=lead,
                model_choice=model_choice,
                is_demo=False,
                source_label=f"csv:{names[0]}",
            )
    elif exts == {".dat"}:
        stem = Path(names[0]).stem
        raise HTTPException(
            status_code=422,
            detail=f"Selected {names[0]} alone. Please also attach the matching {stem}.hea file.",
        )
    elif exts == {".hea"}:
        stem = Path(names[0]).stem
        raise HTTPException(
            status_code=422,
            detail=f"Selected {names[0]} alone. Please also attach the matching {stem}.dat file.",
        )
    elif exts == {".dat", ".hea"} and len(usable_files) == 2:
        stems = {Path(n).stem for n in names}
        if len(stems) != 1:
            raise HTTPException(
                status_code=422,
                detail="WFDB .dat and .hea files must share the same record basename.",
            )
        stem = next(iter(stems))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for up, safe_name in zip(usable_files, names):
                data = await _read_bounded_upload(up)
                (tmp_dir / safe_name).write_bytes(data)
            try:
                rec = wfdb.rdrecord(str(tmp_dir / stem))
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid WFDB record: {exc}") from exc

        fs_actual = float(rec.fs)
        if fs_actual < 50 or fs_actual > 5000:
            raise HTTPException(status_code=422, detail=f"Unsupported WFDB sampling rate: {fs_actual} Hz.")

        sig_names = list(rec.sig_name or [])
        ch = 0
        chosen_lead = sig_names[0] if sig_names else lead
        for idx, sname in enumerate(sig_names):
            if sname.strip().lower() == lead.strip().lower():
                ch = idx
                chosen_lead = sname
                break

        sig = np.asarray(rec.p_signal[:MAX_SIGNAL_SAMPLES, ch], dtype=np.float64)
        if not np.all(np.isfinite(sig)):
            finite_mask = np.isfinite(sig)
            if not np.any(finite_mask):
                raise HTTPException(status_code=422, detail="WFDB signal has no finite samples.")
            x_idx = np.arange(sig.size)
            sig = np.interp(x_idx, x_idx[finite_mask], sig[finite_mask])

        result = svc.analyze_continuous_signal(
            sig,
            fs=fs_actual,
            lead=chosen_lead,
            model_choice=model_choice,
            is_demo=False,
            source_label=f"wfdb:{stem}",
        )
        result["available_leads"] = sig_names
    else:
        raise HTTPException(
            status_code=422,
            detail="Unsupported file format. Upload a single .csv or a matching WFDB (.dat + .hea) pair.",
        )

    session_id, _ = _maybe_save_ecg_session(
        result,
        symptoms=symptoms,
        save_flag=save_to_history,
        consent_given=consent_given,
    )
    result["session_id"] = session_id
    return result


@app.post("/api/rhythm/save")
def save_rhythm_session(req: RhythmSessionRequest) -> dict:
    """Save Live Listen or Camera PPG rhythm session (no audio stored, no ECG classes)."""
    if not req.consent_given:
        raise HTTPException(
            status_code=400,
            detail="User consent is required before saving rhythm session history.",
        )
    urgency = evaluate_symptom_urgency(req.symptoms)
    payload = req.model_dump()
    payload["symptom_urgency"] = urgency
    payload["scientific_note"] = (
        "Live Listen (heart sounds) and Camera PPG report heart rate, rhythm regularity, "
        "and signal quality only. They never produce ECG arrhythmia beat classes."
    )

    session_id = save_session(
        mode=req.mode,
        source_label=req.mode,
        is_demo=False,
        status_label=req.status,
        bpm=req.bpm,
        abnormal_pct=None,
        beat_count=len(req.beat_timestamps_s),
        urgent_warning=bool(urgency["urgent_warning"]),
        symptoms=req.symptoms.model_dump() if req.symptoms else None,
        payload=payload,
    )
    return {
        "session_id": session_id,
        "status": req.status,
        "bpm": req.bpm,
        "rmssd_ms": req.rmssd_ms,
        "irregularity_score": req.irregularity_score,
        "symptom_urgency": urgency,
    }


@app.get("/api/history")
def api_list_history(limit: int = 100) -> dict:
    """List saved screening sessions and symptom diaries."""
    return {"sessions": list_sessions(limit=min(max(1, limit), 500))}


@app.get("/api/history/{session_id}")
def api_get_history_item(session_id: str) -> dict:
    item = get_session(session_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return item


@app.patch("/api/history/{session_id}/symptoms")
def api_update_history_symptoms(session_id: str, symptoms: SymptomForm) -> dict:
    """Attach or update Symptom & Context Diary fields on a stored session."""
    urgency = evaluate_symptom_urgency(symptoms)
    updated = update_session_symptoms(
        session_id,
        symptoms=symptoms.model_dump(),
        urgent_warning=bool(urgency["urgent_warning"]),
        symptom_urgency=urgency,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"updated": True, "session_id": session_id, "symptom_urgency": urgency}


@app.delete("/api/history/{session_id}")
def api_delete_history_item(session_id: str) -> dict:
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": True, "session_id": session_id}


@app.delete("/api/history")
def api_delete_all_history() -> dict:
    """Privacy endpoint: let users delete all locally stored session data."""
    count = delete_all_sessions()
    return {"deleted_all": True, "removed_count": count}


@app.get("/api/reports/{session_id}/pdf")
def api_download_pdf_report(session_id: str) -> Response:
    """Generate and return a doctor-ready PDF summary for a stored session."""
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    pdf_bytes = generate_session_pdf(session)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="pulsesense-{session_id[:8]}.pdf"'},
    )


@app.websocket("/ws/ecg-stream")
async def ws_ecg_stream(websocket: WebSocket) -> None:
    """Real-time AD8232/ESP32 ECG WebSocket stream using shared preprocess_ecg."""
    await websocket.accept()
    svc = get_inference_service()
    buffer: list[float] = []
    fs = 250.0
    lead = "AD8232-LeadI"

    try:
        while True:
            raw_msg = await websocket.receive_text()
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "detail": "Invalid JSON message."})
                continue

            if "fs" in msg:
                fs_val = float(msg["fs"])
                if 50.0 <= fs_val <= 2000.0:
                    fs = fs_val
            if "lead" in msg and isinstance(msg["lead"], str):
                lead = msg["lead"][:32]

            samples = msg.get("samples") or []
            if samples:
                arr = np.asarray(samples, dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    await websocket.send_json({"type": "error", "detail": "Non-finite samples dropped."})
                    continue
                buffer.extend(arr.tolist())
                # Keep at most last 10 seconds in rolling buffer
                max_buf = int(10.0 * fs)
                if len(buffer) > max_buf:
                    buffer = buffer[-max_buf:]

            if msg.get("flush") or len(buffer) >= int(4.0 * fs):
                sig_np = np.asarray(buffer, dtype=np.float64)
                if sig_np.size >= int(fs):
                    res = svc.analyze_continuous_signal(
                        sig_np,
                        fs=fs,
                        lead=lead,
                        model_choice="auto",
                        is_demo=False,
                        source_label="ble_ad8232",
                    )
                    await websocket.send_json({"type": "analysis", "result": res})
                if msg.get("flush"):
                    buffer.clear()
            else:
                await websocket.send_json(
                    {
                        "type": "buffering",
                        "buffered_samples": len(buffer),
                        "needed_samples": int(4.0 * fs),
                    }
                )
    except WebSocketDisconnect:
        return
