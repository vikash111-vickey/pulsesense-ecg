"""Comprehensive FastAPI backend tests for PulseSense Phase 3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import app

MITDB_DIR = Path(__file__).resolve().parent.parent / "data" / "mitdb_raw"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Isolated SQLite DB per test module run via PULSESENSE_DB_PATH."""
    db_file = tmp_path / "test_pulsesense.db"
    monkeypatch.setenv("PULSESENSE_DB_PATH", str(db_file))
    with TestClient(app) as tc:
        yield tc


def test_health_and_model_comparison_and_samples(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["educational_prototype_only"] is True
    assert body["target_fs_hz"] == 125

    mc = client.get("/api/models/comparison")
    assert mc.status_code == 200
    mc_json = mc.json()
    assert "interpatient_ds1_ds2" in mc_json["evaluation"]
    assert "kaggle_split" in mc_json["evaluation"]
    assert set(mc_json["class_explanations"].keys()) == {"N", "S", "V", "F", "Q"}

    smp = client.get("/api/samples")
    assert smp.status_code == 200
    smp_json = smp.json()
    assert smp_json["is_demo"] is True
    assert smp_json["demo_label"] == "Demo"
    assert set(smp_json["samples"].keys()) == {"N", "S", "V", "F", "Q"}


def test_demo_beat_classification_and_gradcam(client: TestClient) -> None:
    smp = client.get("/api/samples").json()
    v_beat = smp["samples"]["V"][0]["beat"]

    resp = client.post(
        "/api/ecg/analyze",
        json={
            "beats": [v_beat],
            "is_demo": True,
            "source_label": "Demo Sample Library",
            "save_to_history": True,
            "consent_given": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_demo"] is True
    assert data["beat_count"] == 1
    b0 = data["beats"][0]
    assert b0["predicted_class"] in {"N", "S", "V", "F", "Q", "Uncertain"}
    assert len(b0["gradcam"]) == 187
    assert 0.0 <= min(b0["gradcam"]) <= max(b0["gradcam"]) <= 1.0
    assert data["session_id"] is not None

    # PDF report generation for the saved session
    pdf = client.get(f"/api/reports/{data['session_id']}/pdf")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF-")


def test_symptom_red_flag_triggers_112_warning(client: TestClient) -> None:
    smp = client.get("/api/samples").json()
    n_beat = smp["samples"]["N"][0]["beat"]

    resp = client.post(
        "/api/ecg/analyze",
        json={
            "beats": [n_beat],
            "is_demo": True,
            "source_label": "Demo Normal",
            "save_to_history": True,
            "consent_given": True,
            "symptoms": {
                "age": 54,
                "chest_pain": True,
                "fainting": False,
                "severe_breathlessness": False,
                "medicines": "Aspirin",
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["symptom_urgency"]["urgent_warning"] is True
    assert "112" in data["symptom_urgency"]["message"]
    assert "chest pain" in data["symptom_urgency"]["triggered_symptoms"]


def test_csv_upload_validation_and_analysis(client: TestClient) -> None:
    # Missing sampling rate -> 422
    bad = client.post(
        "/api/ecg/analyze-file",
        files=[("files", ("ecg.csv", b"0.1\n0.2\n0.3\n", "text/csv"))],
    )
    assert bad.status_code == 422

    # Valid synthetic 12-second 125 Hz ECG CSV
    fs = 125.0
    t = np.arange(int(12 * fs), dtype=np.float64) / fs
    sig = np.zeros_like(t)
    for pt in np.arange(0.5, 11.5, 0.8):
        sig += 1.2 * np.exp(-0.5 * ((t - pt) / 0.012) ** 2)
        sig -= 0.2 * np.exp(-0.5 * ((t - (pt + 0.03)) / 0.014) ** 2)
        sig += 0.25 * np.exp(-0.5 * ((t - (pt + 0.24)) / 0.04) ** 2)
    csv_bytes = ("MLII\n" + "\n".join(f"{v:.5f}" for v in sig)).encode("utf-8")

    ok = client.post(
        "/api/ecg/analyze-file",
        files=[("files", ("test_ecg.csv", csv_bytes, "text/csv"))],
        data={"sampling_rate": "125", "lead": "MLII", "consent_given": "true", "save_to_history": "true"},
    )
    assert ok.status_code == 200
    res = ok.json()
    assert res["beat_count"] >= 10
    assert res["bpm"] is not None and 65.0 <= res["bpm"] <= 85.0
    assert res["is_demo"] is False


@pytest.mark.skipif(not (MITDB_DIR / "100.hea").exists(), reason="Raw MIT-BIH not present")
def test_wfdb_pair_upload(client: TestClient) -> None:
    # Use first 16 KB of 100.dat? No, WFDB expects full record length matching .hea or valid pair;
    # record 100 .dat is ~1.95 MB, well under 10 MB limit!
    hea_bytes = (MITDB_DIR / "100.hea").read_bytes()
    dat_bytes = (MITDB_DIR / "100.dat").read_bytes()

    resp = client.post(
        "/api/ecg/analyze-file",
        files=[
            ("files", ("100.hea", hea_bytes, "application/octet-stream")),
            ("files", ("100.dat", dat_bytes, "application/octet-stream")),
        ],
        data={"lead": "MLII", "save_to_history": "false"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["sampling_rate_hz"] == 360.0
    assert data["lead"] == "MLII"
    assert data["beat_count"] > 1000
    assert data["is_demo"] is False


def test_rhythm_session_privacy_and_delete_all(client: TestClient) -> None:
    # Consent required
    no_consent = client.post(
        "/api/rhythm/save",
        json={
            "mode": "live_listen",
            "status": "Regular",
            "bpm": 72.0,
            "rmssd_ms": 34.2,
            "irregularity_score": 0.12,
            "signal_quality": 0.88,
            "duration_seconds": 32.0,
            "consent_given": False,
        },
    )
    assert no_consent.status_code == 400

    # Valid Live Listen save (no ECG classes)
    saved = client.post(
        "/api/rhythm/save",
        json={
            "mode": "live_listen",
            "status": "Possibly irregular, record an ECG",
            "bpm": 84.0,
            "rmssd_ms": 92.5,
            "irregularity_score": 0.68,
            "signal_quality": 0.82,
            "duration_seconds": 31.5,
            "beat_timestamps_s": [0.7, 1.4, 2.3],
            "consent_given": True,
        },
    )
    assert saved.status_code == 200
    sid = saved.json()["session_id"]

    # History contains it, PDF works, then delete all wipes SQLite
    hist = client.get("/api/history").json()
    assert len(hist["sessions"]) == 1
    assert hist["sessions"][0]["id"] == sid

    pdf = client.get(f"/api/reports/{sid}/pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF-")

    wiped = client.delete("/api/history")
    assert wiped.status_code == 200
    assert wiped.json()["deleted_all"] is True
    assert client.get("/api/history").json()["sessions"] == []


def test_websocket_ad8232_stream(client: TestClient) -> None:
    fs = 250.0
    t = np.arange(int(5 * fs), dtype=np.float64) / fs
    sig = np.zeros_like(t)
    for pt in np.arange(0.5, 4.5, 0.8):
        sig += 1.2 * np.exp(-0.5 * ((t - pt) / 0.012) ** 2)
        sig -= 0.2 * np.exp(-0.5 * ((t - (pt + 0.03)) / 0.014) ** 2)

    with client.websocket_connect("/ws/ecg-stream") as ws:
        ws.send_text(json.dumps({"fs": 250, "lead": "AD8232-LeadI", "samples": sig[:400].tolist()}))
        m1 = ws.receive_json()
        assert m1["type"] == "buffering"

        ws.send_text(json.dumps({"samples": sig[400:].tolist(), "flush": True}))
        m2 = ws.receive_json()
        assert m2["type"] == "analysis"
        assert m2["result"]["beat_count"] >= 3
        assert m2["result"]["source_label"] == "ble_ad8232"
