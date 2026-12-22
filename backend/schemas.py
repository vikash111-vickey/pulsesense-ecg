"""Pydantic schemas and clinical safety rules for PulseSense API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ml.constants import BEAT_LENGTH

URGENT_SYMPTOM_KEYS = ("chest_pain", "fainting", "severe_breathlessness")


class SymptomForm(BaseModel):
    """Optional user-entered context stored with session; NEVER fed to ML models."""

    age: int | None = Field(default=None, ge=1, le=120)
    chest_pain: bool = False
    fainting: bool = False
    severe_breathlessness: bool = False
    palpitations: bool = False
    dizziness: bool = False
    fatigue: bool = False
    medicines: str = Field(default="", max_length=500)
    known_conditions: str = Field(default="", max_length=500)
    notes: str = Field(default="", max_length=1000)


def evaluate_symptom_urgency(symptoms: SymptomForm | None) -> dict:
    """Trigger immediate emergency guidance (112 in India) for red-flag symptoms."""
    if symptoms is None:
        return {"urgent_warning": False, "triggered_symptoms": [], "message": None}

    triggered: list[str] = []
    if symptoms.chest_pain:
        triggered.append("chest pain")
    if symptoms.fainting:
        triggered.append("fainting")
    if symptoms.severe_breathlessness:
        triggered.append("severe breathlessness")

    if not triggered:
        return {"urgent_warning": False, "triggered_symptoms": [], "message": None}

    return {
        "urgent_warning": True,
        "triggered_symptoms": triggered,
        "message": (
            "URGENT: You reported "
            + ", ".join(triggered)
            + ". Call emergency services immediately (112 in India) or seek urgent medical "
            "care, regardless of any screening result shown by this educational prototype."
        ),
    }


class EcgSignalAnalyzeRequest(BaseModel):
    """JSON request for analyzing continuous ECG signal or pre-segmented demo beat(s)."""

    signal: list[float] | None = Field(default=None, description="Continuous 1D ECG waveform")
    sampling_rate: float | None = Field(default=None, gt=0, le=5000)
    lead: str = Field(default="MLII", max_length=32)
    beats: list[list[float]] | None = Field(
        default=None, description="Pre-segmented 187-sample beats (e.g. Demo library)"
    )
    is_demo: bool = False
    source_label: str = Field(default="ecg_signal", max_length=64)
    model_choice: Literal["auto", "interpatient", "kaggle_dl"] = "auto"
    consent_given: bool = False
    save_to_history: bool = False
    symptoms: SymptomForm | None = None

    @field_validator("beats")
    @classmethod
    def _validate_beats_len(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        if v is None:
            return v
        if len(v) == 0 or len(v) > 5000:
            raise ValueError("beats must contain between 1 and 5000 beats.")
        for b in v:
            if len(b) != BEAT_LENGTH:
                raise ValueError(f"Each pre-segmented beat must have length {BEAT_LENGTH}.")
        return v


class RhythmSessionRequest(BaseModel):
    """Save a Live Listen (heart sound) or Camera PPG rhythm session (NO ECG classes)."""

    mode: Literal["live_listen", "camera_ppg"]
    status: Literal["Regular", "Possibly irregular, record an ECG", "Could not read"]
    bpm: float | None = Field(default=None, ge=25.0, le=240.0)
    rmssd_ms: float | None = Field(default=None, ge=0.0, le=1000.0)
    irregularity_score: float | None = Field(default=None, ge=0.0, le=1.0)
    signal_quality: float = Field(ge=0.0, le=1.0)
    duration_seconds: float = Field(ge=0.0, le=600.0)
    beat_timestamps_s: list[float] = Field(default_factory=list, max_length=1000)
    consent_given: bool = True
    symptoms: SymptomForm | None = None
    notes: str = Field(default="", max_length=500)
