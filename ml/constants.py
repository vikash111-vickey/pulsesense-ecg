"""Domain constants, AAMI class mappings, and standard MIT-BIH DS1/DS2 splits."""

from __future__ import annotations

TARGET_FS: int = 125
BEAT_LENGTH: int = 187
WINDOW_SECONDS: float = 10.0
RR_WINDOW_MULTIPLIER: float = 1.2
DEFAULT_RR_SAMPLES: int = 100  # 0.8 s at 125 Hz (~75 BPM)
MIN_RR_SAMPLES: int = 37       # ~0.30 s (200 BPM)
MAX_RR_SAMPLES: int = 156      # ~1.25 s (48 BPM)

# AAMI EC57 5-class labels matching Kaggle shayanfazeli/heartbeat integer encoding
AAMI_CLASSES: tuple[str, ...] = ("N", "S", "V", "F", "Q")
CLASS_TO_INDEX: dict[str, int] = {cls: i for i, cls in enumerate(AAMI_CLASSES)}
INDEX_TO_CLASS: dict[int, str] = {i: cls for i, cls in enumerate(AAMI_CLASSES)}

CLASS_EXPLANATIONS: dict[str, dict[str, str]] = {
    "N": {
        "name": "Normal / Bundle Branch Block Group (N)",
        "short": "Normal beat",
        "plain_language": (
            "Normal sinus beats and certain conduction variants (such as bundle branch "
            "block or nodal escape beats) grouped under the AAMI 'N' category. "
            "Within this 5-class standard, these beats are treated as the baseline non-ectopic group."
        ),
        "severity": "normal",
    },
    "S": {
        "name": "Supraventricular Ectopic Beat (S)",
        "short": "Early upper-chamber beat",
        "plain_language": (
            "An extra or early heartbeat triggered in the upper chambers of the heart (atria "
            "or AV junction) rather than the natural pacemaker. Occasional isolated beats are "
            "common, though frequent beats warrant review by a clinician."
        ),
        "severity": "abnormal",
    },
    "V": {
        "name": "Ventricular Ectopic Beat (V)",
        "short": "Early lower-chamber beat",
        "plain_language": (
            "A premature or escape heartbeat originating in the heart's lower pumping "
            "chambers (ventricles), often appearing wider on an ECG. Frequent or clustered "
            "ventricular beats should be evaluated by a doctor."
        ),
        "severity": "abnormal",
    },
    "F": {
        "name": "Fusion Beat (F)",
        "short": "Combined beat",
        "plain_language": (
            "A hybrid heartbeat that occurs when a normal upper-chamber impulse and a "
            "ventricular impulse activate the heart muscle at nearly the same time, "
            "producing a blended waveform."
        ),
        "severity": "abnormal",
    },
    "Q": {
        "name": "Unknown or Paced Beat (Q)",
        "short": "Unclassified or paced beat",
        "plain_language": (
            "A beat that cannot be reliably classified into the other four categories, or "
            "a beat driven by an artificial cardiac pacemaker (note: in the standard MIT-BIH "
            "dataset, nearly all 'Q' examples come from paced recordings)."
        ),
        "severity": "uncertain",
    },
}

SCOPE_LIMITATION_NOTE: str = (
    "PulseSense classifies individual ECG heartbeats into only the five AAMI EC57 "
    "categories (N, S, V, F, Q). It does NOT detect heart attacks (myocardial infarction), "
    "ischemia, atrial fibrillation, or structural heart disease, and is an educational "
    "screening prototype rather than a medical device."
)

# MIT-BIH annotation symbol -> AAMI 5-class mapping (AAMI EC57 / Kachuee et al. 2018)
MITBIH_TO_AAMI: dict[str, str] = {
    "N": "N",  # Normal beat
    "L": "N",  # Left bundle branch block beat
    "R": "N",  # Right bundle branch block beat
    "e": "N",  # Atrial escape beat
    "j": "N",  # Nodal (junctional) escape beat
    "A": "S",  # Atrial premature beat
    "a": "S",  # Aberrated atrial premature beat
    "J": "S",  # Nodal (junctional) premature beat
    "S": "S",  # Supraventricular premature or ectopic beat
    "V": "V",  # Premature ventricular contraction
    "E": "V",  # Ventricular escape beat
    "F": "F",  # Fusion of ventricular and normal beat
    "/": "Q",  # Paced beat
    "f": "Q",  # Fusion of paced and normal beat
    "Q": "Q",  # Unclassifiable beat
}

# Standard de Chazal et al. (2004) inter-patient split (44 non-paced records, 22 + 22)
DS1_RECORDS: tuple[str, ...] = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
)
DS2_RECORDS: tuple[str, ...] = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
)
# Paced records excluded under AAMI EC57 standard DS1/DS2 protocol
PACED_RECORDS: tuple[str, ...] = ("102", "104", "107", "217")
