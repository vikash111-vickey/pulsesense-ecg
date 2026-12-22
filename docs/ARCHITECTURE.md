# PulseSense System Architecture

PulseSense enforces a strict scientific separation between **ECG inputs** (which go through the shared 125 Hz preprocessing + AAMI 5-class classifier + Grad-CAM pipeline) and **phone microphone / camera PPG inputs** (which compute heart rate and rhythm regularity only on-device, never ECG beat classes).

```mermaid
flowchart TD
    subgraph Phone["Phone / Browser Client (Next.js 15 + OGL Orb + PWA)"]
        A1["Demo Sample Library (MIT-BIH Test Beats)"]
        A2["ECG File Upload (.csv / WFDB .dat+.hea)"]
        A3["ESP32 + AD8232 BLE Sensor (Battery Only)"]
        B1["Live Listen (Mic 20-200 Hz S1 Detector)"]
        B2["Finger on Camera (PPG Pulse + Torch Fallback)"]
        SYM["Symptom & Context Form (Age, Meds, Red Flags)"]
    end

    subgraph OnDevice["On-Device Rhythm & Audio Gate (Never Sent to ECG Model)"]
        DSP["rhythmDsp.ts: 30s Clean Gate + Noise/Silence Rejection"]
        RHY["BPM, RMSSD, Regularity -> Regular / Possibly irregular / Could not read"]
    end

    subgraph Backend["FastAPI Backend (backend/app.py)"]
        VAL["Format, Size <=10MB & Sampling Rate Validation"]
        PREP["Shared ml/preprocessing.py (125 Hz, Median+LPF40, QRS, 1.2T -> 187)"]
        INF["Calibrated Inference (Temp Scaling + Uncertain < 0.50)"]
        CAM["1D Grad-CAM Waveform Explainer"]
        URG["Emergency 112 Rule (Chest Pain / Fainting / Breathlessness)"]
        DB[("SQLite (data/pulsesense.db)")]
        PDF["ReportLab Doctor PDF Generator"]
    end

    A1 --> VAL
    A2 --> VAL
    A3 -->|"WebSocket /ws/ecg-stream"| PREP
    VAL --> PREP
    PREP --> INF
    INF --> CAM
    CAM --> DB

    B1 -->|"Raw Audio Stays On Device"| DSP
    B2 --> DSP
    DSP --> RHY
    RHY -->|"POST /api/rhythm/save (Consent)"| DB

    SYM -->|"Never Fed to ML Models"| URG
    URG --> DB
    DB --> PDF
```
