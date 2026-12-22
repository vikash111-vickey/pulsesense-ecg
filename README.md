# PulseSense: ECG-Based Arrhythmia Classification

> **Live Web App (HTTPS):** [https://pulsesense-ecg-app.web.app](https://pulsesense-ecg-app.web.app)  
> **Educational Screening Prototype — Not a Medical Device.**
> PulseSense classifies individual ECG heartbeats into **only** the 5 AAMI EC57 categories (`N`, `S`, `V`, `F`, `Q`). It does **not** detect heart attacks, ischemia, or atrial fibrillation. If you experience chest pain, fainting, or severe breathlessness, call **112 (India)** or local emergency services immediately.

## Key Capabilities & Scientific Guardrails
- **Strict Modality Separation:**
  - **ECG Inputs** (Sample Library labeled `Demo`, `.csv` or WFDB `.dat + .hea` upload, and `AD8232 + ESP32` BLE sensor) run through one shared 125 Hz preprocessing pipeline (`ml/preprocessing.py`), calibrated classifiers, and 1D Grad-CAM waveform highlighting.
  - **Phone Microphone (`Live Listen`) & Camera (`PPG`)** record heart sounds or fingertip pulse waves—**never ECG**. They are never fed to the ECG model and report only heart rate, RMSSD, irregularity score, signal quality, and `"Regular"`, `"Possibly irregular, record an ECG"`, or `"Could not read"` after a 30-second clean-signal gate.
- **Symptom Safety Rule:** The symptom diary is stored locally with consent for doctor PDF reports and is **never** fed to ML models. Chest pain, fainting, or severe breathlessness triggers an immediate **112 (India)** emergency warning regardless of model output.
- **Privacy First:** Consent required before saving; raw microphone audio and camera frames stay strictly on your device; one-click **Delete All Data** wipes SQLite history.

## Repository Layout
```text
├── ml/                       # Shared preprocessing, features, DL/ML models, calibration, Grad-CAM
├── backend/                  # FastAPI REST + WebSocket API, SQLite store, ReportLab PDF generator
├── frontend/                 # Next.js 15 + TypeScript + Tailwind + OGL Orb + PWA
├── hardware/esp32_ad8232_ble/# Arduino BLE GATT sketch (250 Hz, battery power only)
├── deploy/                   # Caddy HTTPS reverse proxy & Docker Compose files
├── scripts/                  # Local launch helper (scripts/start_servers.ps1)
├── tests/                    # Python pytest suite (preprocessing, models, API)
├── docs/ARCHITECTURE.md      # System architecture & Mermaid diagram
└── reports/                  # Phase 1 & 2 evaluation JSON/Markdown + PROJECT_REPORT.md
```

## Quickstart (Local Development)

### 1. Python Backend
```powershell
pip install -r requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### 2. Next.js Frontend
```powershell
npm --prefix frontend install
npm --prefix frontend run build
npm --prefix frontend run start -- -p 3000
```
Or launch both together via `.\scripts\start_servers.ps1`.

### 3. HTTPS for Phone Testing (Required for Mic, Camera & Web Bluetooth)
Mobile browsers block `getUserMedia` and Web Bluetooth on plain HTTP (except `localhost`):
- **Option A (LAN Caddy HTTPS):** Run `caddy run --config deploy/Caddyfile` (uses `tls internal` and proxies `/api/*`, `/health`, `/ws/*` to `:8000` and `/` to `:3000`).
- **Option B (Docker Compose):** `cd deploy && docker compose up --build`.

## Running Tests
```powershell
# Python ML, shared preprocessing, and FastAPI backend tests (17 tests)
pytest -v

# Frontend rhythm DSP, silence/speech rejection, and 30s gate tests (5 tests)
node --test frontend/tests/rhythmDsp.test.ts

# Production TypeScript & Next.js bundle check
npm --prefix frontend run build
```

## AD8232 + ESP32 Hardware Wiring (Battery Power Only)
- **Safety:** Power the ESP32 solely from a LiPo battery or isolated USB power bank while electrodes are attached to skin. Never connect mains chargers or grounded laptop USB ports during recording.
- **Pins:** `3.3V -> 3V3`, `GND -> GND`, `OUTPUT -> GPIO 34`, `LO+ -> GPIO 32`, `LO- -> GPIO 33`.
- **Sketch:** [hardware/esp32_ad8232_ble/pulsesense_ecg_ble.ino](file:///D:/DL%20PROJECT/hardware/esp32_ad8232_ble/pulsesense_ecg_ble.ino).

## Deploying Standalone Web App (Firebase Hosting HTTPS)
The `NEXT_PUBLIC_OFFLINE_STANDALONE=1` build runs 100% client-side in TypeScript using quantized/exported weights (`frontend/public/offline/*.bin`), requiring no external backend server:
```powershell
$env:NEXT_PUBLIC_OFFLINE_STANDALONE="1"
npm --prefix frontend run build
npx -y firebase-tools@latest deploy --only hosting --project pulsesense-ecg-app
```
