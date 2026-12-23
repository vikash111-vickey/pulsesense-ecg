<div align="center">

# PulseSense — ECG Arrhythmia Classification & Cardiac Rhythm Screening

**Multi-modal cardiac rhythm screening web app, PWA, and 100% offline Android APK featuring patient-disjoint ECG ML/DL models, 1D Grad-CAM waveform highlighting, live phonocardiography, and optical camera PPG.**

[![Live Web App](https://img.shields.io/badge/Live%20App-Firebase%20HTTPS-FFCA28?style=for-the-badge&logo=firebase&logoColor=black)](https://pulsesense-ecg-app.web.app)
[![Next.js](https://img.shields.io/badge/Next.js-15-000000?style=for-the-badge&logo=nextdotjs)](https://nextjs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.12-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-CNN--BiLSTM-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Capacitor](https://img.shields.io/badge/Android-Capacitor%20Offline%20APK-3DDC84?style=for-the-badge&logo=android&logoColor=black)](https://capacitorjs.com/)

[Live Web App](https://pulsesense-ecg-app.web.app) · [System Architecture](docs/ARCHITECTURE.md) · [Evaluation Report](reports/phase2_evaluation_report.md) · [Project Report](reports/PROJECT_REPORT.md)

</div>

---

> [!CAUTION]
> **Educational Screening Prototype — Not a Medical Device.**  
> PulseSense classifies individual ECG heartbeats into **only** the 5 AAMI EC57 categories (`N`, `S`, `V`, `F`, `Q`, plus calibrated `Uncertain`). It does **not** detect myocardial infarction (heart attack), ischemia, or atrial fibrillation.  
> If chest pain, fainting, or severe breathlessness occurs, call **112 (India)** or local emergency services immediately regardless of any output shown.

---

## Live Deployment & Runtime Modes

PulseSense runs cleanly across **three deployment targets** backed by the exact same 125 Hz DSP logic and calibrated weights:

| Mode | Compute Engine | Persistence & PDF | Network Requirement | Target |
| :--- | :--- | :--- | :--- | :--- |
| **Public HTTPS Web App** | Client-side TypeScript DSP + quantized/binary weights (`frontend/public/offline/`) | Browser `localStorage` + pure-TS `%PDF-1.4` | Static HTTPS CDN only | [pulsesense-ecg-app.web.app](https://pulsesense-ecg-app.web.app) |
| **Android APK (Capacitor)** | On-device TypeScript DSP + `dl_weights.bin` / `rf_weights.bin` | On-device `localStorage` + Web Share / PDF download | **100% Offline** | Build via `frontend/android` |
| **Full-Stack Dev / Server** | FastAPI + TensorFlow/Keras + scikit-learn/XGBoost + `wfdb` | SQLite (`data/pulsesense.db`) + ReportLab PDF | Local / LAN HTTPS (`Caddyfile` / Docker) | `localhost:3000` + `:8000` |

---

## Scientific Guardrails & Modality Isolation

PulseSense enforces strict biophysical boundaries in both UI and backend validation:

1. **ECG Signals Only Enter ECG Classifiers:** Only real ECG sources (built-in `Demo` MIT-BIH test beats, uploaded `.csv` / WFDB `.dat + .hea`, and `AD8232 + ESP32` BLE streams) are classified into AAMI EC57 classes (`N`, `S`, `V`, `F`, `Q`).
2. **Audio & Camera Are Rhythm-Only:**
   - **Live Listen (Chest Microphone):** Captures raw `getUserMedia` audio (`echoCancellation`, `noiseSuppression`, `autoGainControl` disabled), band-passes **20–200 Hz**, measures `> 350 Hz` room/speech noise, detects `S1` energy peaks, and enforces a **30-second clean-signal gate**.
   - **Camera PPG:** Uses rear camera optical pulse absorption with automatic **LED flashlight (`torch`)** activation (plus bright-room fallback when unsupported) and the same **30-second clean contact gate**.
   - Neither sensor ever calls ECG arrhythmia classification—both output only BPM, RMSSD, irregularity score, signal quality, and `"Regular"`, `"Possibly irregular, record an ECG"`, or `"Could not read"`.
3. **Symptom Context Isolation & 112 Safety Trigger:** Age, medications, known conditions, and symptoms are stored locally for Doctor PDF reports and **never fed to ML models**. Red-flag symptoms (`chest_pain`, `fainting`, `severe_breathlessness`) or heavy abnormal ECG burden trigger an **Emergency Guidance & SOS Card** with 1-tap `112` calling and GPS-assisted nearby emergency hospital search.
4. **Device-Local Privacy:** Consent gating before history storage, zero server upload of raw mic audio or camera frames, and one-click **Delete All Data**.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Inputs["Modality-Isolated Inputs"]
        M["Chest Microphone (20–200 Hz PCG)"]
        C["Rear Camera + Auto-Torch (PPG)"]
        B["AD8232 + ESP32 (250 Hz BLE)"]
        F["Manual ECG Upload (.csv / WFDB .dat+.hea) & Demo Library"]
    end

    subgraph Frontend["Next.js 15 + TypeScript + Tailwind + OGL Shader"]
        DSP["Rhythm DSP (rhythmDsp.ts) · 30s Gate · 8 kHz WAV"]
        TSML["Offline 125 Hz Pipeline + Inference (dl_weights.bin / rf_weights.bin)"]
        UI["Waveform Highlights · 1D Grad-CAM · Meniscus Nav · SOS Maps/112 · PDF"]
    end

    subgraph Backend["Optional FastAPI Server (:8000)"]
        API["REST + /ws/ecg-stream WebSocket"]
        PY["Shared 125 Hz Pipeline (ml/preprocessing.py)"]
        DB["SQLite + ReportLab Doctor PDF"]
    end

    M --> DSP --> UI
    C --> DSP
    B -->|"Web Bluetooth"| UI
    F --> TSML --> UI
    F -->|"When online backend active"| API --> PY --> DB
```

---

## Core Features

- **Problem-Highlighted ECG Analysis Graphs:** Non-normal (`S`, `V`, `F`, `Q`) and `Uncertain` beats are shaded directly across the continuous 125 Hz ECG timeline with tap-to-inspect **1D Grad-CAM** attention heatmaps and interactive **Beat Replay**.
- **Plain-Language Interpretation & SOS Guidance:** Every ECG and rhythm screening renders an **In Simple Words** summary tailored for non-clinical users, paired with **Emergency Guidance + SOS (`tel:112` + Nearest Hospital Maps)** when red-flag symptoms or high abnormal beat burden appear.
- **Resilient Manual ECG Upload (`up to 150 MB`):**
  - Supports continuous 1-column / multi-column / single-row `.csv` waveforms, pre-segmented 187/188-column Kaggle beat CSVs (via fast 512 KB header-peek + 2 MB slice parsing), and MIT-BIH **WFDB `.dat + .hea`** pairs (formats `212` and `16`).
  - Merges sequential `.dat` then `.hea` file selections on mobile pickers and skips `.atr` annotation files gracefully.
- **Real-Time Live Listen Playback:** Records continuous `20–200 Hz` heart audio locally into standard **`8000 Hz` normalized PCM WAV** for immediate in-browser replay and `.wav` download.
- **Downloadable Doctor Screening PDF & History Trends:** Automatic local persistence (`localStorage` offline / SQLite on backend), cross-session BPM & abnormal-% trend charts, symptom diary updates (`PATCH /api/history/{id}/symptoms`), and instant single-page A4 Doctor PDF export.

---

## Data, Shared Preprocessing & Measured ML Benchmarks

All metrics below are measured directly from trained checkpoints with **zero test-set leakage** ([phase2_evaluation_report.md](reports/phase2_evaluation_report.md), [PROJECT_REPORT.md](reports/PROJECT_REPORT.md)).

### 1. Datasets & Leakage Audit
- **Kaggle Arrhythmia Heartbeat Dataset (`shayanfazeli/heartbeat`):** Verified 109,446 beats (`mitbih_train.csv`: 87,554; `mitbih_test.csv`: 21,892) at **125 Hz, 187 samples/beat** across 5 classes. Fixed the baseline notebook's `iloc[:, :186]` off-by-one truncation and replaced test-set validation leakage with a held-out 15% stratified training validation split.
- **PhysioNet Raw MIT-BIH (`wfdb`):** Downloaded all 48 dual-lead 360 Hz recordings and partitioned strictly by patient under AAMI EC57:
  - `DS1_TRAIN` (17 patients): **39,980** beats
  - `DS1_VAL` (5 patients): **11,037** beats *(used exclusively for model selection & temperature calibration)*
  - `DS2_TEST` (22 unseen patients): **49,704** beats *(4 paced records excluded per AAMI EC57)*

### 2. Shared 125 Hz Preprocessing Pipeline (`ml/preprocessing.py` ↔ `offlineEcgPreprocess.ts`)
1. Rational polyphase resampling to **125 Hz**
2. Two-stage median baseline wander removal (`200 ms + 600 ms`) + `40 Hz` 4th-order zero-phase Butterworth LPF
3. QRS bandpass (`5–15 Hz`), derivative-squared MWI, and adaptive R-peak detection:
   - MIT-BIH Record `100`: **100.00% Sensitivity / 100.00% PPV** (2,273 beats)
   - MIT-BIH Record `106`: **99.85% Sensitivity / 99.95% PPV** (2,027 beats)
   - MIT-BIH Record `119`: **100.00% Sensitivity / 99.95% PPV** (1,987 beats)
   - MIT-BIH Record `200`: **99.88% Sensitivity / 99.92% PPV** (2,601 beats)
4. 10-second `[0, 1]` min-max scaling, R-R adaptive beat slicing (`1.2 * T` zero-padded to 187), and 67-dimensional wavelet (`db4`), morphological, statistical, and R-R interval feature extraction.

### 3. Imbalance Strategy Ablation (`DS1_VAL`, Notebook CNN)

| Strategy | Val Accuracy | Val Macro F1 (`N,S,V,F`) | Val Macro F1 (All 5) | Val ROC-AUC |
| :--- | ---: | ---: | ---: | ---: |
| `class_weights` | 0.9394 | 0.4370 | 0.3496 | 0.7931 |
| `focal_loss` | 0.5243 | 0.2324 | 0.1859 | 0.6602 |
| **`aug_oversample`** *(selected)* | 0.9334 | **0.4609** | **0.3688** | **0.8435** |

### 4. Model Comparison: Inter-Patient (`DS1 → DS2`) vs. Beat-Level (`Kaggle`)

| Split | Model | Val Macro F1 (`N,S,V,F`) | Test Acc | Test Macro F1 (`N,S,V,F`) | Test ROC-AUC | Test ECE | Size (MB) | Latency (ms/beat) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DS1 → DS2** | `random_forest` *(selected)* | **0.4535** | 0.9399 | 0.4708 | 0.8586 | 0.0352 | 6.41 | 0.0113 |
| **DS1 → DS2** | `svm_rbf` | 0.4345 | **0.9407** | **0.5633** | 0.8528 | 0.0219 | 0.52 | 0.2091 |
| **DS1 → DS2** | `xgboost` | 0.4421 | 0.9361 | 0.5588 | **0.9183** | **0.0104** | 0.91 | 0.0060 |
| **DS1 → DS2** | `notebook_cnn` *(Grad-CAM DL)* | 0.4508 | 0.7792 | 0.3370 | 0.8078 | 0.0670 | 1.42 | 0.0802 |
| **DS1 → DS2** | `resnet1d` | 0.4498 | 0.8363 | 0.4051 | 0.8368 | 0.0619 | 1.39 | 0.0698 |
| **DS1 → DS2** | `cnn_bilstm_attention` | 0.4440 | 0.9048 | 0.4135 | 0.7572 | 0.0220 | 0.90 | 0.1057 |
| **Kaggle** | `xgboost` *(selected)* | **0.9008** | **0.9752** | **0.8846** | 0.9904 | 0.0020 | 1.84 | **0.0037** |
| **Kaggle** | `random_forest` | 0.8781 | 0.9721 | 0.8625 | **0.9919** | **0.0018** | 28.42 | 0.0120 |
| **Kaggle** | `cnn_bilstm_attention` *(Grad-CAM DL)* | 0.8095 | 0.9501 | 0.8035 | 0.9851 | 0.0054 | **0.90** | 0.2425 |

> [!NOTE]
> **Key Research Takeaway:** Random beat-level splits (`Kaggle`) achieve 97.52% accuracy because heartbeats from the same patients appear in both training and test splits. Under strict patient-disjoint evaluation (`DS1 → DS2`), classical models using explicit R-R interval context (`svm_rbf`, `xgboost`, `random_forest`) generalize substantially better on unseen patients than waveform-only deep networks.

---

## Hardware Integration (`AD8232 + ESP32` BLE)

> [!WARNING]
> **Electrical Safety Requirement:** Always power the ESP32 + AD8232 solely from an isolated LiPo battery or standalone battery bank when electrodes are attached to skin. Never connect mains USB chargers or grounded laptops during recording.

| AD8232 Pin | ESP32 GPIO | Function |
| :--- | :--- | :--- |
| `3.3V` | `3V3` | Isolated 3.3V supply |
| `GND` | `GND` | Common reference |
| `OUTPUT` | `GPIO 34` | 250 Hz analog ECG output |
| `LO+` | `GPIO 32` | Lead-off positive detection |
| `LO-` | `GPIO 33` | Lead-off negative detection |

Firmware sketch: [hardware/esp32_ad8232_ble/pulsesense_ecg_ble.ino](hardware/esp32_ad8232_ble/pulsesense_ecg_ble.ino)

---

## Repository Structure

```text
├── ml/                        # Shared 125 Hz preprocessing, 67-dim features, ML/DL training, calibration, Grad-CAM
├── backend/                   # FastAPI REST + /ws/ecg-stream WebSocket API, SQLite persistence, ReportLab PDFs
├── frontend/                  # Next.js 15 + TypeScript + Tailwind + OGL Orb + Meniscus UI + Capacitor Android
│   ├── public/offline/        # Binary Float32 weights (dl_weights.bin, rf_weights.bin), DSP filters & sample library
│   ├── lib/                   # Offline TS preprocessing, calibrated inference, Grad-CAM, PDF 1.4 & rhythm DSP
│   └── android/               # Capacitor Android project producing standalone offline APK
├── hardware/esp32_ad8232_ble/ # Arduino BLE GATT streamer (250 Hz, battery only)
├── data/samples/              # Ready-to-upload 15 s continuous MIT-BIH CSV samples (Records 100 & 200 @ 360 Hz)
├── scripts/                   # Weight exporter (export_offline_models.py), dev HTTPS proxy & launcher
├── deploy/                    # Caddy HTTPS reverse proxy & Docker Compose manifests
├── docs/                      # Detailed architecture documentation (ARCHITECTURE.md)
├── reports/                   # Phase 1 & 2 evaluation reports + PROJECT_REPORT.md
└── tests/                     # Python preprocessing, ML evaluation, and FastAPI test suites
```

---

## Quickstart & Deployment

### 1. Local Full-Stack (FastAPI + Next.js)
```powershell
# Terminal 1 — Python Backend (:8000)
pip install -r requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — Next.js Frontend (:3000)
npm --prefix frontend install
npm --prefix frontend run build
npm --prefix frontend run start -- -p 3000
```
For mobile testing (`getUserMedia` / Web Bluetooth require HTTPS on LAN), run Caddy (`caddy run --config deploy/Caddyfile`) or `cd deploy && docker compose up --build`.

### 2. Standalone Static Export & Firebase Hosting Deploy
```powershell
$env:NEXT_PUBLIC_OFFLINE_STANDALONE="1"
npm --prefix frontend run build
npx -y firebase-tools@latest deploy --only hosting --project pulsesense-ecg-app
```

### 3. Build Offline Android APK
```powershell
$env:NEXT_PUBLIC_OFFLINE_STANDALONE="1"
npm --prefix frontend run build
cd frontend && npx cap copy android
cd android && .\gradlew.bat assembleDebug --offline
```

---

## Automated Verification Suite

```powershell
# Python ML, shared preprocessing parity & FastAPI API tests (17 tests total)
pytest -v

# Frontend rhythm DSP, 8 kHz WAV header, silence/speech rejection & offline TS/Python parity (11 tests)
node --import ./frontend/tests/tsResolveLoader.mjs --test frontend/tests/offlineParity.test.ts frontend/tests/rhythmDsp.test.ts
```

Verified highlights:
- Bit-for-bit training vs. inference preprocessing match (`atol=1e-12`).
- Offline TypeScript CNN/Grad-CAM inference matches Python within `< 0.003` probability and `< 0.01` saliency delta.
- Live Listen DSP passes silence (`0.0001` RMS) and `> 350 Hz` speech/room noise rejection, irregular rhythm flagging, strict 30 s gating, and `>= 8000 Hz` PCM WAV encoding.

---

<div align="center">

Built as an educational cardiac screening & signal-processing prototype using MIT-BIH Arrhythmia data (PhysioNet) and AAMI EC57 standards.

</div>
