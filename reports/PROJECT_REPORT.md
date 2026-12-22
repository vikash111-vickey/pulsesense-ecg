# PulseSense: Final Engineering & Evaluation Report

**Status:** Educational Screening Prototype (Not a Medical Device)  
**Scope:** 5 AAMI EC57 Heartbeat Classes (`N`, `S`, `V`, `F`, `Q`)

---

## 1. Data Exploration & Kaggle Baseline Audit (Phase 1)
- **Kaggle Kernel Audited:** `gregoiredc/arrhythmia-on-ecg-classification-using-cnn` (`notebooks/kaggle_baseline/arrhythmia-on-ecg-classification-using-cnn.ipynb`).
- **Dataset Confirmed:** `shayanfazeli/heartbeat` (`mitbih_train.csv`: 87,554 rows; `mitbih_test.csv`: 21,892 rows; **109,446** total beats, **125 Hz**, **187 samples** in columns `0..186`, integer class `0..4` in column `187`).
- **Notebook Issues Identified & Fixed:**
  1. The Kaggle notebook sliced `iloc[:, :186]` (dropping the 187th sample) and passed `(X_test, y_test)` directly to `model.fit(..., validation_data=...)`.
  2. PulseSense uses all 187 samples and enforces a held-out 15% stratified validation split on `mitbih_train.csv` so `mitbih_test.csv` is never touched during training or selection.
- **Raw PhysioNet MIT-BIH (`wfdb`):** All 48 records downloaded (360 Hz, 2 leads/record) and partitioned under standard AAMI EC57 patient-disjoint splits:
  - **DS1 Train (17 patients):** `N=35,724`, `S=729`, `V=3,138`, `F=381`, `Q=8` (39,980 beats)
  - **DS1 Val (5 patients):** `N=10,138`, `S=215`, `V=650`, `F=34`, `Q=0` (11,037 beats)
  - **DS2 Test (22 unseen patients):** `N=44,251`, `S=1,837`, `V=3,221`, `F=388`, `Q=7` (49,704 segmented beats)
  - **Paced Records (4 records excluded from strict DS1/DS2):** `N=506`, `V=227`, `Q=8,028` (8,761 beats)

---

## 2. Shared Preprocessing Verification (Phase 1)
One shared module (`ml/preprocessing.py`) powers both DS1/DS2 training and live/file API inference:
1. Rational polyphase resampling (`resample_poly`) to **125 Hz**.
2. Baseline wander removal (`200 ms + 600 ms` two-stage median filter) + `40 Hz` 4th-order zero-phase Butterworth LPF.
3. QRS bandpass (`5–15 Hz`) + derivative-squared MWI + local 4 s adaptive threshold R-peak detection.
4. 10-second window `[0, 1]` min-max scaling, median R-R interval `T`, slicing `[R_i : R_i + 1.2T]`, zero-padding to `187` samples, plus 4 R-R features where raw continuous signals exist.

**Measured R-peak Detection Accuracy on Raw MIT-BIH Records (`reports/phase1_data_exploration.json`):**
- Record `100`: **100.00% Sensitivity**, **100.00% PPV** (2,273 beats)
- Record `106`: **99.85% Sensitivity**, **99.95% PPV** (2,027 beats)
- Record `119`: **100.00% Sensitivity**, **99.95% PPV** (1,987 beats)
- Record `200`: **99.88% Sensitivity**, **99.92% PPV** (2,601 beats)
- `test_training_and_inference_preprocessing_match_exactly` confirms bit-for-bit identical beats (`atol=1e-12`).

---

## 3. Model Comparison, Imbalance Ablation & Calibration (Phase 2)

### 3.1 Imbalance Strategy Comparison (`DS1_VAL`, Notebook CNN)
Oversampling + waveform augmentation (Gaussian noise, scaling, small shifts) was applied strictly to `X_train`:

| Strategy | Val Accuracy | Val Macro F1 (N,S,V,F) | Val Macro F1 (All 5) | Val ROC-AUC |
|---|---:|---:|---:|---:|
| `class_weights` | 0.9394 | 0.4370 | 0.3496 | 0.7931 |
| `focal_loss` | 0.5243 | 0.2324 | 0.1859 | 0.6602 |
| `aug_oversample` | 0.9334 | **0.4609** | **0.3688** | **0.8435** |

### 3.2 Inter-Patient DS1/DS2 vs Kaggle Beat-Level Split (`reports/phase2_evaluation.json`)
All models were selected strictly by validation macro F1 (`DS1_VAL` or Kaggle 15% val) and calibrated via temperature scaling:

| Split | Model | Val Macro F1 (Major) | Test Acc | Test Macro F1 (Major) | Test ROC-AUC | Test ECE | Size (MB) | ms/beat |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DS1→DS2 | `random_forest` *(selected)* | **0.4535** | 0.9399 | 0.4708 | 0.8586 | 0.0352 | 6.41 | 0.0113 |
| DS1→DS2 | `svm_rbf` | 0.4345 | **0.9407** | **0.5633** | 0.8528 | 0.0219 | 0.52 | 0.2091 |
| DS1→DS2 | `xgboost` | 0.4421 | 0.9361 | 0.5588 | **0.9183** | **0.0104** | 0.91 | 0.0060 |
| DS1→DS2 | `notebook_cnn` *(selected DL)* | 0.4508 | 0.7792 | 0.3370 | 0.8078 | 0.0670 | 1.42 | 0.0802 |
| DS1→DS2 | `resnet1d` | 0.4498 | 0.8363 | 0.4051 | 0.8368 | 0.0619 | 1.39 | 0.0698 |
| DS1→DS2 | `cnn_bilstm_attention` | 0.4440 | 0.9048 | 0.4135 | 0.7572 | 0.0220 | 0.90 | 0.1057 |
| Kaggle | `random_forest` | 0.8781 | 0.9721 | 0.8625 | **0.9919** | **0.0018** | 28.42 | 0.0120 |
| Kaggle | `svm_rbf` | 0.8454 | 0.9678 | 0.8413 | 0.9774 | 0.0046 | 1.66 | 0.5681 |
| Kaggle | `xgboost` *(selected)* | **0.9008** | **0.9752** | **0.8846** | 0.9904 | 0.0020 | 1.84 | **0.0037** |
| Kaggle | `notebook_cnn` | 0.7987 | 0.9428 | 0.7907 | 0.9882 | 0.0028 | 1.42 | 0.0851 |
| Kaggle | `resnet1d` | 0.7632 | 0.9254 | 0.7521 | 0.9829 | 0.0127 | 1.39 | 0.1732 |
| Kaggle | `cnn_bilstm_attention` *(selected DL)* | 0.8095 | 0.9501 | 0.8035 | 0.9851 | 0.0054 | **0.90** | 0.2425 |

**Key Scientific Finding:** Beat-level Kaggle splits reach 97.52% accuracy / 0.8846 macro F1 because the same patients appear in both train and test. Under strict patient-disjoint `DS1 → DS2`, waveform-only DL models struggle on premature supraventricular (`S`) beats without R-R timing, whereas classical ML baselines with R-R interval features generalize substantially better (`svm_rbf` 0.5633, `xgboost` 0.5588 major-class macro F1).

---

## 4. System Implementation & Verification Summary (Phases 3–7)
- **Backend (`backend/`):** FastAPI REST + `/ws/ecg-stream` WebSocket, SQLite history with consent and full deletion, ReportLab doctor PDF reports, and 17/17 passing pytest tests.
- **Frontend (`frontend/`):** Next.js 15 + TypeScript + Tailwind + OGL WebGL orb (shaders externalized outside React, single `useHeartAudio` stream, ref callbacks + throttled state, single pulse per beat, reduced-motion/hidden-tab/low-power safeguards), Live Listen + Camera PPG (with 30s gate and torch-unsupported fallback), AD8232+ESP32 BLE + wiring diagram, History trends & symptom diary, and installable PWA.
- **Automated Verification Status:**
  - Sample & uploaded ECG classification + calibrated confidence + 187-point Grad-CAM verified end-to-end.
  - Silence, >350 Hz speech/room noise rejection, regular 72 BPM, irregular rhythm, and 30s gate verified via `node --test frontend/tests/rhythmDsp.test.ts` (5/5 pass).
  - **Physical Hardware Verification Pending User Session:** Live Listen vs manual pulse count on a physical phone over HTTPS (`Caddyfile` / `docker-compose`) and physical ESP32+AD8232 BLE pairing.
