# PulseSense Phase 2 Model Comparison & Evaluation Report

All metrics below are measured directly from trained checkpoints with **zero test-set leakage**:
- **Model selection & calibration** use validation sets only (`15%` stratified val for Kaggle; 5 disjoint validation patients `DS1_VAL` for inter-patient).
- **Inter-patient test (`DS2_TEST`)** contains 22 patients never seen in training or validation.
- Under strict AAMI EC57 DS1/DS2 (excluding 4 paced records), Class `Q` has only 8 beats in DS1 and 7 in DS2; therefore both 5-class `Macro F1` and major-class `Macro F1 (N,S,V,F)` are reported honestly.

## 1. Imbalance Strategy Comparison (DS1 Validation Patients, Notebook CNN)

| Strategy | Val Accuracy | Val Macro F1 (N,S,V,F) | Val Macro F1 (All 5) | Val ROC-AUC |
|---|---:|---:|---:|---:|
| `class_weights` | 0.9394 | 0.4370 | 0.3496 | 0.7931 |
| `focal_loss` | 0.5243 | 0.2324 | 0.1859 | 0.6602 |
| `aug_oversample` | 0.9334 | 0.4609 | 0.3688 | 0.8435 |

Selected DL imbalance strategy (by DS1_VAL): **`aug_oversample`**

## 2. Inter-Patient Split (DS1 Train/Val -> DS2 Test, R-R Features Enabled for ML)
- **Selected model (by validation macro F1):** `random_forest`
- **Selected DL model for Grad-CAM:** `notebook_cnn`

| Model | Val Macro F1 (Major) | Test Acc | Test Macro F1 (Major) | Test Macro F1 (All 5) | Test ROC-AUC | Test ECE | Size (MB) | Latency (ms/beat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_forest` | 0.4535 | 0.9399 | 0.4708 | 0.3766 | 0.8586 | 0.0352 | 6.41 | 0.0113 |
| `svm_rbf` | 0.4345 | 0.9407 | 0.5633 | 0.4507 | 0.8528 | 0.0219 | 0.52 | 0.2091 |
| `xgboost` | 0.4421 | 0.9361 | 0.5588 | 0.4471 | 0.9183 | 0.0104 | 0.91 | 0.0060 |
| `notebook_cnn` | 0.4508 | 0.7792 | 0.3370 | 0.2982 | 0.8078 | 0.0670 | 1.42 | 0.0802 |
| `resnet1d` | 0.4498 | 0.8363 | 0.4051 | 0.3241 | 0.8368 | 0.0619 | 1.39 | 0.0698 |
| `cnn_bilstm_attention` | 0.4440 | 0.9048 | 0.4135 | 0.3308 | 0.7572 | 0.0220 | 0.90 | 0.1057 |

### Per-Class Test Breakdown (`notebook_cnn`)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| N | 0.9697 | 0.8109 | 0.8832 | 44251 |
| S | 0.0461 | 0.0261 | 0.0333 | 1837 |
| V | 0.2823 | 0.8659 | 0.4258 | 3221 |
| F | 0.0034 | 0.0155 | 0.0056 | 388 |
| Q | 0.1429 | 0.1429 | 0.1429 | 7 |

## 3. Kaggle Beat-Level Split (mitbih_train -> mitbih_test, Waveform Features Only)
- **Selected model (by validation macro F1):** `xgboost`
- **Selected DL model for Grad-CAM:** `cnn_bilstm_attention`

| Model | Val Macro F1 (Major) | Test Acc | Test Macro F1 (Major) | Test Macro F1 (All 5) | Test ROC-AUC | Test ECE | Size (MB) | Latency (ms/beat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_forest` | 0.8781 | 0.9721 | 0.8625 | 0.8625 | 0.9919 | 0.0018 | 28.42 | 0.0120 |
| `svm_rbf` | 0.8454 | 0.9678 | 0.8413 | 0.8413 | 0.9774 | 0.0046 | 1.66 | 0.5681 |
| `xgboost` | 0.9008 | 0.9752 | 0.8846 | 0.8846 | 0.9904 | 0.0020 | 1.84 | 0.0037 |
| `notebook_cnn` | 0.7987 | 0.9428 | 0.7907 | 0.7907 | 0.9882 | 0.0028 | 1.42 | 0.0851 |
| `resnet1d` | 0.7632 | 0.9254 | 0.7521 | 0.7521 | 0.9829 | 0.0127 | 1.39 | 0.1732 |
| `cnn_bilstm_attention` | 0.8095 | 0.9501 | 0.8035 | 0.8035 | 0.9851 | 0.0054 | 0.90 | 0.2425 |

### Per-Class Test Breakdown (`cnn_bilstm_attention`)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| N | 0.9896 | 0.9538 | 0.9714 | 18118 |
| S | 0.4928 | 0.7374 | 0.5908 | 556 |
| V | 0.8580 | 0.9558 | 0.9043 | 1448 |
| F | 0.4599 | 0.8148 | 0.5880 | 162 |
| Q | 0.9376 | 0.9900 | 0.9631 | 1608 |

## 4. Calibration & Grad-CAM Verification
- **Production inter-patient DL model:** `D:\DL PROJECT\models\interpatient_ds1_ds2\interpatient_ds1_ds2_notebook_cnn.keras` (Temp=1.9368, Uncertain threshold=0.5)
- **Grad-CAM sanity check on real DS2 test beats:** 5 classes explained, non-zero waveform heatmaps in `[0, 1]`.
