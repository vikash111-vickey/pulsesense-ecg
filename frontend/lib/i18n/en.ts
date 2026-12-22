export const en = {
  appName: "PulseSense",
  subtitle: "ECG-Based Arrhythmia Screening Prototype",
  prototypeBadge: "Educational Screening Prototype — Not a Medical Device",
  emergencyCall: "112 (India Emergency)",
  nav: {
    home: "Home",
    analyze: "ECG Analysis",
    results: "Results",
    liveListen: "Live Listen",
    camera: "Camera PPG",
    sensor: "BLE Sensor",
    history: "History",
    modelLab: "Model Lab",
    learn: "Learn",
    about: "About",
  },
  home: {
    headline: "Calm, transparent ECG beat screening.",
    description:
      "PulseSense separates normal from abnormal heartbeats across the 5 AAMI categories (N, S, V, F, Q), highlights waveform regions with Grad-CAM, and surfaces calibrated confidence.",
    ctaAnalyze: "Analyze ECG or Demo Beats",
    ctaModelLab: "Compare Trained Models",
    statusRegular: "Ready — Educational Screening Mode",
    scientificNote:
      "Arrhythmia beat classes come only from real ECG data or labeled Demo ECG samples. PulseSense does not detect heart attacks or atrial fibrillation.",
  },
  toneLabels: {
    teal: "Regular",
    amber: "Uncertain / Caution",
    red: "Abnormal Beats Detected",
  },
  symptoms: {
    title: "Symptom & Context Diary (Optional)",
    helper:
      "Stored locally with your session for your doctor report. Never fed into the ECG model.",
    urgentTitle: "Urgent Medical Warning",
    urgentBody:
      "Chest pain, fainting, or severe breathlessness can be life-threatening. Call emergency services (112 in India) immediately, regardless of any result shown here.",
  },
  classes: {
    N: {
      title: "N — Normal / Bundle Branch Group",
      summary: "Baseline normal heartbeats and grouped bundle-branch/escape variants.",
    },
    S: {
      title: "S — Supraventricular Ectopic Beat",
      summary: "Early beat starting in the upper heart chambers (atria or AV junction).",
    },
    V: {
      title: "V — Ventricular Ectopic Beat",
      summary: "Early or escape beat starting in the lower pumping chambers (ventricles).",
    },
    F: {
      title: "F — Fusion Beat",
      summary: "Blended beat caused when normal and ventricular impulses meet simultaneously.",
    },
    Q: {
      title: "Q — Unknown or Paced Beat",
      summary: "Artificial pacemaker beat or beat that cannot be reliably categorized.",
    },
  },
} as const;

export type TranslationDict = typeof en;
