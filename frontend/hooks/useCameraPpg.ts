"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  computeRhythmSummary,
  REQUIRED_CLEAN_SECONDS,
  type RhythmStatus,
} from "@/lib/rhythmDsp";

export interface CameraPpgMetrics {
  isRunning: boolean;
  torchSupported: boolean | null;
  torchEnabled: boolean;
  fingerDetected: boolean;
  elapsedSeconds: number;
  cleanSeconds: number;
  gateMet: boolean;
  bpm: number | null;
  rmssdMs: number | null;
  irregularityScore: number | null;
  signalQuality: number;
  rhythmStatus: RhythmStatus;
  coachTip: string;
  waveformPreview: number[];
  beatTimestampsSec: number[];
  error: string | null;
}

const INITIAL_PPG: CameraPpgMetrics = {
  isRunning: false,
  torchSupported: null,
  torchEnabled: false,
  fingerDetected: false,
  elapsedSeconds: 0,
  cleanSeconds: 0,
  gateMet: false,
  bpm: null,
  rmssdMs: null,
  irregularityScore: null,
  signalQuality: 0,
  rhythmStatus: "Could not read",
  coachTip: "Give consent, then gently cover the rear camera lens with your fingertip.",
  waveformPreview: [],
  beatTimestampsSec: [],
  error: null,
};

export interface CameraPpgCompletedSummary {
  rhythmStatus: RhythmStatus;
  bpm: number | null;
  rmssdMs: number | null;
  irregularityScore: number | null;
  signalQuality: number;
  elapsedSeconds: number;
  cleanSeconds: number;
  beatTimestampsSec: number[];
}

/**
 * Rear-camera + torch photoplethysmography (PPG) hook.
 * Automatically turns on rear LED torch when supported, detects fingertip pulse peaks,
 * enforces the 30s clean gate, and computes heart rate, RMSSD, and regularity only — NEVER ECG classes.
 */
export function useCameraPpg(options?: {
  onBeat?: (timestampSec: number) => void;
  onComplete?: (summary: CameraPpgCompletedSummary) => void;
}) {
  const [metrics, setMetrics] = useState<CameraPpgMetrics>(INITIAL_PPG);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureVideoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const finalizeRef = useRef<(() => void) | null>(null);
  const torchSupportedRef = useRef<boolean | null>(null);
  const torchEnabledRef = useRef<boolean>(false);
  const lastBeatTimeMsRef = useRef<number>(0);
  const ppgEnergyRef = useRef<number>(0);
  const onBeatRef = useRef(options?.onBeat);
  const onCompleteRef = useRef(options?.onComplete);
  onBeatRef.current = options?.onBeat;
  onCompleteRef.current = options?.onComplete;

  const cleanupCamera = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => {
        try {
          if (t.kind === "video" && torchEnabledRef.current && typeof t.applyConstraints === "function") {
            void t.applyConstraints({ advanced: [{ torch: false } as MediaTrackConstraintSet] }).catch(() => {});
          }
        } catch {
          // ignore
        }
        t.stop();
      });
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (captureVideoRef.current) {
      captureVideoRef.current.srcObject = null;
      captureVideoRef.current = null;
    }
    torchEnabledRef.current = false;
    ppgEnergyRef.current = 0;
  }, []);

  const stop = useCallback(() => {
    if (finalizeRef.current) {
      const fn = finalizeRef.current;
      finalizeRef.current = null;
      fn();
      return;
    }
    cleanupCamera();
    setMetrics((prev) => ({
      ...prev,
      isRunning: false,
      torchEnabled: false,
      rhythmStatus:
        prev.cleanSeconds >= REQUIRED_CLEAN_SECONDS ? prev.rhythmStatus : "Could not read",
    }));
  }, [cleanupCamera]);

  const start = useCallback(async () => {
    cleanupCamera();
    finalizeRef.current = null;
    torchSupportedRef.current = null;
    torchEnabledRef.current = false;

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia
    ) {
      setMetrics({
        ...INITIAL_PPG,
        error: "Camera access requires HTTPS in a modern browser.",
      });
      return;
    }

    const tryEnableTorch = async (track: MediaStreamTrack | undefined) => {
      if (!track || track.readyState !== "live") return;
      try {
        if (typeof track.getCapabilities === "function") {
          const caps = track.getCapabilities() as MediaTrackCapabilities & { torch?: boolean };
          if (caps.torch) {
            torchSupportedRef.current = true;
            await track.applyConstraints({
              advanced: [{ torch: true } as MediaTrackConstraintSet],
            });
            torchEnabledRef.current = true;
            return;
          }
          if (caps.torch === false) {
            torchSupportedRef.current = false;
          }
        }
        // Fallback attempt for browsers where capabilities.torch is omitted but torch constraint works
        await track.applyConstraints({
          advanced: [{ torch: true } as MediaTrackConstraintSet],
        });
        torchSupportedRef.current = true;
        torchEnabledRef.current = true;
      } catch {
        if (torchSupportedRef.current === null) torchSupportedRef.current = false;
      }
    };

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 320 },
          height: { ideal: 240 },
          frameRate: { ideal: 30 },
        },
      });
      streamRef.current = stream;

      const track = stream.getVideoTracks()[0];
      await tryEnableTorch(track);

      // Always keep an internal off-screen video playing immediately so conditionally mounted <video> preview never blocks pixel reading
      const capVideo = document.createElement("video");
      capVideo.muted = true;
      capVideo.playsInline = true;
      capVideo.autoplay = true;
      capVideo.srcObject = stream;
      captureVideoRef.current = capVideo;
      await capVideo.play().catch(() => undefined);

      if (videoRef.current && videoRef.current.srcObject !== stream) {
        videoRef.current.srcObject = stream;
        void videoRef.current.play().catch(() => undefined);
      }

      // Some Android Chrome builds expose Camera2 torch capabilities only after video.play() renders first frames
      if (!torchEnabledRef.current && track) {
        window.setTimeout(() => {
          if (streamRef.current === stream && !torchEnabledRef.current) {
            void tryEnableTorch(track);
          }
        }, 250);
        window.setTimeout(() => {
          if (streamRef.current === stream && !torchEnabledRef.current) {
            void tryEnableTorch(track);
          }
        }, 700);
      }

      const canvas = document.createElement("canvas");
      canvas.width = 64;
      canvas.height = 64;
      const ctx2d = canvas.getContext("2d", { willReadFrequently: true });

      const startMs = performance.now();
      let lastFrameMs = startMs;
      let lastUiPushMs = 0;
      let cleanAccumSec = 0;
      let dcMean = 0;
      let smoothAc = 0;
      let prevAc = 0;
      let rising = false;
      let acPeakScale = 0.6;
      const beatTimesSec: number[] = [];
      const waveHistory: number[] = [];
      let lastFingerDetected = false;

      finalizeRef.current = () => {
        cleanupCamera();
        const elapsedSec = (performance.now() - startMs) / 1000;
        const summary = computeRhythmSummary(
          beatTimesSec,
          cleanAccumSec,
          REQUIRED_CLEAN_SECONDS
        );
        const gateMet = cleanAccumSec >= REQUIRED_CLEAN_SECONDS;
        const q = lastFingerDetected || gateMet ? 0.85 : cleanAccumSec > 2 ? 0.55 : 0.12;
        const completed: CameraPpgCompletedSummary = {
          rhythmStatus: summary.status,
          bpm: summary.bpm,
          rmssdMs: summary.rmssdMs,
          irregularityScore: summary.irregularityScore,
          signalQuality: q,
          elapsedSeconds: Number(elapsedSec.toFixed(1)),
          cleanSeconds: Number(cleanAccumSec.toFixed(1)),
          beatTimestampsSec: [...beatTimesSec],
        };
        setMetrics((prev) => ({
          ...prev,
          isRunning: false,
          torchEnabled: false,
          elapsedSeconds: completed.elapsedSeconds,
          cleanSeconds: completed.cleanSeconds,
          gateMet,
          bpm: completed.bpm,
          rmssdMs: completed.rmssdMs,
          irregularityScore: completed.irregularityScore,
          signalQuality: completed.signalQuality,
          rhythmStatus: completed.rhythmStatus,
          waveformPreview: [...waveHistory],
          beatTimestampsSec: completed.beatTimestampsSec,
          coachTip:
            completed.rhythmStatus === "Could not read"
              ? "Not enough clean 30s pulse signal. Keep finger lightly over the rear lens + flash."
              : "Camera PPG rhythm check complete.",
        }));
        onCompleteRef.current?.(completed);
      };

      const tick = (nowMs: number) => {
        if (!streamRef.current || !ctx2d) return;
        // Attach stream cleanly to visible preview <video> once React mounts it
        if (videoRef.current && videoRef.current.srcObject !== streamRef.current) {
          videoRef.current.srcObject = streamRef.current;
          void videoRef.current.play().catch(() => undefined);
        }
        const activeVid = captureVideoRef.current ?? videoRef.current;
        if (!activeVid) return;

        const dtSec = Math.min(0.1, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
        lastFrameMs = nowMs;

        if (activeVid.readyState >= 2) {
          ctx2d.drawImage(activeVid, 0, 0, 64, 64);
          const pixels = ctx2d.getImageData(16, 16, 32, 32).data;
          let rSum = 0;
          let gSum = 0;
          let bSum = 0;
          const count = pixels.length / 4;
          for (let i = 0; i < pixels.length; i += 4) {
            rSum += pixels[i];
            gSum += pixels[i + 1];
            bSum += pixels[i + 2];
          }
          const rMean = rSum / count;
          const gMean = gSum / count;
          const bMean = bSum / count;

          // Finger-on-lens check: strong red dominance vs green/blue
          const redDominance = rMean / Math.max(1, (gMean + bMean) * 0.5);
          const fingerDetected = rMean > 90 && redDominance > 1.45;
          lastFingerDetected = fingerDetected;

          if (dcMean === 0) dcMean = rMean;
          dcMean = 0.94 * dcMean + 0.06 * rMean;
          const ac = -(rMean - dcMean); // Inverted: systolic blood volume absorbs light
          smoothAc = 0.65 * smoothAc + 0.35 * ac;

          if (fingerDetected) {
            cleanAccumSec += dtSec;
            acPeakScale = 0.97 * acPeakScale + 0.03 * Math.max(0.3, Math.abs(smoothAc) * 1.5);
          }

          const normAc = smoothAc / Math.max(0.3, acPeakScale);
          ppgEnergyRef.current = fingerDetected
            ? Math.min(1, Math.max(0, 0.5 + normAc * 0.5))
            : 0;

          // Systolic peak detection with >= 350 ms refractory
          const elapsedSec = (nowMs - startMs) / 1000;
          if (fingerDetected) {
            if (smoothAc > prevAc) {
              rising = true;
            } else if (rising && prevAc > Math.max(0.18, acPeakScale * 0.35)) {
              rising = false;
              if (nowMs - lastBeatTimeMsRef.current > 350) {
                lastBeatTimeMsRef.current = nowMs;
                beatTimesSec.push(Number(elapsedSec.toFixed(3)));
                onBeatRef.current?.(elapsedSec);
              }
            } else {
              rising = false;
            }
          }
          prevAc = smoothAc;

          waveHistory.push(Number(Math.max(-1, Math.min(1, normAc)).toFixed(3)));
          if (waveHistory.length > 160) waveHistory.shift();

          // Auto-finalize cleanly when 30-second clean pulse gate completes
          if (cleanAccumSec >= REQUIRED_CLEAN_SECONDS && finalizeRef.current) {
            const fn = finalizeRef.current;
            finalizeRef.current = null;
            fn();
            return;
          }

          if (nowMs - lastUiPushMs >= 125) {
            lastUiPushMs = nowMs;
            const summary = computeRhythmSummary(
              beatTimesSec,
              cleanAccumSec,
              REQUIRED_CLEAN_SECONDS
            );
            const gateMet = cleanAccumSec >= REQUIRED_CLEAN_SECONDS;
            const isTorchOn = torchEnabledRef.current;

            let coachTip = "Cover the rear camera lens gently with your fingertip.";
            if (!fingerDetected) {
              coachTip = isTorchOn
                ? "Flashlight ON — cover the rear lens completely without pressing too hard."
                : "Torch unsupported/off — place your fingertip over the rear camera under a bright lamp.";
            } else if (!gateMet) {
              const rem = Math.max(0, Math.ceil(REQUIRED_CLEAN_SECONDS - cleanAccumSec));
              coachTip = `Pulse wave locked — keep fingertip steady (${rem}s left for 30s gate).`;
            } else {
              coachTip = "30-second clean pulse gate complete.";
            }

            setMetrics({
              isRunning: true,
              torchSupported: torchSupportedRef.current,
              torchEnabled: isTorchOn,
              fingerDetected,
              elapsedSeconds: Number(elapsedSec.toFixed(1)),
              cleanSeconds: Number(cleanAccumSec.toFixed(1)),
              gateMet,
              bpm: summary.bpm,
              rmssdMs: summary.rmssdMs,
              irregularityScore: summary.irregularityScore,
              signalQuality: fingerDetected ? 0.85 : 0.12,
              rhythmStatus: summary.status,
              coachTip,
              waveformPreview: [...waveHistory],
              beatTimestampsSec: [...beatTimesSec],
              error: null,
            });
          }
        }

        rafRef.current = requestAnimationFrame(tick);
      };

      rafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      setMetrics({
        ...INITIAL_PPG,
        error:
          err instanceof Error
            ? err.message
            : "Camera permission denied or unavailable.",
      });
    }
  }, [cleanupCamera]);

  useEffect(() => {
    return () => {
      cleanupCamera();
    };
  }, [cleanupCamera]);

  return {
    metrics,
    videoRef,
    start,
    stop,
    lastBeatTimeMsRef,
    ppgEnergyRef,
  };
}
