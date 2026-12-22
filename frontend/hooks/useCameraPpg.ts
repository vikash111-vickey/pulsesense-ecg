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

/**
 * Rear-camera + torch photoplethysmography (PPG) hook.
 * Computes heart rate, RMSSD, and regularity only — NEVER ECG classes.
 */
export function useCameraPpg(options?: { onBeat?: (timestampSec: number) => void }) {
  const [metrics, setMetrics] = useState<CameraPpgMetrics>(INITIAL_PPG);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastBeatTimeMsRef = useRef<number>(0);
  const ppgEnergyRef = useRef<number>(0);
  const onBeatRef = useRef(options?.onBeat);
  onBeatRef.current = options?.onBeat;

  const stop = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    ppgEnergyRef.current = 0;
    setMetrics((prev) => ({
      ...prev,
      isRunning: false,
      torchEnabled: false,
      rhythmStatus:
        prev.cleanSeconds >= REQUIRED_CLEAN_SECONDS ? prev.rhythmStatus : "Could not read",
    }));
  }, []);

  const start = useCallback(async () => {
    stop();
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
      let torchSupported = false;
      let torchEnabled = false;

      if (track && typeof track.getCapabilities === "function") {
        const caps = track.getCapabilities() as MediaTrackCapabilities & {
          torch?: boolean;
        };
        if (caps.torch) {
          torchSupported = true;
          try {
            await track.applyConstraints({
              advanced: [{ torch: true } as MediaTrackConstraintSet],
            });
            torchEnabled = true;
          } catch {
            torchEnabled = false;
          }
        }
      }

      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play();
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

      const tick = (nowMs: number) => {
        if (!streamRef.current || !ctx2d || !videoRef.current) return;
        const dtSec = Math.min(0.1, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
        lastFrameMs = nowMs;

        if (videoRef.current.readyState >= 2) {
          ctx2d.drawImage(videoRef.current, 0, 0, 64, 64);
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

          if (nowMs - lastUiPushMs >= 125) {
            lastUiPushMs = nowMs;
            const summary = computeRhythmSummary(
              beatTimesSec,
              cleanAccumSec,
              REQUIRED_CLEAN_SECONDS
            );
            const gateMet = cleanAccumSec >= REQUIRED_CLEAN_SECONDS;

            let coachTip = "Cover the rear camera lens gently with your fingertip.";
            if (!fingerDetected) {
              coachTip = torchEnabled
                ? "No finger detected — cover the rear lens completely without pressing too hard."
                : "Torch unavailable — place your fingertip over the rear camera under a bright lamp.";
            } else if (!gateMet) {
              const rem = Math.max(0, Math.ceil(REQUIRED_CLEAN_SECONDS - cleanAccumSec));
              coachTip = `Pulse wave locked — keep fingertip steady (${rem}s left for 30s gate).`;
            } else {
              coachTip = "30-second clean pulse gate complete.";
            }

            setMetrics({
              isRunning: true,
              torchSupported,
              torchEnabled,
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
  }, [stop]);

  useEffect(() => {
    return () => {
      stop();
    };
  }, [stop]);

  return {
    metrics,
    videoRef,
    start,
    stop,
    lastBeatTimeMsRef,
    ppgEnergyRef,
  };
}
