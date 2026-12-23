"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  classifyAudioFrame,
  computeRhythmSummary,
  encodeWavBuffer,
  REQUIRED_CLEAN_SECONDS,
  type RhythmStatus,
} from "@/lib/rhythmDsp";

export type { RhythmStatus };

export interface RecordedHeartAnalysis {
  status: RhythmStatus;
  bpm: number | null;
  rmssdMs: number | null;
  irregularityScore: number | null;
  signalQuality: number;
  cleanSeconds: number;
  elapsedSeconds: number;
  beatTimestampsSec: number[];
  rrIntervalsMs: number[];
  /** Downsampled ~100 Hz signed 20-200 Hz PCG waveform */
  recordedWaveform: number[];
  waveformSampleRateHz: number;
  /** On-device filtered WAV Blob URL for local playback only (never uploaded) */
  audioPlaybackUrl: string | null;
}

export interface HeartAudioMetrics {
  isListening: boolean;
  elapsedSeconds: number;
  cleanSeconds: number;
  bpm: number | null;
  rmssdMs: number | null;
  irregularityScore: number | null;
  signalQuality: number;
  noiseLevel: number;
  heartLevel: number;
  coachTip: string;
  rhythmStatus: RhythmStatus;
  gateMet: boolean;
  /** Live scrolling signed 20-200 Hz PCG waveform window */
  waveformPreview: number[];
  beatTimestampsSec: number[];
  analysis: RecordedHeartAnalysis | null;
  error: string | null;
}

const INITIAL_METRICS: HeartAudioMetrics = {
  isListening: false,
  elapsedSeconds: 0,
  cleanSeconds: 0,
  bpm: null,
  rmssdMs: null,
  irregularityScore: null,
  signalQuality: 0,
  noiseLevel: 0,
  heartLevel: 0,
  coachTip: "Give consent and press Record Heartbeat. Raw audio stays on your device.",
  rhythmStatus: "Could not read",
  gateMet: false,
  waveformPreview: [],
  beatTimestampsSec: [],
  analysis: null,
  error: null,
};

export function encodeWavBlob(samples: Float32Array, sampleRate: number): Blob {
  return new Blob([encodeWavBuffer(samples, sampleRate)], { type: "audio/wav" });
}

/**
 * Owns ONE microphone stream (echoCancellation/noiseSuppression/autoGain off),
 * filters 20-200 Hz heart sounds, captures real PCG waveform + S1 beat markers,
 * enforces the 30s clean-signal gate, and builds full local post-recording analysis.
 */
export function useHeartAudio(options?: {
  onBeat?: (timestampSec: number) => void;
  onComplete?: (analysis: RecordedHeartAnalysis) => void;
}) {
  const [metrics, setMetrics] = useState<HeartAudioMetrics>(INITIAL_METRICS);

  const lastBeatTimeMsRef = useRef<number>(0);
  const audioEnergyRef = useRef<number>(0);
  const onBeatRef = useRef(options?.onBeat);
  const onCompleteRef = useRef(options?.onComplete);
  onBeatRef.current = options?.onBeat;
  onCompleteRef.current = options?.onComplete;

  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const scriptProcRef = useRef<ScriptProcessorNode | null>(null);
  const muteGainRef = useRef<GainNode | null>(null);
  const rafRef = useRef<number | null>(null);
  const playbackUrlRef = useRef<string | null>(null);

  // Recording accumulators stored in refs for clean finalization on stop or 30s gate
  const finalizeRef = useRef<(() => void) | null>(null);

  const cleanupStreams = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (scriptProcRef.current) {
      try {
        scriptProcRef.current.onaudioprocess = null;
        scriptProcRef.current.disconnect();
      } catch {
        // ignore
      }
      scriptProcRef.current = null;
    }
    if (muteGainRef.current) {
      try {
        muteGainRef.current.disconnect();
      } catch {
        // ignore
      }
      muteGainRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close();
      audioCtxRef.current = null;
    }
    audioEnergyRef.current = 0;
  }, []);

  const stop = useCallback(() => {
    if (finalizeRef.current) {
      const fn = finalizeRef.current;
      finalizeRef.current = null;
      fn();
    } else {
      cleanupStreams();
      setMetrics((prev) => ({ ...prev, isListening: false }));
    }
  }, [cleanupStreams]);

  const start = useCallback(async () => {
    cleanupStreams();
    finalizeRef.current = null;

    if (playbackUrlRef.current) {
      URL.revokeObjectURL(playbackUrlRef.current);
      playbackUrlRef.current = null;
    }

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia
    ) {
      setMetrics({
        ...INITIAL_METRICS,
        error: "Microphone capture requires a modern browser over HTTPS (or 127.0.0.1).",
      });
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
        video: false,
      });
      streamRef.current = stream;

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      audioCtxRef.current = ctx;

      const source = ctx.createMediaStreamSource(stream);

      const hp = ctx.createBiquadFilter();
      hp.type = "highpass";
      hp.frequency.value = 20;
      hp.Q.value = 0.707;

      const lp = ctx.createBiquadFilter();
      lp.type = "lowpass";
      lp.frequency.value = 200;
      lp.Q.value = 0.707;

      const heartAnalyser = ctx.createAnalyser();
      heartAnalyser.fftSize = 2048;

      const noiseHp = ctx.createBiquadFilter();
      noiseHp.type = "highpass";
      noiseHp.frequency.value = 350;
      const noiseAnalyser = ctx.createAnalyser();
      noiseAnalyser.fftSize = 1024;

      source.connect(hp);
      hp.connect(lp);
      lp.connect(heartAnalyser);

      source.connect(noiseHp);
      noiseHp.connect(noiseAnalyser);

      const heartBuf = new Float32Array(heartAnalyser.fftSize);
      const noiseBuf = new Float32Array(noiseAnalyser.fftSize);

      // Capture genuine continuous 8000 Hz mono PCM from the 20-200 Hz band-pass output.
      // Browsers require standard >= 8000 Hz WAV sample rates so <audio> reports duration & plays cleanly.
      const PLAYBACK_HZ = 8000;
      const recordedPcm8k: number[] = [];
      const maxPcmSamples = PLAYBACK_HZ * 180; // cap at 3 minutes in memory (~2.8 MB)
      let pcmPhase = 0;
      const pcmRatio = Math.max(1, ctx.sampleRate / PLAYBACK_HZ);

      if (typeof ctx.createScriptProcessor === "function") {
        const proc = ctx.createScriptProcessor(2048, 1, 1);
        const muteGain = ctx.createGain();
        muteGain.gain.value = 0;
        proc.onaudioprocess = (ev: AudioProcessingEvent) => {
          const input = ev.inputBuffer.getChannelData(0);
          while (pcmPhase < input.length && recordedPcm8k.length < maxPcmSamples) {
            const idx = Math.min(input.length - 1, Math.floor(pcmPhase));
            recordedPcm8k.push(input[idx]);
            pcmPhase += pcmRatio;
          }
          pcmPhase -= input.length;
        };
        lp.connect(proc);
        proc.connect(muteGain);
        muteGain.connect(ctx.destination);
        scriptProcRef.current = proc;
        muteGainRef.current = muteGain;
      }

      const startMs = performance.now();
      let lastUiPushMs = 0;
      let cleanAccumSec = 0;
      let lastFrameMs = startMs;
      let baselineEnv = 0.002;
      let peakAvgEnv = 0.01;
      let prevEnv = 0;
      const beatTimesSec: number[] = [];
      const liveWaveWindow: number[] = [];
      const recordedWave100Hz: number[] = [];
      const qualitySamples: number[] = [];

      // Approximate 100 Hz recording buffer for fast SVG plotting
      const TARGET_WAVE_HZ = 100;
      let waveAccumDt = 0;

      const buildFinalAnalysis = (finalQuality: number): RecordedHeartAnalysis => {
        const elapsedSec = (performance.now() - startMs) / 1000;
        const summary = computeRhythmSummary(
          beatTimesSec,
          cleanAccumSec,
          REQUIRED_CLEAN_SECONDS
        );
        const rrIntervalsMs = summary.rrIntervalsSec.map((s) => Math.round(s * 1000));
        let url: string | null = null;
        if (recordedPcm8k.length >= PLAYBACK_HZ * 0.25) {
          const wavBlob = encodeWavBlob(new Float32Array(recordedPcm8k), PLAYBACK_HZ);
          url = URL.createObjectURL(wavBlob);
          playbackUrlRef.current = url;
        } else if (recordedWave100Hz.length >= 25) {
          // Fallback: interpolate 100 Hz preview buffer cleanly up to standard 8000 Hz WAV
          const waveArr = recordedWave100Hz;
          const upFactor = Math.round(PLAYBACK_HZ / TARGET_WAVE_HZ); // 80 -> 8000 Hz
          const upArr = new Float32Array(waveArr.length * upFactor);
          for (let i = 0; i < waveArr.length - 1; i++) {
            const a = waveArr[i];
            const b = waveArr[i + 1];
            for (let k = 0; k < upFactor; k++) {
              upArr[i * upFactor + k] = a + ((b - a) * k) / upFactor;
            }
          }
          const wavBlob = encodeWavBlob(upArr, PLAYBACK_HZ);
          url = URL.createObjectURL(wavBlob);
          playbackUrlRef.current = url;
        }

        return {
          status: summary.status,
          bpm: summary.bpm,
          rmssdMs: summary.rmssdMs,
          irregularityScore: summary.irregularityScore,
          signalQuality: Number(finalQuality.toFixed(2)),
          cleanSeconds: Number(cleanAccumSec.toFixed(1)),
          elapsedSeconds: Number(elapsedSec.toFixed(1)),
          beatTimestampsSec: [...beatTimesSec],
          rrIntervalsMs,
          recordedWaveform: [...recordedWave100Hz],
          waveformSampleRateHz: TARGET_WAVE_HZ,
          audioPlaybackUrl: url,
        };
      };

      finalizeRef.current = () => {
        cleanupStreams();
        const avgQ =
          qualitySamples.length > 0
            ? qualitySamples.reduce((a, b) => a + b, 0) / qualitySamples.length
            : 0;
        const analysis = buildFinalAnalysis(avgQ);
        setMetrics((prev) => ({
          ...prev,
          isListening: false,
          bpm: analysis.bpm,
          rmssdMs: analysis.rmssdMs,
          irregularityScore: analysis.irregularityScore,
          signalQuality: analysis.signalQuality,
          rhythmStatus: analysis.status,
          gateMet: analysis.cleanSeconds >= REQUIRED_CLEAN_SECONDS,
          analysis,
          coachTip:
            analysis.status === "Could not read"
              ? "Not enough clean 30s heart sound signal. Try a quieter spot and press mic gently lower-left."
              : "Recording complete — rhythm analysis ready below.",
        }));
        onCompleteRef.current?.(analysis);
      };

      const tick = (nowMs: number) => {
        if (!streamRef.current) return;
        const dtSec = Math.min(0.1, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
        lastFrameMs = nowMs;

        heartAnalyser.getFloatTimeDomainData(heartBuf);
        noiseAnalyser.getFloatTimeDomainData(noiseBuf);

        let heartEnergySq = 0;
        for (let i = 0; i < heartBuf.length; i++) {
          heartEnergySq += heartBuf[i] * heartBuf[i];
        }
        const heartRms = Math.sqrt(heartEnergySq / heartBuf.length);

        let noiseEnergySq = 0;
        for (let i = 0; i < noiseBuf.length; i++) {
          noiseEnergySq += noiseBuf[i] * noiseBuf[i];
        }
        const noiseRms = Math.sqrt(noiseEnergySq / noiseBuf.length);

        // Capture real oscillating 20-200 Hz PCG waveform samples at ~100 Hz
        waveAccumDt += dtSec;
        const stepSamples = Math.max(1, Math.floor(waveAccumDt * TARGET_WAVE_HZ));
        if (stepSamples > 0) {
          waveAccumDt -= stepSamples / TARGET_WAVE_HZ;
          const tailWindow = Math.min(heartBuf.length, Math.max(16, Math.round(ctx.sampleRate * dtSec)));
          const baseIdx = heartBuf.length - tailWindow;
          for (let s = 0; s < stepSamples; s++) {
            const idx = Math.min(
              heartBuf.length - 1,
              baseIdx + Math.floor((s / stepSamples) * tailWindow)
            );
            const val = Number(heartBuf[idx].toFixed(5));
            recordedWave100Hz.push(val);
            liveWaveWindow.push(val);
            if (liveWaveWindow.length > 350) liveWaveWindow.shift(); // 3.5s scrolling PCG
          }
        }

        const env = 0.7 * prevEnv + 0.3 * heartRms;
        prevEnv = env;
        audioEnergyRef.current = Math.min(1.0, env * 18.0);

        const gate = classifyAudioFrame(env, noiseRms);
        qualitySamples.push(gate.quality);
        if (gate.isClean) {
          cleanAccumSec += dtSec;
        }

        baselineEnv = 0.985 * baselineEnv + 0.015 * Math.min(env, baselineEnv * 2.5 + 0.001);
        const elapsedSec = (nowMs - startMs) / 1000;
        const threshold = Math.max(baselineEnv * 2.4, peakAvgEnv * 0.48, 0.0045);
        const sinceLastBeatMs = nowMs - lastBeatTimeMsRef.current;

        if (gate.isClean && env > threshold && sinceLastBeatMs > 380) {
          lastBeatTimeMsRef.current = nowMs;
          peakAvgEnv = 0.75 * peakAvgEnv + 0.25 * env;
          beatTimesSec.push(Number(elapsedSec.toFixed(3)));
          onBeatRef.current?.(elapsedSec);
        }

        // Auto-complete right after reaching 30s clean signal!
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

          let coachTip = "Hold phone gently over lower-left chest.";
          if (gate.isSilent) {
            coachTip =
              "Signal too quiet — press phone mic gently lower-left of the breastbone.";
          } else if (gate.isSpeechOrNoise) {
            coachTip =
              "Too noisy (speech or room noise) — pause in a quiet room.";
          } else {
            const rem = Math.max(0, Math.ceil(REQUIRED_CLEAN_SECONDS - cleanAccumSec));
            coachTip = `Recording clean heartbeat waveform — ${rem}s remaining.`;
          }

          setMetrics({
            isListening: true,
            elapsedSeconds: Number(elapsedSec.toFixed(1)),
            cleanSeconds: Number(cleanAccumSec.toFixed(1)),
            bpm: summary.bpm,
            rmssdMs: summary.rmssdMs,
            irregularityScore: summary.irregularityScore,
            signalQuality: Number(gate.quality.toFixed(2)),
            noiseLevel: Number(Math.min(1, noiseRms * 18).toFixed(2)),
            heartLevel: Number(Math.min(1, env * 20).toFixed(2)),
            coachTip,
            rhythmStatus: summary.status,
            gateMet,
            waveformPreview: [...liveWaveWindow],
            beatTimestampsSec: [...beatTimesSec],
            analysis: null,
            error: null,
          });
        }

        rafRef.current = requestAnimationFrame(tick);
      };

      rafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      setMetrics({
        ...INITIAL_METRICS,
        error:
          err instanceof Error
            ? err.message
            : "Microphone permission denied or unavailable.",
      });
    }
  }, [cleanupStreams]);

  useEffect(() => {
    return () => {
      cleanupStreams();
      if (playbackUrlRef.current) {
        URL.revokeObjectURL(playbackUrlRef.current);
      }
    };
  }, [cleanupStreams]);

  return {
    metrics,
    start,
    stop,
    lastBeatTimeMsRef,
    audioEnergyRef,
  };
}
