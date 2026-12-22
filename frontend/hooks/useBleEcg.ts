"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { isOfflineStandaloneMode } from "@/lib/api";
import { analyzeContinuousSignalOffline } from "@/lib/offlineInference";
import type { EcgAnalysisResult } from "@/lib/types";

export const PULSESENSE_BLE_SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b";
export const PULSESENSE_BLE_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8";

export interface BleEcgState {
  supported: boolean;
  connected: boolean;
  streaming: boolean;
  deviceName: string | null;
  samplesReceived: number;
  liveWaveform: number[];
  latestAnalysis: EcgAnalysisResult | null;
  error: string | null;
}

function getWsUrl(): string {
  if (typeof window === "undefined") return "ws://127.0.0.1:8000/ws/ecg-stream";
  const envWs = process.env.NEXT_PUBLIC_WS_URL;
  if (envWs) return envWs;
  if (window.location.protocol === "https:") {
    return `wss://${window.location.host}/ws/ecg-stream`;
  }
  const host = window.location.hostname || "127.0.0.1";
  return `ws://${host}:8000/ws/ecg-stream`;
}

export function useBleEcg(options?: { onBeatPulse?: () => void }) {
  const [state, setState] = useState<BleEcgState>({
    // Keep initial render deterministic across SSR and hydration; useEffect sets actual support on mount.
    supported: false,
    connected: false,
    streaming: false,
    deviceName: null,
    samplesReceived: 0,
    liveWaveform: [],
    latestAnalysis: null,
    error: null,
  });

  const wsRef = useRef<WebSocket | null>(null);
  const deviceRef = useRef<{ gatt?: { disconnect?: () => void } } | null>(null);
  const charRef = useRef<{
    stopNotifications?: () => Promise<unknown>;
    removeEventListener?: (t: string, fn: EventListener) => void;
  } | null>(null);
  const onBeatPulseRef = useRef(options?.onBeatPulse);
  onBeatPulseRef.current = options?.onBeatPulse;

  const waveBufRef = useRef<number[]>([]);
  const fullTraceRef = useRef<number[]>([]);
  const pendingChunkRef = useRef<number[]>([]);

  useEffect(() => {
    setState((prev) => ({
      ...prev,
      supported: typeof navigator !== "undefined" && "bluetooth" in navigator,
    }));
  }, []);

  const disconnect = useCallback(async () => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      if (pendingChunkRef.current.length > 0) {
        wsRef.current.send(
          JSON.stringify({
            samples: pendingChunkRef.current,
            flush: true,
          })
        );
        pendingChunkRef.current = [];
      }
      wsRef.current.close();
    } else if (fullTraceRef.current.length >= 250) {
      // Offline on-device flush analysis
      try {
        const res = await analyzeContinuousSignalOffline({
          signal: fullTraceRef.current.slice(-2500),
          fs: 250,
          lead: "AD8232-LeadI",
          modelChoice: "auto",
          isDemo: false,
          sourceLabel: "ble_ad8232",
          symptoms: null,
        });
        setState((prev) => ({ ...prev, latestAnalysis: res }));
      } catch {
        // ignore flush error
      }
    }
    wsRef.current = null;

    try {
      if (charRef.current?.stopNotifications) {
        await charRef.current.stopNotifications();
      }
    } catch {
      // ignore disconnect errors
    }
    charRef.current = null;

    try {
      deviceRef.current?.gatt?.disconnect?.();
    } catch {
      // ignore
    }
    deviceRef.current = null;

    setState((prev) => ({
      ...prev,
      connected: false,
      streaming: false,
    }));
  }, []);

  const openWebSocket = useCallback((fsHz: number, leadName: string): Promise<WebSocket> => {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(getWsUrl());
      ws.onopen = () => {
        ws.send(JSON.stringify({ fs: fsHz, lead: leadName, samples: [] }));
        resolve(ws);
      };
      ws.onerror = () => reject(new Error("Could not connect to ECG analysis WebSocket (/ws/ecg-stream)."));
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "analysis" && msg.result) {
            onBeatPulseRef.current?.();
            setState((prev) => ({
              ...prev,
              latestAnalysis: msg.result as EcgAnalysisResult,
            }));
          } else if (msg.type === "error") {
            setState((prev) => ({ ...prev, error: String(msg.detail || "Stream error") }));
          }
        } catch {
          // ignore
        }
      };
    });
  }, []);

  const connectBle = useCallback(async () => {
    const navBle = (
      navigator as Navigator & {
        bluetooth?: {
          requestDevice: (opts: unknown) => Promise<{
            name?: string;
            gatt?: {
              connect: () => Promise<{
                getPrimaryService: (uuid: string) => Promise<{
                  getCharacteristic: (uuid: string) => Promise<{
                    startNotifications: () => Promise<void>;
                    stopNotifications: () => Promise<void>;
                    addEventListener: (t: string, fn: (e: Event) => void) => void;
                    removeEventListener: (t: string, fn: (e: Event) => void) => void;
                  }>;
                }>;
              }>;
              disconnect: () => void;
            };
          }>;
        };
      }
    ).bluetooth;

    if (!navBle) {
      setState((prev) => ({
        ...prev,
        supported: false,
        error: "Web Bluetooth is not supported in this browser (e.g. iPhone Safari).",
      }));
      return;
    }

    setState((prev) => ({ ...prev, error: null }));
    waveBufRef.current = [];
    fullTraceRef.current = [];
    pendingChunkRef.current = [];

    try {
      const device = await navBle.requestDevice({
        filters: [{ services: [PULSESENSE_BLE_SERVICE_UUID] }],
      });
      deviceRef.current = device;

      const server = await device.gatt?.connect();
      if (!server) throw new Error("GATT connection failed.");

      const service = await server.getPrimaryService(PULSESENSE_BLE_SERVICE_UUID);
      const char = await service.getCharacteristic(PULSESENSE_BLE_CHAR_UUID);
      charRef.current = char;

      if (!isOfflineStandaloneMode()) {
        try {
          const ws = await openWebSocket(250, "AD8232-LeadI");
          wsRef.current = ws;
        } catch {
          wsRef.current = null; // fallback to on-device analysis
        }
      } else {
        wsRef.current = null;
      }

      const offlineAnalyzeInFlight = { busy: false };

      const onNotify = (ev: Event) => {
        const target = ev.target as unknown as { value?: DataView };
        const dv = target?.value;
        if (!dv) return;
        const batch: number[] = [];
        for (let off = 0; off + 1 < dv.byteLength; off += 2) {
          const mv = dv.getInt16(off, true) / 1000.0;
          batch.push(mv);
          waveBufRef.current.push(mv);
          fullTraceRef.current.push(mv);
        }
        if (waveBufRef.current.length > 500) {
          waveBufRef.current = waveBufRef.current.slice(-500);
        }
        pendingChunkRef.current.push(...batch);
        if (wsRef.current?.readyState === WebSocket.OPEN) {
          if (pendingChunkRef.current.length >= 250) {
            wsRef.current.send(JSON.stringify({ samples: pendingChunkRef.current }));
            pendingChunkRef.current = [];
          }
        } else if (fullTraceRef.current.length >= 1000 && pendingChunkRef.current.length >= 250 && !offlineAnalyzeInFlight.busy) {
          pendingChunkRef.current = [];
          offlineAnalyzeInFlight.busy = true;
          const windowSlice = fullTraceRef.current.slice(-2500);
          void analyzeContinuousSignalOffline({
            signal: windowSlice,
            fs: 250,
            lead: "AD8232-LeadI",
            modelChoice: "auto",
            isDemo: false,
            sourceLabel: "ble_ad8232",
            symptoms: null,
          })
            .then((res) => {
              onBeatPulseRef.current?.();
              setState((prev) => ({ ...prev, latestAnalysis: res }));
            })
            .catch(() => {})
            .finally(() => {
              offlineAnalyzeInFlight.busy = false;
            });
        }
        setState((prev) => ({
          ...prev,
          samplesReceived: prev.samplesReceived + batch.length,
          liveWaveform: [...waveBufRef.current],
        }));
      };

      char.addEventListener("characteristicvaluechanged", onNotify);
      await char.startNotifications();

      setState((prev) => ({
        ...prev,
        connected: true,
        streaming: true,
        deviceName: device.name || "PulseSense-ECG",
      }));
    } catch (err) {
      await disconnect();
      setState((prev) => ({
        ...prev,
        error: err instanceof Error ? err.message : "Bluetooth connection cancelled or failed.",
      }));
    }
  }, [disconnect, openWebSocket]);

  useEffect(() => {
    return () => {
      void disconnect();
    };
  }, [disconnect]);

  return {
    state,
    connectBle,
    disconnect,
    getFullTrace: () => fullTraceRef.current,
  };
}
