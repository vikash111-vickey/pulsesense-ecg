"use client";

import React, { useState } from "react";
import { useRouter } from "next/navigation";
import {
  Activity,
  BatteryCharging,
  Bluetooth,
  BluetoothOff,
  Check,
  Copy,
  Download,
  ShieldAlert,
} from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { VoicePoweredOrb } from "@/components/ui/voice-powered-orb";
import { useBleEcg } from "@/hooks/useBleEcg";
import { saveLastResultToBrowser } from "@/lib/api";

const FIRMWARE_SNIPPET = `// PulseSense ESP32 + AD8232 BLE Streamer (250 Hz, Battery Power ONLY)
// Pins: AD8232 3.3V->3V3 | GND->GND | OUTPUT->GPIO34 | LO+->GPIO32 | LO-->GPIO33
// Service UUID: 4fafc201-1fb5-459e-8fcc-c5c9c331914b
// Char UUID:    beb5483e-36e1-4688-b7f5-ea07361b26a8
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#define ECG_ADC_PIN 34
#define LO_PLUS_PIN 32
#define LO_MINUS_PIN 33
// Full sketch saved at hardware/esp32_ad8232_ble/pulsesense_ecg_ble.ino`;

export default function SensorPage() {
  const router = useRouter();
  const [beatNonce, setBeatNonce] = useState(0);
  const { state, connectBle, disconnect } = useBleEcg({
    onBeatPulse: () => setBeatNonce((n) => n + 1),
  });
  const [batteryConfirmed, setBatteryConfirmed] = useState(false);
  const [copied, setCopied] = useState(false);

  const tone = state.latestAnalysis?.status_tone ?? "teal";

  // Normalize live waveform preview into SVG
  const vals = state.liveWaveform;
  const minV = vals.length ? Math.min(...vals) : -1;
  const maxV = vals.length ? Math.max(...vals) : 1;
  const span = Math.max(0.05, maxV - minV);
  const wavePts = vals
    .map((v, i) => {
      const x = (i / Math.max(1, vals.length - 1)) * 720;
      const y = 96 - ((v - minV) / span) * 80;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const handleCopyFirmware = async () => {
    try {
      await navigator.clipboard.writeText(FIRMWARE_SNIPPET);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // ignore
    }
  };

  const handleOpenFullResults = () => {
    if (!state.latestAnalysis) return;
    saveLastResultToBrowser(state.latestAnalysis);
    router.push("/results");
  };

  return (
    <AppShell tone={tone} beatNonce={beatNonce}>
      <div className="page-enter space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h1 className="text-2xl font-bold text-[#1a1420] flex items-center gap-2">
              <Bluetooth className="h-6 w-6 text-teal-600" />
              ECG Sensor (AD8232 + ESP32 Web Bluetooth)
            </h1>
            <p className="text-sm text-[#5d5470]">
              Streams 250 Hz single-lead ECG over BLE directly into the shared 125 Hz classifier &amp;
              Grad-CAM pipeline.
            </p>
          </div>
          <Badge className="border-teal-200 bg-teal-50 text-teal-800">
            Real ECG Input
          </Badge>
        </div>

        {/* Battery-Only Electrical Safety Banner */}
        <Card className="border-rose-300 bg-rose-50/90">
          <CardContent className="p-4 space-y-3">
            <div className="flex items-start gap-3">
              <ShieldAlert className="h-5 w-5 text-rose-600 shrink-0 mt-0.5" />
              <div className="space-y-1 text-sm text-rose-950">
                <p className="font-bold flex items-center gap-2">
                  <BatteryCharging className="h-4 w-4" />
                  ELECTRICAL SAFETY: BATTERY POWER ONLY WHILE ELECTRODES ARE ATTACHED
                </p>
                <p className="text-xs text-rose-800 leading-relaxed">
                  Never attach ECG skin electrodes while the ESP32 is plugged into a wall charger,
                  mains-powered laptop, or grounded USB port. Always run the ESP32 from an isolated
                  LiPo battery or standalone battery bank when wearing electrodes.
                </p>
              </div>
            </div>
            <label className="flex items-center gap-2.5 text-xs text-rose-900 cursor-pointer pt-1">
              <input
                type="checkbox"
                checked={batteryConfirmed}
                onChange={(e) => setBatteryConfirmed(e.target.checked)}
                className="h-4 w-4 accent-rose-600"
              />
              I confirm my ESP32 + AD8232 is powered solely by an isolated battery.
            </label>
          </CardContent>
        </Card>

        {/* Unsupported browser notice (e.g. iPhone Safari / Firefox) */}
        {!state.supported && (
          <div className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-amber-950 flex items-start gap-3">
            <BluetoothOff className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
            <div className="space-y-1 text-sm">
              <p className="font-semibold">
                Web Bluetooth Is Not Supported in This Browser (e.g., iPhone Safari)
              </p>
              <p className="text-xs text-amber-800 leading-relaxed">
                Apple iOS Safari and Firefox do not expose the Web Bluetooth API. Use Chrome or Edge
                on Android / desktop over HTTPS to connect an ESP32 BLE sensor, or upload a recorded
                CSV/WFDB file on the <strong>ECG Analysis</strong> tab.
              </p>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Live BLE Stream Card */}
          <Card className="lg:col-span-7">
            <CardHeader>
              <div className="flex items-center justify-between">
                <CardTitle className="text-base">Live BLE ECG Stream</CardTitle>
                <Badge
                  className={
                    state.connected
                      ? "border-teal-200 bg-teal-50 text-teal-800"
                      : "border-slate-200 bg-slate-100 text-slate-700"
                  }
                >
                  {state.connected ? `Connected: ${state.deviceName}` : "Disconnected"}
                </Badge>
              </div>
              <CardDescription>
                {state.samplesReceived} samples received · streams to FastAPI <code>/ws/ecg-stream</code>
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex items-center justify-between gap-4">
                <div className="h-24 w-24 shrink-0">
                  <VoicePoweredOrb tone={tone} beatNonce={beatNonce} className="h-full w-full" />
                </div>
                <div className="flex flex-wrap gap-2">
                  {!state.connected ? (
                    <Button
                      size="lg"
                      disabled={!state.supported || !batteryConfirmed}
                      onClick={() => void connectBle()}
                    >
                      <Bluetooth className="h-4 w-4" />
                      Connect PulseSense-ECG
                    </Button>
                  ) : (
                    <Button size="lg" variant="destructive" onClick={() => void disconnect()}>
                      Disconnect &amp; Flush
                    </Button>
                  )}
                  {state.latestAnalysis && (
                    <Button variant="secondary" onClick={handleOpenFullResults}>
                      <Activity className="h-4 w-4" />
                      Open Full Results
                    </Button>
                  )}
                </div>
              </div>

              {state.error && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                  {state.error}
                </div>
              )}

              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                <div className="flex justify-between text-xs text-slate-500 mb-1">
                  <span>Live AD8232 Trace (250 Hz raw mV)</span>
                  <span>
                    {state.latestAnalysis
                      ? `${state.latestAnalysis.overall_status} (${state.latestAnalysis.bpm ?? "—"} BPM)`
                      : "Waiting for 4s window..."}
                  </span>
                </div>
                <svg viewBox="0 0 720 110" className="w-full h-28">
                  {wavePts && (
                    <polyline fill="none" stroke="#0f766e" strokeWidth="2" points={wavePts} />
                  )}
                </svg>
              </div>
            </CardContent>
          </Card>

          {/* Wiring Diagram & Firmware */}
          <Card className="lg:col-span-5">
            <CardHeader>
              <CardTitle className="text-base">AD8232 + ESP32 Wiring Diagram</CardTitle>
              <CardDescription>
                3-electrode Lead I setup (RA right chest, LA left chest, RL lower-right abdomen).
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="rounded-xl border border-slate-200 bg-slate-900 p-3">
                <svg viewBox="0 0 360 190" className="w-full h-44">
                  {/* Battery */}
                  <rect x="14" y="20" width="76" height="44" rx="8" fill="#0f2924" stroke="#14b8a6" />
                  <text x="52" y="39" textAnchor="middle" fill="#99f6e4" fontSize="10" fontWeight="bold">
                    LiPo Battery
                  </text>
                  <text x="52" y="53" textAnchor="middle" fill="#5eead4" fontSize="8">
                    (Isolated ONLY)
                  </text>

                  {/* ESP32 */}
                  <rect x="120" y="18" width="96" height="154" rx="10" fill="#0c1a2a" stroke="#38bdf8" />
                  <text x="168" y="38" textAnchor="middle" fill="#e0f2fe" fontSize="11" fontWeight="bold">
                    ESP32
                  </text>
                  <text x="206" y="64" textAnchor="end" fill="#94a3b8" fontSize="9">3V3</text>
                  <text x="206" y="86" textAnchor="end" fill="#94a3b8" fontSize="9">GND</text>
                  <text x="206" y="108" textAnchor="end" fill="#2dd4bf" fontSize="9">GPIO 34</text>
                  <text x="206" y="130" textAnchor="end" fill="#fbbf24" fontSize="9">GPIO 32</text>
                  <text x="206" y="152" textAnchor="end" fill="#fbbf24" fontSize="9">GPIO 33</text>

                  {/* Battery -> ESP32 */}
                  <line x1="90" y1="42" x2="120" y2="42" stroke="#14b8a6" strokeWidth="2" />

                  {/* AD8232 */}
                  <rect x="256" y="34" width="90" height="136" rx="10" fill="#17142b" stroke="#a78bfa" />
                  <text x="301" y="52" textAnchor="middle" fill="#ede9fe" fontSize="11" fontWeight="bold">
                    AD8232
                  </text>
                  <text x="266" y="64" fill="#cbd5e1" fontSize="9">3.3V</text>
                  <text x="266" y="86" fill="#cbd5e1" fontSize="9">GND</text>
                  <text x="266" y="108" fill="#2dd4bf" fontSize="9">OUTPUT</text>
                  <text x="266" y="130" fill="#fbbf24" fontSize="9">LO+</text>
                  <text x="266" y="152" fill="#fbbf24" fontSize="9">LO-</text>

                  {/* Pin wires */}
                  <line x1="216" y1="61" x2="256" y2="61" stroke="#ef4444" strokeWidth="1.6" />
                  <line x1="216" y1="83" x2="256" y2="83" stroke="#64748b" strokeWidth="1.6" />
                  <line x1="216" y1="105" x2="256" y2="105" stroke="#2dd4bf" strokeWidth="1.8" />
                  <line x1="216" y1="127" x2="256" y2="127" stroke="#fbbf24" strokeWidth="1.5" />
                  <line x1="216" y1="149" x2="256" y2="149" stroke="#fbbf24" strokeWidth="1.5" />
                </svg>
              </div>

              <div className="flex flex-wrap gap-2">
                <Button size="sm" variant="secondary" onClick={() => void handleCopyFirmware()}>
                  {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                  {copied ? "Copied Snippet" : "Copy Firmware Header"}
                </Button>
                <a
                  href={`data:text/plain;charset=utf-8,${encodeURIComponent(FIRMWARE_SNIPPET)}`}
                  download="pulsesense_ecg_ble_header.ino"
                >
                  <Button size="sm" variant="outline">
                    <Download className="h-3.5 w-3.5" />
                    Download .ino Info
                  </Button>
                </a>
              </div>
              <p className="text-[11px] text-slate-500">
                Full Arduino sketch included in the repo at{" "}
                <code>hardware/esp32_ad8232_ble/pulsesense_ecg_ble.ino</code>.
              </p>
            </CardContent>
          </Card>
        </div>
      </div>
    </AppShell>
  );
}
