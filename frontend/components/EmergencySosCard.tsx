"use client";

import React, { useState } from "react";
import { MapPin, PhoneCall, ShieldAlert } from "lucide-react";
import { Button } from "@/components/ui/button";

export function EmergencySosCard({
  title = "Emergency Guidance — Seek Immediate Care",
  reasons,
  guidanceSteps,
  compact = false,
}: {
  title?: string;
  reasons: string[];
  guidanceSteps?: string[];
  compact?: boolean;
}) {
  const [locating, setLocating] = useState(false);
  const [mapHint, setMapHint] = useState<string | null>(null);

  const openNearbyHospital = () => {
    if (typeof window === "undefined") return;
    const fallbackUrl =
      "https://www.google.com/maps/search/?api=1&query=emergency+hospital+near+me";

    if (!navigator.geolocation) {
      window.open(fallbackUrl, "_blank", "noopener,noreferrer");
      setMapHint("Opened Google Maps search for nearby emergency hospitals.");
      return;
    }

    setLocating(true);
    setMapHint("Finding your location for the nearest emergency hospital...");
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setLocating(false);
        const { latitude, longitude } = pos.coords;
        const gpsUrl = `https://www.google.com/maps/search/emergency+hospital/@${latitude.toFixed(5)},${longitude.toFixed(5)},14z`;
        window.open(gpsUrl, "_blank", "noopener,noreferrer");
        setMapHint("Opened nearest hospitals on Google Maps using your GPS location.");
      },
      () => {
        setLocating(false);
        window.open(fallbackUrl, "_blank", "noopener,noreferrer");
        setMapHint("Location unavailable — opened Maps search for emergency hospitals near you.");
      },
      { enableHighAccuracy: true, timeout: 3500, maximumAge: 60_000 }
    );
  };

  const steps = guidanceSteps ?? [
    "Stop physical activity immediately and sit or lie down in a safe spot.",
    "Call emergency services (112 in India) or have someone nearby call right away.",
    "Tap Nearest Hospital SOS below for turn-by-turn emergency directions.",
    "Bring your saved PulseSense PDF report and medication list for responders.",
  ];

  return (
    <div
      className={
        compact
          ? "rounded-2xl border-2 border-rose-500 bg-rose-50 p-4 text-rose-950 shadow-sm space-y-3"
          : "rounded-2xl border-2 border-rose-500 bg-rose-50 p-5 text-rose-950 shadow-md space-y-3.5"
      }
    >
      <div className="flex items-start gap-3">
        <ShieldAlert className="h-6 w-6 text-rose-600 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <h3 className="text-base font-bold text-rose-950">{title}</h3>
          {reasons.length > 0 && (
            <p className="text-xs font-medium text-rose-800">
              Triggered by: {reasons.join(" · ")}
            </p>
          )}
        </div>
      </div>

      <ol className="list-decimal list-inside space-y-1 text-xs text-rose-900 leading-relaxed pl-0.5">
        {steps.map((step, i) => (
          <li key={i}>{step}</li>
        ))}
      </ol>

      <div className="flex flex-wrap items-center gap-2.5 pt-1">
        <a
          href="tel:112"
          className="inline-flex items-center justify-center gap-2 rounded-xl bg-rose-600 px-4 py-2.5 text-sm font-bold text-white shadow-sm hover:bg-rose-700 min-h-[46px]"
        >
          <PhoneCall className="h-4 w-4" />
          SOS · Call 112 (Emergency)
        </a>
        <Button
          type="button"
          variant="outline"
          disabled={locating}
          onClick={openNearbyHospital}
          className="border-rose-400 bg-white text-rose-900 hover:bg-rose-100 min-h-[46px] font-semibold"
        >
          <MapPin className="h-4 w-4 text-rose-600" />
          {locating ? "Locating Hospitals..." : "SOS · Nearby Hospital (Maps)"}
        </Button>
      </div>

      {mapHint && <p className="text-[11px] text-rose-800">{mapHint}</p>}
      <p className="text-[11px] text-rose-700/90">
        Automated safety guidance — not a medical diagnosis. When in doubt, seek emergency care immediately.
      </p>
    </div>
  );
}
