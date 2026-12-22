"use client";

import React from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { Activity, Info, ShieldAlert } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import MeniscusTabBar, { type MeniscusItem } from "@/components/ui/meniscus-liquid-tab-bar";
import { VoicePoweredOrb } from "@/components/ui/voice-powered-orb";
import { getDictionary } from "@/lib/i18n";
import type { StatusTone } from "@/lib/types";

const dict = getDictionary("en");

const PULSESENSE_TABS: MeniscusItem[] = [
  {
    label: "Live",
    accent: "#2dd4bf",
    icon: (
      <>
        <rect x="9" y="3" width="6" height="11" rx="3" />
        <path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
      </>
    ),
  },
  {
    label: "ECG",
    accent: "#38bdf8",
    icon: (
      <>
        <polyline points="2 12 6 12 9 5 13 19 16 12 22 12" />
      </>
    ),
  },
  {
    label: "History",
    accent: "#a78bfa",
    icon: (
      <>
        <circle cx="12" cy="12" r="8" />
        <polyline points="12 8 12 12 15 14" />
      </>
    ),
  },
  {
    label: "Models",
    accent: "#fbbf24",
    icon: (
      <>
        <line x1="6" y1="19" x2="6" y2="11" />
        <line x1="12" y1="19" x2="12" y2="5" />
        <line x1="18" y1="19" x2="18" y2="9" />
      </>
    ),
  },
];

export function AppShell({
  children,
  tone = "teal",
  beatNonce = 0,
  activeHomeSection,
  onSelectHomeSection,
}: {
  children: React.ReactNode;
  tone?: StatusTone;
  beatNonce?: number;
  activeHomeSection?: "live" | "manual";
  onSelectHomeSection?: (sec: "live" | "manual") => void;
}) {
  const pathname = usePathname();
  const router = useRouter();
  const reduce = useReducedMotion();

  const currentTab =
    pathname === "/history"
      ? 2
      : pathname === "/model-lab"
        ? 3
        : pathname === "/" && activeHomeSection === "manual"
          ? 1
          : pathname === "/analyze" || pathname === "/results"
            ? 1
            : 0;

  const activeAccent = PULSESENSE_TABS[currentTab]?.accent ?? "#2dd4bf";

  const handleTabChange = (idx: number) => {
    if (idx === 0) {
      if (pathname === "/" && onSelectHomeSection) {
        onSelectHomeSection("live");
      } else {
        router.push("/?section=live");
      }
    } else if (idx === 1) {
      if (pathname === "/" && onSelectHomeSection) {
        onSelectHomeSection("manual");
      } else {
        router.push("/?section=manual");
      }
    } else if (idx === 2) {
      router.push("/history");
    } else if (idx === 3) {
      router.push("/model-lab");
    }
  };

  return (
    <div
      className="relative min-h-screen text-[#3D2918]"
      style={{
        background:
          "radial-gradient(92% 54% at 50% 4%, #FFDBBB, transparent 78%), linear-gradient(180deg, #FFDBBB 0%, #CCBEB1 100%)",
        backgroundColor: "#CCBEB1",
      }}
    >
      {/* Subtle warm fluid shader backdrop rippling with each beat */}
      <div className="pointer-events-none fixed inset-0 z-0 opacity-55">
        <VoicePoweredOrb
          fullScreenBackdrop
          tone={tone}
          beatNonce={beatNonce}
          className="h-full w-full"
        />
      </div>

      {/* Ambient wash matching the selected Meniscus tab colour */}
      <motion.div
        aria-hidden
        className="pointer-events-none fixed inset-0 z-0"
        initial={false}
        animate={{
          background: `radial-gradient(46% 32% at 50% 85%, ${activeAccent}38, transparent 74%)`,
        }}
        transition={{ duration: reduce ? 0 : 0.6, ease: "easeInOut" }}
      />

      {/* Minimal top header */}
      <header className="sticky top-0 z-30 border-b border-[#997E67]/30 bg-[#FFDBBB]/75 backdrop-blur-xl">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-3 px-4 py-2.5">
          <Link href="/" className="flex items-center gap-2.5 min-h-[44px]">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#664930]/10 border border-[#997E67]/40 text-[#664930]">
              <Activity className="h-5 w-5" />
            </span>
            <div>
              <div className="text-sm font-semibold tracking-tight text-[#3D2918]">
                {dict.appName}
              </div>
              <div className="text-[11px] text-[#664930]">
                Educational Prototype · Not a Medical Device
              </div>
            </div>
          </Link>

          <div className="flex items-center gap-2">
            <Link
              href="/about"
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-2 text-xs text-[#664930] hover:bg-[#997E67]/15 hover:text-[#3D2918] min-h-[38px]"
            >
              <Info className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">About &amp; Limits</span>
            </Link>
            <div className="inline-flex items-center gap-1.5 rounded-full border border-rose-300 bg-rose-50/90 px-3 py-1 text-[11px] font-medium text-rose-800">
              <ShieldAlert className="h-3.5 w-3.5 text-rose-600" />
              112 (India)
            </div>
          </div>
        </div>
      </header>

      <main className="relative z-10 mx-auto max-w-5xl px-4 pb-36 pt-6">
        {children}
      </main>

      {/* Floating Meniscus Liquid Bottom Tab Bar */}
      <div className="pointer-events-none fixed inset-x-0 bottom-4 z-40 flex justify-center px-4">
        <div className="pointer-events-auto w-full max-w-[440px]">
          <MeniscusTabBar
            items={PULSESENSE_TABS}
            value={currentTab}
            onChange={handleTabChange}
            theme="light"
            stiffness={140}
            liquid={1}
            height={74}
            ariaLabel="PulseSense Navigation"
          />
        </div>
      </div>
    </div>
  );
}
