"use client";

import React, { useEffect, useRef } from "react";
import { Mesh, Program, Renderer, Triangle } from "ogl";
import type { StatusTone } from "@/lib/types";
import { cn } from "@/lib/utils";

// Shaders defined OUTSIDE the component so references never change across renders.
const VERTEX_SHADER = /* glsl */ `
  attribute vec2 position;
  attribute vec2 uv;
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position, 0.0, 1.0);
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform float uTime;
  uniform vec2 uResolution;
  uniform vec2 uPointer;
  uniform float uBeatPulse;
  uniform float uEnergy;
  uniform vec3 uPrimaryColor;
  uniform vec3 uSecondaryColor;
  uniform float uFullScreenMode;
  uniform float uQualityScale;

  varying vec2 vUv;

  float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
  }

  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
      mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    int octaves = uQualityScale > 0.7 ? 4 : 2;
    for (int i = 0; i < 4; i++) {
      if (i >= octaves) break;
      v += a * noise(p);
      p = p * 2.02 + vec2(13.1, 7.7);
      a *= 0.5;
    }
    return v;
  }

  void main() {
    vec2 aspect = vec2(uResolution.x / max(uResolution.y, 1.0), 1.0);
    vec2 p = (vUv - 0.5) * aspect;
    vec2 ptr = (uPointer - 0.5) * aspect;

    float dPtr = length(p - ptr);
    float touchRipple = exp(-dPtr * 4.5) * 0.25;

    float r = length(p);
    float rippleWave = sin(r * 18.0 - uBeatPulse * 8.0) * exp(-r * 2.4) * uBeatPulse * 0.28;

    float flow = fbm(p * 2.6 + vec2(uTime * 0.14, -uTime * 0.11) + touchRipple);
    float flow2 = fbm(p * 4.2 - vec2(uTime * 0.09, uTime * 0.15) + flow * 0.65);

    if (uFullScreenMode > 0.5) {
      // Warm Neutral Elegance (#FFDBBB -> #CCBEB1) fluid field backdrop rippling gently with beats
      vec3 topWarm = vec3(1.0, 0.859, 0.733);    // #FFDBBB
      vec3 stoneWarm = vec3(0.800, 0.745, 0.694); // #CCBEB1
      vec3 baseBg = mix(stoneWarm, topWarm, clamp(vUv.y * 0.85 + 0.15, 0.0, 1.0));
      float veil = smoothstep(0.25, 0.85, flow * 0.7 + flow2 * 0.45);
      vec3 softTint = mix(baseBg, uPrimaryColor, 0.07);
      vec3 field = mix(baseBg, softTint, veil);
      field = mix(field, uPrimaryColor, clamp(abs(rippleWave) * 0.22 + touchRipple * 0.14, 0.0, 0.22));
      gl_FragColor = vec4(field, 1.0);
      return;
    }

    // Orb mode: smooth luminous sphere driven by beat pulse + fluid membrane
    float orbRadius = 0.27 + uBeatPulse * 0.042 + uEnergy * 0.025 + touchRipple * 0.04;
    float distort = (flow2 - 0.5) * (0.045 + uBeatPulse * 0.035);
    float dist = r - (orbRadius + distort);

    float core = smoothstep(0.035, -0.04, dist);
    float halo = exp(-max(dist, 0.0) * 7.5) * (0.55 + uBeatPulse * 0.45);
    float ring = exp(-abs(dist - uBeatPulse * 0.12) * 32.0) * uBeatPulse * 0.85;

    vec3 inner = mix(uSecondaryColor, uPrimaryColor, clamp(flow + 0.2, 0.0, 1.0));
    vec3 col = inner * core + uPrimaryColor * (halo + ring);
    float alpha = clamp(core + halo * 0.85 + ring * 0.9, 0.0, 1.0);

    gl_FragColor = vec4(col, alpha);
  }
`;

const TONE_RGB: Record<StatusTone, { primary: [number, number, number]; secondary: [number, number, number] }> = {
  teal: {
    primary: [0.08, 0.78, 0.70],
    secondary: [0.05, 0.36, 0.48],
  },
  amber: {
    primary: [0.96, 0.68, 0.12],
    secondary: [0.58, 0.30, 0.06],
  },
  red: {
    primary: [0.94, 0.27, 0.31],
    secondary: [0.55, 0.08, 0.18],
  },
};

const TONE_TEXT_LABELS: Record<StatusTone, string> = {
  teal: "Regular",
  amber: "Uncertain",
  red: "Abnormal",
};

export interface VoicePoweredOrbProps {
  tone?: StatusTone;
  statusLabel?: string;
  showStatusPill?: boolean;
  fullScreenBackdrop?: boolean;
  /** Incrementing counter or beat timestamp (ms) from heart detector / ECG replay */
  beatNonce?: number;
  lastBeatTimeMsRef?: React.MutableRefObject<number>;
  audioEnergyRef?: React.MutableRefObject<number>;
  onPulse?: () => void;
  className?: string;
}

export function VoicePoweredOrb({
  tone = "teal",
  statusLabel,
  showStatusPill = false,
  fullScreenBackdrop = false,
  beatNonce = 0,
  lastBeatTimeMsRef,
  audioEnergyRef,
  onPulse,
  className,
}: VoicePoweredOrbProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  // Refs prevent WebGL/effect restarts when props or callbacks update
  const toneRef = useRef<StatusTone>(tone);
  const fullScreenRef = useRef<boolean>(fullScreenBackdrop);
  const onPulseRef = useRef(onPulse);
  const pulseImpulseRef = useRef<number>(0);
  const lastSeenBeatMsRef = useRef<number>(0);

  toneRef.current = tone;
  fullScreenRef.current = fullScreenBackdrop;
  onPulseRef.current = onPulse;

  useEffect(() => {
    if (beatNonce > 0) {
      pulseImpulseRef.current = 1.0;
      onPulseRef.current?.();
    }
  }, [beatNonce]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
    const mem =
      typeof navigator !== "undefined"
        ? (navigator as Navigator & { deviceMemory?: number }).deviceMemory || 4
        : 4;
    const isWeakPhone = cores <= 4 || mem <= 2;

    const renderer = new Renderer({
      alpha: !fullScreenRef.current,
      antialias: !isWeakPhone,
      dpr: isWeakPhone ? 1 : Math.min(window.devicePixelRatio || 1, 2),
      premultipliedAlpha: false,
    });
    const gl = renderer.gl;
    gl.canvas.style.width = "100%";
    gl.canvas.style.height = "100%";
    gl.canvas.style.display = "block";
    el.appendChild(gl.canvas);

    const geometry = new Triangle(gl);
    const initialColors = TONE_RGB[toneRef.current];
    const currentPrimary: [number, number, number] = [...initialColors.primary];
    const currentSecondary: [number, number, number] = [...initialColors.secondary];

    const program = new Program(gl, {
      vertex: VERTEX_SHADER,
      fragment: FRAGMENT_SHADER,
      transparent: !fullScreenRef.current,
      uniforms: {
        uTime: { value: 0 },
        uResolution: { value: new Float32Array([el.clientWidth || 300, el.clientHeight || 300]) },
        uPointer: { value: new Float32Array([0.5, 0.5]) },
        uBeatPulse: { value: 0 },
        uEnergy: { value: 0 },
        uPrimaryColor: { value: new Float32Array(currentPrimary) },
        uSecondaryColor: { value: new Float32Array(currentSecondary) },
        uFullScreenMode: { value: fullScreenRef.current ? 1.0 : 0.0 },
        uQualityScale: { value: isWeakPhone ? 0.5 : 1.0 },
      },
    });
    const mesh = new Mesh(gl, { geometry, program });

    const resize = () => {
      const w = el.clientWidth || window.innerWidth;
      const h = el.clientHeight || window.innerHeight;
      renderer.setSize(w, h);
      program.uniforms.uResolution.value[0] = gl.canvas.width;
      program.uniforms.uResolution.value[1] = gl.canvas.height;
    };
    resize();

    const ro = new ResizeObserver(resize);
    ro.observe(el);

    const handlePointerMove = (ev: PointerEvent) => {
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      program.uniforms.uPointer.value[0] = (ev.clientX - rect.left) / rect.width;
      program.uniforms.uPointer.value[1] = 1.0 - (ev.clientY - rect.top) / rect.height;
    };
    window.addEventListener("pointermove", handlePointerMove, { passive: true });

    let rafId = 0;
    let isHidden = typeof document !== "undefined" ? document.hidden : false;
    let lastTime = performance.now();

    const renderFrame = (now: number) => {
      if (isHidden) return;
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;

      // Detect new heartbeat pulse from shared audio ref without React re-render
      if (lastBeatTimeMsRef && lastBeatTimeMsRef.current > lastSeenBeatMsRef.current) {
        lastSeenBeatMsRef.current = lastBeatTimeMsRef.current;
        pulseImpulseRef.current = 1.0;
        onPulseRef.current?.();
      }

      // Smooth exponential decay of single-beat impulse
      pulseImpulseRef.current *= Math.exp(-dt * 4.8);
      if (pulseImpulseRef.current < 0.005) pulseImpulseRef.current = 0;

      // Smooth color transition across Regular (teal) / Uncertain (amber) / Abnormal (red)
      const target = TONE_RGB[toneRef.current];
      for (let i = 0; i < 3; i++) {
        currentPrimary[i] += (target.primary[i] - currentPrimary[i]) * Math.min(1, dt * 4.0);
        currentSecondary[i] += (target.secondary[i] - currentSecondary[i]) * Math.min(1, dt * 4.0);
      }
      program.uniforms.uPrimaryColor.value.set(currentPrimary);
      program.uniforms.uSecondaryColor.value.set(currentSecondary);
      program.uniforms.uBeatPulse.value = prefersReducedMotion ? 0 : pulseImpulseRef.current;
      program.uniforms.uEnergy.value = prefersReducedMotion ? 0 : (audioEnergyRef?.current ?? 0);
      program.uniforms.uFullScreenMode.value = fullScreenRef.current ? 1.0 : 0.0;

      if (!prefersReducedMotion) {
        program.uniforms.uTime.value += dt;
      }

      renderer.render({ scene: mesh });
      if (!prefersReducedMotion) {
        rafId = requestAnimationFrame(renderFrame);
      }
    };

    const handleVisibility = () => {
      isHidden = document.hidden;
      if (!isHidden && !prefersReducedMotion) {
        lastTime = performance.now();
        rafId = requestAnimationFrame(renderFrame);
      } else if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };
    document.addEventListener("visibilitychange", handleVisibility);

    // Draw initial frame immediately; loop only when visible & motion enabled
    renderer.render({ scene: mesh });
    if (!prefersReducedMotion && !isHidden) {
      rafId = requestAnimationFrame(renderFrame);
    }

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      document.removeEventListener("visibilitychange", handleVisibility);
      window.removeEventListener("pointermove", handlePointerMove);
      ro.disconnect();
      if (gl.canvas.parentNode === el) {
        el.removeChild(gl.canvas);
      }
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    };
  }, [lastBeatTimeMsRef, audioEnergyRef]);

  const pillText = statusLabel ?? TONE_TEXT_LABELS[tone];
  const pillStyle =
    tone === "red"
      ? "border-rose-300 bg-white/90 text-rose-800 shadow-sm"
      : tone === "amber"
        ? "border-amber-300 bg-white/90 text-amber-800 shadow-sm"
        : "border-teal-300 bg-white/90 text-teal-800 shadow-sm";

  return (
    <div className={cn("relative select-none", className)}>
      <div ref={containerRef} className="h-full w-full" aria-hidden="true" />
      {showStatusPill && (
        <div className="pointer-events-none absolute inset-x-0 bottom-3 flex justify-center">
          <span
            className={cn(
              "rounded-full border px-3 py-1 text-xs font-semibold tracking-wide backdrop-blur-md",
              pillStyle
            )}
          >
            {pillText}
          </span>
        </div>
      )}
    </div>
  );
}
