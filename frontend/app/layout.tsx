import type { Metadata, Viewport } from "next";
import { PwaRegister } from "@/components/PwaRegister";
import "./globals.css";

export const metadata: Metadata = {
  title: "PulseSense: ECG-Based Arrhythmia Classification",
  description:
    "Educational ECG arrhythmia screening prototype classifying N, S, V, F, Q beats with Grad-CAM explainability.",
  manifest: "/manifest.webmanifest",
  appleWebApp: {
    capable: true,
    statusBarStyle: "black-translucent",
    title: "PulseSense",
  },
};

export const viewport: Viewport = {
  themeColor: "#050a0f",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#FFDBBB] text-[#4d3522] antialiased">
        <PwaRegister />
        {children}
      </body>
    </html>
  );
}
