import type { NextConfig } from "next";

const isOfflineStandalone = process.env.NEXT_PUBLIC_OFFLINE_STANDALONE === "1";

const nextConfig: NextConfig = isOfflineStandalone
  ? {
      output: "export",
      images: { unoptimized: true },
    }
  : {
      async rewrites() {
        const apiBase = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
        return [
          {
            source: "/api/:path*",
            destination: `${apiBase}/api/:path*`,
          },
          {
            source: "/health",
            destination: `${apiBase}/health`,
          },
        ];
      },
    };

export default nextConfig;
