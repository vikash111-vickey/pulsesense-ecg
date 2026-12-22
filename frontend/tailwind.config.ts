import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: ["class"],
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./hooks/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        background: "#050a0f",
        foreground: "#e2edf5",
        card: "#0a131d",
        "card-foreground": "#e2edf5",
        border: "#162636",
        muted: "#0f1c29",
        "muted-foreground": "#8aa1b5",
        primary: {
          DEFAULT: "#14b8a6",
          foreground: "#031a18",
        },
        secondary: {
          DEFAULT: "#122233",
          foreground: "#d7e6f2",
        },
        destructive: {
          DEFAULT: "#ef4444",
          foreground: "#ffffff",
        },
        amber: {
          400: "#fbbf24",
          500: "#f59e0b",
        },
      },
      borderRadius: {
        lg: "0.9rem",
        md: "0.65rem",
        sm: "0.45rem",
      },
    },
  },
  plugins: [],
};

export default config;
