import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, /api is proxied to the LangGraph agent server (`langgraph dev`, port 2024),
// so the browser talks to one origin. Set VITE_LANGGRAPH_API_URL to point at a
// deployed agent server instead.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5180,
    proxy: {
      "/api": {
        target: process.env.LANGGRAPH_DEV_URL ?? "http://127.0.0.1:2024",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
