import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The API serves the built files under /app/. In development Vite serves them and passes
// every request for data on to the API.
const api = "http://127.0.0.1:8000";

export default defineConfig({
  base: "/app/",
  plugins: [react()],
  server: { port: 5173, strictPort: true, proxy: { "/v1": api } },
  build: { assetsInlineLimit: 0 }, // the page's security policy allows files, not data in styles
  test: { environment: "jsdom", setupFiles: "src/test/setup.ts", css: false },
});
