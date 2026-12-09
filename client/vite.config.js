import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The React page runs on http://localhost:5173 and talks to the Python server on port 8000.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
});
