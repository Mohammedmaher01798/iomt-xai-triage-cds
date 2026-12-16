import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  // allow importing the shared ../config/thresholds.json (single source of truth)
  server: { fs: { allow: ['..'] } },
});
