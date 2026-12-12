import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // Read the repo-root .env; only VITE_* values reach the browser.
  envDir: '../../',
  server: { port: 5173, strictPort: true },
  preview: { port: 5173, strictPort: true },
});
