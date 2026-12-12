import tailwindcss from '@tailwindcss/vite';
import { defineConfig } from 'vite';

/**
 * The fan page must stay under 60 KB of initial JS gzip (docs/DESIGN.md §14). React DOM alone is ~58 KB,
 * so this app runs on Preact's React-compatible runtime: the code still imports 'react', and the alias
 * swaps the implementation. Admin and web stay on React.
 */
export default defineConfig({
  plugins: [tailwindcss()],
  esbuild: { jsx: 'automatic', jsxImportSource: 'preact' },
  resolve: {
    alias: [
      { find: /^react-dom\/client$/, replacement: 'preact/compat/client' },
      { find: /^react-dom$/, replacement: 'preact/compat' },
      { find: /^react\/jsx-runtime$/, replacement: 'preact/jsx-runtime' },
      { find: /^react$/, replacement: 'preact/compat' },
    ],
  },
  // Read the repo-root .env; only VITE_* values reach the browser.
  envDir: '../../',
  server: { port: 5175, strictPort: true },
  preview: { port: 5175, strictPort: true },
});
