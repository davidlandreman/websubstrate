import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    port: 5176,
  },
  build: {
    target: 'esnext',
    outDir: 'dist/demo',
  },
});
