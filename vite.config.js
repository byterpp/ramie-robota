import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  server: { port: 8782 },
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
  build: { chunkSizeWarningLimit: 1200, target: 'es2022', assetsInlineLimit: 0 },
});
