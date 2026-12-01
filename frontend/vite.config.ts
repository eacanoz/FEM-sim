import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

// En desarrollo, /api va al servidor de FEM-sim (python -m femsim.server); el build lo sirve el propio servidor con --frontend.
export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 700 }, // el visor (three.js) es un trozo aparte que solo se baja al abrir una ejecución terminada
  server: { proxy: { '/api': { target: 'http://127.0.0.1:8765', changeOrigin: false } } },
  test: { environment: 'node', include: ['src/**/*.test.ts'] },
})
