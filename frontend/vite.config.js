import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Proxy API calls to FastAPI during development
      '/dashboard': 'http://localhost:8000',
      '/playground': 'http://localhost:8000',
    },
  },
})
