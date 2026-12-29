import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const isDemo = mode === 'demo';
  return {
    plugins: [react()],
    server: {
      proxy: {
        '/api': 'http://127.0.0.1:8085',
      },
    },
    build: {
      outDir: isDemo ? '../dist-demo' : 'dist',
      emptyOutDir: true,
      sourcemap: false,
    },
  };
});
