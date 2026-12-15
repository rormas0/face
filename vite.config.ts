import { defineConfig } from 'vite';

export default defineConfig({
  // GitHub Pages(https://<user>.github.io/face/)에서도 동작하도록 상대 경로
  base: './',
  // onnxruntime-web(transformers.js)는 사전 번들링하면 wasm 경로가 깨질 수 있어 제외
  optimizeDeps: { exclude: ['@huggingface/transformers'] },
  build: { target: 'es2022' },
  worker: { format: 'es' },
  test: { environment: 'node' },
} as any);
