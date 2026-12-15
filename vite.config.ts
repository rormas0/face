import { defineConfig } from 'vite';

export default defineConfig({
  // onnxruntime-web(transformers.js)는 사전 번들링하면 wasm 경로가 깨질 수 있어 제외
  optimizeDeps: { exclude: ['@huggingface/transformers'] },
  build: { target: 'es2022' },
  worker: { format: 'es' },
  test: { environment: 'node' },
} as any);
