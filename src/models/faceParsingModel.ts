import type { LabelMaps, LoadProgress, MaskRecipe, SegInput, SegModel } from './types';
import { getFaceLandmarker } from './mediapipeShared';
import { resampleBilinear } from '../core/maskOps';

const MODEL_ID = 'Xenova/face-parsing';

/**
 * 모델 B: SegFormer face-parsing (CelebAMask-HQ 19클래스), transformers.js
 * - 양자화(q8) ONNX 사용, 첫 로드 때 진행률 표시, 브라우저 Cache API에 캐시
 * - 소프트 경계를 얻기 위해 파이프라인의 processor/model로 logits를 직접 받아
 *   업샘플 → softmax 한다. 실패하면 파이프라인 기본 출력(이진 마스크)으로 폴백.
 */
export class FaceParsingModel implements SegModel {
  readonly id = 'face-parsing';
  readonly name = 'Face Parsing (고정밀)';
  readonly inputSize = 512;
  readonly recipe: MaskRecipe = {
    core: ['skin', 'l_brow', 'r_brow', 'l_eye', 'r_eye', 'eye_g', 'l_ear', 'r_ear', 'nose', 'mouth', 'u_lip', 'l_lip'],
    hair: ['hair'],
    exclude: ['neck', 'neck_l', 'cloth', 'hat', 'ear_r', 'background'],
    geometricSkinRules: false,
    jawBias: 0,
  };
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private seg: any = null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private tf: any = null;

  async load(onProgress?: (p: LoadProgress) => void) {
    if (this.seg) return;
    onProgress?.({ message: 'transformers.js 불러오는 중…' });
    const tf = await import('@huggingface/transformers');
    tf.env.allowLocalModels = false;
    tf.env.useBrowserCache = true; // 두 번째부터는 캐시에서 즉시 로드
    this.tf = tf;
    await getFaceLandmarker(); // 크롭용 랜드마크

    const files = new Map<string, { loaded: number; total: number }>();
    this.seg = await tf.pipeline('image-segmentation', MODEL_ID, {
      dtype: 'q8', // onnx/model_quantized.onnx
      device: 'wasm',
      progress_callback: (p: any) => {
        if (p.status === 'progress' && p.file) {
          files.set(p.file, { loaded: p.loaded ?? 0, total: p.total ?? 0 });
          let l = 0, t = 0;
          files.forEach((f) => { l += f.loaded; t += f.total; });
          onProgress?.({
            ratio: t ? l / t : undefined,
            message: `Face Parsing 모델 다운로드 ${(l / 1048576).toFixed(1)} / ${(t / 1048576).toFixed(1)} MB`,
          });
        } else if (p.status === 'ready') {
          onProgress?.({ ratio: 1, message: '준비 완료' });
        }
      },
    });
  }

  async segment(img: SegInput): Promise<LabelMaps> {
    if (!this.seg) throw new Error('모델이 로드되지 않았습니다');
    const W = img.width, H = img.height;
    const ctx = (img as HTMLCanvasElement).getContext('2d') as CanvasRenderingContext2D;
    const rgba = ctx.getImageData(0, 0, W, H).data;
    const rgb = new Uint8ClampedArray(W * H * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
      rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2];
    }
    const raw = new this.tf.RawImage(rgb, W, H, 3);

    try {
      return await this.segmentSoft(raw, W, H);
    } catch (e) {
      console.warn('logits 경로 실패, 파이프라인 출력으로 폴백', e);
      const results: { label: string; mask: { data: Uint8Array; width: number; height: number } }[] =
        await this.seg(raw);
      const out: LabelMaps = {};
      for (const r of results) {
        const m = new Float32Array(r.mask.data.length);
        for (let i = 0; i < m.length; i++) m[i] = r.mask.data[i] / 255;
        out[r.label] = r.mask.width === W && r.mask.height === H
          ? m : resampleBilinear(m, r.mask.width, r.mask.height, W, H);
      }
      return out;
    }
  }

  private async segmentSoft(raw: unknown, W: number, H: number): Promise<LabelMaps> {
    const inputs = await this.seg.processor(raw);
    const { logits } = await this.seg.model(inputs);
    const [, C, h, w] = logits.dims as number[];
    const data = logits.data as Float32Array;
    const id2label: Record<string, string> = this.seg.model.config.id2label;

    // 클래스별 logits를 W×H로 bilinear 업샘플 후 픽셀 단위 softmax
    const up: Float32Array[] = [];
    for (let c = 0; c < C; c++) up.push(resampleBilinear(data.subarray(c * h * w, (c + 1) * h * w), w, h, W, H));
    const n = W * H;
    for (let i = 0; i < n; i++) {
      let mx = -Infinity;
      for (let c = 0; c < C; c++) if (up[c][i] > mx) mx = up[c][i];
      let s = 0;
      for (let c = 0; c < C; c++) { const e = Math.exp(up[c][i] - mx); up[c][i] = e; s += e; }
      for (let c = 0; c < C; c++) up[c][i] /= s;
    }
    const out: LabelMaps = {};
    for (let c = 0; c < C; c++) out[id2label[c] ?? id2label[String(c)] ?? `class${c}`] = up[c];
    return out;
  }
}
