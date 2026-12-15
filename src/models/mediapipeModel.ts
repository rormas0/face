import { ImageSegmenter } from '@mediapipe/tasks-vision';
import type { LabelMaps, LoadProgress, MaskRecipe, SegInput, SegModel } from './types';
import { getFaceLandmarker, getVisionFileset, SELFIE_MULTICLASS_URL, withDelegateFallback } from './mediapipeShared';
import { resampleBilinear } from '../core/maskOps';

const DEFAULT_LABELS = ['background', 'hair', 'body-skin', 'face-skin', 'clothes', 'others'];

/**
 * 모델 A: MediaPipe selfie_multiclass_256x256 (+ Face Landmarker)
 * 클래스: 0 background, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 others
 * 목/귀를 구분하지 못하므로 geometricSkinRules = true.
 */
export class MediaPipeModel implements SegModel {
  readonly id = 'mediapipe';
  readonly name = 'MediaPipe (빠름)';
  readonly inputSize = 768;
  readonly recipe: MaskRecipe = {
    core: ['face-skin'],
    hair: ['hair'],
    extraSkin: ['body-skin'],
    exclude: ['background', 'clothes', 'others'],
    geometricSkinRules: true,
    jawBias: 0,
  };
  private segmenter: ImageSegmenter | null = null;

  async load(onProgress?: (p: LoadProgress) => void) {
    if (this.segmenter) return;
    onProgress?.({ message: 'MediaPipe 런타임 불러오는 중…' });
    const fs = await getVisionFileset();
    onProgress?.({ message: '얼굴 랜드마크 모델 불러오는 중…', ratio: 0.3 });
    await getFaceLandmarker();
    onProgress?.({ message: '세그멘테이션 모델 불러오는 중…', ratio: 0.6 });
    this.segmenter = await withDelegateFallback((delegate) =>
      ImageSegmenter.createFromOptions(fs, {
        baseOptions: { modelAssetPath: SELFIE_MULTICLASS_URL, delegate },
        runningMode: 'IMAGE',
        outputConfidenceMasks: true,
        outputCategoryMask: false,
      }),
    );
    onProgress?.({ message: '준비 완료', ratio: 1 });
  }

  async segment(img: SegInput): Promise<LabelMaps> {
    if (!this.segmenter) throw new Error('모델이 로드되지 않았습니다');
    const labels = this.segmenter.getLabels();
    const names = labels.length ? labels : DEFAULT_LABELS;
    const out: LabelMaps = {};
    const res = this.segmenter.segment(img as HTMLCanvasElement);
    try {
      const masks = res.confidenceMasks ?? [];
      masks.forEach((m, i) => {
        const data = m.getAsFloat32Array();
        out[names[i] ?? `class${i}`] =
          m.width === img.width && m.height === img.height
            ? data.slice()
            : resampleBilinear(data, m.width, m.height, img.width, img.height);
      });
    } finally {
      res.close();
    }
    return out;
  }
}
