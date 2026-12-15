import { FilesetResolver, FaceLandmarker } from '@mediapipe/tasks-vision';

/** package.json의 @mediapipe/tasks-vision 버전과 맞춘다 */
export const MP_VERSION = '0.10.35';
const WASM_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`;

export const FACE_LANDMARKER_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
export const SELFIE_MULTICLASS_URL =
  'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';

let filesetPromise: ReturnType<typeof FilesetResolver.forVisionTasks> | null = null;
export function getVisionFileset() {
  if (!filesetPromise) filesetPromise = FilesetResolver.forVisionTasks(WASM_BASE);
  return filesetPromise;
}

/** GPU 위임이 안 되는 기기(일부 모바일)를 위해 CPU로 자동 재시도 */
export async function withDelegateFallback<T>(make: (d: 'GPU' | 'CPU') => Promise<T>): Promise<T> {
  try {
    return await make('GPU');
  } catch (e) {
    console.warn('GPU delegate 실패, CPU로 재시도', e);
    return make('CPU');
  }
}

const landmarkers = new Map<string, Promise<FaceLandmarker>>();

/**
 * Face Landmarker. delegate를 주지 않으면 GPU(실패 시 CPU).
 * 일부 안드로이드 GPU에서는 오류 없이 빈 결과만 나오는 경우가 있어 'CPU'를 따로 요청할 수 있다.
 */
export function getFaceLandmarker(delegate?: 'CPU'): Promise<FaceLandmarker> {
  const key = delegate ?? 'auto';
  let p = landmarkers.get(key);
  if (!p) {
    p = (async () => {
      const fs = await getVisionFileset();
      const make = (d: 'GPU' | 'CPU') =>
        FaceLandmarker.createFromOptions(fs, {
          baseOptions: { modelAssetPath: FACE_LANDMARKER_URL, delegate: d },
          runningMode: 'IMAGE',
          numFaces: 10,
          minFaceDetectionConfidence: 0.3,
          minFacePresenceConfidence: 0.3,
        });
      return delegate ? make(delegate) : withDelegateFallback(make);
    })();
    p.catch(() => landmarkers.delete(key));
    landmarkers.set(key, p);
  }
  return p;
}
