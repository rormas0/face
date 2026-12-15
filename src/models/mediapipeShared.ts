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

let landmarkerPromise: Promise<FaceLandmarker> | null = null;
export function getFaceLandmarker(): Promise<FaceLandmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const fs = await getVisionFileset();
      return withDelegateFallback((delegate) =>
        FaceLandmarker.createFromOptions(fs, {
          baseOptions: { modelAssetPath: FACE_LANDMARKER_URL, delegate },
          runningMode: 'IMAGE',
          numFaces: 10,
          minFaceDetectionConfidence: 0.4,
          minFacePresenceConfidence: 0.4,
        }),
      );
    })();
    landmarkerPromise.catch(() => (landmarkerPromise = null));
  }
  return landmarkerPromise;
}
