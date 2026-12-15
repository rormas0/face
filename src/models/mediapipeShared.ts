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

/**
 * 기본은 CPU. 일부 안드로이드(갤럭시 등) GPU에서는 오류 없이 틀린 좌표·빈 마스크가 나와서
 * 사진 한 장 처리에는 CPU가 더 안전하다. 주소 뒤에 ?gpu 를 붙이면 GPU를 먼저 시도한다.
 */
export async function withDelegateFallback<T>(make: (d: 'GPU' | 'CPU') => Promise<T>): Promise<T> {
  const preferGpu = typeof location !== 'undefined' && new URLSearchParams(location.search).has('gpu');
  if (!preferGpu) return make('CPU');
  try {
    return await make('GPU');
  } catch (e) {
    console.warn('GPU delegate 실패, CPU로 재시도', e);
    return make('CPU');
  }
}

const landmarkers = new Map<string, Promise<FaceLandmarker>>();

/**
 * Face Landmarker. delegate를 주지 않으면 기본 설정(CPU, ?gpu면 GPU 우선).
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
