import type { SegModel } from './types';
import { MediaPipeModel } from './mediapipeModel';
import { FaceParsingModel } from './faceParsingModel';

/** 모델 추가: SegModel 구현 → 여기에 한 줄 등록. 첫 항목이 기본값. */
export const MODELS: SegModel[] = [new MediaPipeModel(), new FaceParsingModel()];

export function getModel(id: string): SegModel {
  return MODELS.find((m) => m.id === id) ?? MODELS[0];
}
