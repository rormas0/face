/**
 * 모델 어댑터 공통 인터페이스.
 * 새 모델을 붙이려면 SegModel을 구현하고 registry.ts에 등록하면 된다.
 */

/** 라벨 이름 → 확률 맵(0..1). 각 맵은 segment()에 넣은 이미지와 같은 width*height 크기. */
export type LabelMaps = Record<string, Float32Array>;

export type SegInput = HTMLCanvasElement | OffscreenCanvas;

export interface LoadProgress {
  /** 0..1, 알 수 없으면 undefined */
  ratio?: number;
  message: string;
}

/**
 * 라벨을 "그룹"으로 묶는 방법. 라벨은 숫자 id가 아니라 이름으로 매칭한다.
 * - core: 얼굴 본체(피부, 눈, 코, 입, 귀 …). 턱선 아래에서는 잘린다.
 * - hair: 머리카락. 턱선 아래에서도 유지된다(긴 머리).
 * - extraSkin: 목/귀를 구분 못 하는 모델용. 지오메트리 규칙(귀 높이)으로만 허용된다.
 * - exclude: 문서화용(소프트맥스 확률이라 포함 라벨 합만 쓰면 자동으로 빠진다).
 */
export interface MaskRecipe {
  core: string[];
  hair: string[];
  extraSkin?: string[];
  exclude: string[];
  /** 목/귀를 구분 못 하는 모델: 얼굴 윤곽(FACE_OVAL)·귀 높이 규칙으로 피부를 거른다 */
  geometricSkinRules: boolean;
  /** 턱선 기본 오프셋(얼굴 높이 대비). 슬라이더 값에 더해진다 */
  jawBias: number;
}

export interface SegModel {
  readonly id: string;
  readonly name: string;
  readonly recipe: MaskRecipe;
  /** 모델에 넣을 크롭 이미지 한 변(px). 모델 입력 해상도에 맞춘다 */
  readonly inputSize: number;
  load(onProgress?: (p: LoadProgress) => void): Promise<void>;
  segment(img: SegInput): Promise<LabelMaps>;
}

/** 라벨 이름 정규화: "Face-Skin", "face_skin" → "faceskin" */
export function normLabel(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]/g, '');
}
