/** 브라우저 측 처리 흐름: 이미지 로드 → 얼굴 검출/정밀화 → 크롭 세그멘테이션 → ROI 그룹 맵 */
import type { SegModel } from '../models/types';
import { getFaceLandmarker } from '../models/mediapipeShared';
import { boxFromLandmarks, cropSquare, type FaceInfo, type Pt } from './face';
import { groupLabels, type Groups } from './postprocess';
import { resampleCropToRoi, type Rect } from './maskOps';

export function makeCanvas(w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

export async function loadImageFile(file: Blob): Promise<HTMLCanvasElement> {
  const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const c = makeCanvas(bmp.width, bmp.height);
  c.getContext('2d', { willReadFrequently: true })!.drawImage(bmp, 0, 0);
  bmp.close();
  return c;
}

/** 원본 일부(정사각, 바깥은 회색)를 size×size 캔버스로 */
function cropToCanvas(src: HTMLCanvasElement, crop: { x: number; y: number; side: number }, size: number) {
  const c = makeCanvas(size, size);
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, size, size);
  // 소스 사각형을 이미지 범위로 클리핑하고 대상도 비율대로 맞춤(브라우저별 차이 방지)
  const k = size / crop.side;
  const sx0 = Math.max(0, crop.x), sy0 = Math.max(0, crop.y);
  const sx1 = Math.min(src.width, crop.x + crop.side), sy1 = Math.min(src.height, crop.y + crop.side);
  if (sx1 > sx0 && sy1 > sy0) {
    ctx.drawImage(src, sx0, sy0, sx1 - sx0, sy1 - sy0, (sx0 - crop.x) * k, (sy0 - crop.y) * k, (sx1 - sx0) * k, (sy1 - sy0) * k);
  }
  return c;
}

async function landmarksOn(canvas: HTMLCanvasElement): Promise<Pt[][]> {
  const lmk = await getFaceLandmarker();
  const res = lmk.detect(canvas);
  return res.faceLandmarks.map((pts) => pts.map((p) => ({ x: p.x * canvas.width, y: p.y * canvas.height })));
}

/** 전체 사진에서 얼굴 검출(긴 변 1280으로 축소해 실행) */
export async function detectFaces(src: HTMLCanvasElement): Promise<FaceInfo[]> {
  const k = Math.min(1, 1280 / Math.max(src.width, src.height));
  const c = makeCanvas(Math.round(src.width * k), Math.round(src.height * k));
  c.getContext('2d')!.drawImage(src, 0, 0, c.width, c.height);
  const faces = await landmarksOn(c);
  return faces
    .map((pts) => pts.map((p) => ({ x: p.x / k, y: p.y / k })))
    .map((landmarks) => ({ landmarks, box: boxFromLandmarks(landmarks) }))
    .sort((a, b) => b.box.w * b.box.h - a.box.w * a.box.h);
}

/** 선택한 얼굴 주변(박스 2배)을 고해상도로 잘라 랜드마크를 다시 구해 정밀도를 높인다 */
export async function refineFace(src: HTMLCanvasElement, face: FaceInfo): Promise<FaceInfo> {
  const crop = cropSquare(face.box, 2.0);
  const size = 1024;
  const c = cropToCanvas(src, crop, size);
  const found = await landmarksOn(c);
  if (!found.length) return face;
  const k = crop.side / size;
  const center = { x: face.box.x + face.box.w / 2, y: face.box.y + face.box.h / 2 };
  let best: Pt[] | null = null, bd = Infinity;
  for (const pts of found) {
    const mapped = pts.map((p) => ({ x: crop.x + p.x * k, y: crop.y + p.y * k }));
    const b = boxFromLandmarks(mapped);
    const d = Math.hypot(b.x + b.w / 2 - center.x, b.y + b.h / 2 - center.y);
    if (d < bd) { bd = d; best = mapped; }
  }
  if (!best || bd > face.box.w * 0.5) return face;
  return { landmarks: best, box: boxFromLandmarks(best) };
}

export interface SegOutput { roi: Rect; groups: Groups; scale: number; missing: string[] }

/**
 * 얼굴 주변을 크롭해 모델에 넣고 결과를 원본 좌표 ROI로 되돌린다.
 * 기본 박스 2배. 머리카락이 크롭 경계에 닿으면(뻗친/긴 머리) 2.8배, 3.6배로 넓혀 재시도.
 */
export async function segmentFace(model: SegModel, src: HTMLCanvasElement, face: FaceInfo): Promise<SegOutput> {
  const scales = [2.0, 2.8, 3.6];
  let last: SegOutput | null = null;
  for (const scale of scales) {
    const crop = cropSquare(face.box, scale);
    const S = model.inputSize;
    const cv = cropToCanvas(src, crop, S);
    const maps = await model.segment(cv);
    const { groups: g, missing } = groupLabels(maps, model.recipe, S * S);

    const roi = clipRect({ x: Math.floor(crop.x), y: Math.floor(crop.y), w: Math.ceil(crop.side) + 1, h: Math.ceil(crop.side) + 1 }, src.width, src.height);
    const groups: Groups = {
      core: resampleCropToRoi(g.core, S, S, crop, roi),
      hair: resampleCropToRoi(g.hair, S, S, crop, roi),
    };
    if (g.extraSkin) groups.extraSkin = resampleCropToRoi(g.extraSkin, S, S, crop, roi);
    last = { roi, groups, scale, missing };

    const coversImage = crop.x <= 0 && crop.y <= 0 && crop.x + crop.side >= src.width && crop.y + crop.side >= src.height;
    if (coversImage || !hairTouchesEdge(g.hair, S, crop, src)) break;
  }
  return last!;
}

/** 크롭 경계(이미지 안쪽에 있는 변만) 중 머리카락이 닿은 비율 */
function hairTouchesEdge(hair: Float32Array, S: number, crop: { x: number; y: number; side: number }, src: HTMLCanvasElement) {
  const edges: [boolean, (t: number) => number][] = [
    [crop.y > 0, (t) => t], // top
    [crop.x > 0, (t) => t * S], // left
    [crop.x + crop.side < src.width, (t) => t * S + S - 1], // right
    [crop.y + crop.side < src.height, (t) => (S - 1) * S + t], // bottom
  ];
  for (const [inside, idx] of edges) {
    if (!inside) continue;
    let hit = 0;
    for (let t = 0; t < S; t++) if (hair[idx(t)] > 0.5) hit++;
    if (hit / S > 0.02) return true;
  }
  return false;
}

export function clipRect(r: Rect, W: number, H: number): Rect {
  const x0 = Math.max(0, r.x), y0 = Math.max(0, r.y);
  const x1 = Math.min(W, r.x + r.w), y1 = Math.min(H, r.y + r.h);
  return { x: x0, y: y0, w: Math.max(1, x1 - x0), h: Math.max(1, y1 - y0) };
}
