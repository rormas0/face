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

/** 파일 앞부분으로 HEIC/HEIF 여부 판별(확장자·MIME이 비어 있는 경우 대비) */
export async function isHeicFile(file: Blob): Promise<boolean> {
  if (/hei[cf]/i.test(file.type)) return true;
  if ((file as File).name && /\.(heic|heif)$/i.test((file as File).name)) return true;
  const head = new Uint8Array(await file.slice(0, 32).arrayBuffer());
  const ascii = String.fromCharCode(...head);
  return ascii.slice(4, 8) === 'ftyp' && /heic|heix|hevc|hevx|heim|heis|hevm|hevs|mif1|msf1/.test(ascii.slice(8, 32));
}

export class ImageDecodeError extends Error {}

async function decodeNative(file: Blob): Promise<ImageBitmap | HTMLImageElement> {
  try { return await createImageBitmap(file, { imageOrientation: 'from-image' }); } catch { /* 다음 방법 */ }
  try { return await createImageBitmap(file); } catch { /* 다음 방법 */ }
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * 사진 열기. 크롬/삼성 인터넷은 HEIC(갤럭시·아이폰 기본 형식)를 직접 못 읽으므로
 * 브라우저 안에서 libheif(wasm)로 변환한다. 변환기는 HEIC일 때만 불러온다.
 */
export async function loadImageFile(file: Blob, onStatus?: (msg: string) => void): Promise<HTMLCanvasElement> {
  let src: ImageBitmap | HTMLImageElement | null = null;
  const heic = await isHeicFile(file);
  try {
    src = await decodeNative(file);
  } catch {
    if (!heic) throw new ImageDecodeError('이 사진 형식은 열 수 없습니다');
  }
  if (!src && heic) {
    onStatus?.('HEIC 사진 변환 중… (처음 한 번은 변환기를 내려받습니다)');
    try {
      const { heicTo } = await import('heic-to');
      src = await heicTo({ blob: file, type: 'bitmap' });
    } catch (e) {
      console.error(e);
      throw new ImageDecodeError('HEIC 사진을 변환하지 못했습니다');
    }
  }
  const w = (src as ImageBitmap).width || (src as HTMLImageElement).naturalWidth;
  const h = (src as ImageBitmap).height || (src as HTMLImageElement).naturalHeight;
  const c = makeCanvas(w, h);
  c.getContext('2d', { willReadFrequently: true })!.drawImage(src!, 0, 0);
  if ('close' in src!) src.close();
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

async function landmarksOn(canvas: HTMLCanvasElement, delegate?: 'CPU'): Promise<Pt[][]> {
  const lmk = await getFaceLandmarker(delegate);
  const res = lmk.detect(canvas);
  return res.faceLandmarks.map((pts) => pts.map((p) => ({ x: p.x * canvas.width, y: p.y * canvas.height })));
}

/** 사진을 축소/확대하고 사방에 여백(pad, 짧은 변 대비)을 붙인 캔버스. 좌표 변환 정보 포함 */
function prepCanvas(src: HTMLCanvasElement, longSide: number, pad: number) {
  const k = longSide / Math.max(src.width, src.height);
  const w = Math.round(src.width * k), h = Math.round(src.height * k);
  const p = Math.round(Math.max(w, h) * pad);
  const c = makeCanvas(w + 2 * p, h + 2 * p);
  const g = c.getContext('2d')!;
  if (p) {
    // 여백은 사진 가장자리 색을 흐리게 늘려 채움(증명사진 단색 배경과 자연스럽게 이어짐)
    g.filter = 'blur(12px)';
    g.drawImage(src, -p * 0.5, -p * 0.5, w + p * 3, h + p * 3);
    g.filter = 'none';
  }
  g.drawImage(src, p, p, w, h);
  return { c, k, p };
}

/**
 * 전체 사진에서 얼굴 검출. 실패하면 방식을 바꿔 재시도한다.
 * 1) 긴 변 1280(작은 사진은 최소 640으로 확대)
 * 2) 사방 여백 40% — 증명사진처럼 얼굴이 화면을 꽉 채우거나 가장자리에 닿은 경우
 * 3) 여백 80% + 작은 크기 — 얼굴이 아주 큰 경우
 * 4) CPU로 2) 다시 — 일부 기기 GPU에서 결과가 비는 경우
 */
export async function detectFaces(src: HTMLCanvasElement): Promise<FaceInfo[]> {
  const long = Math.max(src.width, src.height);
  const base = Math.min(1280, Math.max(640, long));
  const attempts: { longSide: number; pad: number; delegate?: 'CPU' }[] = [
    { longSide: base, pad: 0 },
    { longSide: Math.min(base, 960), pad: 0.4 },
    { longSide: 640, pad: 0.8 },
    { longSide: Math.min(base, 960), pad: 0.4, delegate: 'CPU' },
  ];
  for (const a of attempts) {
    let faces: Pt[][] = [];
    try {
      const { c, k, p } = prepCanvas(src, a.longSide, a.pad);
      faces = (await landmarksOn(c, a.delegate)).map((pts) => pts.map((q) => ({ x: (q.x - p) / k, y: (q.y - p) / k })));
    } catch (e) {
      console.warn('얼굴 검출 시도 실패', a, e);
      continue;
    }
    const valid = dedupeFaces(
      faces
        .map((landmarks) => ({ landmarks, box: boxFromLandmarks(landmarks) }))
        .filter((f) => isPlausibleFace(f, src.width, src.height)),
    );
    if (faces.length && !valid.length) console.warn('얼굴 좌표가 비정상이라 버림', a, faces.length);
    if (valid.length) {
      console.info('얼굴 검출 성공', a, valid.length);
      return valid;
    }
  }
  return [];
}

/** 좌표가 숫자이고, 사진 안(조금 벗어나는 것은 허용)에 있고, 크기가 말이 되는 얼굴만 */
export function isPlausibleFace(f: FaceInfo, W: number, H: number): boolean {
  const b = f.box;
  if (![b.x, b.y, b.w, b.h].every(Number.isFinite)) return false;
  if (f.landmarks.some((p) => !Number.isFinite(p.x) || !Number.isFinite(p.y))) return false;
  const m = Math.max(W, H);
  if (b.w < m * 0.01 || b.h < m * 0.01 || b.w > W * 1.2 || b.h > H * 1.2) return false;
  const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
  return cx >= 0 && cx <= W && cy >= 0 && cy <= H;
}

/** 같은 얼굴이 두 번 잡힌 경우 큰 것 하나만 남긴다(겹침 IoU > 0.3) */
export function dedupeFaces(faces: FaceInfo[]): FaceInfo[] {
  const sorted = [...faces].sort((x, y) => y.box.w * y.box.h - x.box.w * x.box.h);
  const out: FaceInfo[] = [];
  for (const f of sorted) if (!out.some((o) => iou(o.box, f.box) > 0.3)) out.push(f);
  return out;
}

function iou(a: Rect, b: Rect) {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return inter / (a.w * a.h + b.w * b.h - inter || 1);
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
  const refined = { landmarks: best, box: boxFromLandmarks(best) };
  return isPlausibleFace(refined, src.width, src.height) ? refined : face;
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
