import type { Rect } from './maskOps';

export interface Pt { x: number; y: number }

/** 원본 이미지 픽셀 좌표의 얼굴 정보 */
export interface FaceInfo {
  landmarks: Pt[]; // MediaPipe Face Mesh 478점
  box: Rect;
}

/** MediaPipe FACE_OVAL, 정수리(10)에서 시작하는 순서 */
export const FACE_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];
const JAW_START = 8; // 454 (한쪽 귀 앞)
const JAW_END = 28; // 234 (반대쪽 귀 앞), 사이에 턱끝 152
export const LM = { top: 10, chin: 152, left: 234, right: 454, noseTip: 1, browL: 105, browR: 334 };

export function boxFromLandmarks(lm: Pt[]): Rect {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of lm) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); }
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

const sub = (a: Pt, b: Pt): Pt => ({ x: a.x - b.x, y: a.y - b.y });
const add = (a: Pt, b: Pt): Pt => ({ x: a.x + b.x, y: a.y + b.y });
const mul = (a: Pt, k: number): Pt => ({ x: a.x * k, y: a.y * k });
const dot = (a: Pt, b: Pt) => a.x * b.x + a.y * b.y;
const len = (a: Pt) => Math.hypot(a.x, a.y);

/** 얼굴 로컬 좌표계: right(귀→귀), down(이마→턱). 고개 기울기에 대응 */
export interface FaceFrame { o: Pt; right: Pt; down: Pt; faceW: number; faceH: number }

export function faceFrame(lm: Pt[]): FaceFrame {
  const l = lm[LM.left], r = lm[LM.right];
  let right = sub(r, l);
  const faceW = len(right) || 1;
  right = mul(right, 1 / faceW);
  let down: Pt = { x: -right.y, y: right.x };
  const td = sub(lm[LM.chin], lm[LM.top]);
  if (dot(down, td) < 0) down = mul(down, -1);
  // 좌/우 정의가 뒤집혀도 down만 일관되면 된다
  const faceH = Math.abs(dot(td, down)) || faceW;
  return { o: mul(add(l, r), 0.5), right, down, faceW, faceH };
}

export function toLocal(f: FaceFrame, p: Pt) { const d = sub(p, f.o); return { u: dot(d, f.right), v: dot(d, f.down) }; }

/** Catmull-Rom 스플라인으로 점열을 매끈하게 */
export function catmullRom(pts: Pt[], closed: boolean, samples = 8): Pt[] {
  const n = pts.length, out: Pt[] = [];
  const get = (i: number) => closed ? pts[(i + n) % n] : pts[Math.max(0, Math.min(n - 1, i))];
  const segs = closed ? n : n - 1;
  for (let i = 0; i < segs; i++) {
    const p0 = get(i - 1), p1 = get(i), p2 = get(i + 1), p3 = get(i + 2);
    for (let s = 0; s < samples; s++) {
      const t = s / samples, t2 = t * t, t3 = t2 * t;
      out.push({
        x: 0.5 * (2 * p1.x + (-p0.x + p2.x) * t + (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2 + (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3),
        y: 0.5 * (2 * p1.y + (-p0.y + p2.y) * t + (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2 + (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3),
      });
    }
  }
  if (!closed) out.push(pts[n - 1]);
  return out;
}

/**
 * 턱선 오프셋 적용한 FACE_OVAL 점들.
 * jawOffset(얼굴 높이 대비, 예: +0.05 = 5% 아래로)은 턱끝에서 최대, 귀 쪽 끝점에서 0이 되도록 가중.
 */
export function shiftedOval(lm: Pt[], jawOffset: number): Pt[] {
  const f = faceFrame(lm);
  const vEar = (toLocal(f, lm[LM.left]).v + toLocal(f, lm[LM.right]).v) / 2;
  const vChin = toLocal(f, lm[LM.chin]).v;
  return FACE_OVAL.map((idx) => {
    const p = lm[idx];
    const v = toLocal(f, p).v;
    let wgt = (v - vEar) / (vChin - vEar || 1);
    wgt = Math.max(0, Math.min(1, wgt));
    wgt = Math.sin((wgt * Math.PI) / 2); // 부드러운 가중
    return add(p, mul(f.down, jawOffset * f.faceH * wgt));
  });
}

/** 얼굴 윤곽 닫힌 곡선(턱선 오프셋 포함) */
export function ovalPolygon(lm: Pt[], jawOffset: number): Pt[] {
  return catmullRom(shiftedOval(lm, jawOffset), true, 8);
}

/** 턱선 곡선(454 → 턱끝 → 234) */
export function jawCurve(lm: Pt[], jawOffset: number): Pt[] {
  const o = shiftedOval(lm, jawOffset);
  return catmullRom(o.slice(JAW_START, JAW_END + 1), false, 10);
}

/**
 * 목 영역: 턱선 곡선 아래쪽, 양 끝점에서 얼굴 down 방향으로 길게 내린 다각형.
 * 이 영역의 얼굴 본체(피부) 알파는 0이 된다.
 */
export function neckZonePolygon(lm: Pt[], jawOffset: number): Pt[] {
  const f = faceFrame(lm);
  const c = jawCurve(lm, jawOffset);
  const L = f.faceH * 20;
  const a = c[0], b = c[c.length - 1];
  return [...c, add(b, mul(f.down, L)), add(a, mul(f.down, L))];
}

/** 귀 허용 밴드(얼굴 로컬 좌표): 눈썹 높이 ~ 코끝 아래 조금, 윤곽 바깥 0.3*얼굴폭 이내 */
export function earBand(lm: Pt[]) {
  const f = faceFrame(lm);
  const top = (toLocal(f, lm[LM.browL]).v + toLocal(f, lm[LM.browR]).v) / 2;
  const bottom = toLocal(f, lm[LM.noseTip]).v + 0.15 * f.faceH;
  return { frame: f, top, bottom, maxU: f.faceW * 0.5 + f.faceW * 0.3 };
}

/** 모델 입력용 정사각 크롭: 얼굴 박스 중심(조금 위) 기준 scale배 */
export function cropSquare(box: Rect, scale: number) {
  const side = Math.max(box.w, box.h) * scale;
  const cx = box.x + box.w / 2, cy = box.y + box.h / 2 - box.h * 0.1;
  return { x: cx - side / 2, y: cy - side / 2, side };
}
