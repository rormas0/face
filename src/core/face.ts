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
 * 목 영역: 턱선 곡선 아래쪽, 양쪽 턱 모서리(397/172)에서 얼굴 down 방향으로 내린 다각형.
 * 이 영역의 얼굴 본체(피부) 알파는 0이 된다.
 * 옆선을 귀 앞(454/234)이 아니라 턱 모서리에서 내려야 귓불이 세로로 잘리지 않는다.
 */
export const JAW_ANGLE_START = 12; // FACE_OVAL에서 397
export const JAW_ANGLE_END = 24; // FACE_OVAL에서 172
export function neckZonePolygon(lm: Pt[], jawOffset: number): Pt[] {
  const f = faceFrame(lm);
  const o = shiftedOval(lm, jawOffset);
  const c = catmullRom(o.slice(JAW_ANGLE_START - 1, JAW_ANGLE_END + 2), false, 10);
  // 양 끝 보조점(288/58)은 곡선 모양용, 다각형은 397~172 구간만
  const seg = c.slice(10, c.length - 11);
  const L = f.faceH * 20;
  const a = seg[0], b = seg[seg.length - 1];
  // 옆선은 아래로 갈수록 바깥으로 벌어지게(기울기 0.6): 고개가 기울어도 곧게 내려간 목을 덮는다
  const out = (p: Pt, other: Pt) => {
    const side = Math.sign((p.x - other.x) * f.right.x + (p.y - other.y) * f.right.y) || 1;
    return add(add(p, mul(f.down, L)), mul(f.right, side * L * 0.6));
  };
  return [...seg, out(b, a), out(a, b)];
}

/**
 * 귀 허용 영역(얼굴 로컬 좌표). 좌우 각각 둥근 사각형(초타원) 모양.
 * - 세로: 눈썹 조금 위 ~ 코끝 아래 0.22·얼굴높이(귓불 포함)
 * - 가로: 얼굴 윤곽 안쪽 일부 ~ 윤곽 바깥 약 0.3·얼굴폭
 * 경계는 부드럽게 줄어들어 귀가 가로/세로 직선으로 잘리지 않는다.
 * 실제 귀 모양은 세그멘테이션 확률이 정하고, 이 영역은 목·어깨 피부를 막는 울타리 역할만 한다.
 */
export function earBand(lm: Pt[]) {
  const f = faceFrame(lm);
  const brow = (toLocal(f, lm[LM.browL]).v + toLocal(f, lm[LM.browR]).v) / 2;
  const top = brow - 0.05 * f.faceH;
  const bottom = toLocal(f, lm[LM.noseTip]).v + 0.22 * f.faceH;
  return {
    frame: f,
    top: brow, // 이보다 위(이마·관자놀이)는 얼굴 피부 허용
    cv: (top + bottom) / 2,
    rv: (bottom - top) / 2,
    cu: f.faceW * 0.56,
    ru: f.faceW * 0.24,
  };
}

/** 귀 영역 가중치 0..1 (초타원, 바깥 15%에서 부드럽게 감소) */
export function earWeight(eb: ReturnType<typeof earBand>, u: number, v: number): number {
  const x = (Math.abs(u) - eb.cu) / eb.ru, y = (v - eb.cv) / eb.rv;
  const d = Math.pow(x * x * x * x + y * y * y * y, 0.25); // 1 = 경계
  if (d <= 0.85) return 1;
  if (d >= 1.15) return 0;
  const t = (d - 0.85) / 0.3;
  return 1 - t * t * (3 - 2 * t);
}

/** 모델 입력용 정사각 크롭: 얼굴 박스 중심(조금 위) 기준 scale배 */
export function cropSquare(box: Rect, scale: number) {
  const side = Math.max(box.w, box.h) * scale;
  const cx = box.x + box.w / 2, cy = box.y + box.h / 2 - box.h * 0.1;
  return { x: cx - side / 2, y: cy - side / 2, side };
}
