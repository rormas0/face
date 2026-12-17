import { describe, it, expect } from 'vitest';
import { rasterizePolygon } from '../src/core/raster';
import { FACE_OVAL, boxFromLandmarks, jawCurve, type FaceInfo, type Pt } from '../src/core/face';
import { buildAlpha, defringe, DEFAULT_POST, groupLabels } from '../src/core/postprocess';
import { fillHoles, keepOneComponent, resampleBilinear } from '../src/core/maskOps';
import { History, StrokeEngine, finalAlpha } from '../src/editor/brush';
import { paddedBBox } from '../src/core/export';
import { FaceParsingModel } from '../src/models/faceParsingModel';
import { MediaPipeModel } from '../src/models/mediapipeModel';

const W = 400, H = 480;
const roi = { x: 0, y: 0, w: W, h: H };
const CX = 200, CY = 200, RX = 80, RY = 110;

/** 타원 얼굴 합성 랜드마크(필요한 인덱스만 의미 있음). tilt: 라디안 */
function synthFace(tilt = 0): FaceInfo {
  const lm: Pt[] = Array.from({ length: 478 }, () => ({ x: CX, y: CY }));
  const rot = (x: number, y: number): Pt => ({
    x: CX + x * Math.cos(tilt) - y * Math.sin(tilt),
    y: CY + x * Math.sin(tilt) + y * Math.cos(tilt),
  });
  FACE_OVAL.forEach((idx, k) => {
    const th = (-90 + (k * 360) / FACE_OVAL.length) * (Math.PI / 180);
    lm[idx] = rot(RX * Math.cos(th), RY * Math.sin(th));
  });
  lm[1] = rot(0, 15); // 코끝
  lm[105] = rot(-35, -40); lm[334] = rot(35, -40); // 눈썹
  return { landmarks: lm, box: boxFromLandmarks(lm) };
}

function fill(fn: (x: number, y: number) => number) {
  const a = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) a[y * W + x] = fn(x + 0.5, y + 0.5);
  return a;
}
const inEllipse = (x: number, y: number, cx: number, cy: number, rx: number, ry: number) => ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1;

/** 턱선 곡선의 x에서의 y(아래쪽 경계) */
function curveYAt(curve: Pt[], x: number) {
  let best = -Infinity;
  for (let i = 0; i + 1 < curve.length; i++) {
    const a = curve[i], b = curve[i + 1];
    if ((a.x - x) * (b.x - x) <= 0 && a.x !== b.x) best = Math.max(best, a.y + ((x - a.x) / (b.x - a.x)) * (b.y - a.y));
  }
  return best;
}

describe('rasterizePolygon', () => {
  it('원 면적이 πr²에 근접(안티에일리어싱 커버리지)', () => {
    const pts: Pt[] = Array.from({ length: 256 }, (_, i) => ({ x: 100 + 50 * Math.cos((i / 256) * 2 * Math.PI), y: 100 + 50 * Math.sin((i / 256) * 2 * Math.PI) }));
    const cov = rasterizePolygon(pts, { x: 0, y: 0, w: 200, h: 200 });
    const area = cov.reduce((s, v) => s + v, 0);
    expect(Math.abs(area - Math.PI * 2500) / (Math.PI * 2500)).toBeLessThan(0.005);
    // 경계 픽셀에 중간값이 존재해야 함(계단 아님)
    expect([...cov].some((v) => v > 0.2 && v < 0.8)).toBe(true);
  });
});

describe('턱선 컷 — 목 피부 0px', () => {
  for (const [name, model] of [['Face Parsing', new FaceParsingModel()], ['MediaPipe', new MediaPipeModel()]] as const) {
    for (const tilt of [0, 0.25]) {
      it(`${name}, 기울기 ${tilt}rad: 턱선 아래 목 픽셀 알파 = 0`, () => {
        const face = synthFace(tilt);
        // 모델이 목까지 얼굴 피부로 잘못 칠한 최악의 경우
        const skin = fill((x, y) => (inEllipse(x, y, CX, CY, RX, RY) || (Math.abs(x - CX) < 55 && y > CY)) ? 1 : 0);
        const hair = new Float32Array(W * H);
        const groups = model.recipe.geometricSkinRules ? { core: skin, hair, extraSkin: new Float32Array(W * H) } : { core: skin, hair };
        const alpha = buildAlpha(groups, roi, face, model.recipe, DEFAULT_POST);
        const curve = jawCurve(face.landmarks, model.recipe.jawBias);
        let leaked = 0, checked = 0;
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const cy = curveYAt(curve, x + 0.5);
          if (cy === -Infinity) continue;
          // 픽셀 전체가 곡선보다 1px 이상 아래(기울기 고려 여유 1.5px)
          if (y > cy + 1.5 && Math.abs(x + 0.5 - CX) < 50) { checked++; if (alpha[y * W + x] > 0) leaked++; }
        }
        expect(checked).toBeGreaterThan(5000);
        expect(leaked).toBe(0);
        // 얼굴 중앙은 완전 불투명
        expect(alpha[CY * W + CX]).toBeCloseTo(1, 3);
      });
    }
  }

  it('턱선 슬라이더 +5%는 턱을 더 아래까지 남긴다', () => {
    const face = synthFace();
    const skin = fill((x, y) => (inEllipse(x, y, CX, CY, RX, RY + 30) || (Math.abs(x - CX) < 55 && y > CY)) ? 1 : 0);
    const m = new FaceParsingModel();
    const lowest = (off: number) => {
      const a = buildAlpha({ core: skin, hair: new Float32Array(W * H) }, roi, face, m.recipe, { ...DEFAULT_POST, jawOffset: off });
      for (let y = H - 1; y >= 0; y--) if (a[y * W + CX] > 0.5) return y;
      return -1;
    };
    expect(lowest(0.05)).toBeGreaterThan(lowest(0) + 8);
    expect(lowest(-0.05)).toBeLessThan(lowest(0) - 8);
  });

  it('턱선 경계가 매끈(열마다 경계 높이 변화가 완만)', () => {
    const face = synthFace();
    const skin = fill((x, y) => (inEllipse(x, y, CX, CY, RX, RY) || (Math.abs(x - CX) < 55 && y > CY)) ? 1 : 0);
    const m = new FaceParsingModel();
    const a = buildAlpha({ core: skin, hair: new Float32Array(W * H) }, roi, face, m.recipe, DEFAULT_POST);
    // 서브픽셀 경계 위치 = 열 알파 합
    const edges: number[] = [];
    for (let x = CX - 40; x <= CX + 40; x++) { let s = 0; for (let y = CY; y < H; y++) s += a[y * W + x]; edges.push(s); }
    const d2 = edges.slice(2).map((v, i) => Math.abs(v - 2 * edges[i + 1] + edges[i]));
    expect(Math.max(...d2)).toBeLessThan(0.6); // 2차 차분 작음 = 계단 없음
  });
});

describe('MediaPipe 지오메트리 규칙(귀/목/어깨)', () => {
  it('귀 높이의 바깥 피부는 남기고, 그 아래 목/어깨 피부는 제거', () => {
    const face = synthFace();
    const core = fill((x, y) => inEllipse(x, y, CX, CY, RX, RY) ? 1 : 0);
    const body = fill((x, y) =>
      (inEllipse(x, y, CX - RX - 8, CY - 5, 16, 30) || inEllipse(x, y, CX + RX + 8, CY - 5, 16, 30)) ? 1 // 귀
        : (Math.abs(x - CX) < 55 && y > CY + 60) || y > CY + 200 ? 1 : 0); // 목, 어깨
    const m = new MediaPipeModel();
    const a = buildAlpha({ core, hair: new Float32Array(W * H), extraSkin: body }, roi, face, m.recipe, DEFAULT_POST);
    expect(a[(CY - 5) * W + (CX - RX - 10)]).toBeGreaterThan(0.9); // 왼쪽 귀
    expect(a[(CY - 5) * W + (CX + RX + 10)]).toBeGreaterThan(0.9); // 오른쪽 귀
    expect(a[(CY + RY + 30) * W + CX]).toBe(0); // 목
    expect(a[(H - 10) * W + 30]).toBe(0); // 어깨
  });

  it('긴 머리카락은 턱 아래에서도 유지', () => {
    const face = synthFace();
    const core = fill((x, y) => inEllipse(x, y, CX, CY, RX, RY) ? 1 : 0);
    const hair = fill((x, y) => (inEllipse(x, y, CX, CY - 30, RX + 25, RY + 10) && !inEllipse(x, y, CX, CY, RX, RY)) || (Math.abs(x - CX) > RX - 5 && Math.abs(x - CX) < RX + 25 && y > CY && y < CY + 220) ? 1 : 0);
    const m = new MediaPipeModel();
    const a = buildAlpha({ core, hair, extraSkin: new Float32Array(W * H) }, roi, face, m.recipe, DEFAULT_POST);
    expect(a[(CY + 180) * W + (CX - RX - 10)]).toBeGreaterThan(0.9);
  });
});

describe('후처리', () => {
  it('코끝 덩어리 하나만 유지(다른 사람/노이즈 제거)', () => {
    const a = fill((x, y) => inEllipse(x, y, 100, 100, 40, 40) || inEllipse(x, y, 300, 300, 80, 80) ? 1 : 0);
    const k = keepOneComponent(a, W, H, { x: 100, y: 100 });
    expect(k[100 * W + 100]).toBe(1);
    expect(k[300 * W + 300]).toBe(0);
  });
  it('작은 구멍(눈/입)은 메우고 테두리에 닿은 배경은 그대로', () => {
    const a = fill((x, y) => inEllipse(x, y, 200, 200, 100, 100) && !inEllipse(x, y, 180, 180, 6, 4) ? 1 : 0);
    const f = fillHoles(a, W, H, 0.03);
    expect(f[180 * W + 180]).toBe(1);
    expect(f[5 * W + 5]).toBe(0);
  });
  it('라벨은 이름으로 매칭(대소문자/구분자 무시)', () => {
    const n = 4;
    const maps = { 'Face-Skin': new Float32Array(n).fill(0.6), HAIR: new Float32Array(n).fill(0.3), body_skin: new Float32Array(n).fill(0.1) };
    const { groups, missing } = groupLabels(maps, new MediaPipeModel().recipe, n);
    expect(groups.core[0]).toBeCloseTo(0.6);
    expect(groups.hair[0]).toBeCloseTo(0.3);
    expect(groups.extraSkin![0]).toBeCloseTo(0.1);
    expect(missing).toEqual([]);
  });
  it('가장자리 색 번짐 보정: 초록 배경 테두리 색이 줄어든다', () => {
    const w = 60, h = 20;
    const alpha = new Float32Array(w * h), rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const a = Math.min(1, Math.max(0, (40 - x) / 10)); // 왼쪽 전경(살색), 오른쪽 배경(초록)
      alpha[y * w + x] = a;
      const F = [220, 170, 140], B = [20, 220, 40], i = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) rgba[i + c] = a * F[c] + (1 - a) * B[c];
    }
    const out = defringe(rgba, alpha, w, h);
    const i = (10 * w + 35) * 4; // a=0.5
    expect(out[i + 1]).toBeLessThan(rgba[i + 1] - 20);
    expect(Math.abs(out[i] - 220)).toBeLessThan(25);
  });
  it('bilinear 업샘플', () => {
    const up = resampleBilinear(new Float32Array([0, 1, 0, 1]), 2, 2, 4, 4);
    expect(up[0]).toBe(0); expect(up[3]).toBe(1); expect(up[1]).toBeCloseTo(0.25);
  });
  it('내보내기 박스: 바운딩 박스 + 5% 여백', () => {
    const a = new Float32Array(1000 * 1000);
    for (let y = 300; y < 500; y++) for (let x = 400; x < 600; x++) a[y * 1000 + x] = 1;
    expect(paddedBBox((i) => a[i], 1000, 1000)).toEqual({ x: 390, y: 290, w: 220, h: 220 });
  });
});

describe('브러시 / 실행 취소', () => {
  it('지우기 → 실행 취소 → 다시 실행', () => {
    const w = 300, h = 200, edit = new Float32Array(w * h);
    const eng = new StrokeEngine(w, h, edit), hist = new History(50);
    eng.begin('erase');
    for (let x = 20; x < 280; x += 3) eng.dab(x, 100, 15, 1);
    hist.push(eng.end()!);
    expect(edit[100 * w + 150]).toBe(-1);
    expect(finalAlpha(1, edit[100 * w + 150])).toBe(0);
    hist.undo(edit, w);
    expect(edit.every((v) => v === 0)).toBe(true);
    hist.redo(edit, w);
    expect(edit[100 * w + 150]).toBe(-1);
  });
  it('같은 획 안에서 여러 번 지나가도 불투명도가 누적되지 않음(부드러운 브러시)', () => {
    const w = 100, h = 100, edit = new Float32Array(w * h);
    const eng = new StrokeEngine(w, h, edit);
    eng.begin('erase'); eng.dab(50, 50, 20, 0, 0.5);
    const once = edit[50 * w + 50];
    for (let i = 0; i < 10; i++) eng.dab(50, 50, 20, 0, 0.5);
    expect(edit[50 * w + 50]).toBe(once);
    eng.end();
  });
  it('복원은 자동 마스크가 0인 곳을 되살림', () => {
    expect(finalAlpha(0, 1)).toBe(1);
    expect(finalAlpha(0.3, 0)).toBeCloseTo(0.3);
  });
  it('최소 30단계(실제 50단계) 기록, 획 취소는 원상복구', () => {
    const w = 128, h = 128, edit = new Float32Array(w * h);
    const eng = new StrokeEngine(w, h, edit), hist = new History(50);
    for (let k = 0; k < 60; k++) { eng.begin(k % 2 ? 'restore' : 'erase'); eng.dab(k * 2, 64, 5, 1); hist.push(eng.end()!); }
    let n = 0; while (hist.undo(edit, w)) n++;
    expect(n).toBe(50);
    const snap = edit.slice();
    eng.begin('erase'); eng.dab(64, 64, 30, 1); eng.cancel();
    expect(edit).toEqual(snap);
  });
});

import { dedupeFaces, isPlausibleFace } from '../src/core/pipeline';
describe('얼굴 검출 결과 검증', () => {
  const mk = (x: number, y: number, s: number) => {
    const lm = [{ x, y }, { x: x + s, y: y + s * 1.3 }];
    return { landmarks: lm, box: boxFromLandmarks(lm) };
  };
  it('같은 얼굴 중복 제거', () => {
    expect(dedupeFaces([mk(100, 100, 200), mk(110, 105, 190)]).length).toBe(1);
    expect(dedupeFaces([mk(100, 100, 200), mk(600, 100, 200)]).length).toBe(2);
  });
  it('사진 밖·비정상 좌표는 버림', () => {
    expect(isPlausibleFace(mk(100, 100, 200), 1000, 1000)).toBe(true);
    expect(isPlausibleFace(mk(-5000, 100, 200), 1000, 1000)).toBe(false);
    expect(isPlausibleFace(mk(0, 0, 5000), 1000, 1000)).toBe(false);
    expect(isPlausibleFace(mk(NaN, 0, 100), 1000, 1000)).toBe(false);
  });
});

describe('귀 영역(둥근 모양)', () => {
  it('귓불(코끝 아래)까지 남기고, 귀 아래 목 옆 피부는 제거', () => {
    const face = synthFace();
    const core = fill((x, y) => inEllipse(x, y, CX, CY, RX, RY) ? 1 : 0);
    // 귀: 눈썹~코끝 아래 45px(귓불)까지 내려오는 타원
    const ears = fill((x, y) => inEllipse(x, y, CX - RX - 10, CY + 5, 16, 50) || inEllipse(x, y, CX + RX + 10, CY + 5, 16, 50) ? 1 : 0);
    const neckSide = fill((x, y) => (Math.abs(x - CX) > RX - 10 && Math.abs(x - CX) < RX + 20 && y > CY + 120 && y < CY + 200) ? 1 : 0);
    const body = new Float32Array(W * H);
    for (let i = 0; i < body.length; i++) body[i] = Math.max(ears[i], neckSide[i]);
    const m = new MediaPipeModel();
    const a = buildAlpha({ core, hair: new Float32Array(W * H), extraSkin: body }, roi, face, m.recipe, DEFAULT_POST);
    expect(a[(CY + 45) * W + (CX - RX - 10)]).toBeGreaterThan(0.9); // 왼쪽 귓불
    expect(a[(CY + 45) * W + (CX + RX + 10)]).toBeGreaterThan(0.9); // 오른쪽 귓불
    expect(a[(CY + 160) * W + (CX - RX - 5)]).toBe(0); // 귀 아래 목 옆
  });
});

describe('귓불이 목 영역 옆선에 세로로 잘리지 않음', () => {
  for (const [name, model] of [['MediaPipe', new MediaPipeModel()], ['Face Parsing', new FaceParsingModel()]] as const) {
    it(name, () => {
      const face = synthFace();
      const core = fill((x, y) => inEllipse(x, y, CX, CY, RX, RY) ? 1 : 0);
      // 뺨에 붙은 귀: 귓불 안쪽이 얼굴 가장 바깥선(234/454)보다 안쪽까지 들어옴
      const ear = fill((x, y) => inEllipse(x, y, CX - RX - 2, CY + 5, 18, 48) || inEllipse(x, y, CX + RX + 2, CY + 5, 18, 48) ? 1 : 0);
      const groups = model.recipe.geometricSkinRules
        ? { core, hair: new Float32Array(W * H), extraSkin: ear }
        : { core: core.map((v, i) => Math.max(v, ear[i])), hair: new Float32Array(W * H) };
      const a = buildAlpha(groups, roi, face, model.recipe, DEFAULT_POST);
      // 234/454 수직선보다 4px 안쪽, 코끝 아래 25px(귓불)
      expect(a[(CY + 40) * W + (CX - RX + 4)]).toBeGreaterThan(0.9);
      expect(a[(CY + 40) * W + (CX + RX - 5)]).toBeGreaterThan(0.9);
    });
  }
});

describe('귀 윤곽 자동 다듬기', () => {
  it('각진 귀 아래 모서리는 둥글게 깎이고 귀 가운데는 그대로', () => {
    const face = synthFace();
    const core = fill((x, y) => inEllipse(x, y, CX, CY, RX, RY) ? 1 : 0);
    // 아래쪽이 직각인 귀(사각형)
    const ear = fill((x, y) => (x > CX - RX - 26 && x < CX - RX + 4 && y > CY - 30 && y < CY + 40) ? 1 : 0);
    const m = new MediaPipeModel();
    const run = (earSmooth: number) => buildAlpha({ core, hair: new Float32Array(W * H), extraSkin: ear }, roi, face, m.recipe, { ...DEFAULT_POST, earSmooth });
    const off = run(0), on = run(DEFAULT_POST.earSmooth);
    const corner = (CY + 36) * W + (CX - RX - 22);
    expect(off[corner]).toBeGreaterThan(0.8); // 다듬기 전: 각진 모서리가 그대로
    expect(on[corner]).toBeLessThan(0.3); // 다듬은 후: 둥글게 깎임
    expect(on[(CY + 5) * W + (CX - RX - 12)]).toBeGreaterThan(0.95); // 귀 가운데 유지
    expect(on[CY * W + CX]).toBeCloseTo(1, 3); // 얼굴 영향 없음
  });
});
