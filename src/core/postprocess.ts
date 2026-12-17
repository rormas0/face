import type { MaskRecipe } from '../models/types';
import { normLabel } from '../models/types';
import type { LabelMaps } from '../models/types';
import { boxBlur, clamp01, erode, feather, fillHoles, keepOneComponent, type Rect } from './maskOps';
import { earBand, earWeight, LM, neckZonePolygon, ovalPolygon, type FaceInfo } from './face';
import { rasterizePolygon } from './raster';

/** 레시피에 따라 라벨 맵을 그룹(core/hair/extraSkin)으로 합친다. 이름으로 매칭. */
export interface Groups { core: Float32Array; hair: Float32Array; extraSkin?: Float32Array }

export function groupLabels(maps: LabelMaps, recipe: MaskRecipe, n: number): { groups: Groups; missing: string[] } {
  const byName = new Map<string, Float32Array>();
  for (const k of Object.keys(maps)) byName.set(normLabel(k), maps[k]);
  const missing: string[] = [];
  const sum = (names: string[]) => {
    const out = new Float32Array(n);
    for (const nm of names) {
      const m = byName.get(normLabel(nm));
      if (!m) { missing.push(nm); continue; }
      for (let i = 0; i < n; i++) out[i] += m[i];
    }
    for (let i = 0; i < n; i++) if (out[i] > 1) out[i] = 1;
    return out;
  };
  const groups: Groups = { core: sum(recipe.core), hair: sum(recipe.hair) };
  if (recipe.extraSkin) groups.extraSkin = sum(recipe.extraSkin);
  return { groups, missing };
}

export interface PostParams {
  jawOffset: number; // -0.1..0.1 (슬라이더)
  erodePx: number; // 1
  featherPx: number; // 2~3
  maxHoleFrac: number; // 작은 구멍 기준(전경 면적 대비)
  earSmooth: number; // 귀 윤곽 둥글게 다듬는 반경(얼굴 높이 대비), 0이면 끔
}
export const DEFAULT_POST: PostParams = { jawOffset: 0, erodePx: 1, featherPx: 2.5, maxHoleFrac: 0.03, earSmooth: 0.025 };

/**
 * ROI(원본 해상도) 그룹 확률 → 최종 자동 알파.
 * 1) 레시피 결합 + (모델 A) 얼굴 윤곽/귀 높이 규칙 + 턱선 아래 피부 제거
 * 2) 코끝을 포함한 연결 덩어리 하나만 유지
 * 3) 작은 구멍/얼굴 윤곽 안 구멍 메우기
 * 4) 1px 침식 → 2~3px 페더링
 * 5) 페더링으로 턱 아래로 번진 알파를 턱선 곡선으로 다시 잘라 목 0px 보장
 */
export function buildAlpha(groups: Groups, roi: Rect, face: FaceInfo, recipe: MaskRecipe, p: PostParams): Float32Array {
  const { w, h } = roi, n = w * h;
  const lm = face.landmarks;
  const jaw = p.jawOffset + recipe.jawBias;
  const oval = rasterizePolygon(ovalPolygon(lm, jaw), roi);
  const zone = rasterizePolygon(neckZonePolygon(lm, jaw), roi);
  const { core, hair, extraSkin } = groups;

  const a0 = new Float32Array(n);
  if (recipe.geometricSkinRules) {
    const eb = earBand(lm);
    const f = eb.frame;
    // 얼굴 윤곽을 5% 넓힌 영역: 뺨과 귀 사이 이음새에 틈이 생기지 않도록(목은 턱선 컷이 따로 막음)
    const ovalPts = ovalPolygon(lm, jaw);
    let mx = 0, my = 0;
    for (const q of ovalPts) { mx += q.x; my += q.y; }
    mx /= ovalPts.length; my /= ovalPts.length;
    const ovalWide = rasterizePolygon(ovalPts.map((q) => ({ x: mx + (q.x - mx) * 1.05, y: my + (q.y - my) * 1.05 })), roi);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const dx = roi.x + x + 0.5 - f.o.x, dy = roi.y + y + 0.5 - f.o.y;
      const u = dx * f.right.x + dy * f.right.y, v = dx * f.down.x + dy * f.down.y;
      const ear = earWeight(eb, u, v);
      const keep = Math.max(ovalWide[i], ear);
      const skin = clamp01(core[i] + (extraSkin ? extraSkin[i] : 0));
      // 윤곽 안 or 귀 밴드: 얼굴/몸 피부 모두. 귀 위쪽(이마/관자놀이): 얼굴 피부만. 그 외(목/어깨): 제외
      let s = skin * keep + (v < eb.top ? core[i] * (1 - keep) : 0);
      s *= 1 - zone[i];
      a0[i] = clamp01(s + hair[i]);
    }
  } else {
    for (let i = 0; i < n; i++) a0[i] = clamp01(core[i] * (1 - zone[i]) + hair[i]);
  }

  // 확률 대비 보정: 0.75 이상은 완전 불투명, 0.2 이하는 0 → 귀처럼 확률이 애매한 부위가 반투명하게 흐려지지 않게
  for (let i = 0; i < n; i++) a0[i] = clamp01((a0[i] - 0.2) / 0.55);

  const nose = lm[LM.noseTip];
  const a1 = keepOneComponent(a0, w, h, { x: nose.x - roi.x, y: nose.y - roi.y });
  const a2 = fillHoles(a1, w, h, p.maxHoleFrac, oval);
  smoothEars(a2, w, h, roi, face, oval, hair, p.earSmooth);

  // 침식: 머리카락 가는 가닥은 완전히 깎지 않도록 원래 알파의 70%까지는 보존
  const a3 = erode(a2, w, h, p.erodePx);
  for (let i = 0; i < n; i++) if (hair[i] > 0.5) a3[i] = Math.max(a3[i], a2[i] * 0.7);
  const a4 = feather(a3, w, h, p.featherPx);

  for (let i = 0; i < n; i++) {
    const hs = clamp01((hair[i] - 0.3) / 0.4);
    let v = a4[i] * (1 - zone[i] * (1 - hs));
    if (v < 1 / 255) v = 0;
    a4[i] = v > 1 ? 1 : v;
  }
  return a4;
}

/**
 * 귀 윤곽 자동 다듬기: 귀 영역(얼굴 윤곽 바깥, 귀 높이)에서만
 * 알파를 크게 흐린 뒤 0.5 기준으로 다시 선명하게 → 각진 모서리는 둥글게, 파인 홈은 메워진다.
 * 얼굴 안쪽·머리카락 경계는 건드리지 않는다. a를 제자리에서 수정.
 */
export function smoothEars(a: Float32Array, w: number, h: number, roi: Rect, face: FaceInfo,
  oval: Float32Array, hair: Float32Array, radiusFrac: number) {
  if (radiusFrac <= 0) return;
  const eb = earBand(face.landmarks);
  const f = eb.frame;
  const r = Math.max(2, Math.round(f.faceH * radiusFrac));
  const blurred = boxBlur(boxBlur(boxBlur(a, w, h, r), w, h, r), w, h, r);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    const dx = roi.x + x + 0.5 - f.o.x, dy = roi.y + y + 0.5 - f.o.y;
    const u = dx * f.right.x + dy * f.right.y, v = dx * f.down.x + dy * f.down.y;
    // 귀 영역 가중치(윤곽 안쪽과 머리카락은 제외). 영역을 조금 넓혀 귀 끝 바깥까지 다듬는다
    let m = earWeight({ ...eb, ru: eb.ru * 1.15, rv: eb.rv * 1.1 }, u, v) * (1 - oval[i]);
    if (hair[i] > 0.5) m = 0;
    if (m <= 0) continue;
    const t = clamp01((blurred[i] - 0.46) / 0.08);
    const sm = t * t * (3 - 2 * t);
    a[i] = a[i] + (sm - a[i]) * m;
  }
}

/**
 * 가장자리 색 번짐 보정(color decontamination).
 * 경계 픽셀 C = a·F + (1-a)·B 에서 주변 배경색 B를 추정해 F를 풀고,
 * 알파가 낮은 곳은 안쪽 전경색 평균으로 대체 → 배경색 테두리 제거.
 * 반환: 보정된 RGBA(알파 채널은 원본 그대로, 사용하지 않음)
 */
export function defringe(rgba: Uint8ClampedArray, alpha: Float32Array, w: number, h: number): Uint8ClampedArray {
  const n = w * h;
  const out = new Uint8ClampedArray(rgba);
  const fg = new Float32Array(n), bg = new Float32Array(n);
  let any = false;
  for (let i = 0; i < n; i++) {
    if (alpha[i] > 0.95) fg[i] = 1;
    if (alpha[i] < 0.05) bg[i] = 1;
    if (alpha[i] > 0.004 && alpha[i] < 0.98) any = true;
  }
  if (!any) return out;
  const R = 3;
  const blur3 = (a: Float32Array) => boxBlur(boxBlur(boxBlur(a, w, h, R), w, h, R), w, h, R);
  const fgW = blur3(fg), bgW = blur3(bg);
  const fgC: Float32Array[] = [], bgC: Float32Array[] = [];
  for (let c = 0; c < 3; c++) {
    const tf = new Float32Array(n), tb = new Float32Array(n);
    for (let i = 0; i < n; i++) { const v = rgba[i * 4 + c]; tf[i] = v * fg[i]; tb[i] = v * bg[i]; }
    fgC.push(blur3(tf)); bgC.push(blur3(tb));
  }
  for (let i = 0; i < n; i++) {
    const a = alpha[i];
    if (a <= 0.004 || a >= 0.98) continue;
    const wgt = a <= 0.15 ? 0 : a >= 0.85 ? 1 : ((a - 0.15) / 0.7) ** 2 * (3 - 2 * ((a - 0.15) / 0.7));
    for (let c = 0; c < 3; c++) {
      const C = rgba[i * 4 + c];
      const Fb = fgW[i] > 1e-3 ? fgC[c][i] / fgW[i] : C;
      const Fs = bgW[i] > 1e-3 ? Math.min(255, Math.max(0, (C - (1 - a) * (bgC[c][i] / bgW[i])) / a)) : C;
      out[i * 4 + c] = Fb * (1 - wgt) + Fs * wgt;
    }
  }
  return out;
}

/**
 * 선명하게(언샤프 마스크). 얼굴/머리 영역에서만, 알파 가중 블러를 써서 배경색이 섞인 테두리 번짐(헤일로)이 생기지 않게 한다.
 * amount 0..1, radius(px)는 얼굴 크기에 맞춰 호출 측에서 정한다. 아주 작은 차이(노이즈)는 키우지 않는다.
 */
export function sharpen(rgba: Uint8ClampedArray, alpha: Float32Array, w: number, h: number, amount: number, radius: number): Uint8ClampedArray {
  const out = new Uint8ClampedArray(rgba);
  if (amount <= 0) return out;
  const n = w * h;
  const r = Math.max(1, Math.round(radius));
  const blur = (a: Float32Array) => boxBlur(boxBlur(a, w, h, r), w, h, r);
  const wgt = blur(alpha);
  const k = amount * 1.6;
  for (let c = 0; c < 3; c++) {
    const t = new Float32Array(n);
    for (let i = 0; i < n; i++) t[i] = rgba[i * 4 + c] * alpha[i];
    const b = blur(t);
    for (let i = 0; i < n; i++) {
      if (alpha[i] <= 0.01 || wgt[i] < 1e-3) continue;
      const C = rgba[i * 4 + c];
      let d = C - b[i] / wgt[i];
      // 노이즈 억제: 2 이하의 차이는 무시, 2~6은 서서히
      const ad = Math.abs(d);
      if (ad < 2) continue;
      if (ad < 6) d *= (ad - 2) / 4;
      out[i * 4 + c] = C + k * d * Math.min(1, alpha[i] * 1.5);
    }
  }
  return out;
}
