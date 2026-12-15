/** 순수 함수 마스크 연산. DOM 의존 없음(테스트 가능). 모든 배열은 row-major w*h. */

export interface Rect { x: number; y: number; w: number; h: number }

/** bilinear 리샘플 (픽셀 중심 정렬) */
export function resampleBilinear(src: ArrayLike<number>, sw: number, sh: number, dw: number, dh: number): Float32Array {
  const out = new Float32Array(dw * dh);
  const sx = sw / dw, sy = sh / dh;
  for (let y = 0; y < dh; y++) {
    let fy = (y + 0.5) * sy - 0.5;
    if (fy < 0) fy = 0; else if (fy > sh - 1) fy = sh - 1;
    const y0 = Math.floor(fy), y1 = Math.min(y0 + 1, sh - 1), ty = fy - y0;
    for (let x = 0; x < dw; x++) {
      let fx = (x + 0.5) * sx - 0.5;
      if (fx < 0) fx = 0; else if (fx > sw - 1) fx = sw - 1;
      const x0 = Math.floor(fx), x1 = Math.min(x0 + 1, sw - 1), tx = fx - x0;
      const a = src[y0 * sw + x0], b = src[y0 * sw + x1], c = src[y1 * sw + x0], d = src[y1 * sw + x1];
      out[y * dw + x] = (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty;
    }
  }
  return out;
}

/**
 * 정사각 크롭(이미지 좌표 crop.x,y,side)에서 얻은 sw×sh 맵을
 * 원본 해상도의 ROI(이미지 좌표 rect) 영역으로 bilinear 샘플링.
 */
export function resampleCropToRoi(
  src: ArrayLike<number>, sw: number, sh: number,
  crop: { x: number; y: number; side: number }, roi: Rect,
): Float32Array {
  const out = new Float32Array(roi.w * roi.h);
  const kx = sw / crop.side, ky = sh / crop.side;
  for (let y = 0; y < roi.h; y++) {
    let fy = (roi.y + y + 0.5 - crop.y) * ky - 0.5;
    if (fy < 0) fy = 0; else if (fy > sh - 1) fy = sh - 1;
    const y0 = Math.floor(fy), y1 = Math.min(y0 + 1, sh - 1), ty = fy - y0;
    for (let x = 0; x < roi.w; x++) {
      let fx = (roi.x + x + 0.5 - crop.x) * kx - 0.5;
      if (fx < 0) fx = 0; else if (fx > sw - 1) fx = sw - 1;
      const x0 = Math.floor(fx), x1 = Math.min(x0 + 1, sw - 1), tx = fx - x0;
      const a = src[y0 * sw + x0], b = src[y0 * sw + x1], c = src[y1 * sw + x0], d = src[y1 * sw + x1];
      out[y * roi.w + x] = (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty;
    }
  }
  return out;
}

/** 이동 합 기반 박스 블러(가로+세로 1패스). O(n) */
export function boxBlur(src: Float32Array, w: number, h: number, r: number): Float32Array {
  if (r <= 0) return src.slice();
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  const k = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let s = 0;
    for (let i = -r; i <= r; i++) s += src[row + Math.min(w - 1, Math.max(0, i))];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = s / k;
      s += src[row + Math.min(w - 1, x + r + 1)] - src[row + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += tmp[Math.min(h - 1, Math.max(0, i)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = s / k;
      s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
  return out;
}

/** 박스 블러 3회 ≈ 가우시안. featherPx(2~3)에 맞춰 반경 선택 */
export function feather(src: Float32Array, w: number, h: number, featherPx: number): Float32Array {
  const r = Math.max(1, Math.round(featherPx / 2));
  return boxBlur(boxBlur(boxBlur(src, w, h, r), w, h, r), w, h, r);
}

/** 최소값 필터(침식), 정사각 반경 r */
export function erode(src: Float32Array, w: number, h: number, r: number): Float32Array {
  if (r <= 0) return src.slice();
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let m = 1e9;
    for (let i = Math.max(0, x - r); i <= Math.min(w - 1, x + r); i++) m = Math.min(m, src[y * w + i]);
    tmp[y * w + x] = m;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let m = 1e9;
    for (let j = Math.max(0, y - r); j <= Math.min(h - 1, y + r); j++) m = Math.min(m, tmp[j * w + x]);
    out[y * w + x] = m;
  }
  return out;
}

/** 이진 팽창(정사각 반경 r) */
export function dilateBinary(bin: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    let last = -1e9;
    for (let x = 0; x < w; x++) { if (bin[y * w + x]) last = x; if (x - last <= r) tmp[y * w + x] = 1; }
    last = 1e9;
    for (let x = w - 1; x >= 0; x--) { if (bin[y * w + x]) last = x; if (last - x <= r) tmp[y * w + x] = 1; }
  }
  for (let x = 0; x < w; x++) {
    let last = -1e9;
    for (let y = 0; y < h; y++) { if (tmp[y * w + x]) last = y; if (y - last <= r) out[y * w + x] = 1; }
    last = 1e9;
    for (let y = h - 1; y >= 0; y--) { if (tmp[y * w + x]) last = y; if (last - y <= r) out[y * w + x] = 1; }
  }
  return out;
}

/** 4-연결 레이블링. 반환: labels(0=없음, 1..n), sizes[label] */
export function labelComponents(bin: Uint8Array, w: number, h: number) {
  const labels = new Int32Array(w * h);
  const sizes: number[] = [0];
  const q = new Int32Array(w * h);
  let n = 0;
  for (let i = 0; i < w * h; i++) {
    if (!bin[i] || labels[i]) continue;
    n++;
    let head = 0, tail = 0, size = 0;
    q[tail++] = i; labels[i] = n;
    while (head < tail) {
      const p = q[head++]; size++;
      const x = p % w, y = (p / w) | 0;
      if (x > 0 && bin[p - 1] && !labels[p - 1]) { labels[p - 1] = n; q[tail++] = p - 1; }
      if (x < w - 1 && bin[p + 1] && !labels[p + 1]) { labels[p + 1] = n; q[tail++] = p + 1; }
      if (y > 0 && bin[p - w] && !labels[p - w]) { labels[p - w] = n; q[tail++] = p - w; }
      if (y < h - 1 && bin[p + w] && !labels[p + w]) { labels[p + w] = n; q[tail++] = p + w; }
    }
    sizes.push(size);
  }
  return { labels, sizes, count: n };
}

/**
 * 연결 덩어리 하나만 남긴다: seed(코끝)를 포함하는 덩어리, 없으면 가장 큰 덩어리.
 * 경계의 부드러운 알파가 깎이지 않도록 선택된 덩어리를 2px 팽창한 영역 안의 알파는 유지.
 */
export function keepOneComponent(alpha: Float32Array, w: number, h: number, seed: { x: number; y: number } | null, thr = 0.35): Float32Array {
  const bin = new Uint8Array(w * h);
  for (let i = 0; i < bin.length; i++) bin[i] = alpha[i] >= thr ? 1 : 0;
  const { labels, sizes, count } = labelComponents(bin, w, h);
  if (count === 0) return new Float32Array(w * h);
  let pick = 0;
  if (seed) {
    const sx = Math.round(seed.x), sy = Math.round(seed.y);
    // 코끝 주변 작은 창에서 가장 많이 나온 레이블
    const votes = new Map<number, number>();
    for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) {
      const x = sx + dx, y = sy + dy;
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const l = labels[y * w + x];
      if (l) votes.set(l, (votes.get(l) ?? 0) + 1);
    }
    let best = 0;
    votes.forEach((v, l) => { if (v > best) { best = v; pick = l; } });
  }
  if (!pick) {
    let best = 0;
    for (let l = 1; l <= count; l++) if (sizes[l] > best) { best = sizes[l]; pick = l; }
  }
  const keep = new Uint8Array(w * h);
  for (let i = 0; i < keep.length; i++) keep[i] = labels[i] === pick ? 1 : 0;
  const keepD = dilateBinary(keep, w, h, 2);
  const out = new Float32Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = keepD[i] ? alpha[i] : 0;
  return out;
}

/**
 * 안쪽 구멍 메우기. 테두리와 연결되지 않은 배경 영역 중
 * (a) 면적이 maxHoleFrac*전경면적 이하이거나 (b) force 영역(얼굴 윤곽) 안에 절반 이상 있으면 메운다.
 */
export function fillHoles(alpha: Float32Array, w: number, h: number, maxHoleFrac = 0.03, force?: Float32Array, thr = 0.5): Float32Array {
  const bg = new Uint8Array(w * h);
  let fgArea = 0;
  for (let i = 0; i < bg.length; i++) { if (alpha[i] < thr) bg[i] = 1; else fgArea++; }
  const { labels, sizes, count } = labelComponents(bg, w, h);
  const touches = new Uint8Array(count + 1);
  for (let x = 0; x < w; x++) { touches[labels[x]] = 1; touches[labels[(h - 1) * w + x]] = 1; }
  for (let y = 0; y < h; y++) { touches[labels[y * w]] = 1; touches[labels[y * w + w - 1]] = 1; }
  const forceSum = new Float32Array(count + 1);
  if (force) for (let i = 0; i < labels.length; i++) if (labels[i]) forceSum[labels[i]] += force[i];
  const fill = new Uint8Array(count + 1);
  for (let l = 1; l <= count; l++) {
    if (touches[l]) continue;
    if (sizes[l] <= maxHoleFrac * fgArea || (force && forceSum[l] / sizes[l] > 0.5)) fill[l] = 1;
  }
  const out = alpha.slice();
  for (let i = 0; i < out.length; i++) if (fill[labels[i]]) out[i] = 1;
  return out;
}

export function clamp01(v: number) { return v < 0 ? 0 : v > 1 ? 1 : v; }
