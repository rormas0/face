import type { Rect } from './maskOps';
import type { Pt } from './face';

/**
 * 다각형을 ROI 좌표계로 안티에일리어싱 래스터화(커버리지 0..1, even-odd).
 * 세로 8샘플 슈퍼샘플링 + 가로 정확 커버리지 → 턱선이 계단 없이 매끈한 곡선이 된다.
 * pts는 원본 이미지 좌표.
 */
export function rasterizePolygon(pts: Pt[], roi: Rect): Float32Array {
  const { w, h } = roi;
  const out = new Float32Array(w * h);
  const n = pts.length;
  if (n < 3) return out;
  const SS = 8, inv = 1 / SS;
  let minY = Infinity, maxY = -Infinity;
  for (const p of pts) { minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
  const y0 = Math.max(0, Math.floor(minY - roi.y)), y1 = Math.min(h - 1, Math.ceil(maxY - roi.y));
  const xs: number[] = [];
  for (let y = y0; y <= y1; y++) {
    const row = y * w;
    for (let s = 0; s < SS; s++) {
      const sy = roi.y + y + (s + 0.5) * inv;
      xs.length = 0;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const a = pts[j], b = pts[i];
        if ((a.y <= sy && b.y > sy) || (b.y <= sy && a.y > sy)) {
          xs.push(a.x + ((sy - a.y) / (b.y - a.y)) * (b.x - a.x) - roi.x);
        }
      }
      xs.sort((p, q) => p - q);
      for (let k = 0; k + 1 < xs.length; k += 2) {
        const xa = Math.max(0, xs[k]), xb = Math.min(w, xs[k + 1]);
        if (xb <= xa) continue;
        const ia = Math.floor(xa), ib = Math.floor(xb);
        if (ia === ib) { out[row + ia] += (xb - xa) * inv; continue; }
        out[row + ia] += (ia + 1 - xa) * inv;
        for (let i = ia + 1; i < ib; i++) out[row + i] += inv;
        if (ib < w) out[row + ib] += (xb - ib) * inv;
      }
    }
  }
  for (let i = 0; i < out.length; i++) if (out[i] > 1) out[i] = 1;
  return out;
}
