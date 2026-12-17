import type { Editor } from '../editor/editor';
import type { Rect } from './maskOps';

/** 알파 바운딩 박스(얼굴+머리) + 가로/세로 각각 5% 여백, 이미지 범위로 클리핑 */
export function paddedBBox(alphaAt: (i: number) => number, W: number, H: number, pad = 0.05, thr = 0.02): Rect | null {
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if (alphaAt(row + x) > thr) {
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
  const px = Math.round(bw * pad), py = Math.round(bh * pad);
  const X0 = Math.max(0, x0 - px), Y0 = Math.max(0, y0 - py);
  const X1 = Math.min(W, x1 + 1 + px), Y1 = Math.min(H, y1 + 1 + py);
  return { x: X0, y: Y0, w: X1 - X0, h: Y1 - Y0 };
}

/** 원본 해상도 PNG (스케일 없음). white면 흰 바탕에 합성, transparent면 투명 */
export async function exportPng(ed: Editor, background: 'white' | 'transparent' = 'transparent'): Promise<Blob | null> {
  const { w: W, h: H } = ed.size;
  const box = paddedBBox((i) => ed.finalAlphaAt(i), W, H);
  if (!box) return null;
  const c = document.createElement('canvas');
  c.width = box.w; c.height = box.h;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(box.w, box.h);
  for (let y = 0; y < box.h; y++) for (let x = 0; x < box.w; x++) {
    ed.finalPixel((box.y + y) * W + box.x + x, img.data, (y * box.w + x) * 4);
  }
  if (background === 'white') {
    const d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      const a = d[i + 3] / 255;
      d[i] = d[i] * a + 255 * (1 - a);
      d[i + 1] = d[i + 1] * a + 255 * (1 - a);
      d[i + 2] = d[i + 2] * a + 255 * (1 - a);
      d[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return new Promise((res) => c.toBlob(res, 'image/png'));
}
