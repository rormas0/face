/**
 * 마스크 편집 레이어용 브러시 엔진 + 실행 취소 기록. DOM 의존 없음(테스트 가능).
 *
 * 편집 레이어 edit[i] ∈ [-1, 1]:  -1 = 완전히 지움, +1 = 완전히 복원, 0 = 자동 마스크 그대로
 *   최종 알파 = edit ≥ 0 ? auto + (1-auto)·edit : auto·(1+edit)
 * 자동 마스크와 분리되어 있으므로 재분석/턱선 조정을 해도 브러시 수정이 유지된다.
 *
 * 한 획(stroke) 안에서는 픽셀별 최대 커버리지를 쓰므로 같은 곳을 여러 번 문질러도
 * 겹침 얼룩이 생기지 않는다(포토샵 '불투명도' 방식). 실행 취소는 64×64 타일 단위 diff.
 */
import type { Rect } from '../core/maskOps';

export const TILE = 64;

export interface TileDelta { x: number; y: number; w: number; h: number; before: Float32Array; after: Float32Array }
export interface HistoryEntry { tiles: TileDelta[]; rect: Rect }

export function finalAlpha(auto: number, edit: number) {
  return edit >= 0 ? auto + (1 - auto) * edit : auto * (1 + edit);
}

/** 브러시 감쇠: hardness 1 = 딱딱한 원(1px 안티에일리어싱), 0 = 가장자리까지 부드럽게 */
export function brushWeight(d: number, r: number, hardness: number) {
  const edge = Math.min(1, Math.max(0, r + 0.5 - d));
  if (edge <= 0) return 0;
  const inner = r * hardness;
  if (d <= inner) return edge;
  const x = Math.min(1, (d - inner) / Math.max(1e-6, r - inner));
  return Math.min(edge, 1 - x * x * (3 - 2 * x));
}

export class StrokeEngine {
  private before = new Map<number, Float32Array>();
  private cov = new Map<number, Float32Array>();
  private target = 0;
  private dirty: Rect | null = null;
  active = false;
  readonly tilesX: number;

  constructor(readonly w: number, readonly h: number, readonly edit: Float32Array) {
    this.tilesX = Math.ceil(w / TILE);
  }

  begin(mode: 'erase' | 'restore') {
    this.before.clear(); this.cov.clear();
    this.target = mode === 'erase' ? -1 : 1;
    this.dirty = null;
    this.active = true;
  }

  private tileRect(ti: number) {
    const x = (ti % this.tilesX) * TILE, y = Math.floor(ti / this.tilesX) * TILE;
    return { x, y, w: Math.min(TILE, this.w - x), h: Math.min(TILE, this.h - y) };
  }

  private ensureTile(ti: number) {
    let c = this.cov.get(ti);
    if (c) return c;
    const r = this.tileRect(ti);
    const b = new Float32Array(r.w * r.h);
    for (let y = 0; y < r.h; y++) b.set(this.edit.subarray((r.y + y) * this.w + r.x, (r.y + y) * this.w + r.x + r.w), y * r.w);
    this.before.set(ti, b);
    c = new Float32Array(r.w * r.h);
    this.cov.set(ti, c);
    return c;
  }

  /** 원형 도장 하나. (cx, cy)는 이미지 픽셀 좌표, radius는 px. 갱신된 영역 반환 */
  dab(cx: number, cy: number, radius: number, hardness: number, strength = 1): Rect | null {
    if (!this.active) return null;
    const r = Math.max(0.5, radius);
    const x0 = Math.max(0, Math.floor(cx - r - 1)), x1 = Math.min(this.w - 1, Math.ceil(cx + r + 1));
    const y0 = Math.max(0, Math.floor(cy - r - 1)), y1 = Math.min(this.h - 1, Math.ceil(cy + r + 1));
    if (x1 < x0 || y1 < y0) return null;
    for (let y = y0; y <= y1; y++) {
      const ty = Math.floor(y / TILE);
      for (let x = x0; x <= x1; x++) {
        const s = brushWeight(Math.hypot(x + 0.5 - cx, y + 0.5 - cy), r, hardness) * strength;
        if (s <= 0) continue;
        const ti = ty * this.tilesX + Math.floor(x / TILE);
        const cov = this.ensureTile(ti);
        const tr = this.tileRect(ti);
        const li = (y - tr.y) * tr.w + (x - tr.x);
        if (s <= cov[li]) continue;
        cov[li] = s;
        const b = this.before.get(ti)![li];
        this.edit[y * this.w + x] = b + (this.target - b) * s;
      }
    }
    const rect = { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
    this.dirty = this.dirty ? union(this.dirty, rect) : rect;
    return rect;
  }

  /** 획 종료 → 기록 항목 */
  end(): HistoryEntry | null {
    this.active = false;
    if (!this.before.size || !this.dirty) return null;
    const tiles: TileDelta[] = [];
    this.before.forEach((before, ti) => {
      const r = this.tileRect(ti);
      const after = new Float32Array(r.w * r.h);
      for (let y = 0; y < r.h; y++) after.set(this.edit.subarray((r.y + y) * this.w + r.x, (r.y + y) * this.w + r.x + r.w), y * r.w);
      tiles.push({ ...r, before, after });
    });
    const e = { tiles, rect: this.dirty };
    this.before.clear(); this.cov.clear();
    return e;
  }

  /** 진행 중인 획 취소(핀치 시작 등) */
  cancel(): Rect | null {
    this.active = false;
    const rect = this.dirty;
    this.before.forEach((b, ti) => writeTile(this.edit, this.w, { ...this.tileRect(ti), data: b }));
    this.before.clear(); this.cov.clear(); this.dirty = null;
    return rect;
  }
}

function writeTile(edit: Float32Array, W: number, t: { x: number; y: number; w: number; h: number; data: Float32Array }) {
  for (let y = 0; y < t.h; y++) edit.set(t.data.subarray(y * t.w, (y + 1) * t.w), (t.y + y) * W + t.x);
}

export function union(a: Rect, b: Rect): Rect {
  const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y);
  return { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y };
}

export class History {
  private undoStack: HistoryEntry[] = [];
  private redoStack: HistoryEntry[] = [];
  constructor(readonly limit = 50) {}

  push(e: HistoryEntry) {
    this.undoStack.push(e);
    if (this.undoStack.length > this.limit) this.undoStack.shift();
    this.redoStack.length = 0;
  }
  get canUndo() { return this.undoStack.length > 0; }
  get canRedo() { return this.redoStack.length > 0; }
  get size() { return this.undoStack.length; }

  undo(edit: Float32Array, W: number): Rect | null {
    const e = this.undoStack.pop();
    if (!e) return null;
    for (const t of e.tiles) writeTile(edit, W, { ...t, data: t.before });
    this.redoStack.push(e);
    return e.rect;
  }
  redo(edit: Float32Array, W: number): Rect | null {
    const e = this.redoStack.pop();
    if (!e) return null;
    for (const t of e.tiles) writeTile(edit, W, { ...t, data: t.after });
    this.undoStack.push(e);
    return e.rect;
  }
  clear() { this.undoStack.length = 0; this.redoStack.length = 0; }
}
