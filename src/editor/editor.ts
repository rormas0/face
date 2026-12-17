/**
 * 마스크 편집기: 확대/축소/이동, 브러시(지우기/복원), 보기 모드, 원본|결과 비교.
 * 원본 픽셀(orig)은 절대 수정하지 않는다. 칠하는 대상은 edit 레이어뿐.
 */
import type { Rect } from '../core/maskOps';
import { finalAlpha, History, StrokeEngine, TILE, union, type HistoryEntry, type TileDelta } from './brush';

export type ViewMode = 'checker' | 'red' | 'mask';
export type BrushMode = 'erase' | 'restore';

export interface EditorState { canUndo: boolean; canRedo: boolean; scale: number }

export class Editor {
  readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private W = 0; private H = 0;
  private origCanvas: HTMLCanvasElement | null = null;
  private orig!: Uint8ClampedArray; // 원본 RGBA (읽기 전용)
  private auto!: Float32Array; // 자동 알파
  private autoRGB!: Uint8ClampedArray; // 가장자리 색 보정된 RGB(자동 마스크용)
  private edit!: Float32Array; // 브러시 레이어 [-1,1]
  private comp: HTMLCanvasElement = document.createElement('canvas');
  private compCtx = this.comp.getContext('2d')!;
  private engine: StrokeEngine | null = null;
  readonly history = new History(50);

  // 보기
  scale = 1; tx = 0; ty = 0;
  viewMode: ViewMode = 'checker';
  /** 결과 배경: 흰색이면 체커보드 대신 흰 바탕으로 보여 주고 내보낸다 */
  background: 'white' | 'transparent' = 'white';
  compare = { on: false, pos: 0.5 };
  // 브러시
  brush = { mode: 'erase' as BrushMode, size: 30, hardness: 0.8 };

  onState: (s: EditorState) => void = () => {};

  private dpr = 1;
  private hover: { x: number; y: number } | null = null;
  private pointers = new Map<number, { x: number; y: number }>();
  private gesture: 'none' | 'stroke' | 'pan' | 'pinch' | 'compare' = 'none';
  private last: { x: number; y: number; r: number } | null = null;
  private panStart = { x: 0, y: 0, tx: 0, ty: 0 };
  private pinchStart = { d: 1, mx: 0, my: 0, scale: 1, tx: 0, ty: 0 };
  private spaceDown = false;
  private penSeen = false;
  private raf = 0;
  private checker: CanvasPattern | null = null;

  constructor(private host: HTMLElement) {
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'editor-canvas';
    this.canvas.style.touchAction = 'none';
    host.appendChild(this.canvas);
    this.ctx = this.canvas.getContext('2d')!;
    this.makeChecker();
    new ResizeObserver(() => this.resize()).observe(host);
    this.bindInput();
  }

  get hasImage() { return this.W > 0; }
  get size() { return { w: this.W, h: this.H }; }

  // ───────── 데이터 ─────────
  setImage(src: HTMLCanvasElement) {
    this.W = src.width; this.H = src.height;
    this.origCanvas = src;
    this.orig = src.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, this.W, this.H).data;
    this.auto = new Float32Array(this.W * this.H);
    this.autoRGB = new Uint8ClampedArray(this.orig);
    this.edit = new Float32Array(this.W * this.H);
    this.engine = new StrokeEngine(this.W, this.H, this.edit);
    this.history.clear();
    this.comp.width = this.W; this.comp.height = this.H;
    this.refreshAll();
    this.fit();
  }

  /** 자동 마스크 갱신(ROI 바깥은 0). 브러시 레이어는 그대로 유지 */
  setAuto(roi: Rect, alpha: Float32Array, rgba: Uint8ClampedArray) {
    this.auto.fill(0);
    this.autoRGB.set(this.orig);
    for (let y = 0; y < roi.h; y++) {
      this.auto.set(alpha.subarray(y * roi.w, (y + 1) * roi.w), (roi.y + y) * this.W + roi.x);
      this.autoRGB.set(rgba.subarray(y * roi.w * 4, (y + 1) * roi.w * 4), ((roi.y + y) * this.W + roi.x) * 4);
    }
    this.refreshAll();
  }

  /** 브러시 수정 전체 초기화(실행 취소 가능) */
  resetEdits() {
    if (!this.engine) return;
    const tiles: TileDelta[] = [];
    for (let ty = 0; ty < this.H; ty += TILE) for (let tx = 0; tx < this.W; tx += TILE) {
      const w = Math.min(TILE, this.W - tx), h = Math.min(TILE, this.H - ty);
      let nz = false;
      const before = new Float32Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const v = this.edit[(ty + y) * this.W + tx + x];
        before[y * w + x] = v; if (v) nz = true;
      }
      if (nz) tiles.push({ x: tx, y: ty, w, h, before, after: new Float32Array(w * h) });
    }
    if (!tiles.length) return;
    let rect: Rect = tiles[0];
    for (const t of tiles) { rect = union(rect, t); for (let y = 0; y < t.h; y++) this.edit.fill(0, (t.y + y) * this.W + t.x, (t.y + y) * this.W + t.x + t.w); }
    this.history.push({ tiles, rect: { x: rect.x, y: rect.y, w: rect.w, h: rect.h } } as HistoryEntry);
    this.refreshAll();
  }

  undo() { const r = this.history.undo(this.edit, this.W); if (r) this.refresh(r); this.emit(); }
  redo() { const r = this.history.redo(this.edit, this.W); if (r) this.refresh(r); this.emit(); }

  /** 내보내기용 최종 RGBA (원본 해상도) */
  finalPixel(i: number, out: Uint8ClampedArray, o: number) {
    const e = this.edit[i];
    const a = finalAlpha(this.auto[i], e);
    const p = i * 4;
    if (e > 0) {
      out[o] = this.autoRGB[p] + (this.orig[p] - this.autoRGB[p]) * e;
      out[o + 1] = this.autoRGB[p + 1] + (this.orig[p + 1] - this.autoRGB[p + 1]) * e;
      out[o + 2] = this.autoRGB[p + 2] + (this.orig[p + 2] - this.autoRGB[p + 2]) * e;
    } else {
      out[o] = this.autoRGB[p]; out[o + 1] = this.autoRGB[p + 1]; out[o + 2] = this.autoRGB[p + 2];
    }
    out[o + 3] = Math.round(a * 255);
  }

  finalAlphaAt(i: number) { return finalAlpha(this.auto[i], this.edit[i]); }

  // ───────── 합성 ─────────
  private refreshAll() { if (this.W) this.refresh({ x: 0, y: 0, w: this.W, h: this.H }); }

  private refresh(r: Rect) {
    const x0 = Math.max(0, r.x), y0 = Math.max(0, r.y);
    const w = Math.min(this.W, r.x + r.w) - x0, h = Math.min(this.H, r.y + r.h) - y0;
    if (w <= 0 || h <= 0) return;
    const img = this.compCtx.createImageData(w, h);
    const d = img.data;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = (y0 + y) * this.W + x0 + x, o = (y * w + x) * 4;
      if (this.viewMode === 'checker') {
        this.finalPixel(i, d, o);
      } else {
        const a = finalAlpha(this.auto[i], this.edit[i]);
        if (this.viewMode === 'mask') {
          const g = Math.round(a * 255);
          d[o] = d[o + 1] = d[o + 2] = g;
        } else {
          const k = (1 - a) * 0.6, p = i * 4;
          d[o] = this.orig[p] * (1 - k) + 255 * k;
          d[o + 1] = this.orig[p + 1] * (1 - k);
          d[o + 2] = this.orig[p + 2] * (1 - k);
        }
        d[o + 3] = 255;
      }
    }
    this.compCtx.putImageData(img, x0, y0);
    this.requestDraw();
  }

  setBackground(b: 'white' | 'transparent') { this.background = b; this.requestDraw(); }

  setViewMode(m: ViewMode) { this.viewMode = m; this.refreshAll(); }
  setCompare(on: boolean, pos = this.compare.pos) { this.compare = { on, pos }; this.requestDraw(); }

  // ───────── 보기 변환 ─────────
  private resize() {
    this.dpr = window.devicePixelRatio || 1;
    const r = this.host.getBoundingClientRect();
    this.canvas.width = Math.max(1, Math.round(r.width * this.dpr));
    this.canvas.height = Math.max(1, Math.round(r.height * this.dpr));
    this.canvas.style.width = r.width + 'px';
    this.canvas.style.height = r.height + 'px';
    this.requestDraw();
  }

  fit() {
    if (!this.W) return;
    const r = this.host.getBoundingClientRect();
    this.scale = Math.min((r.width - 24) / this.W, (r.height - 24) / this.H);
    this.tx = (r.width - this.W * this.scale) / 2;
    this.ty = (r.height - this.H * this.scale) / 2;
    this.requestDraw(); this.emit();
  }

  zoomAt(sx: number, sy: number, factor: number) {
    const ns = Math.min(32, Math.max(0.02, this.scale * factor));
    const k = ns / this.scale;
    this.tx = sx - (sx - this.tx) * k;
    this.ty = sy - (sy - this.ty) * k;
    this.scale = ns;
    this.requestDraw(); this.emit();
  }

  /** 1:1 보기 (화면 중앙 기준) */
  actualSize() {
    const r = this.host.getBoundingClientRect();
    this.zoomAt(r.width / 2, r.height / 2, 1 / this.scale);
  }

  private toImage(sx: number, sy: number) { return { x: (sx - this.tx) / this.scale, y: (sy - this.ty) / this.scale }; }

  requestDraw() {
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => { this.raf = 0; this.draw(); });
  }

  private makeChecker() {
    const c = document.createElement('canvas');
    c.width = c.height = 16;
    const g = c.getContext('2d')!;
    g.fillStyle = '#ffffff'; g.fillRect(0, 0, 16, 16);
    g.fillStyle = '#d4d4d4'; g.fillRect(0, 0, 8, 8); g.fillRect(8, 8, 8, 8);
    this.checker = this.ctx.createPattern(c, 'repeat');
  }

  private draw() {
    const ctx = this.ctx, dpr = this.dpr;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (!this.W) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const iw = this.W * this.scale, ih = this.H * this.scale;
    const split = this.tx + iw * this.compare.pos;

    if (this.viewMode === 'checker') {
      ctx.fillStyle = this.background === 'white' ? '#ffffff' : this.checker ?? '#fff';
      ctx.fillRect(this.tx, this.ty, iw, ih);
    }
    ctx.imageSmoothingEnabled = this.scale < 2;
    ctx.imageSmoothingQuality = 'high';
    if (this.compare.on && this.origCanvas) {
      ctx.save(); ctx.beginPath(); ctx.rect(this.tx, this.ty, split - this.tx, ih); ctx.clip();
      ctx.drawImage(this.origCanvas, this.tx, this.ty, iw, ih);
      ctx.restore();
      ctx.save(); ctx.beginPath(); ctx.rect(split, this.ty, this.tx + iw - split, ih); ctx.clip();
      ctx.drawImage(this.comp, this.tx, this.ty, iw, ih);
      ctx.restore();
      ctx.fillStyle = '#fff'; ctx.fillRect(split - 1, this.ty, 2, ih);
      ctx.beginPath(); ctx.arc(split, this.ty + ih / 2, 12, 0, Math.PI * 2);
      ctx.fillStyle = '#fff'; ctx.fill(); ctx.strokeStyle = '#111'; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = '#111'; ctx.font = '600 11px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText('⇔', split, this.ty + ih / 2 + 0.5);
      ctx.font = '600 12px system-ui';
      this.tag(ctx, '원본', split - 34, this.ty + 18);
      this.tag(ctx, '결과', split + 34, this.ty + 18);
    } else {
      ctx.drawImage(this.comp, this.tx, this.ty, iw, ih);
    }

    // 실제 크기 브러시 커서
    if (this.hover && this.gesture !== 'pan' && this.gesture !== 'pinch' && !this.spaceDown && this.gesture !== 'compare') {
      const r = this.currentRadius(1) * this.scale;
      ctx.lineWidth = 1;
      ctx.strokeStyle = 'rgba(0,0,0,0.85)';
      ctx.beginPath(); ctx.arc(this.hover.x, this.hover.y, r + 0.5, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = this.brush.mode === 'erase' ? 'rgba(255,90,90,1)' : 'rgba(90,220,140,1)';
      ctx.beginPath(); ctx.arc(this.hover.x, this.hover.y, Math.max(0.5, r - 0.5), 0, Math.PI * 2); ctx.stroke();
      if (this.brush.hardness < 1 && r > 6) {
        ctx.setLineDash([3, 3]); ctx.strokeStyle = 'rgba(255,255,255,0.7)';
        ctx.beginPath(); ctx.arc(this.hover.x, this.hover.y, r * this.brush.hardness, 0, Math.PI * 2); ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  private tag(ctx: CanvasRenderingContext2D, text: string, x: number, y: number) {
    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.fillRect(x - 20, y - 10, 40, 20);
    ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(text, x, y);
  }

  private currentRadius(pressure: number) { return (this.brush.size / 2) * pressure; }

  private emit() { this.onState({ canUndo: this.history.canUndo, canRedo: this.history.canRedo, scale: this.scale }); }

  // ───────── 입력 ─────────
  private local(e: PointerEvent | WheelEvent) {
    const r = this.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  private bindInput() {
    const c = this.canvas;
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    c.addEventListener('pointerdown', (e) => this.onDown(e));
    c.addEventListener('pointermove', (e) => this.onMove(e));
    c.addEventListener('pointerup', (e) => this.onUp(e));
    c.addEventListener('pointercancel', (e) => this.onUp(e));
    c.addEventListener('pointerleave', () => { this.hover = null; this.requestDraw(); });
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (!this.W) return;
      const p = this.local(e);
      // 트랙패드 핀치는 ctrlKey 휠로 들어온다
      const k = e.ctrlKey ? 0.01 : 0.0015;
      this.zoomAt(p.x, p.y, Math.exp(-e.deltaY * k * (e.deltaMode === 1 ? 16 : 1)));
    }, { passive: false });

    window.addEventListener('keydown', (e) => {
      const t = e.target as HTMLElement;
      const typing = t && (t.tagName === 'INPUT' && (t as HTMLInputElement).type === 'text' || t.tagName === 'TEXTAREA');
      if (typing) return;
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? this.redo() : this.undo(); return; }
      if (mod && e.key.toLowerCase() === 'y') { e.preventDefault(); this.redo(); return; }
      if (e.code === 'Space') {
        if (t && (t.tagName === 'BUTTON' || t.tagName === 'SELECT' || t.tagName === 'INPUT')) t.blur();
        e.preventDefault();
        if (!this.spaceDown) { this.spaceDown = true; c.style.cursor = 'grab'; this.requestDraw(); }
      }
    });
    window.addEventListener('keyup', (e) => {
      if (e.code === 'Space') { this.spaceDown = false; c.style.cursor = 'none'; this.requestDraw(); }
    });
  }

  private onDown(e: PointerEvent) {
    if (!this.W) return;
    if (e.pointerType === 'pen') this.penSeen = true;
    this.canvas.setPointerCapture(e.pointerId);
    const p = this.local(e);
    this.pointers.set(e.pointerId, p);

    if (this.pointers.size === 2) {
      // 두 손가락 → 핀치 확대/이동. 진행 중이던 획은 취소
      if (this.gesture === 'stroke' && this.engine) { const r = this.engine.cancel(); if (r) this.refresh(r); }
      const [a, b] = [...this.pointers.values()];
      this.pinchStart = { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2, scale: this.scale, tx: this.tx, ty: this.ty };
      this.gesture = 'pinch';
      return;
    }
    if (this.pointers.size > 2) return;

    const iw = this.W * this.scale, split = this.tx + iw * this.compare.pos;
    const touchPans = e.pointerType === 'touch' && this.penSeen; // 펜을 쓰면 손가락은 이동 전용
    if (this.compare.on && Math.abs(p.x - split) < (e.pointerType === 'mouse' ? 8 : 18)) {
      this.gesture = 'compare';
    } else if (this.spaceDown || e.button === 1 || e.button === 2 || touchPans) {
      this.gesture = 'pan';
      this.panStart = { x: p.x, y: p.y, tx: this.tx, ty: this.ty };
      this.canvas.style.cursor = 'grabbing';
    } else if (e.button === 0 && this.engine) {
      this.gesture = 'stroke';
      this.engine.begin(this.brush.mode);
      const ip = this.toImage(p.x, p.y);
      const pr = this.pressure(e);
      this.last = { x: ip.x, y: ip.y, r: this.currentRadius(pr.size) };
      const r = this.engine.dab(ip.x, ip.y, this.last.r, this.brush.hardness, pr.flow);
      if (r) this.refresh(r);
    }
  }

  private pressure(e: PointerEvent) {
    if (e.pointerType !== 'pen') return { size: 1, flow: 1 };
    const p = e.pressure > 0 ? e.pressure : 0.5;
    return { size: 0.25 + 0.75 * p, flow: Math.min(1, 0.15 + p * 1.1) };
  }

  private onMove(e: PointerEvent) {
    const p = this.local(e);
    if (e.pointerType !== 'touch') this.hover = p;
    if (this.pointers.has(e.pointerId)) this.pointers.set(e.pointerId, p);

    if (this.gesture === 'pinch' && this.pointers.size >= 2) {
      const [a, b] = [...this.pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y) || 1;
      const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      const s0 = this.pinchStart;
      const ns = Math.min(32, Math.max(0.02, s0.scale * (d / s0.d)));
      const k = ns / s0.scale;
      this.scale = ns;
      this.tx = mx - (s0.mx - s0.tx) * k;
      this.ty = my - (s0.my - s0.ty) * k;
      this.emit();
    } else if (this.gesture === 'pan') {
      this.tx = this.panStart.tx + p.x - this.panStart.x;
      this.ty = this.panStart.ty + p.y - this.panStart.y;
    } else if (this.gesture === 'compare') {
      this.compare.pos = Math.min(1, Math.max(0, (p.x - this.tx) / (this.W * this.scale)));
      this.host.dispatchEvent(new CustomEvent('comparechange', { detail: this.compare.pos }));
    } else if (this.gesture === 'stroke' && this.engine && this.last) {
      const evs = typeof e.getCoalescedEvents === 'function' ? e.getCoalescedEvents() : [];
      let dirty: Rect | null = null;
      for (const ev of evs.length ? evs : [e]) {
        const lp = this.local(ev);
        const ip = this.toImage(lp.x, lp.y);
        const pr = this.pressure(ev);
        const r1 = this.currentRadius(pr.size);
        const dist = Math.hypot(ip.x - this.last.x, ip.y - this.last.y);
        const step = Math.max(0.5, Math.min(this.last.r, r1) * 0.2);
        const n = Math.max(1, Math.ceil(dist / step));
        for (let i = 1; i <= n; i++) {
          const t = i / n;
          const rr = this.engine.dab(this.last.x + (ip.x - this.last.x) * t, this.last.y + (ip.y - this.last.y) * t,
            this.last.r + (r1 - this.last.r) * t, this.brush.hardness, pr.flow);
          if (rr) dirty = dirty ? union(dirty, rr) : rr;
        }
        this.last = { x: ip.x, y: ip.y, r: r1 };
      }
      if (dirty) this.refresh(dirty);
    }
    this.requestDraw();
  }

  private onUp(e: PointerEvent) {
    this.pointers.delete(e.pointerId);
    if (this.gesture === 'stroke' && this.engine) {
      const entry = this.engine.end();
      if (entry) this.history.push(entry);
      this.emit();
    }
    if (this.gesture === 'pinch' && this.pointers.size > 0) return; // 남은 손가락으로 그리지 않음
    if (this.pointers.size === 0) {
      this.gesture = 'none';
      this.canvas.style.cursor = this.spaceDown ? 'grab' : 'none';
    }
    this.last = null;
    if (e.pointerType === 'touch') this.hover = null;
    this.requestDraw();
  }
}
