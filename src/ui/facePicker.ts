import type { FaceInfo } from '../core/face';

/** 얼굴이 2개 이상일 때 박스를 보여 주고 하나를 고르게 한다. 취소 시 null */
export function pickFace(src: HTMLCanvasElement, faces: FaceInfo[]): Promise<number | null> {
  return new Promise((resolve) => {
    const dlg = document.createElement('div');
    dlg.className = 'modal';
    dlg.innerHTML = `
      <div class="modal-card">
        <div class="modal-head"><strong>얼굴 ${faces.length}개를 찾았습니다</strong><span>누끼 딸 얼굴을 눌러 주세요</span></div>
        <div class="picker-wrap"><canvas></canvas></div>
        <div class="modal-foot"><button class="btn" data-cancel>취소</button></div>
      </div>`;
    document.body.appendChild(dlg);
    const cv = dlg.querySelector('canvas')!;
    const maxW = Math.min(window.innerWidth * 0.88, 900), maxH = window.innerHeight * 0.65;
    const k = Math.min(maxW / src.width, maxH / src.height, 1);
    cv.width = Math.round(src.width * k); cv.height = Math.round(src.height * k);
    const ctx = cv.getContext('2d')!;
    let hover = -1;

    const pad = (f: FaceInfo) => {
      const b = f.box, m = b.h * 0.35;
      return { x: (b.x - m * 0.5) * k, y: (b.y - m) * k, w: (b.w + m) * k, h: (b.h + m * 1.3) * k };
    };
    const draw = () => {
      ctx.drawImage(src, 0, 0, cv.width, cv.height);
      faces.forEach((f, i) => {
        const r = pad(f);
        ctx.lineWidth = i === hover ? 4 : 2.5;
        ctx.strokeStyle = i === hover ? '#ffd400' : '#33d17a';
        ctx.strokeRect(r.x, r.y, r.w, r.h);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fillRect(r.x, r.y - 22, 26, 22);
        ctx.fillStyle = '#000'; ctx.font = 'bold 14px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(String(i + 1), r.x + 13, r.y - 11);
      });
    };
    const hit = (e: PointerEvent) => {
      const rc = cv.getBoundingClientRect();
      const x = (e.clientX - rc.left) * (cv.width / rc.width), y = (e.clientY - rc.top) * (cv.height / rc.height);
      // 작은 얼굴 우선(겹칠 때)
      let best = -1, area = Infinity;
      faces.forEach((f, i) => {
        const r = pad(f);
        if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h && r.w * r.h < area) { best = i; area = r.w * r.h; }
      });
      return best;
    };
    cv.addEventListener('pointermove', (e) => { const h = hit(e); if (h !== hover) { hover = h; draw(); } cv.style.cursor = h >= 0 ? 'pointer' : 'default'; });
    cv.addEventListener('click', (e) => { const h = hit(e as PointerEvent); if (h >= 0) { dlg.remove(); resolve(h); } });
    dlg.querySelector('[data-cancel]')!.addEventListener('click', () => { dlg.remove(); resolve(null); });
    draw();
  });
}
