import { MODELS, getModel } from './models/registry';
import type { SegModel } from './models/types';
import { Editor, type ViewMode, type BrushMode } from './editor/editor';
import { detectFaces, ImageDecodeError, loadImageFile, refineFace, segmentFace, type SegOutput } from './core/pipeline';
import { buildAlpha, defringe, DEFAULT_POST, sharpen } from './core/postprocess';
import { exportPng } from './core/export';
import { pickFace } from './ui/facePicker';
import { inAppBrowser, openInExternalBrowser, saveImage } from './ui/saveImage';
import type { FaceInfo } from './core/face';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const els = {
  model: $<HTMLSelectElement>('model'),
  status: $('status-text'),
  progress: $('progress'),
  bar: $('progress-bar'),
  drop: $('drop'),
  stage: $('stage'),
  host: $('editor-host'),
  panel: $('panel'),
  size: $<HTMLInputElement>('size'), sizeOut: $('size-out'),
  hard: $<HTMLInputElement>('hard'), hardOut: $('hard-out'),
  jaw: $<HTMLInputElement>('jaw'), jawOut: $('jaw-out'),
  sharp: $<HTMLInputElement>('sharp'), sharpOut: $('sharp-out'),
  undo: $<HTMLButtonElement>('undo'), redo: $<HTMLButtonElement>('redo'),
  compare: $<HTMLInputElement>('compare'), comparePos: $<HTMLInputElement>('compare-pos'),
  download: $<HTMLButtonElement>('download'),
  zoom: $('zoom'),
  reface: $<HTMLButtonElement>('reface'),
};

const editor = new Editor(els.host);

interface Session {
  src: HTMLCanvasElement;
  name: string;
  faces: FaceInfo[];
  face: FaceInfo | null;
  seg: SegOutput | null;
  segModelId: string | null;
  /** 선명도만 바꿀 때 다시 쓰는 후처리 결과 */
  post?: { alpha: Float32Array; rgb: Uint8ClampedArray };
}
let session: Session | null = null;
let model: SegModel = MODELS[0];
let busy = false;

// ───────── 상태 표시 ─────────
function status(msg: string, ratio?: number | null) {
  els.status.textContent = msg;
  if (ratio === null || ratio === undefined) {
    els.progress.hidden = ratio === null;
    els.progress.classList.toggle('indeterminate', ratio === undefined);
    els.bar.style.width = '';
  } else {
    els.progress.hidden = false;
    els.progress.classList.remove('indeterminate');
    els.bar.style.width = `${Math.round(ratio * 100)}%`;
  }
}
const idle = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));

// ───────── 모델 선택 ─────────
for (const m of MODELS) els.model.add(new Option(m.name, m.id));
const savedModel = localStorage.getItem('face-cutout-model');
if (savedModel) { model = getModel(savedModel); els.model.value = model.id; }
els.model.addEventListener('change', async () => {
  model = getModel(els.model.value);
  try { localStorage.setItem('face-cutout-model', model.id); } catch { /* 무시 */ }
  if (session?.face) await runSegmentation();
});

async function ensureModel() {
  await model.load((p) => status(p.message, p.ratio));
}

// ───────── 업로드 ─────────
function bindFile(input: HTMLInputElement) {
  input.addEventListener('change', () => { const f = input.files?.[0]; if (f) handleFile(f); input.value = ''; });
}
bindFile($<HTMLInputElement>('file'));
bindFile($<HTMLInputElement>('file2'));
['dragenter', 'dragover'].forEach((t) => els.stage.addEventListener(t, (e) => { e.preventDefault(); els.stage.classList.add('dragging'); }));
['dragleave', 'drop'].forEach((t) => els.stage.addEventListener(t, (e) => { e.preventDefault(); els.stage.classList.remove('dragging'); }));
els.stage.addEventListener('drop', (e) => {
  const f = [...((e as DragEvent).dataTransfer?.files ?? [])].find((x) => x.type.startsWith('image/'));
  if (f) handleFile(f);
});
window.addEventListener('paste', (e) => {
  const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith('image/'));
  if (f) handleFile(f);
});

async function handleFile(file: File) {
  if (busy) return;
  busy = true;
  try {
    status('사진 여는 중…', undefined);
    const src = await loadImageFile(file, (m) => status(m, undefined));
    session = { src, name: file.name.replace(/\.[^.]+$/, ''), faces: [], face: null, seg: null, segModelId: null };
    els.drop.hidden = true;
    els.host.classList.add('on');
    editor.setImage(src);
    els.panel.setAttribute('aria-disabled', 'false');
    enterEditorHistory();
    els.download.disabled = true;

    await ensureModel();
    status('얼굴 찾는 중…', undefined);
    await idle();
    session.faces = await detectFaces(src);
    if (session.faces.length === 0) {
      status('얼굴을 찾지 못했습니다. 얼굴이 잘 보이는 사진(정면~측면 60° 이내)을 올려 주세요.', null);
      return;
    }
    els.reface.hidden = session.faces.length < 2;
    busy = false;
    await chooseFace();
  } catch (err) {
    console.error(err);
    if (err instanceof ImageDecodeError) {
      status(`${err.message}. JPG나 PNG 사진으로 다시 시도해 주세요.`, null);
      if (!session?.faces.length) { els.drop.hidden = false; els.host.classList.remove('on'); }
    } else {
      status(`오류: ${(err as Error).message ?? err}. 인터넷 연결(모델 다운로드)을 확인해 주세요.`, null);
    }
  } finally {
    busy = false;
  }
}

async function chooseFace() {
  if (!session) return;
  let idx = 0;
  if (session.faces.length > 1) {
    status(`얼굴 ${session.faces.length}개 — 하나를 선택해 주세요`, null);
    const pick = await pickFace(session.src, session.faces);
    if (pick === null) { status('얼굴 선택이 취소되었습니다. "얼굴 다시 선택"으로 고를 수 있습니다.', null); return; }
    idx = pick;
  }
  busy = true;
  try {
    status('랜드마크 정밀화 중…', undefined);
    await idle();
    session.face = await refineFace(session.src, session.faces[idx]);
  } finally { busy = false; }
  await runSegmentation();
}

// ───────── 분석 ─────────
async function runSegmentation() {
  if (!session?.face || busy) return;
  busy = true;
  try {
    await ensureModel();
    status(`${model.name} 분석 중…`, undefined);
    await idle();
    const t0 = performance.now();
    session.seg = await segmentFace(model, session.src, session.face);
    session.segModelId = model.id;
    if (session.seg.missing.length) console.warn('모델에 없는 라벨:', session.seg.missing);
    const coverage = await applyPost();
    if (coverage < 0.002) {
      const other = MODELS.find((m) => m.id !== model.id);
      status(`얼굴 영역을 만들지 못했습니다. 위의 모델을 "${other?.name ?? '다른 모델'}"(으)로 바꿔 보거나 "재분석"을 눌러 주세요.`, null);
      return;
    }
    status(`완료 (${model.name}, ${Math.round(performance.now() - t0)}ms, 크롭 ${session.seg.scale}배). 브러시로 다듬을 수 있습니다.`, null);
    els.download.disabled = false;
  } catch (err) {
    console.error(err);
    status(`분석 실패: ${(err as Error).message ?? err}`, null);
  } finally { busy = false; }
}

/** 캐시된 모델 출력으로 후처리만 다시(턱선 슬라이더용, 빠름) */
/** 반환: 결과 영역이 ROI에서 차지하는 비율(0이면 빈 결과) */
async function applyPost(): Promise<number> {
  if (!session?.seg || !session.face) return 0;
  const { roi, groups } = session.seg;
  const m = getModel(session.segModelId ?? model.id);
  const alpha = buildAlpha(groups, roi, session.face, m.recipe, { ...DEFAULT_POST, jawOffset: Number(els.jaw.value) / 100 });
  const rgba = session.src.getContext('2d', { willReadFrequently: true })!.getImageData(roi.x, roi.y, roi.w, roi.h).data;
  session.post = { alpha, rgb: defringe(rgba, alpha, roi.w, roi.h) };
  applySharpen();
  let on = 0;
  for (let i = 0; i < alpha.length; i++) if (alpha[i] > 0.5) on++;
  return on / alpha.length;
}

/** 선명도 적용(후처리 결과 재사용, 빠름). 반경은 얼굴 높이에 비례 */
function applySharpen() {
  if (!session?.seg || !session.post || !session.face) return;
  const { roi } = session.seg;
  const lm = session.face.landmarks;
  const faceH = Math.hypot(lm[152].x - lm[10].x, lm[152].y - lm[10].y);
  const radius = Math.min(4, Math.max(1, faceH / 300));
  const amt = Number(els.sharp.value) / 100;
  editor.setAuto(roi, session.post.alpha, sharpen(session.post.rgb, session.post.alpha, roi.w, roi.h, amt, radius));
}

let jawTimer = 0;
els.jaw.addEventListener('input', () => {
  els.jawOut.textContent = (Number(els.jaw.value) > 0 ? '+' : '') + els.jaw.value;
  clearTimeout(jawTimer);
  jawTimer = window.setTimeout(() => { if (!busy) applyPost(); }, 120);
});
try { const v = localStorage.getItem('face-cutout-sharp'); if (v !== null) els.sharp.value = v; } catch { /* 무시 */ }
els.sharpOut.textContent = els.sharp.value;
let sharpTimer = 0;
els.sharp.addEventListener('input', () => {
  els.sharpOut.textContent = els.sharp.value;
  try { localStorage.setItem('face-cutout-sharp', els.sharp.value); } catch { /* 무시 */ }
  clearTimeout(sharpTimer);
  sharpTimer = window.setTimeout(() => { if (!busy) applySharpen(); }, 80);
});
$('reanalyze').addEventListener('click', () => runSegmentation());
els.reface.addEventListener('click', () => chooseFace());
$('reset-edits').addEventListener('click', () => editor.resetEdits());

// ───────── 브러시/보기 ─────────
function setMode(m: BrushMode) {
  editor.brush.mode = m;
  document.querySelectorAll<HTMLButtonElement>('[data-mode]').forEach((b) => b.classList.toggle('active', b.dataset.mode === m));
  editor.requestDraw();
}
document.querySelectorAll<HTMLButtonElement>('[data-mode]').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode as BrushMode)));
document.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((b) => b.addEventListener('click', () => {
  editor.setViewMode(b.dataset.view as ViewMode);
  document.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((x) => x.classList.toggle('active', x === b));
}));
// ───────── 배경(흰색/투명) ─────────
let background: 'white' | 'transparent' = 'white';
try { if (localStorage.getItem('face-cutout-bg') === 'transparent') background = 'transparent'; } catch { /* 무시 */ }
function setBackground(b: 'white' | 'transparent') {
  background = b;
  editor.setBackground(b);
  document.querySelectorAll<HTMLButtonElement>('[data-bg]').forEach((x) => x.classList.toggle('active', x.dataset.bg === b));
  try { localStorage.setItem('face-cutout-bg', b); } catch { /* 무시 */ }
}
document.querySelectorAll<HTMLButtonElement>('[data-bg]').forEach((x) => x.addEventListener('click', () => setBackground(x.dataset.bg as 'white' | 'transparent')));
setBackground(background);

const syncSize = () => { editor.brush.size = Number(els.size.value); els.sizeOut.textContent = els.size.value; editor.requestDraw(); };
const syncHard = () => { editor.brush.hardness = Number(els.hard.value) / 100; els.hardOut.textContent = els.hard.value; editor.requestDraw(); };
els.size.addEventListener('input', syncSize);
els.hard.addEventListener('input', syncHard);
els.undo.addEventListener('click', () => editor.undo());
els.redo.addEventListener('click', () => editor.redo());
$('fit').addEventListener('click', () => editor.fit());
$('one').addEventListener('click', () => editor.actualSize());
els.compare.addEventListener('change', () => { els.comparePos.disabled = !els.compare.checked; editor.setCompare(els.compare.checked, Number(els.comparePos.value) / 100); });
els.comparePos.addEventListener('input', () => editor.setCompare(els.compare.checked, Number(els.comparePos.value) / 100));
els.host.addEventListener('comparechange', (e) => { els.comparePos.value = String(Math.round((e as CustomEvent).detail * 100)); });

editor.onState = (s) => {
  els.undo.disabled = !s.canUndo;
  els.redo.disabled = !s.canRedo;
  els.zoom.textContent = `${Math.round(s.scale * 100)}%`;
};

window.addEventListener('keydown', (e) => {
  const t = e.target as HTMLElement;
  if (t.tagName === 'INPUT' && (t as HTMLInputElement).type === 'text') return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'e' || e.key === 'E') setMode('erase');
  else if (e.key === 'r' || e.key === 'R') setMode('restore');
  else if (e.key === '[') { els.size.value = String(Math.max(2, Number(els.size.value) - (Number(els.size.value) > 20 ? 5 : 1))); syncSize(); }
  else if (e.key === ']') { els.size.value = String(Math.min(100, Number(els.size.value) + (Number(els.size.value) >= 20 ? 5 : 1))); syncSize(); }
});

// ───────── 다운로드 ─────────
els.download.addEventListener('click', async () => {
  if (!session) return;
  status('PNG 만드는 중…', undefined);
  await idle();
  const blob = await exportPng(editor, background);
  if (!blob) { status('남은 영역이 없습니다. 복원 브러시로 되살려 주세요.', null); return; }
  const how = await saveImage(blob, `${session.name}_face${background === 'white' ? '_white' : ''}.png`);
  status(how === 'downloaded' ? '다운로드 완료' : '이미지를 길게 눌러 저장하세요', null);
});

// 카카오톡 등 앱 안의 브라우저 안내(저장·HEIC 처리 제약)
if (inAppBrowser()) {
  const bar = document.createElement('div');
  bar.className = 'inapp-bar';
  bar.innerHTML = inAppBrowser() === 'kakao'
    ? '카카오톡 안에서는 저장이 불편해요. <button class="btn primary" data-ext>크롬 등 다른 브라우저로 열기</button>'
    : '앱 안의 브라우저에서는 저장이 제한될 수 있어요. 메뉴에서 "다른 브라우저로 열기"를 권장해요.';
  document.body.prepend(bar);
  bar.querySelector('[data-ext]')?.addEventListener('click', openInExternalBrowser);
}

// ───────── 뒤로 가기 ─────────
// 편집 화면에 들어갈 때 기록을 하나 쌓아 두면, 휴대폰 뒤로 가기가 사이트를 나가는 대신
// (1) 얼굴 선택 창을 닫고 (2) 처음 화면으로 돌아간다.
function enterEditorHistory() {
  if (history.state?.screen !== 'editor') history.pushState({ screen: 'editor' }, '');
}

function showUploadScreen() {
  session = null;
  els.host.classList.remove('on');
  els.drop.hidden = false;
  els.panel.setAttribute('aria-disabled', 'true');
  els.download.disabled = true;
  els.reface.hidden = true;
  status('사진을 올려 주세요', null);
}

window.addEventListener('popstate', () => {
  const modalCancel = document.querySelector<HTMLButtonElement>('.modal [data-cancel]');
  if (modalCancel) {
    modalCancel.click(); // 얼굴 선택 창만 닫고 편집 화면에 머문다
    history.pushState({ screen: 'editor' }, '');
    return;
  }
  if (!session) return;
  if (busy) { history.pushState({ screen: 'editor' }, ''); return; } // 처리 중에는 화면 유지
  if (editor.history.canUndo && !confirm('브러시로 고친 내용이 사라집니다. 처음 화면으로 돌아갈까요?')) {
    history.pushState({ screen: 'editor' }, '');
    return;
  }
  showUploadScreen();
});

syncSize(); syncHard();
status('사진을 올려 주세요', null);
