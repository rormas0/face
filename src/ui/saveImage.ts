/**
 * 이미지 저장.
 * - 일반 브라우저(크롬·삼성 인터넷·사파리): 파일 다운로드
 * - 앱 안의 브라우저(카카오톡·네이버·인스타그램 등): 파일 다운로드가 막혀 있어
 *   결과 이미지를 화면에 띄우고 "길게 눌러 저장"하게 한다. 공유 기능이 되면 공유 버튼도 보여 준다.
 */

export function inAppBrowser(): 'kakao' | 'other' | null {
  const ua = navigator.userAgent;
  if (/KAKAOTALK/i.test(ua)) return 'kakao';
  if (/NAVER\(inapp|Instagram|FBAN|FBAV|Line\/|everytimeApp|DaumApps|; wv\)/i.test(ua)) return 'other';
  return null;
}

/** 카카오톡 인앱 브라우저에서 기본 브라우저로 현재 주소 열기 */
export function openInExternalBrowser() {
  location.href = 'kakaotalk://web/openExternal?url=' + encodeURIComponent(location.href);
}

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result as string);
    r.onerror = () => rej(r.error);
    r.readAsDataURL(blob);
  });
}

export async function saveImage(blob: Blob, filename: string): Promise<'downloaded' | 'shown'> {
  if (!inAppBrowser()) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    return 'downloaded';
  }
  await showSaveSheet(blob, filename);
  return 'shown';
}

async function showSaveSheet(blob: Blob, filename: string) {
  const url = await blobToDataUrl(blob); // 웹뷰에서는 blob: 주소 길게 눌러 저장이 안 되는 경우가 있어 data: 주소 사용
  const file = new File([blob], filename, { type: 'image/png' });
  const canShare = !!navigator.canShare?.({ files: [file] });
  const kakao = inAppBrowser() === 'kakao';

  const dlg = document.createElement('div');
  dlg.className = 'modal';
  dlg.innerHTML = `
    <div class="modal-card save-card">
      <div class="modal-head">
        <strong>이미지를 길게 눌러 저장하세요</strong>
        <span>이 앱 안의 브라우저에서는 바로 다운로드가 되지 않아요.</span>
      </div>
      <div class="save-img-wrap"><img alt="결과 이미지" /></div>
      <div class="save-actions">
        ${canShare ? '<button class="btn primary" data-share>공유 / 저장</button>' : ''}
        ${kakao ? '<button class="btn" data-external>다른 브라우저로 열기</button>' : ''}
        <button class="btn ghost" data-close>닫기</button>
      </div>
    </div>`;
  (dlg.querySelector('img') as HTMLImageElement).src = url;
  document.body.appendChild(dlg);
  dlg.querySelector('[data-close]')!.addEventListener('click', () => dlg.remove());
  dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.remove(); });
  dlg.querySelector('[data-external]')?.addEventListener('click', openInExternalBrowser);
  dlg.querySelector('[data-share]')?.addEventListener('click', async () => {
    try { await navigator.share({ files: [file], title: filename }); } catch { /* 취소 */ }
  });
}
