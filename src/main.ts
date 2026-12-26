// ─── حکم‌یار: نقطهٔ ورود، مسیریابی Hash، رویدادهای سراسری ──────────
import 'vazirmatn/Vazirmatn-font-face.css';
import './style.css';
import {
  App, addArchive, applySettings, bootStorage, closeModal, confirmModal,
  isModalOpen, openModal, persistDraft, persistMatch, persistSettings,
  resolveConfirm, toast, undoLast,
} from './ui-common';
import {
  afterEnterView, handleImportFile, renderHome, renderRegister, renderReport,
  renderSettings, renderSetup, renderTrump, setupActions, syncDraftNames,
} from './ui-setup';
import { ensureQuickSuit, liveActions, renderAnalysis, renderHistory, renderLive, scheduleBots } from './ui-live';
import { coachActions, renderCoach } from './ui-coach';
import { parseFaInt } from './ui-common';
import { currentSeat } from './core/engine';
import { sanitizeMatchState } from './core/storage';
import type { Suit } from './core/cards';

const RENDERERS: Record<string, (el: HTMLElement) => void> = {
  home: renderHome,
  setup: renderSetup,
  register: renderRegister,
  trump: renderTrump,
  live: renderLive,
  analysis: renderAnalysis,
  history: renderHistory,
  report: renderReport,
  settings: renderSettings,
  coach: renderCoach,
};

const archivedKeys = new Set<string>();
let suppressHash = false;

function currentSection(): HTMLElement | null {
  return document.querySelector<HTMLElement>(`[data-view="${App.view}"]`);
}

function renderCurrent(): void {
  const el = currentSection();
  const fn = RENDERERS[App.view];
  if (el && fn) fn(el);
  const back = document.getElementById('btn-back');
  back?.classList.toggle('hidden', App.view === 'home');
}

async function acquireWakeLock(): Promise<void> {
  if (!App.settings.wakeLock || App.view !== 'live') return;
  try {
    App.wakeLockSentinel = (await navigator.wakeLock?.request('screen')) ?? null;
  } catch { App.wakeLockSentinel = null; }
}
async function releaseWakeLock(): Promise<void> {
  try { await App.wakeLockSentinel?.release(); } catch { /* noop */ }
  App.wakeLockSentinel = null;
}

function show(view: string, pushHash = true): void {
  if (!RENDERERS[view]) view = 'home';
  const prev = App.view;
  if (prev !== view && isModalOpen()) closeModal();
  App.view = view;
  document.querySelectorAll<HTMLElement>('[data-view]').forEach((s) => {
    s.classList.toggle('active', s.dataset.view === view);
  });
  if (pushHash && location.hash !== `#/${view}`) {
    suppressHash = true;
    location.hash = `/${view}`;
    setTimeout(() => { suppressHash = false; }, 0);
  }
  afterEnterView(view);
  renderCurrent();
  if (view !== 'live') void releaseWakeLock();
  else void acquireWakeLock();
  if (view === 'live') scheduleBots();
  if (prev !== view) window.scrollTo({ top: 0 });
}

App.show = show;
App.render = renderCurrent;
App.onStateChanged = () => {
  const m = App.match;
  if (m?.phase === 'match-ended' && m.matchWinnerTeam !== null) {
    const key = `${m.tableId}-${m.createdAt}-${m.roundNumber}`;
    if (!archivedKeys.has(key)) {
      archivedKeys.add(key);
      addArchive(m, 'مسابقهٔ تمام‌شده');
    }
  }
  if (App.view === 'live') scheduleBots();
};

// ─── اکشن‌های سراسری ────────────────────────────────────────────────
const ALL_ACTIONS: Record<string, (el: HTMLElement) => void | Promise<void>> = {
  ...setupActions,
  ...liveActions,
  ...coachActions,
  'back': () => {
    if (isModalOpen()) { closeModal(); return; }
    if (App.view === 'live' || App.view === 'analysis' || App.view === 'history') { show('live'); return; }
    show('home');
  },
  'nav': (el) => show(el.dataset.target ?? 'home'),
  'nav-home': () => show('home'),
  'toggle-theme': () => {
    App.settings.theme = App.settings.theme === 'dark' ? 'light' : 'dark';
    persistSettings();
    renderCurrent();
  },
  'modal-close': () => closeModal(),
  'modal-cancel': () => resolveConfirm(false),
  'modal-confirm': () => resolveConfirm(true),
  'sw-update': async () => {
    const upd = (window as unknown as { __hokmyarUpdateSW?: (r: boolean) => Promise<void> }).__hokmyarUpdateSW;
    closeModal();
    if (upd) await upd(true);
    else location.reload();
  },
};

// ژست کشیدن روی ردیف خال‌های کیبورد سریع: تعویض خال با سوایپ افقی
let kbSwipeStart: { x: number; y: number } | null = null;
let lastKbSwipeAt = 0;
document.addEventListener('touchstart', (ev) => {
  const t = ev.touches[0];
  kbSwipeStart = t ? { x: t.clientX, y: t.clientY } : null;
}, { passive: true });
document.addEventListener('touchend', (ev) => {
  const start = kbSwipeStart;
  kbSwipeStart = null;
  if (!start) return;
  const t = ev.changedTouches[0];
  const target = ev.target as HTMLElement | null;
  if (!t || !target?.closest || !target.closest('.kb-suits')) return;
  const dx = t.clientX - start.x;
  const dy = t.clientY - start.y;
  if (Math.abs(dx) < 48 || Math.abs(dy) > 40) return;
  const m = App.match;
  if (!m || m.phase !== 'playing') return;
  const turn = currentSeat(m);
  if (turn === null) return;
  const cur = ensureQuickSuit(m, turn);
  if (cur === null) return;
  const next = ((cur + (dx < 0 ? 1 : 3)) % 4) as Suit;
  App.quickSuit = next;
  lastKbSwipeAt = Date.now();
  App.render();
}, { passive: true });

document.addEventListener('click', (ev) => {
  const target = ev.target as HTMLElement;
  if (target.id === 'modal-overlay') { closeModal(); return; }
  const el = target.closest<HTMLElement>('[data-action]');
  if (!el) return;
  const action = el.dataset.action ?? '';
  // کلیکِ ساخته‌شده پس از سوایپِ خال نباید خالِ دیگری انتخاب کند
  if (action === 'quick-suit' && Date.now() - lastKbSwipeAt < 400) return;
  const fn = ALL_ACTIONS[action];
  if (fn) {
    if (el.tagName === 'BUTTON' && (el as HTMLButtonElement).disabled) return;
    void fn(el);
  }
});

// ─── تغییر ورودی‌ها ──────────────────────────────────────────────────
document.addEventListener('change', (ev) => {
  const el = ev.target as HTMLElement;
  const nameInput = el.getAttribute('data-name-input');
  if (nameInput !== null) {
    App.draft.names[Number(nameInput)] = (el as HTMLInputElement).value;
    persistDraft();
    return;
  }
  const numInput = el.getAttribute('data-num-input');
  if (numInput === 'nPlayers' || numInput === 'nDecks') {
    const v = parseFaInt((el as HTMLInputElement).value);
    if (v !== null) {
      if (numInput === 'nPlayers') { App.draft.nPlayers = Math.max(3, Math.min(500, v)); syncDraftNames(); }
      else App.draft.nDecks = Math.max(1, Math.min(50, v));
      persistDraft();
    }
    renderCurrent();
    return;
  }
  if (el.hasAttribute('data-draft-text')) {
    App.draft.tableName = (el as HTMLInputElement).value;
    persistDraft();
    return;
  }
  if (el.hasAttribute('data-draft-check')) {
    const key = el.getAttribute('data-draft-check') as 'practice' | 'practiceSmart' | 'educational';
    App.draft[key] = (el as HTMLInputElement).checked;
    persistDraft();
    return;
  }
  if (el.hasAttribute('data-rule-num')) {
    const key = el.getAttribute('data-rule-num') as string;
    const raw = (el as HTMLInputElement).value.trim();
    if (key === 'winTricksOverride') {
      App.draft.rules.winTricksOverride = raw === '' ? null : parseFaInt(raw);
    } else {
      const v = parseFaInt(raw);
      (App.draft.rules as unknown as Record<string, unknown>)[key] = v ?? -1;
    }
    persistDraft();
    renderCurrent();
    return;
  }
  if (el.hasAttribute('data-rule-check')) {
    const key = el.getAttribute('data-rule-check') as 'allowDehlokam' | 'specialScoreSingleTrick';
    App.draft.rules[key] = (el as HTMLInputElement).checked;
    persistDraft();
    return;
  }
  if (el.hasAttribute('data-setting')) {
    const key = el.getAttribute('data-setting') as string;
    const checked = (el as HTMLInputElement).checked;
    if (key === 'lightTheme') App.settings.theme = checked ? 'light' : 'dark';
    else if (key === 'fourColor') App.settings.fourColor = checked;
    else if (key === 'bigText') App.settings.bigText = checked;
    else if (key === 'vibration') App.settings.vibration = checked;
    else if (key === 'leftHanded') App.settings.leftHanded = checked;
    else if (key === 'wakeLock') {
      App.settings.wakeLock = checked;
      if (checked) void acquireWakeLock(); else void releaseWakeLock();
    }
    persistSettings();
    renderCurrent();
    return;
  }
  if (el.hasAttribute('data-setting-select')) {
    const key = el.getAttribute('data-setting-select') as 'keyboardMode' | 'budget' | 'algorithm' | 'powerMode';
    App.settings[key] = (el as HTMLSelectElement).value as never;
    persistSettings();
    if (key === 'budget' || key === 'algorithm' || key === 'powerMode') { App.rec.key = ''; }
    renderCurrent();
  }
});

// کشیدن صندلی‌ها در صفحهٔ تنظیم میز
let dragSeat: number | null = null;
document.addEventListener('dragstart', (ev) => {
  const row = (ev.target as HTMLElement).closest<HTMLElement>('[data-seat-row]');
  if (!row) return;
  dragSeat = Number(row.dataset.seatRow);
});
document.addEventListener('dragover', (ev) => {
  if ((ev.target as HTMLElement).closest('[data-seat-row]')) ev.preventDefault();
});
document.addEventListener('drop', (ev) => {
  const row = (ev.target as HTMLElement).closest<HTMLElement>('[data-seat-row]');
  if (!row || dragSeat === null) return;
  ev.preventDefault();
  const fromSeat = dragSeat;
  const to = Number(row.dataset.seatRow);
  const dr = App.draft;
  const names = [...dr.names];
  const [moved] = names.splice(fromSeat, 1);
  names.splice(to, 0, moved);
  const remap = (idx: number): number => {
    if (idx === fromSeat) return to;
    if (fromSeat < to && idx > fromSeat && idx <= to) return idx - 1;
    if (fromSeat > to && idx < dragSeat! && idx >= to) return idx + 1;
    return idx;
  };
  dr.names = names;
  dr.userSeat = remap(dr.userSeat);
  dr.hakimSeat = remap(dr.hakimSeat);
  dragSeat = null;
  persistDraft();
  renderCurrent();
});
document.addEventListener('dragend', () => { dragSeat = null; });

// ─── فایل ورودی ─────────────────────────────────────────────────────
document.getElementById('file-input')?.addEventListener('change', (ev) => {
  const input = ev.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = '';
  if (file) handleImportFile(file);
});

// ─── چرخهٔ حیات ──────────────────────────────────────────────────────
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    void persistMatch();
    void releaseWakeLock();
  } else if (App.view === 'live') {
    void acquireWakeLock();
    scheduleBots();
  }
});
window.addEventListener('beforeunload', () => {
  try {
    if (App.match) localStorage.setItem('hokmyar:active-backup', JSON.stringify(App.match));
  } catch { /* noop */ }
  void persistMatch();
});
window.addEventListener('hashchange', () => {
  if (suppressHash) return;
  const view = location.hash.replace(/^#\//, '').split('?')[0] || 'home';
  if (view !== App.view) show(view, false);
});

// ─── راه‌اندازی ──────────────────────────────────────────────────────
async function boot(): Promise<void> {
  applySettings();
  await bootStorage();
  // اگر بازی فعالی در حافظهٔ پشتیبان هست ولی بارگذاری اصلی شکست خورد:
  if (!App.match) {
    try {
      const raw = localStorage.getItem('hokmyar:active-backup');
      if (raw) {
        const parsed: unknown = JSON.parse(raw);
        const restored = sanitizeMatchState(parsed);
        if (restored) App.match = restored;
      }
    } catch { /* noop */ }
  }
  const initial = location.hash.replace(/^#\//, '').split('?')[0] || 'home';
  show(RENDERERS[initial] ? initial : 'home', false);
  void persistMatch();

  // ثبت Service Worker و اعلان آمادهٔ آفلاین/به‌روزرسانی
  try {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const mod = await import('virtual:pwa-register' as any);
    const registerSW = mod.registerSW as (opts: {
      onNeedRefresh?: () => void;
      onOfflineReady?: () => void;
      onRegisteredSW?: (url: string, reg?: ServiceWorkerRegistration) => void;
    }) => (reload: boolean) => Promise<void>;
    const updateSW = registerSW({
      onOfflineReady: () => {
        document.getElementById('offline-badge')?.classList.remove('hidden');
      },
      onNeedRefresh: () => {
        (window as unknown as { __hokmyarUpdateSW?: (r: boolean) => Promise<void> }).__hokmyarUpdateSW = updateSW;
        openModal(`
          <h3 style="margin-top:0">نسخهٔ تازهٔ حکم‌یار آماده است</h3>
          <p>به‌روزرسانی وسط بازی، بازی ذخیره‌شده را پاک نمی‌کند. هر وقت آماده بودید انجامش دهید؛ تا آن موقع همین نسخه کار می‌کند.</p>
          <div class="btn-row">
            <button class="btn primary" data-action="sw-update">همین حالا به‌روز کن</button>
            <button class="btn" data-action="modal-close">بعداً</button>
          </div>`);
      },
    });
    (window as unknown as { __hokmyarUpdateSW?: (r: boolean) => Promise<void> }).__hokmyarUpdateSW = updateSW;
    const badge = document.getElementById('offline-badge');
    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.getRegistrations().then((regs) => {
        if (regs.length) badge?.classList.remove('hidden');
      }).catch(() => undefined);
    }
  } catch {
    // محیط توسعه بدون PWA: برنامه همچنان کامل کار می‌کند.
  }
  // بازدارندهٔ بازگشت اندروید از طریق تاریخچهٔ Hash: در history یک ورودی داخلی می‌گذاریم
  try { history.replaceState(null, '', location.href); } catch { /* noop */ }
}

void boot();

// استفاده‌های ارجاعی برای جلوگیری از حذف درخت‌شکن (undoLast در اکشن‌ها مصرف شده است)
void undoLast;
void confirmModal;
