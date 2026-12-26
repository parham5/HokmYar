// ─── هستهٔ مشترک رابط: وضعیت برنامه، Worker، مودال، ذخیره ──────────
import { SUIT_NAMES_FA, SUIT_SYMBOLS, RANKS, toFaDigits, type Suit } from './core/cards';
import { DEFAULT_RULES, deriveTable, validateTableConfig, type RulesConfig, type TableConfig } from './core/rules';
import { RuleError, type MatchState } from './core/engine';
import { adviseTrump, adviseTrumpV2, ismctsRecommend, recommendMove, recommendMoveV2, suitStrengthScore, type Recommendation, type TrumpAdvice } from './core/ai';
import { recommendOmega } from './core/omega';
import { neuralAvailable, neuralRecommend, neuralTrumpAdvice, type NeuralPowerMode } from './core/neural';
import {
  clearActiveMatch, listTables, loadActiveMatch, sanitizeMatchState, saveActiveMatch, saveTableTemplate,
  type SavedTable,
} from './core/storage';
import type { DrillPosition } from './core/coach';

export interface Settings {
  theme: 'dark' | 'light';
  fourColor: boolean;
  bigText: boolean;
  vibration: boolean;
  wakeLock: boolean;
  leftHanded: boolean;
  keyboardMode: 'quick' | 'grid';
  budget: 'economy' | 'fast' | 'smart' | 'max';
  /** موتور تحلیل: pimc پیش‌فرض اثبات‌شده؛ pimc2 آزمایشی؛ neural شبکهٔ عصبی آموزش‌دیده */
  algorithm?: 'pimc' | 'pimc2' | 'neural' | 'omega';
  /** حالت قدرت شبکهٔ عصبی: سریع/متعادل/حرفه‌ای/نهایی */
  powerMode?: NeuralPowerMode;
}

export const BUDGET_MS: Record<Settings['budget'], number> = {
  economy: 180, fast: 450, smart: 1200, max: 3000,
};

export interface SetupDraft {
  nPlayers: number;
  nDecks: number;
  names: string[];
  userSeat: number;
  hakimSeat: number;
  rules: RulesConfig;
  practice: boolean;
  practiceSmart: boolean;
  educational: boolean;
  tableName: string;
}

export function defaultDraft(): SetupDraft {
  return {
    nPlayers: 4,
    nDecks: 1,
    names: ['من', 'نفر دوم', 'نفر سوم', 'نفر چهارم'],
    userSeat: 0,
    hakimSeat: 1,
    rules: { ...DEFAULT_RULES },
    practice: false,
    practiceSmart: true,
    educational: false,
    tableName: 'میز حکم',
  };
}

export interface ArchiveEntry { at: number; tableName: string; summaryFa: string; state: MatchState }

export const App = {
  match: null as MatchState | null,
  tables: [] as SavedTable[],
  archive: [] as ArchiveEntry[],
  settings: loadSettings(),
  draft: loadDraft(),
  view: 'home' as string,
  prevView: 'home' as string,
  undoStack: [] as MatchState[],
  redoStack: [] as MatchState[],
  rec: { key: '', rec: null as Recommendation | null, loading: false, error: null as string | null, forSeat: -1 },
  recToken: 0,
  trumpAdvice: null as TrumpAdvice | null,
  trumpLoading: false,
  quickSuit: null as Suit | null,
  // حالت ویرایش کارت‌های معلوم یک بازیکن
  knownEdit: null as { seat: number; counts: number[] } | null,
  // حالت ثبت کارت (حذفی/دست)
  reg: null as {
    mode: 'discards' | 'discards-edit' | 'initial' | 'complete' | 'full-hand';
    counts: number[];
    locked: number[];
  } | null,
  botToken: 0,
  wakeLockSentinel: null as WakeLockSentinel | null,
  show: (_v: string) => {},
  render: () => {},
  onStateChanged: () => {},
};

function loadSettings(): Settings {
  const base: Settings = { theme: 'dark', fourColor: false, bigText: false, vibration: true, wakeLock: false, leftHanded: false, keyboardMode: 'quick', budget: 'smart' };
  try {
    const raw = localStorage.getItem('hokmyar-settings');
    if (!raw) return base;
    const value: unknown = JSON.parse(raw);
    if (!value || typeof value !== 'object' || Array.isArray(value)) return base;
    const d = value as Partial<Settings>;
    const out: Settings = { ...base };
    if (d.theme === 'dark' || d.theme === 'light') out.theme = d.theme;
    if (d.keyboardMode === 'quick' || d.keyboardMode === 'grid') out.keyboardMode = d.keyboardMode;
    if (d.budget === 'economy' || d.budget === 'fast' || d.budget === 'smart' || d.budget === 'max') out.budget = d.budget;
    if (d.algorithm === 'pimc' || d.algorithm === 'pimc2' || d.algorithm === 'neural' || d.algorithm === 'omega') out.algorithm = d.algorithm;
    if (d.powerMode === 'fast' || d.powerMode === 'balanced' || d.powerMode === 'pro' || d.powerMode === 'ultimate') out.powerMode = d.powerMode;
    for (const key of ['fourColor', 'bigText', 'vibration', 'wakeLock', 'leftHanded'] as const) {
      if (typeof d[key] === 'boolean') out[key] = d[key];
    }
    return out;
  } catch { return base; }
}

export function persistSettings(): void {
  try { localStorage.setItem('hokmyar-settings', JSON.stringify(App.settings)); } catch { /* noop */ }
  applySettings();
}

export function applySettings(): void {
  const root = document.documentElement;
  root.dataset.theme = App.settings.theme;
  root.dataset.fourcolor = App.settings.fourColor ? '1' : '0';
  root.classList.toggle('big-text', App.settings.bigText);
}

function loadDraft(): SetupDraft {
  const base = defaultDraft();
  try {
    const raw = localStorage.getItem('hokmyar-draft');
    if (!raw) return base;
    const value: unknown = JSON.parse(raw);
    if (!value || typeof value !== 'object' || Array.isArray(value)) return base;
    const d = value as Partial<SetupDraft>;
    const nPlayers = typeof d.nPlayers === 'number' && Number.isInteger(d.nPlayers) ? d.nPlayers : base.nPlayers;
    const nDecks = typeof d.nDecks === 'number' && Number.isInteger(d.nDecks) ? d.nDecks : base.nDecks;
    if (nPlayers < 3 || nPlayers > 500 || nDecks < 1 || nDecks > 50) return base;
    const rules: RulesConfig = d.rules && typeof d.rules === 'object' && !Array.isArray(d.rules)
      ? { ...DEFAULT_RULES, ...d.rules } : { ...DEFAULT_RULES };
    if (validateTableConfig({ nPlayers, nDecks, rules }) !== null) return base;
    const names = Array.from({ length: nPlayers }, (_, i) => {
      const name = Array.isArray(d.names) ? d.names[i] : undefined;
      return typeof name === 'string' && name.trim() ? name.trim().slice(0, 40) : base.names[i] ?? `نفر ${i + 1}`;
    });
    const seat = (value: unknown, fallback: number): number =>
      typeof value === 'number' && Number.isInteger(value) && value >= 0 && value < nPlayers ? value : fallback;
    const bool = (value: unknown, fallback: boolean): boolean => typeof value === 'boolean' ? value : fallback;
    return {
      ...base,
      nPlayers, nDecks, names, rules: structuredClone(rules),
      userSeat: seat(d.userSeat, Math.min(base.userSeat, nPlayers - 1)),
      hakimSeat: seat(d.hakimSeat, Math.min(base.hakimSeat, nPlayers - 1)),
      practice: bool(d.practice, base.practice),
      practiceSmart: bool(d.practiceSmart, base.practiceSmart),
      educational: bool(d.educational, base.educational),
      tableName: typeof d.tableName === 'string' ? d.tableName.slice(0, 60) : base.tableName,
    };
  } catch { return base; }
}
export function persistDraft(): void {
  try { localStorage.setItem('hokmyar-draft', JSON.stringify(App.draft)); } catch { /* noop */ }
}

export function loadArchive(): void {
  try {
    const raw = localStorage.getItem('hokmyar-archive');
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) { App.archive = []; return; }
    App.archive = parsed.flatMap((value): ArchiveEntry[] => {
      if (!value || typeof value !== 'object' || Array.isArray(value)) return [];
      const entry = value as Partial<ArchiveEntry>;
      const state = sanitizeMatchState(entry.state);
      if (!state) return [];
      return [{
        at: typeof entry.at === 'number' && Number.isFinite(entry.at) ? entry.at : state.updatedAt,
        tableName: typeof entry.tableName === 'string' ? entry.tableName.slice(0, 60) : state.tableName,
        summaryFa: typeof entry.summaryFa === 'string' ? entry.summaryFa.slice(0, 300) : 'مسابقهٔ ذخیره‌شده',
        state,
      }];
    }).slice(0, 5);
  } catch { App.archive = []; }
}
function persistArchive(): void {
  try { localStorage.setItem('hokmyar-archive', JSON.stringify(App.archive.slice(0, 5))); } catch { /* پر شده: قدیمی‌ها حذف می‌شوند */ }
}
export function addArchive(state: MatchState, summaryFa: string): void {
  App.archive = [{ at: Date.now(), tableName: state.tableName, summaryFa, state }, ...App.archive].slice(0, 5);
  persistArchive();
}
export function removeArchive(idx: number): void {
  App.archive.splice(idx, 1);
  persistArchive();
}

// ─── تمرین‌های مربی: موقعیت‌های واقعیِ تصمیم‌های خودتان ──────────────
// هر موقعیت فقط نمای لحظه‌ایِ همان تصمیم است (بدون کارت پنهان)؛ روی همین
// مرورگر می‌ماند و با پاک‌کردن داده‌ها حذف می‌شود.

export const AppDrills = {
  list: [] as DrillPosition[],
};

function persistDrills(): void {
  try { localStorage.setItem('hokmyar-drills', JSON.stringify(AppDrills.list.slice(0, 24))); } catch { /* پر شده */ }
}

export function loadDrills(): void {
  try {
    const raw = localStorage.getItem('hokmyar-drills');
    const parsed = raw ? (JSON.parse(raw) as DrillPosition[]) : [];
    AppDrills.list = Array.isArray(parsed) ? parsed.filter((d) => d && d.obs && Array.isArray(d.obs.userHand)) : [];
  } catch { AppDrills.list = []; }
}

export function addDrill(d: DrillPosition): void {
  if (AppDrills.list.some((x) => x.id === d.id)) return;
  AppDrills.list = [d, ...AppDrills.list];
  // موقعیت‌های اشتباهِ معنادار نگه داشته شوند؛ سقف ۲۴، قدیمی‌ترینِ کم‌اهمیت‌تر حذف می‌شود
  if (AppDrills.list.length > 24) {
    const scored = AppDrills.list.map((x, i) => ({ x, i, score: (x.regret ?? 0) * 10 - i * 0.01 }));
    scored.sort((a, b) => b.score - a.score);
    AppDrills.list = scored.slice(0, 24).map((s) => s.x).sort((a, b) => b.at - a.at);
  }
  persistDrills();
}

export function recordDrillAttempt(id: string, correct: boolean): void {
  const d = AppDrills.list.find((x) => x.id === id);
  if (!d) return;
  d.attempts++;
  if (correct) d.correct++;
  persistDrills();
}

export function findDrillByMoment(roundNumber: number, trickIndex: number): DrillPosition | undefined {
  return AppDrills.list.find((x) => x.roundNumber === roundNumber && x.trickIndex === trickIndex);
}

export async function bootStorage(): Promise<void> {
  App.tables = await listTables().catch(() => []);
  loadArchive();
  loadDrills();
  App.match = await loadActiveMatch().catch(() => null);
}

export async function persistMatch(): Promise<boolean> {
  if (!App.match) return true;
  const ok = await saveActiveMatch(App.match).catch(() => false);
  if (!ok) toast('ذخیرهٔ محلی ناموفق بود. همین حالا از «خروجی» نسخهٔ پشتیبان بگیرید.', 'error');
  return ok;
}

export async function wipeMatch(): Promise<void> {
  App.match = null;
  App.undoStack = [];
  App.redoStack = [];
  resetRec();
  await clearActiveMatch().catch(() => undefined);
}

export function resetRec(): void {
  App.recToken++;
  App.rec = { key: '', rec: null, loading: false, error: null, forSeat: -1 };
}

export function saveCurrentAsTemplate(): Promise<void> {
  const m = App.match;
  if (!m) return Promise.resolve();
  return saveTableTemplate({
    tableId: m.tableId,
    tableName: m.tableName,
    config: m.config,
    players: m.players.map((p) => ({ name: p.name })),
    userSeat: m.userSeat,
    hakimSeat: m.hakimSeat,
    savedAt: Date.now(),
  }).then(async () => { App.tables = await listTables().catch(() => App.tables); });
}

// ─── اعمال تغییر روی نسخهٔ کپی (اتمی؛ خطا وضعیت را خراب نمی‌کند) ────
export function commit(mutator: (s: MatchState) => void, opts: { recordUndo?: boolean } = {}): boolean {
  if (!App.match) return false;
  const prev = App.match;
  const next = structuredClone(prev) as MatchState;
  try {
    mutator(next);
  } catch (err) {
    if (err instanceof RuleError) { toast(err.message, 'error'); return false; }
    toast('خطای غیرمنتظره رخ داد؛ وضعیت قبلی حفظ شد.', 'error');
    return false;
  }
  if (opts.recordUndo !== false) {
    App.undoStack.push(prev);
    if (App.undoStack.length > 60) App.undoStack.shift();
    App.redoStack = [];
  }
  App.match = next;
  resetRec();
  void persistMatch();
  App.onStateChanged();
  App.render();
  return true;
}

export function undoLast(): boolean {
  const prev = App.undoStack.pop();
  if (!prev) { toast('بازگشت‌پذیری وجود ندارد.'); return false; }
  if (App.match) App.redoStack.push(App.match);
  App.match = prev;
  App.botToken++;
  resetRec();
  void persistMatch();
  App.onStateChanged();
  App.render();
  toast('یک گام به عقب برگشتید.', 'ok');
  return true;
}

export function redoLast(): boolean {
  const next = App.redoStack.pop();
  if (!next) { toast('بازگردانیِ «بازگردانده‌شده» وجود ندارد.'); return false; }
  if (App.match) App.undoStack.push(App.match);
  App.match = next;
  App.botToken++;
  resetRec();
  void persistMatch();
  App.onStateChanged();
  App.render();
  return true;
}

// ─── ابزارهای نمایشی ────────────────────────────────────────────────
export function esc(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c] as string));
}
export function fa(n: number | string): string { return toFaDigits(n); }
export function pct(x: number): string { return `${fa(Math.round(x * 100))}٪`; }
export function parseFaInt(raw: string): number | null {
  const cleaned = raw.replace(/[۰-۹]/g, (d) => String('۰۱۲۳۴۵۶۷۸۹'.indexOf(d)))
    .replace(/[٠-٩]/g, (d) => String('٠١٢٣٤٥٦٧٨٩'.indexOf(d)))
    .replace(/[^0-9-]/g, '');
  if (!cleaned || cleaned === '-') return null;
  const v = parseInt(cleaned, 10);
  return Number.isFinite(v) ? v : null;
}

export function suitName(suit: Suit): string { return SUIT_NAMES_FA[suit]; }
export function suitSymbol(suit: Suit): string { return SUIT_SYMBOLS[suit]; }

export function rankLabel(rankIdx: number): string {
  // اعداد روی کارت فارسی‌اند (۲ تا ۱۰) تا با بقیهٔ رابط یکدست باشد؛ A/K/Q/J لاتین می‌مانند.
  return rankIdx <= 8 ? toFaDigits(String(rankIdx + 2)) : RANKS[rankIdx];
}

export function cardHTML(cardId: number, opts: { size?: '' | 'mini' | 'lg' | 'xl'; badge?: number; extraClass?: string; style?: string } = {}): string {
  const suit = Math.floor(cardId / 13) as Suit;
  const rank = cardId % 13;
  const sizeCls = opts.size ? ` ${opts.size}` : '';
  const badge = opts.badge && opts.badge > 1 ? `<span class="card-badge">${fa(opts.badge)}</span>` : '';
  const style = opts.style ? ` style="${opts.style}"` : '';
  const sym = suitSymbol(suit);
  const rk = rankLabel(rank);
  return `<span class="playing-card${sizeCls} suit-${suit} ${opts.extraClass ?? ''}"${style}><span class="corner corner-t" aria-hidden="true">${rk}<i>${sym}</i></span><span class="rk">${rk}</span><span class="sym">${sym}</span><span class="corner corner-b" aria-hidden="true">${rk}<i>${sym}</i></span>${badge}</span>`;
}

export function playerName(seat: number): string {
  const m = App.match;
  if (!m || !m.players[seat]) return `نفر ${seat + 1}`;
  const dup = m.players.filter((p) => p.name === m.players[seat].name).length > 1;
  return dup ? `${m.players[seat].name} (${fa(seat + 1)})` : m.players[seat].name;
}

export function toast(msgFa: string, kind: 'normal' | 'error' | 'ok' = 'normal'): void {
  const box = document.getElementById('toast-box');
  if (!box) return;
  while (box.children.length >= 3) box.firstChild?.remove();
  const el = document.createElement('div');
  el.className = `toast${kind === 'normal' ? '' : ` ${kind}`}`;
  el.textContent = msgFa;
  box.appendChild(el);
  setTimeout(() => { el.remove(); }, 4200);
}

// ─── مودال ──────────────────────────────────────────────────────────
let confirmResolver: ((v: boolean) => void) | null = null;

export function openModal(html: string): void {
  const overlay = document.getElementById('modal-overlay');
  const sheet = document.getElementById('modal-sheet');
  if (!overlay || !sheet) return;
  sheet.innerHTML = html;
  overlay.classList.add('open');
  const first = sheet.querySelector<HTMLElement>('button, input, select');
  first?.focus({ preventScroll: true });
}
export function closeModal(): void {
  document.getElementById('modal-overlay')?.classList.remove('open');
  if (confirmResolver) { confirmResolver(false); confirmResolver = null; }
}
export function isModalOpen(): boolean {
  return document.getElementById('modal-overlay')?.classList.contains('open') ?? false;
}
export function confirmModal(titleFa: string, bodyFa: string, confirmTextFa = 'بله', cancelTextFa = 'لغو'): Promise<boolean> {
  openModal(`
    <h3 style="margin-top:0">${esc(titleFa)}</h3>
    <p>${bodyFa}</p>
    <div class="btn-row">
      <button class="btn danger-btn" data-action="modal-confirm">${esc(confirmTextFa)}</button>
      <button class="btn" data-action="modal-cancel">${esc(cancelTextFa)}</button>
    </div>`);
  return new Promise((resolve) => { confirmResolver = resolve; });
}
export function resolveConfirm(v: boolean): void {
  const r = confirmResolver;
  confirmResolver = null;
  document.getElementById('modal-overlay')?.classList.remove('open');
  r?.(v);
}

// ─── Worker تحلیل (با جایگزین نخ اصلی) ───────────────────────────────
let worker: Worker | null = null;
let msgSeq = 0;
const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void; timer: ReturnType<typeof setTimeout> }>();

function ensureWorker(): Worker | null {
  if (worker) return worker;
  try {
    worker = new Worker(new URL('./worker/analysis.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e: MessageEvent) => {
      const { id, ok, result, error } = e.data as { id: number; ok: boolean; result: unknown; error?: string };
      const p = pending.get(id);
      if (!p) return;
      pending.delete(id);
      clearTimeout(p.timer);
      if (ok) p.resolve(result); else p.reject(new Error(error ?? 'خطای تحلیلگر'));
    };
    worker.onerror = () => { terminateWorker(); };
    return worker;
  } catch {
    return null;
  }
}
function terminateWorker(): void {
  try { worker?.terminate(); } catch { /* noop */ }
  worker = null;
  for (const p of pending.values()) { clearTimeout(p.timer); p.reject(new Error('تحلیلگر متوقف شد')); }
  pending.clear();
}

export async function runAnalysis<T>(kind: 'recommend' | 'trump-advice', payload: unknown, timeoutMs = 8000): Promise<T> {
  const w = ensureWorker();
  if (w) {
    const id = ++msgSeq;
    try {
      return await new Promise<T>((resolve, reject) => {
        const timer = setTimeout(() => {
          pending.delete(id);
          terminateWorker();
          reject(new Error('تحلیل دیر شد؛ دوباره تلاش کنید.'));
        }, timeoutMs);
        pending.set(id, { resolve: resolve as (v: unknown) => void, reject, timer });
        w.postMessage({ id, kind, payload });
      });
    } catch (err) {
      if (err instanceof Error && err.message.includes('دیر شد')) throw err;
      // سقوط به اجرای نخ اصلی
    }
  }
  if (kind === 'recommend') {
    const p = payload as { observable: never; budgetMs: number; seed: number; useExactEndgame?: boolean; algorithm?: 'pimc' | 'pimc2' | 'ismcts' | 'neural' | 'omega'; powerMode?: NeuralPowerMode; useBehaviorWeights?: boolean };
    if (p.algorithm === 'neural' && neuralAvailable()) {
      const effBudget = p.powerMode === 'pro' ? Math.max(p.budgetMs, 1500) : p.powerMode === 'ultimate' ? Math.max(p.budgetMs * 2, 3000) : p.powerMode === 'fast' ? Math.min(p.budgetMs, 120) : p.budgetMs;
      return neuralRecommend(p.observable, { budgetMs: effBudget, seed: p.seed, powerMode: p.powerMode ?? 'balanced', useExactEndgame: p.useExactEndgame }) as unknown as T;
    }
    if (p.algorithm === 'ismcts') {
      return ismctsRecommend(p.observable, { budgetMs: p.budgetMs, seed: p.seed, useBehaviorWeights: p.useBehaviorWeights }) as unknown as T;
    }
    if (p.algorithm === 'pimc2') {
      return recommendMoveV2(p.observable, { budgetMs: p.budgetMs, seed: p.seed, useExactEndgame: p.useExactEndgame }) as unknown as T;
    }
    if (p.algorithm === 'omega') {
      return recommendOmega(p.observable, { budgetMs: p.budgetMs, seed: p.seed, useExactEndgame: p.useExactEndgame, rollout: 'v3', allocation: 'seq', behavior: 'zoo' }) as unknown as T;
    }
    return recommendMove(p.observable, { budgetMs: p.budgetMs, seed: p.seed, useExactEndgame: p.useExactEndgame }) as unknown as T;
  }
  const p = payload as Parameters<typeof adviseTrump>[0];
  const tv = (payload as { trumpVersion?: 'v1' | 'v2' | 'neural' }).trumpVersion;
  if (tv === 'neural' && neuralAvailable()) {
    const t0 = performance.now();
    const na = neuralTrumpAdvice({
      fCards: p.fCards, nPlayers: p.nPlayers, nDecks: p.nDecks, handSize: p.handSize,
      winTricks: p.winTricks, hakimSeat: p.hakimSeat, userSeat: p.userSeat, scores: p.scores, rules: p.rules,
    });
    return {
      options: ([0, 1, 2, 3] as const).map((su) => ({
        suit: su, expectedTricks: na.expectedTricksBySuit[su], strengthScore: suitStrengthScore(p.fCards, su),
      })).sort((x, y) => y.expectedTricks - x.expectedTricks),
      best: na.best, samples: 0, elapsedMs: performance.now() - t0, redealExpectedTricks: null,
      explanationFa: 'شبکهٔ عصبی از روی پنج کارت اول، ارزش موردانتظار هر حکم را پیش‌بینی کرد.',
    } as unknown as T;
  }
  return (tv === 'v2' ? adviseTrumpV2(p) : adviseTrump(p)) as unknown as T;
}

export function derivedFor(cfg: TableConfig): ReturnType<typeof deriveTable> {
  return deriveTable(cfg);
}

export function vibrate(): void {
  if (App.settings.vibration) {
    try { navigator.vibrate?.(15); } catch { /* noop */ }
  }
}
