// ─── ذخیرهٔ محلی: IndexedDB با جایگزین localStorage ──────────────────
import type { MatchState } from './engine';

const DB_NAME = 'hokmyar';
const DB_VERSION = 1;
const STORE = 'matches';

export interface SavedTable {
  tableId: string;
  tableName: string;
  config: unknown;
  players: { name: string }[];
  userSeat: number;
  hakimSeat: number;
  savedAt: number;
}

function openDb(): Promise<IDBDatabase | null> {
  return new Promise((resolve) => {
    if (typeof indexedDB === 'undefined') { resolve(null); return; }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) db.createObjectStore(STORE, { keyPath: 'key' });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(null);
  });
}

async function idbPut(key: string, value: unknown): Promise<boolean> {
  const db = await openDb();
  if (!db) return false;
  return new Promise((resolve) => {
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).put({ key, value });
    tx.oncomplete = () => resolve(true);
    tx.onerror = () => resolve(false);
  });
}

async function idbGet(key: string): Promise<unknown> {
  const db = await openDb();
  if (!db) return undefined;
  return new Promise((resolve) => {
    const tx = db.transaction(STORE, 'readonly');
    const req = tx.objectStore(STORE).get(key);
    req.onsuccess = () => resolve(req.result?.value);
    req.onerror = () => resolve(undefined);
  });
}

async function idbDel(key: string): Promise<boolean> {
  const db = await openDb();
  if (!db) return false;
  return new Promise((resolve) => {
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).delete(key);
    tx.oncomplete = () => resolve(true);
    tx.onerror = () => resolve(false);
  });
}

function lsKey(key: string): string { return `hokmyar:${key}`; }

export async function saveActiveMatch(state: MatchState): Promise<boolean> {
  const save = async (): Promise<boolean> => {
    const ok = await idbPut('active-match', state);
    if (ok) return true;
    try {
      localStorage.setItem(lsKey('active-match'), JSON.stringify(state));
      return true;
    } catch { return false; }
  };
  // جلوگیری از ثبت هم‌زمان در دو تب (در صورت پشتیبانی)
  const locks = (navigator as Navigator & { locks?: { request: (n: string, f: () => Promise<unknown>) => Promise<unknown> } }).locks;
  if (locks) {
    try { return !!(await locks.request('hokmyar-save', save)); } catch { return save(); }
  }
  return save();
}

const PHASES = new Set([
  'discard-registration', 'deal-initial', 'hakim-decision', 'trump-choice',
  'complete-hand', 'hand-registration', 'playing', 'round-ended', 'match-ended',
]);

function intIn(x: unknown, lo: number, hi: number, fallback: number): number {
  const n = typeof x === 'number' && Number.isFinite(x) ? Math.trunc(x) : fallback;
  return Math.min(hi, Math.max(lo, n));
}

function counts52(x: unknown, maxEach: number): number[] {
  const out = new Array(52).fill(0);
  if (Array.isArray(x)) {
    for (let i = 0; i < 52; i++) out[i] = intIn(x[i], 0, maxEach, 0);
  }
  return out;
}

/**
 * بازسازی محافظه‌کارانهٔ وضعیت مسابقه از دادهٔ ذخیره‌شده/واردشدهٔ مشکوک:
 * هر فیلد نامعتبر یا حذف‌شده با مقدار امن جایگزین می‌شود تا رندر و موتور
 * با دادهٔ خراب (نسخهٔ قدیمی، دست‌کاری، قطع ذخیره) هرگز کرش نکنند.
 * ساختار کلیِ غیرقابل‌نجات (میز نامعتبر) null برمی‌گرداند.
 */
export function sanitizeMatchState(raw: unknown): MatchState | null {
  if (!raw || typeof raw !== 'object') return null;
  const d = raw as unknown as Record<string, unknown>;
  if (d.version !== 1) return null;
  const cfg = d.config as Record<string, unknown> | null;
  if (!cfg || typeof cfg !== 'object') return null;
  const nPlayers = intIn(cfg.nPlayers, 0, 10000, 0);
  const nDecks = intIn(cfg.nDecks, 0, 100, 0);
  if (nPlayers < 3 || nDecks < 1 || nPlayers > 52 * nDecks) return null;
  const rules = (cfg.rules && typeof cfg.rules === 'object' ? cfg.rules : {}) as Record<string, unknown>;
  const num = (x: unknown, fb: number): number => (typeof x === 'number' && Number.isFinite(x) ? x : fb);
  const teamCount = nPlayers % 2 === 0 ? nPlayers / 2 : nPlayers;

  const playersRaw = Array.isArray(d.players) ? d.players : [];
  const players = Array.from({ length: nPlayers }, (_, i) => {
    const p = (playersRaw[i] && typeof playersRaw[i] === 'object' ? playersRaw[i] : {}) as Record<string, unknown>;
    const name = typeof p.name === 'string' && p.name.trim() ? p.name.trim().slice(0, 40) : `نفر ${i + 1}`;
    return { seat: i, id: typeof p.id === 'string' ? p.id.slice(0, 40) : `seat-${i}`, name };
  });

  const scores = Array.from({ length: teamCount }, (_, i) =>
    intIn(Array.isArray(d.scores) ? d.scores[i] : 0, 0, 100000, 0));

  const knownRaw = Array.isArray(d.knownOthers) ? d.knownOthers : [];
  const knownOthers = Array.from({ length: nPlayers }, (_, i) => counts52(knownRaw[i], nDecks));

  const validCard = (x: unknown): x is number => typeof x === 'number' && Number.isInteger(x) && x >= 0 && x < 52;
  const handOrNull = (x: unknown): number[] | null =>
    Array.isArray(x) ? x.filter(validCard) : null;

  const practiceRaw = (d.practice && typeof d.practice === 'object' ? d.practice : null) as Record<string, unknown> | null;
  let practice: MatchState['practice'] = null;
  const practiceHandsRaw: unknown[] | null = practiceRaw && Array.isArray(practiceRaw.hands) ? practiceRaw.hands : null;
  if (practiceRaw && practiceHandsRaw) {
    const hands = Array.from({ length: nPlayers }, (_, i) => {
      const h = practiceHandsRaw[i];
      return Array.isArray(h) ? h.filter(validCard) : [];
    });
    practice = {
      seed: num(practiceRaw.seed, 1) | 0,
      hands,
      educational: practiceRaw.educational === true,
      botSmart: practiceRaw.botSmart === true,
    };
  }

  const tricksByTeam = Array.from({ length: teamCount }, (_, i) =>
    intIn(Array.isArray(d.tricksByTeam) ? d.tricksByTeam[i] : 0, 0, 100000, 0));

  const trump = d.trump === 0 || d.trump === 1 || d.trump === 2 || d.trump === 3 ? d.trump : null;

  return {
    version: 1,
    tableId: typeof d.tableId === 'string' && d.tableId ? d.tableId.slice(0, 80) : 'imported',
    tableName: typeof d.tableName === 'string' && d.tableName.trim() ? d.tableName.trim().slice(0, 60) : 'میز حکم',
    config: {
      nPlayers,
      nDecks,
      rules: {
        targetScore: intIn(rules.targetScore, 1, 20, 3),
        normalPoints: intIn(rules.normalPoints, 0, 10, 1),
        katPoints: intIn(rules.katPoints, 0, 10, 2),
        hakimKatPoints: intIn(rules.hakimKatPoints, 0, 10, 3),
        initialCount: intIn(rules.initialCount, 1, 52, 5),
        allowDehlokam: rules.allowDehlokam !== false,
        specialScoreSingleTrick: rules.specialScoreSingleTrick !== false,
        winTricksOverride: typeof rules.winTricksOverride === 'number' && Number.isFinite(rules.winTricksOverride)
          ? intIn(rules.winTricksOverride, 1, 52, 1) : null,
      },
    },
    players,
    userSeat: intIn(d.userSeat, 0, nPlayers - 1, 0),
    scores,
    phase: typeof d.phase === 'string' && PHASES.has(d.phase) ? (d.phase as MatchState['phase']) : 'discard-registration',
    roundNumber: intIn(d.roundNumber, 1, 100000, 1),
    hakimSeat: intIn(d.hakimSeat, 0, nPlayers - 1, 0),
    nextHakimSeat: typeof d.nextHakimSeat === 'number' ? intIn(d.nextHakimSeat, 0, nPlayers - 1, 0) : null,
    trump,
    dealAttempt: intIn(d.dealAttempt, 1, 100000, 1),
    discardsKnown: counts52(d.discardsKnown, nDecks),
    userHand: handOrNull(d.userHand),
    userInitialCards: handOrNull(d.userInitialCards),
    knownOthers,
    tricks: Array.isArray(d.tricks) ? (d.tricks as MatchState['tricks']) : [],
    currentTrick: (d.currentTrick && typeof d.currentTrick === 'object' ? d.currentTrick : null) as MatchState['currentTrick'],
    tricksByTeam,
    roundResult: (d.roundResult && typeof d.roundResult === 'object' ? d.roundResult : null) as MatchState['roundResult'],
    matchWinnerTeam: typeof d.matchWinnerTeam === 'number' ? intIn(d.matchWinnerTeam, 0, teamCount - 1, 0) : null,
    events: Array.isArray(d.events) ? (d.events as MatchState['events']) : [],
    practice,
    createdAt: num(d.createdAt, Date.now()),
    updatedAt: num(d.updatedAt, Date.now()),
  };
}

export async function loadActiveMatch(): Promise<MatchState | null> {
  const v = await idbGet('active-match');
  const fromIdb = sanitizeMatchState(v);
  if (fromIdb) return fromIdb;
  try {
    const raw = localStorage.getItem(lsKey('active-match'));
    if (raw) return sanitizeMatchState(JSON.parse(raw) as unknown);
  } catch { /* دادهٔ خراب نادیده گرفته می‌شود */ }
  return null;
}

export async function clearActiveMatch(): Promise<void> {
  await idbDel('active-match');
  try { localStorage.removeItem(lsKey('active-match')); } catch { /* noop */ }
}

export async function saveTableTemplate(t: SavedTable): Promise<void> {
  try {
    const list = await listTables();
    const next = [t, ...list.filter((x) => x.tableId !== t.tableId)].slice(0, 20);
    await idbPut('tables', next);
    localStorage.setItem(lsKey('tables'), JSON.stringify(next));
  } catch { /* حافظهٔ پر: بی‌صدا رد می‌شود و در رابط هشدار داده شده است */ }
}

export async function deleteTableTemplate(tableId: string): Promise<void> {
  const list = (await listTables().catch(() => [] as SavedTable[])).filter((x) => x.tableId !== tableId);
  await idbPut('tables', list).catch(() => undefined);
  try { localStorage.setItem(lsKey('tables'), JSON.stringify(list)); } catch { /* noop */ }
}

export async function listTables(): Promise<SavedTable[]> {
  const v = await idbGet('tables');
  if (Array.isArray(v)) return v as SavedTable[];
  try {
    const raw = localStorage.getItem(lsKey('tables'));
    if (raw) return JSON.parse(raw) as SavedTable[];
  } catch { /* noop */ }
  return [];
}

export interface ExportFile {
  app: 'hokmyar';
  version: 1;
  exportedAt: string;
  kind: 'match' | 'table';
  data: unknown;
}

export function validateImport(raw: unknown): { ok: true; kind: 'match' | 'table'; data: MatchState | SavedTable } | { ok: false; errorFa: string } {
  if (!raw || typeof raw !== 'object') return { ok: false, errorFa: 'این فایل یک فایل حکم‌یار نیست.' };
  const f = raw as Partial<ExportFile>;
  if (f.app !== 'hokmyar' || f.version !== 1) return { ok: false, errorFa: 'نسخهٔ این فایل با نسخهٔ برنامه سازگار نیست.' };
  if (f.kind === 'match') {
    const d = f.data as MatchState;
    if (!d || d.version !== 1 || !Array.isArray(d.players) || !d.config || !Array.isArray(d.events))
      return { ok: false, errorFa: 'ساختار فایل مسابقه نامعتبر است.' };
    const cfg = d.config;
    if (!Number.isInteger(cfg.nPlayers) || cfg.nPlayers < 3 || !Number.isInteger(cfg.nDecks) || cfg.nDecks < 1 || cfg.nPlayers > 52 * cfg.nDecks)
      return { ok: false, errorFa: 'تنظیمات میز داخل فایل نامعتبر است.' };
    if (d.players.length !== cfg.nPlayers || d.players.some((p, i) => !p || p.seat !== i || typeof p.name !== 'string'))
      return { ok: false, errorFa: 'فهرست بازیکنان فایل با تنظیمات میز سازگار نیست.' };
    if (!Number.isInteger(d.userSeat) || d.userSeat < 0 || d.userSeat >= cfg.nPlayers)
      return { ok: false, errorFa: 'صندلی کاربر در فایل نامعتبر است.' };
    const teamCount = cfg.nPlayers % 2 === 0 ? cfg.nPlayers / 2 : cfg.nPlayers;
    if (!Array.isArray(d.scores) || d.scores.length !== teamCount || d.scores.some((x) => !Number.isInteger(x) || x < 0))
      return { ok: false, errorFa: 'امتیازهای فایل نامعتبر است.' };
    if (d.trump !== null && d.trump !== undefined && ![0, 1, 2, 3].includes(d.trump))
      return { ok: false, errorFa: 'حکم فایل نامعتبر است.' };
    if (!Array.isArray(d.discardsKnown) || d.discardsKnown.length !== 52 || d.discardsKnown.some((x) => !Number.isInteger(x) || x < 0 || x > cfg.nDecks))
      return { ok: false, errorFa: 'حذفی‌های فایل نامعتبر است.' };
    if (!cfg.rules || typeof cfg.rules !== 'object') return { ok: false, errorFa: 'قواعد فایل نامعتبر است.' };
    const clean = sanitizeMatchState(d);
    if (!clean) return { ok: false, errorFa: 'ساختار فایل مسابقه نامعتبر است.' };
    return { ok: true, kind: 'match', data: clean };
  }
  if (f.kind === 'table') {
    const d = f.data as Partial<SavedTable> | null;
    if (!d || typeof d.tableName !== 'string' || !d.config || typeof d.config !== 'object') return { ok: false, errorFa: 'ساختار فایل میز نامعتبر است.' };
    const cfg = d.config as unknown as Record<string, unknown>;
    const nPlayers = intIn(cfg.nPlayers, 0, 10000, 0);
    const nDecks = intIn(cfg.nDecks, 0, 100, 0);
    if (nPlayers < 3 || nDecks < 1 || nPlayers > 52 * nDecks) return { ok: false, errorFa: 'تنظیمات میز فایل نامعتبر است.' };
    if (!cfg.rules || typeof cfg.rules !== 'object') return { ok: false, errorFa: 'قواعد میز فایل نامعتبر است.' };
    const playersRaw = Array.isArray(d.players) ? d.players : [];
    const cleanTable: SavedTable = {
      tableId: typeof d.tableId === 'string' && d.tableId ? d.tableId.slice(0, 80) : `imported-${Date.now()}`,
      tableName: d.tableName.trim().slice(0, 60) || 'میز حکم',
      config: d.config,
      players: Array.from({ length: nPlayers }, (_, i) => {
        const p = playersRaw[i] as { name?: unknown } | undefined;
        return { name: p && typeof p.name === 'string' && p.name.trim() ? p.name.trim().slice(0, 40) : `نفر ${i + 1}` };
      }),
      userSeat: intIn(d.userSeat, 0, nPlayers - 1, 0),
      hakimSeat: intIn(d.hakimSeat, 0, nPlayers - 1, 0),
      savedAt: typeof d.savedAt === 'number' && Number.isFinite(d.savedAt) ? d.savedAt : Date.now(),
    };
    return { ok: true, kind: 'table', data: cleanTable };
  }
  return { ok: false, errorFa: 'نوع فایل مشخص نیست.' };
}

export function downloadJson(filename: string, payload: unknown): void {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
