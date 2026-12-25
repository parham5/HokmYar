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

export async function loadActiveMatch(): Promise<MatchState | null> {
  const v = await idbGet('active-match');
  if (v && typeof v === 'object') return v as MatchState;
  try {
    const raw = localStorage.getItem(lsKey('active-match'));
    if (raw) return JSON.parse(raw) as MatchState;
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
    if (d.config.nPlayers < 3 || d.config.nDecks < 1) return { ok: false, errorFa: 'تنظیمات میز داخل فایل نامعتبر است.' };
    return { ok: true, kind: 'match', data: d };
  }
  if (f.kind === 'table') {
    const d = f.data as SavedTable;
    if (!d || typeof d.tableName !== 'string' || !d.config) return { ok: false, errorFa: 'ساختار فایل میز نامعتبر است.' };
    return { ok: true, kind: 'table', data: d };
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
