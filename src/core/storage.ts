// ─── ذخیرهٔ محلی: IndexedDB با جایگزین localStorage ──────────────────
import type { MatchState } from './engine';
import { teamOfSeat, trickWinner, validateTableConfig, type TableConfig } from './rules';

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

function isRecord(x: unknown): x is Record<string, unknown> {
  return !!x && typeof x === 'object' && !Array.isArray(x);
}

function validCard(x: unknown): x is number {
  return typeof x === 'number' && Number.isInteger(x) && x >= 0 && x < 52;
}

function handOrNull(x: unknown, nDecks: number): number[] | null {
  if (!Array.isArray(x) || !x.every(validCard)) return null;
  const counts = new Array(52).fill(0);
  for (const card of x) counts[card]++;
  return counts.every((n) => n <= nDecks) ? [...x] : null;
}

/** Validate history instead of passing a malformed nested object to the engine. */
function sanitizeTrick(
  raw: unknown,
  nPlayers: number,
  trump: number | null,
  completed: boolean,
): MatchState['tricks'][number] | null {
  if (!isRecord(raw) || !Array.isArray(raw.plays)) return null;
  // A completed trick has one play per seat; a current trick is still in
  // progress. Accepting a full/empty history here would make currentSeat and
  // replay disagree with the engine.
  if (completed ? raw.plays.length !== nPlayers : raw.plays.length < 1 || raw.plays.length >= nPlayers) return null;
  const plays: { seat: number; cardId: number; violation?: boolean }[] = [];
  const seen = new Set<number>();
  for (const value of raw.plays) {
    if (!isRecord(value) || !validCard(value.cardId)) return null;
    if (value.violation !== undefined && typeof value.violation !== 'boolean') return null;
    const seat = value.seat;
    if (typeof seat !== 'number' || !Number.isInteger(seat) || seat < 0 || seat >= nPlayers || seen.has(seat)) return null;
    seen.add(seat);
    plays.push({ seat, cardId: value.cardId, ...(value.violation === true ? { violation: true } : {}) });
  }
  const firstSeat = plays[0]?.seat;
  const leader = raw.leader === undefined ? firstSeat : raw.leader;
  if (typeof leader !== 'number' || !Number.isInteger(leader) || leader < 0 || leader >= nPlayers) return null;
  // The engine always records plays in seat order starting at the leader.
  // Rejecting a contradictory leader/order is safer than restoring a trick
  // whose next turn cannot be reconstructed.
  if (firstSeat !== undefined && leader !== firstSeat) return null;
  for (let i = 0; i < plays.length; i++) {
    if (plays[i].seat !== (leader + i) % nPlayers) return null;
  }
  // There is no meaningful trump suit when trump is null. In particular, do
  // not silently use suit 0 just to manufacture a winner for an old/broken
  // record; such a round cannot be resumed safely.
  if (plays.length > 0 && trump === null) return null;
  const winnerSeat = plays.length ? trickWinner(plays, trump as 0 | 1 | 2 | 3) : null;
  return { leader, plays, winnerSeat };
}

function sanitizeEvents(raw: unknown): MatchState['events'] {
  if (!Array.isArray(raw)) return [];
  const events: MatchState['events'] = [];
  for (const [index, value] of raw.entries()) {
    if (!isRecord(value) || typeof value.type !== 'string') continue;
    events.push({
      seq: intIn(value.seq, 1, 1000000, index + 1),
      type: value.type.slice(0, 100),
      payload: isRecord(value.payload) ? value.payload : {},
      at: typeof value.at === 'number' && Number.isFinite(value.at) ? value.at : 0,
    });
  }
  return events;
}

function sanitizeTrickTally(raw: unknown, teamCount: number, handSize: number): number[] | null {
  if (!Array.isArray(raw) || raw.length !== teamCount) return null;
  const out: number[] = [];
  for (const value of raw) {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0 || value > handSize) return null;
    out.push(value);
  }
  return out;
}

function sanitizeRoundResult(
  raw: unknown, teamCount: number, tricksByTeam: number[],
): MatchState['roundResult'] {
  if (!isRecord(raw)) return null;
  const kind = raw.kind === 'win' || raw.kind === 'draw' ? raw.kind : null;
  if (!kind) return null;
  const isDraw = kind === 'draw';
  const winningTeam = !isDraw && typeof raw.winningTeam === 'number'
    && Number.isInteger(raw.winningTeam) && raw.winningTeam >= 0 && raw.winningTeam < teamCount
    ? raw.winningTeam : null;
  if (!isDraw && winningTeam === null) return null;
  const pointsKind = !isDraw && (raw.pointsKind === 'normal' || raw.pointsKind === 'kat' || raw.pointsKind === 'hakimKat')
    ? raw.pointsKind : null;
  return {
    kind,
    winningTeam,
    points: isDraw ? 0 : intIn(raw.points, 0, 100000, 0),
    pointsKind,
    reasonFa: typeof raw.reasonFa === 'string' ? raw.reasonFa.slice(0, 500) : '',
    tricksByTeam: [...tricksByTeam],
  };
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
  if (!cfg || typeof cfg !== 'object' || !isRecord(cfg.rules)) return null;
  if (typeof cfg.nPlayers !== 'number' || !Number.isInteger(cfg.nPlayers)
    || typeof cfg.nDecks !== 'number' || !Number.isInteger(cfg.nDecks)) return null;
  const nPlayers = cfg.nPlayers;
  const nDecks = cfg.nDecks;
  // Match the UI's resource boundary; imported files must not be able to
  // request an unbounded deal or player array.
  if (nPlayers < 3 || nPlayers > 500 || nDecks < 1 || nDecks > 50 || nPlayers > 52 * nDecks) return null;
  const rules = cfg.rules;
  const num = (x: unknown, fb: number): number => (typeof x === 'number' && Number.isFinite(x) ? x : fb);
  const teamCount = nPlayers % 2 === 0 ? nPlayers / 2 : nPlayers;
  const ruleInt = (key: string, fallback: number, min: number, max: number): number | null => {
    const value = rules[key];
    if (value === undefined) return fallback;
    return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max ? value : null;
  };
  const targetScore = ruleInt('targetScore', 3, 1, 20);
  const normalPoints = ruleInt('normalPoints', 1, 0, 10);
  const katPoints = ruleInt('katPoints', 2, 0, 10);
  const hakimKatPoints = ruleInt('hakimKatPoints', 3, 0, 10);
  const initialCount = ruleInt('initialCount', 5, 1, 52);
  if ([targetScore, normalPoints, katPoints, hakimKatPoints, initialCount].some((value) => value === null)) return null;
  let winTricksOverride: number | null = null;
  if (rules.winTricksOverride !== undefined && rules.winTricksOverride !== null) {
    winTricksOverride = ruleInt('winTricksOverride', 1, 1, 52);
    if (winTricksOverride === null) return null;
  }
  for (const key of ['allowDehlokam', 'specialScoreSingleTrick']) {
    if (rules[key] !== undefined && typeof rules[key] !== 'boolean') return null;
  }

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

  const handSize = Math.floor((52 * nDecks) / nPlayers);
  const practiceRaw = isRecord(d.practice) ? d.practice : null;
  let practice: MatchState['practice'] = null;
  if (practiceRaw) {
    if (!Array.isArray(practiceRaw.hands) || practiceRaw.hands.length !== nPlayers) return null;
    const hands: number[][] = [];
    for (const value of practiceRaw.hands) {
      const hand = handOrNull(value, nDecks);
      if (!hand || hand.length > handSize) return null;
      hands.push(hand);
    }
    practice = {
      seed: num(practiceRaw.seed, 1) | 0,
      hands,
      educational: practiceRaw.educational === true,
      botSmart: practiceRaw.botSmart === true,
    };
  }

  const trump = d.trump === 0 || d.trump === 1 || d.trump === 2 || d.trump === 3 ? d.trump : null;
  const tricks: MatchState['tricks'] = [];
  const hasTrickHistory = Array.isArray(d.tricks) && d.tricks.length > 0;
  if (d.tricks !== undefined && d.tricks !== null && !Array.isArray(d.tricks)) return null;
  for (const value of (Array.isArray(d.tricks) ? d.tricks : [])) {
    const trick = sanitizeTrick(value, nPlayers, trump, true);
    if (!trick) return null;
    tricks.push(trick);
  }
  let currentTrick: MatchState['currentTrick'] = null;
  if (d.currentTrick !== undefined && d.currentTrick !== null) {
    currentTrick = sanitizeTrick(d.currentTrick, nPlayers, trump, false);
    if (!currentTrick) return null;
  }

  // Older saves could contain only the public tally. Preserve that tally when
  // there is no trick history, but derive it from validated tricks whenever
  // history exists so a contradictory serialized counter cannot change play.
  const hasSavedTally = d.tricksByTeam !== undefined && d.tricksByTeam !== null;
  const savedTally = hasSavedTally ? sanitizeTrickTally(d.tricksByTeam, teamCount, handSize) : null;
  if (hasSavedTally && !savedTally) return null;
  let tricksByTeam: number[];
  if (!hasTrickHistory && savedTally) {
    tricksByTeam = savedTally;
  } else {
    tricksByTeam = new Array(teamCount).fill(0) as number[];
    for (const trick of tricks) {
      if (trick.winnerSeat !== null) tricksByTeam[teamOfSeat(trick.winnerSeat, nPlayers)]++;
    }
  }

  const config: TableConfig = {
    nPlayers,
    nDecks,
    rules: {
      targetScore: targetScore!,
      normalPoints: normalPoints!,
      katPoints: katPoints!,
      hakimKatPoints: hakimKatPoints!,
      initialCount: initialCount!,
      allowDehlokam: rules.allowDehlokam !== false,
      specialScoreSingleTrick: rules.specialScoreSingleTrick !== false,
      winTricksOverride,
    },
  };
  // Never silently rewrite the rules of a saved match. An impossible
  // configuration is unrecoverable, rather than a different valid game.
  if (validateTableConfig(config) !== null) return null;

  let roundResult: MatchState['roundResult'] = null;
  if (d.roundResult !== undefined && d.roundResult !== null) {
    roundResult = sanitizeRoundResult(d.roundResult, teamCount, tricksByTeam);
    if (!roundResult) return null;
  }
  const events = sanitizeEvents(d.events);
  let phase = typeof d.phase === 'string' && PHASES.has(d.phase) ? (d.phase as MatchState['phase']) : 'discard-registration';
  // A serialized result is authoritative about the round being over; do not
  // leave a restored match in a playable phase with a stale result attached.
  if (roundResult && phase !== 'round-ended' && phase !== 'match-ended') phase = 'round-ended';
  // Derive the terminal winner from the score, rather than trusting a nullable
  // or contradictory matchWinnerTeam. The engine uses the first team to reach
  // the target, so this also preserves its tie behavior.
  const scoreWinner = scores.findIndex((score) => score >= config.rules.targetScore);
  const matchWinnerTeam = scoreWinner >= 0 ? scoreWinner : null;
  if (matchWinnerTeam !== null) phase = 'match-ended';
  else if (phase === 'match-ended') phase = 'round-ended';

  return {
    version: 1,
    tableId: typeof d.tableId === 'string' && d.tableId ? d.tableId.slice(0, 80) : 'imported',
    tableName: typeof d.tableName === 'string' && d.tableName.trim() ? d.tableName.trim().slice(0, 60) : 'میز حکم',
    config,
    players,
    userSeat: intIn(d.userSeat, 0, nPlayers - 1, 0),
    scores,
    phase,
    roundNumber: intIn(d.roundNumber, 1, 100000, 1),
    hakimSeat: intIn(d.hakimSeat, 0, nPlayers - 1, 0),
    nextHakimSeat: typeof d.nextHakimSeat === 'number' ? intIn(d.nextHakimSeat, 0, nPlayers - 1, 0) : null,
    trump,
    dealAttempt: intIn(d.dealAttempt, 1, 100000, 1),
    discardsKnown: counts52(d.discardsKnown, nDecks),
    userHand: handOrNull(d.userHand, nDecks),
    userInitialCards: handOrNull(d.userInitialCards, nDecks),
    knownOthers,
    tricks,
    currentTrick,
    tricksByTeam,
    roundResult,
    matchWinnerTeam,
    events,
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

function cleanTableList(raw: unknown): SavedTable[] {
  if (!Array.isArray(raw)) return [];
  const tables: SavedTable[] = [];
  for (const value of raw) {
    const result = validateImport({ app: 'hokmyar', version: 1, kind: 'table', data: value });
    if (result.ok && result.kind === 'table') tables.push(result.data);
  }
  return tables;
}

export async function listTables(): Promise<SavedTable[]> {
  const v = await idbGet('tables');
  if (Array.isArray(v)) return cleanTableList(v);
  try {
    const raw = localStorage.getItem(lsKey('tables'));
    if (raw) return cleanTableList(JSON.parse(raw) as unknown);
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

export type ImportResult =
  | { ok: true; kind: 'match'; data: MatchState }
  | { ok: true; kind: 'table'; data: SavedTable }
  | { ok: false; errorFa: string };

export function validateImport(raw: unknown): ImportResult {
  if (!raw || typeof raw !== 'object') return { ok: false, errorFa: 'این فایل یک فایل حکم‌یار نیست.' };
  const f = raw as Partial<ExportFile>;
  if (f.app !== 'hokmyar' || f.version !== 1) return { ok: false, errorFa: 'نسخهٔ این فایل با نسخهٔ برنامه سازگار نیست.' };
  if (f.kind === 'match') {
    const d = f.data as MatchState;
    if (!d || d.version !== 1 || !Array.isArray(d.players) || !d.config || !Array.isArray(d.events))
      return { ok: false, errorFa: 'ساختار فایل مسابقه نامعتبر است.' };
    if (d.events.some((event) => !isRecord(event) || typeof event.type !== 'string' || !isRecord(event.payload)))
      return { ok: false, errorFa: 'رخدادهای فایل مسابقه نامعتبر است.' };
    const cfg = d.config;
    if (!Number.isInteger(cfg.nPlayers) || cfg.nPlayers < 3 || cfg.nPlayers > 500
      || !Number.isInteger(cfg.nDecks) || cfg.nDecks < 1 || cfg.nDecks > 50 || cfg.nPlayers > 52 * cfg.nDecks)
      return { ok: false, errorFa: 'تنظیمات میز داخل فایل نامعتبر است.' };
    if (d.players.length !== cfg.nPlayers || d.players.some((p, i) => !p || p.seat !== i || typeof p.name !== 'string'))
      return { ok: false, errorFa: 'فهرست بازیکنان فایل با تنظیمات میز سازگار نیست.' };
    if (!Number.isInteger(d.userSeat) || d.userSeat < 0 || d.userSeat >= cfg.nPlayers)
      return { ok: false, errorFa: 'صندلی کاربر در فایل نامعتبر است.' };
    if (d.phase !== undefined && (typeof d.phase !== 'string' || !PHASES.has(d.phase)))
      return { ok: false, errorFa: 'مرحلهٔ مسابقه در فایل نامعتبر است.' };
    if (d.hakimSeat !== undefined && (!Number.isInteger(d.hakimSeat) || d.hakimSeat < 0 || d.hakimSeat >= cfg.nPlayers))
      return { ok: false, errorFa: 'صندلی حاکم در فایل نامعتبر است.' };
    if (d.nextHakimSeat !== undefined && d.nextHakimSeat !== null
      && (!Number.isInteger(d.nextHakimSeat) || d.nextHakimSeat < 0 || d.nextHakimSeat >= cfg.nPlayers))
      return { ok: false, errorFa: 'صندلی حاکم بعدی در فایل نامعتبر است.' };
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
    if (!Number.isInteger(cfg.nPlayers) || !Number.isInteger(cfg.nDecks)) return { ok: false, errorFa: 'تنظیمات میز فایل نامعتبر است.' };
    const nPlayers = cfg.nPlayers as number;
    const nDecks = cfg.nDecks as number;
    if (nPlayers < 3 || nPlayers > 500 || nDecks < 1 || nDecks > 50 || nPlayers > 52 * nDecks)
      return { ok: false, errorFa: 'تنظیمات میز فایل نامعتبر است.' };
    if (!cfg.rules || typeof cfg.rules !== 'object') return { ok: false, errorFa: 'قواعد میز فایل نامعتبر است.' };
    if (validateTableConfig(d.config as TableConfig) !== null) return { ok: false, errorFa: 'قواعد میز فایل نامعتبر است.' };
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
