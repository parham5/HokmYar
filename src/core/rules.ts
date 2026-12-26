// ─── قوانین قطعی خانواده و تنظیمات قابل تغییر پیش از شروع ──────────
import { cardSuit, rankStrength, type Suit } from './cards';

export interface RulesConfig {
  /** امتیاز هدف مسابقه (پیش‌فرض ۳) */
  targetScore: number;
  /** امتیاز برد عادی */
  normalPoints: number;
  /** امتیاز کت (برد تیم حاکم با صفرِ همهٔ دیگران) */
  katPoints: number;
  /** امتیاز حاکم‌کتی (برد تیم غیرحاکم با صفرِ همهٔ دیگران) */
  hakimKatPoints: number;
  /** تعداد کارت اولیهٔ دید حاکم F (پیش‌فرض ۵) */
  initialCount: number;
  /** فعال بودن درخواست پخش مجدد (ده‌لو کم) */
  allowDehlokam: boolean;
  /** اگر فقط یک دست ممکن است (H=1)، امتیاز ویژهٔ کت برقرار باشد یا نه (پیش‌فرض خانواده: بله) */
  specialScoreSingleTrick: boolean;
  /** حد نصاب برد دور؛ null یعنی floor(H/2)+1 */
  winTricksOverride: number | null;
}

export const DEFAULT_RULES: RulesConfig = {
  targetScore: 3,
  normalPoints: 1,
  katPoints: 2,
  hakimKatPoints: 3,
  initialCount: 5,
  allowDehlokam: true,
  specialScoreSingleTrick: true,
  winTricksOverride: null,
};

export interface TableConfig {
  nPlayers: number;
  nDecks: number;
  rules: RulesConfig;
}

export interface DerivedTable {
  totalCards: number; // 52*D
  handSize: number; // H
  discards: number; // R
  winTricks: number; // W
  initialCount: number; // F
  teamCount: number;
}

export function validateTableConfig(cfg: TableConfig): string | null {
  if (!cfg || typeof cfg !== 'object') return 'تنظیمات میز نامعتبر است.';
  const { nPlayers, nDecks, rules } = cfg;
  if (!rules || typeof rules !== 'object' || Array.isArray(rules)) return 'قواعد میز نامعتبر است.';
  if (!Number.isInteger(nPlayers) || nPlayers < 3) return 'تعداد نفرات باید حداقل ۳ نفر باشد.';
  if (!Number.isInteger(nDecks) || nDecks < 1) return 'تعداد دسته باید حداقل ۱ دسته باشد.';
  // Keep the public engine boundary consistent with the UI and import bounds;
  // otherwise a huge deck count can overflow derived sizes before allocation.
  if (nPlayers > 500 || nDecks > 50) return 'ابعاد میز از حد مجاز ذخیره و اجرا بزرگ‌تر است.';
  if (nPlayers > 52 * nDecks)
    return `با ${nDecks} دسته نمی‌توان ${nPlayers} نفر را کارت داد؛ برای هر نفر دست‌کم یک کارت لازم است (حداکثر ${52 * nDecks} نفر).`;
  const d = deriveTable(cfg);
  if (d.handSize < 1) return 'با این ترکیب حتی یک کارت هم به هر نفر نمی‌رسد.';
  const r = rules;
  if (!Number.isInteger(r.targetScore) || r.targetScore < 1 || r.targetScore > 20)
    return 'امتیاز هدف مسابقه باید عددی صحیح بین ۱ تا ۲۰ باشد.';
  for (const [k, v] of [
    ['امتیاز برد عادی', r.normalPoints],
    ['امتیاز کت', r.katPoints],
    ['امتیاز حاکم‌کتی', r.hakimKatPoints],
  ] as const) {
    if (!Number.isInteger(v) || v < 0 || v > 10) return `${k} باید عددی صحیح بین ۰ تا ۱۰ باشد.`;
  }
  if (typeof r.allowDehlokam !== 'boolean' || typeof r.specialScoreSingleTrick !== 'boolean')
    return 'گزینه‌های ده‌لو کم و امتیاز تک‌دست باید بولین باشند.';
  if (!Number.isInteger(r.initialCount) || r.initialCount < 1 || r.initialCount > d.handSize)
    return `تعداد کارت اولیه باید بین ۱ تا ${d.handSize} (سهم هر نفر) باشد.`;
  if (r.winTricksOverride !== null) {
    if (!Number.isInteger(r.winTricksOverride) || r.winTricksOverride < 1 || r.winTricksOverride > d.handSize)
      return `حد نصاب برد دور باید عددی صحیح بین ۱ تا ${d.handSize} باشد.`;
  }
  return null;
}

export function deriveTable(cfg: TableConfig): DerivedTable {
  const total = 52 * cfg.nDecks;
  const handSize = Math.floor(total / cfg.nPlayers);
  const discards = total % cfg.nPlayers;
  const winTricks = cfg.rules.winTricksOverride ?? Math.floor(handSize / 2) + 1;
  const initialCount = Math.min(cfg.rules.initialCount, handSize);
  const teamCount = cfg.nPlayers % 2 === 0 ? cfg.nPlayers / 2 : cfg.nPlayers;
  return { totalCards: total, handSize, discards, winTricks, initialCount, teamCount };
}

/** تیم صندلی: برای N زوج، روبه‌رو یار است؛ برای N فرد هر نفر تیم مستقل */
export function teamOfSeat(seat: number, nPlayers: number): number {
  if (nPlayers % 2 === 1) return seat;
  const half = nPlayers / 2;
  return seat % half;
}

export function partnerSeat(seat: number, nPlayers: number): number | null {
  if (nPlayers % 2 === 1) return null;
  return (seat + nPlayers / 2) % nPlayers;
}

/** نفر سمت راست در جهت بازی (ترتیب صندلی‌ها در جهت بازی ذخیره می‌شود) */
export function rightNeighbor(seat: number, nPlayers: number): number {
  return (seat + 1) % nPlayers;
}
/** نفر سمت چپ (پخش‌کننده) */
export function leftNeighbor(seat: number, nPlayers: number): number {
  return (seat - 1 + nPlayers) % nPlayers;
}

export interface PlayOnTable {
  seat: number;
  cardId: number;
}

/**
 * برندهٔ یک دست (دستِ ناتمام هم قابل محاسبه است).
 * بالاترین حکم اگر حکمی روی زمین باشد، وگرنه بالاترین کارت زمینه.
 * بین نسخه‌های هم‌قدرت اولین نسخه در ترتیب واقعی بازی می‌برد (مقایسهٔ اکید).
 */
export function trickWinner(plays: PlayOnTable[], trump: Suit): number | null {
  if (plays.length === 0) return null;
  const leadSuit = playSuitOf(plays[0].cardId);
  let best = plays[0];
  for (let i = 1; i < plays.length; i++) {
    const p = plays[i];
    const pSuit = playSuitOf(p.cardId);
    const bSuit = playSuitOf(best.cardId);
    const pTrump = pSuit === trump;
    const bTrump = bSuit === trump;
    if (pTrump && !bTrump) { best = p; continue; }
    if (!pTrump && bTrump) continue;
    // هر دو حکم یا هر دو غیرحکم
    if (pTrump && bTrump) {
      if (rankStrength(cardRankIdxOf(p.cardId)) > rankStrength(cardRankIdxOf(best.cardId))) best = p;
      continue;
    }
    // غیرحکم: فقط کارت زمینه می‌تواند برنده شود
    if (pSuit === leadSuit && bSuit === leadSuit) {
      if (rankStrength(cardRankIdxOf(p.cardId)) > rankStrength(cardRankIdxOf(best.cardId))) best = p;
    } else if (pSuit === leadSuit && bSuit !== leadSuit) {
      best = p;
    }
  }
  return best.seat;
}

function playSuitOf(cardId: number): Suit { return cardSuit(cardId); }
function cardRankIdxOf(cardId: number): number { return cardId % 13; }

/** ده‌لو کم: هیچ‌کدام از کارت‌های اولیه J/Q/K/A نیستند (هر تعداد ۱۰ مجاز است) */
export function isDehlokam(initialCards: number[]): boolean {
  return initialCards.every((c) => {
    const r = c % 13;
    return r <= 8; // 2..10
  });
}

export interface RoundResult {
  kind: 'win' | 'draw';
  winningTeam: number | null;
  /** امتیاز این دور برای تیم برنده */
  points: number;
  /** نوع برد: عادی | کت | حاکم‌کتی */
  pointsKind: 'normal' | 'kat' | 'hakimKat' | null;
  reasonFa: string;
}

/**
 * نتیجهٔ یک دور از روی تعداد دست‌های هر تیم.
 * tricksByTeam به ترتیب شمارهٔ تیم.
 */
export function evaluateRound(
  tricksByTeam: number[],
  hakimTeam: number,
  rules: RulesConfig,
  handSize: number,
): RoundResult {
  const max = Math.max(...tricksByTeam);
  const winners = tricksByTeam.map((t, i) => (t === max ? i : -1)).filter((i) => i >= 0);
  if (winners.length > 1) {
    return {
      kind: 'draw', winningTeam: null, points: 0, pointsKind: null,
      reasonFa: 'تساوی در رتبهٔ اول؛ امتیازی داده نمی‌شود و دور با همان حاکم تکرار می‌شود.',
    };
  }
  const wt = winners[0];
  const othersAllZero = tricksByTeam.every((t, i) => i === wt || t === 0);
  const singleTrickBlock = handSize === 1 && !rules.specialScoreSingleTrick;
  if (othersAllZero && !singleTrickBlock) {
    if (wt === hakimTeam) {
      return {
        kind: 'win', winningTeam: wt, points: rules.katPoints, pointsKind: 'kat',
        reasonFa: 'کت: تیم حاکم همهٔ دست‌ها را برد و همهٔ تیم‌های دیگر صفر ماندند.',
      };
    }
    return {
      kind: 'win', winningTeam: wt, points: rules.hakimKatPoints, pointsKind: 'hakimKat',
      reasonFa: 'حاکم‌کتی: تیم غیرحاکم همهٔ دست‌ها را برد و همهٔ تیم‌های دیگر صفر ماندند.',
    };
  }
  return {
    kind: 'win', winningTeam: wt, points: rules.normalPoints, pointsKind: 'normal',
    reasonFa: 'برد عادی دور.',
  };
}

/** حاکم بعدی: با برد تیم حاکم ثابت؛ در شکست، نفر سمت راست حاکم قبلی */
export function nextHakim(currentHakimSeat: number, winningTeam: number, hakimTeam: number, nPlayers: number): number {
  if (winningTeam === hakimTeam) return currentHakimSeat;
  return rightNeighbor(currentHakimSeat, nPlayers);
}
