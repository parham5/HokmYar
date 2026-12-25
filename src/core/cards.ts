// ─── کارت‌ها: ۵۲ نوع کارت، بدون جوکر ────────────────────────────────
// cardId = suit * 13 + rankIdx ، rankIdx: 0=2 ... 8=10, 9=J, 10=Q, 11=K, 12=A
// قدرت از ضعیف به قوی: 2..10,J,Q,K,A

export type Suit = 0 | 1 | 2 | 3; // 0 پیک, 1 دل, 2 خشت, 3 گشنیز
export const SUITS: Suit[] = [0, 1, 2, 3];

export const SUIT_NAMES_FA = ['پیک', 'دل', 'خشت', 'گشنیز'] as const;
export const SUIT_SYMBOLS = ['♠', '♥', '♦', '♣'] as const;

export const RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A'] as const;
export type RankIdx = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12;

export const RANK_NAMES_FA: Record<string, string> = {
  A: 'آس', K: 'شاه', Q: 'بی‌بی', J: 'سرباز',
  '10': '۱۰', '9': '۹', '8': '۸', '7': '۷', '6': '۶', '5': '۵', '4': '۴', '3': '۳', '2': '۲',
};

/** قدرت رتبه: ۲=۱ ... ۱۰=۹, J=۱۰, Q=۱۱, K=۱۲, A=۱۳ */
export function rankStrength(rankIdx: number): number {
  return rankIdx + 1;
}

export function cardSuit(cardId: number): Suit {
  return Math.floor(cardId / 13) as Suit;
}
export function cardRankIdx(cardId: number): number {
  return cardId % 13;
}
export function makeCard(suit: Suit, rankIdx: number): number {
  return suit * 13 + rankIdx;
}
export function isValidCardId(cardId: number): boolean {
  return Number.isInteger(cardId) && cardId >= 0 && cardId < 52;
}

/** نام کامل فارسی کارت، مثل «شاه دل» */
export function cardNameFa(cardId: number): string {
  return `${RANK_NAMES_FA[RANKS[cardRankIdx(cardId)]]} ${SUIT_NAMES_FA[cardSuit(cardId)]}`;
}

/** برچسب کوتاه روی کارت: «A♠» */
export function cardShortLabel(cardId: number): string {
  return `${RANKS[cardRankIdx(cardId)]}${SUIT_SYMBOLS[cardSuit(cardId)]}`;
}

/** رشتهٔ فارسی برای نام دسترس‌پذیر */
export function cardAriaFa(cardId: number, copiesLeft?: number): string {
  const base = cardNameFa(cardId);
  return copiesLeft === undefined ? base : `${base}، ${copiesLeft} نسخه باقی‌مانده`;
}

export function compareWithinSuit(a: number, b: number): number {
  return rankStrength(cardRankIdx(a)) - rankStrength(cardRankIdx(b));
}

/** شمارندهٔ نسخه‌های یک مجموعه کارت: آرایهٔ ۵۲تایی */
export function countCards(cards: Iterable<number>): number[] {
  const c = new Array<number>(52).fill(0);
  for (const id of cards) if (isValidCardId(id)) c[id]++;
  return c;
}

/** تبدیل شمارندهٔ نسخه‌ها به فهرست cardIdها */
export function expandCounts(counts: number[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < 52; i++) for (let k = 0; k < (counts[i] ?? 0); k++) out.push(i);
  return out;
}

/** اعداد فارسی */
export function toFaDigits(input: string | number): string {
  return String(input).replace(/[0-9]/g, (d) => '۰۱۲۳۴۵۶۷۸۹'[Number(d)]);
}
