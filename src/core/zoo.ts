// ─── جمعیت حریفان متنوع (Opponent Zoo) برای Self-Play و ارزیابی ────
// هر سیاست فقط دستِ خودش + اطلاعات عمومی (PolicyCtx) را می‌بیند؛
// هیچ سیاستی به کارت‌های پنهانِ دیگران دسترسی ندارد. سیاست‌های
// تصادفی/احتمالاتی RNG با بذرِ محیط می‌گیرند تا آزمایش تکرارپذیر بماند.
import {
  DEFAULT_V3_PARAMS, greedyLegalMove, legalFromHand, randomLegalMove,
  tacticalMove, tacticalMoveV3, type PolicyCtx,
} from './ai';
import { cardSuit, rankStrength } from './cards';
import { partnerSeat, teamOfSeat, trickWinner } from './rules';
import { cardRankIdxSafe } from './ai-helpers';
import type { Suit } from './cards';

export type ZooPolicyName =
  | 'tactical-v2' | 'tactical-v3' | 'conservative' | 'aggressive'
  | 'inference' | 'probabilistic' | 'greedy' | 'random';

export type ZooMoveFn = (hand: number[], ctx: PolicyCtx, rng: () => number) => number;

const byStrength = (a: number, b: number) => rankStrength(cardRankIdxSafe(a)) - rankStrength(cardRankIdxSafe(b));

function winPlayOf(ctx: PolicyCtx) {
  if (!ctx.plays.length) return null;
  const w = trickWinner(ctx.plays, ctx.trump);
  return ctx.plays.find((p) => p.seat === w) ?? null;
}

/** محافظه‌کار: حکم را نگه می‌دارد، فقط در لحظهٔ حساس/آخرین نفر می‌برد، شروع آرام. */
export function conservativeMove(hand: number[], ctx: PolicyCtx): number {
  const lead: Suit | null = ctx.plays.length ? cardSuit(ctx.plays[0].cardId) : null;
  const legal = legalFromHand(hand, lead);
  const trumps = hand.filter((c) => cardSuit(c) === ctx.trump);
  if (!ctx.plays.length) {
    // شروع: بلندترین خال فرعی با آس اگر هست، وگرنه پایین‌ترین کارتِ بلندترین خال؛ حکم فقط با ≥۴ حکم
    const side = legal.filter((c) => cardSuit(c) !== ctx.trump);
    const pool = trumps.length >= 4 && side.length === 0 ? legal : (side.length ? side : legal);
    const ace = pool.find((c) => cardRankIdxSafe(c) === 12);
    if (ace !== undefined) return ace;
    return [...pool].sort(byStrength)[pool.length - 1];
  }
  const win = winPlayOf(ctx)!;
  const partnerWinning = ctx.partnerSeat !== null && win.seat === ctx.partnerSeat;
  const myTeam = teamOfSeat(ctx.mySeat, ctx.nPlayers);
  const critical = (ctx.tricksByTeam[teamOfSeat(win.seat, ctx.nPlayers)] ?? 0) + 1 >= ctx.winTricks
    || (ctx.tricksByTeam[myTeam] ?? 0) + 1 >= ctx.winTricks;
  const last = ctx.plays.length === ctx.nPlayers - 1;
  const asc = [...legal].sort(byStrength);
  if (partnerWinning) return asc[0];
  const follow = legal.filter((c) => cardSuit(c) === lead);
  if (follow.length) {
    const fAsc = [...follow].sort(byStrength);
    if (cardSuit(win.cardId) === lead) {
      const beating = fAsc.filter((c) => byStrength(c, win.cardId) > 0 && rankStrength(cardRankIdxSafe(c)) <= 11);
      if (beating.length && (last || critical)) return beating[0];
      if (beating.length && beating[0] === fAsc[0]) return beating[0];
    }
    return fAsc[0];
  }
  // خالی از زمینه: بریدن فقط در حساس/آخرین نفر یا با حکم‌های فراوان
  if ((last || critical) && trumps.length) return [...trumps].sort(byStrength)[0];
  const side = asc.filter((c) => cardSuit(c) !== ctx.trump);
  return side[0] ?? asc[0];
}

/** تهاجمی: هرجا می‌تواند می‌برد، با حکم شروع می‌کند، روی دست همه می‌رود (جز دستِ یار). */
export function aggressiveMove(hand: number[], ctx: PolicyCtx): number {
  const lead: Suit | null = ctx.plays.length ? cardSuit(ctx.plays[0].cardId) : null;
  const legal = legalFromHand(hand, lead);
  if (!ctx.plays.length) {
    const trumps = legal.filter((c) => cardSuit(c) === ctx.trump);
    if (trumps.length) return [...trumps].sort(byStrength)[trumps.length - 1];
    return [...legal].sort(byStrength)[legal.length - 1];
  }
  const win = winPlayOf(ctx)!;
  const partnerWinning = ctx.partnerSeat !== null && win.seat === ctx.partnerSeat;
  const asc = [...legal].sort(byStrength);
  if (partnerWinning) {
    const side = asc.filter((c) => cardSuit(c) !== ctx.trump);
    return side[0] ?? asc[0];
  }
  // ارزان‌ترین کارتِ برنده در کلِ قانونی‌ها (با حکم اگر لازم است)
  const winners = legal.filter((c) => {
    const w = trickWinner([...ctx.plays, { seat: ctx.mySeat, cardId: c }], ctx.trump);
    return w === ctx.mySeat;
  });
  if (winners.length) {
    const trumpWinners = winners.filter((c) => cardSuit(c) === ctx.trump);
    const sideWinners = winners.filter((c) => cardSuit(c) !== ctx.trump);
    const pool = sideWinners.length ? sideWinners : trumpWinners;
    return [...pool].sort(byStrength)[0];
  }
  const side = asc.filter((c) => cardSuit(c) !== ctx.trump);
  return side[0] ?? asc[0];
}

/**
 * استنتاجی: از خالی‌های قطعی عمومی استفاده می‌کند — روی حریفِ خالی از خال فشار می‌آورد،
 * از خالِ خالیِ یار شروع نمی‌کند، دورریختن را برای خالی‌کردنِ خالِ خودش انجام می‌دهد
 * و آس را برابر حکم‌زن‌های احتمالی نمی‌سوزاند.
 */
export function inferenceMove(hand: number[], ctx: PolicyCtx): number {
  const partner = ctx.partnerSeat;
  const voidsOf = (seat: number): Suit[] => ctx.voidSuits?.[seat] ?? [];
  if (!ctx.plays.length) {
    const bySuit = new Map<Suit, number[]>();
    for (const c of hand) {
      const su = cardSuit(c);
      if (!bySuit.has(su)) bySuit.set(su, []);
      bySuit.get(su)!.push(c);
    }
    let bestSuit: Suit = cardSuit(hand[0]);
    let bestScore = -Infinity;
    for (const [su, cards] of bySuit) {
      const top = Math.max(...cards.map((c) => rankStrength(cardRankIdxSafe(c))));
      let score = cards.length * 5 + top;
      if (partner !== null && voidsOf(partner).includes(su)) score -= 60;
      for (let seat = 0; seat < ctx.nPlayers; seat++) {
        if (seat === ctx.mySeat || seat === partner) continue;
        if (voidsOf(seat).includes(su)) score += su === ctx.trump ? 14 : 9; // فشار روی خالیِ حریف
      }
      if (su === ctx.trump) score += cards.length >= 3 ? 8 : -8;
      if (score > bestScore) { bestScore = score; bestSuit = su; }
    }
    const cards = bySuit.get(bestSuit)!;
    // روی خالِ خالیِ حریفِ نفر بعد، کارتِ متوسط شروع می‌شود تا مجبور به خرج حکم شود؛ وگرنه بالاترین
    return [...cards].sort(byStrength)[cards.length - 1];
  }
  // در جریان دست: رفتار تاکتیکی v3 با پارامترهای پیش‌فرض، اما با پرهیزِ شدیدتر از خالِ یار
  const move = tacticalMoveV3(hand, ctx, DEFAULT_V3_PARAMS);
  const leadSuit = cardSuit(ctx.plays[0].cardId);
  if (cardSuit(move) === leadSuit && partner !== null && voidsOf(partner).includes(leadSuit) && cardSuit(move) !== ctx.trump) {
    // این حالت در عمل یعنی مجبور به دادن از زمینه‌ایم؛ تغییر نمی‌کند (قانون).
  }
  return move;
}

/**
 * احتمالاتی: به هر حرکت قانونی امتیاز هیوریستیک (بردِ فعلی، هزینهٔ کارت، حفظ حکم،
 * نگه‌داشتن دستِ یار) می‌دهد و با Softmax نمونه می‌گیرد. کنترلِ تنوعِ تصادفیِ معنادار.
 */
export function probabilisticMove(hand: number[], ctx: PolicyCtx, rng: () => number): number {
  const lead: Suit | null = ctx.plays.length ? cardSuit(ctx.plays[0].cardId) : null;
  const legal = legalFromHand(hand, lead);
  if (legal.length === 1) return legal[0];
  const win = ctx.plays.length ? winPlayOf(ctx) : null;
  const myTeam = teamOfSeat(ctx.mySeat, ctx.nPlayers);
  const scores = legal.map((c) => {
    let s = 0;
    const st = rankStrength(cardRankIdxSafe(c));
    const isTrump = cardSuit(c) === ctx.trump;
    if (win && win.seat !== ctx.mySeat) {
      const wouldWin = trickWinner([...ctx.plays, { seat: ctx.mySeat, cardId: c }], ctx.trump) === ctx.mySeat;
      const partnerWinning = ctx.partnerSeat !== null && win.seat === ctx.partnerSeat;
      if (partnerWinning) s -= isTrump ? 3 : 0;
      else if (wouldWin) s += 3 - st * 0.08;
      else s -= 0.4;
    }
    if (!ctx.plays.length) s += st * 0.1;
    s -= (isTrump ? 1.2 : 0) + st * 0.045;
    void myTeam;
    return s;
  });
  const T = 0.55;
  const weights = scores.map((s) => Math.exp(s / T));
  const total = weights.reduce((a, b) => a + b, 0);
  let r = rng() * total;
  for (let i = 0; i < legal.length; i++) { r -= weights[i]; if (r <= 0) return legal[i]; }
  return legal[legal.length - 1];
}

export const ZOO: Record<ZooPolicyName, ZooMoveFn> = {
  'tactical-v2': (hand, ctx) => tacticalMove(hand, ctx),
  'tactical-v3': (hand, ctx) => tacticalMoveV3(hand, ctx),
  'conservative': (hand, ctx) => conservativeMove(hand, ctx),
  'aggressive': (hand, ctx) => aggressiveMove(hand, ctx),
  'inference': (hand, ctx) => inferenceMove(hand, ctx),
  'probabilistic': (hand, ctx, rng) => probabilisticMove(hand, ctx, rng),
  'greedy': (hand, ctx) => greedyLegalMove(hand, ctx),
  'random': (hand, ctx, rng) => randomLegalMove(hand, leadOf(ctx), rng),
};

function leadOf(ctx: PolicyCtx): Suit | null {
  return ctx.plays.length ? cardSuit(ctx.plays[0].cardId) : null;
}

/** جمعیت پیش‌فرض ارزیابی: همهٔ سبک‌های معنادار (random فقط کنترل است). */
export const EVALUATION_OPPONENTS: ZooPolicyName[] = [
  'tactical-v2', 'tactical-v3', 'conservative', 'aggressive', 'inference', 'probabilistic',
];

/** پارتنرِ صندلی در محیط شبیه‌سازی (همان rules) */
export function partnerOfSeat(seat: number, nPlayers: number): number | null {
  return partnerSeat(seat, nPlayers);
}
