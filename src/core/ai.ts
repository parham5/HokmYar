// ─── مغز حکم‌یار: استنتاج، نمونه‌گیری مقید، مونت‌کارو و حل پایان ────
// اصل طلایی: تحلیلگرِ کاربر فقط داده‌های قابل دسترس کاربر را می‌بیند.
// هر سیاستِ صندلی فقط دستِ خودش و اطلاعات عمومی را دارد.
import { cardSuit, rankStrength, toFaDigits, type Suit } from './cards';
const fa = toFaDigits;
import { cardRankIdxSafe, distinctSorted } from './ai-helpers';
import { deriveTable, evaluateRound, partnerSeat, teamOfSeat, trickWinner, type TableConfig } from './rules';
import type { MatchState } from './engine';
import { capacities, inferredDiscardCounts, leaderSeat, leadSuit, playedCounts, voidSuits } from './engine';
import { simulateToEndFast } from './sim-fast';
import { tacticalMoveFast, tacticalMoveV3Fast } from './tactical-fast';

export { mulberry32 } from './ai-helpers';
import { mulberry32, shuffleInPlace } from './ai-helpers';

// ─── نمای قابل مشاهدهٔ کاربر (ورودی تحلیلگر) ────────────────────────
export interface Observable {
  nPlayers: number;
  nDecks: number;
  handSize: number;
  winTricks: number;
  teamCount: number;
  userSeat: number;
  hakimSeat: number;
  trump: Suit;
  scores: number[];
  tricksByTeam: number[];
  rules: TableConfig['rules'];
  leader: number;
  leadSuit: Suit | null;
  currentPlays: { seat: number; cardId: number }[];
  tricksPlayed: number;
  userHand: number[];
  knownOthers: number[][];
  discardsKnown: number[];
  inferredDiscards: number[];
  voidSuits: Suit[][];
  capacities: number[];
  playedCounts: number[];
  /** همهٔ حرکت‌های این پخش به ترتیب واقعی (برای وزن‌دهی رفتاری؛ فقط اطلاعات عمومی) */
  history?: HistoryPlay[];
  /** برندهٔ هر دستِ کامل‌شده به ترتیب */
  trickWinners?: number[];
}

export function buildObservable(s: MatchState): Observable | null {
  if (s.phase !== 'playing' || s.trump === null || !s.userHand) return null;
  const d = deriveTable(s.config);
  const current = s.currentTrick;
  return {
    nPlayers: s.config.nPlayers,
    nDecks: s.config.nDecks,
    handSize: d.handSize,
    winTricks: d.winTricks,
    teamCount: d.teamCount,
    userSeat: s.userSeat,
    hakimSeat: s.hakimSeat,
    trump: s.trump,
    scores: [...s.scores],
    tricksByTeam: [...s.tricksByTeam],
    rules: structuredClone(s.config.rules),
    leader: leaderSeat(s),
    leadSuit: leadSuit(s),
    currentPlays: current ? current.plays.map((p) => ({ seat: p.seat, cardId: p.cardId })) : [],
    tricksPlayed: s.tricks.length,
    userHand: [...s.userHand],
    knownOthers: s.knownOthers.map((k) => [...k]),
    discardsKnown: [...s.discardsKnown],
    inferredDiscards: inferredDiscardCounts(s),
    voidSuits: voidSuits(s),
    capacities: capacities(s),
    playedCounts: playedCounts(s),
    history: buildHistory(s),
    trickWinners: s.tricks.map((tr) => tr.winnerSeat ?? -1),
  };
}

function buildHistory(s: MatchState): HistoryPlay[] {
  const out: HistoryPlay[] = [];
  const scan = (trick: { leader: number; plays: { seat: number; cardId: number }[] }, trickIndex: number) => {
    trick.plays.forEach((p, pi) => {
      out.push({
        seat: p.seat, cardId: p.cardId, leader: trick.leader, trickIndex,
        playsBefore: trick.plays.slice(0, pi).map((x) => ({ seat: x.seat, cardId: x.cardId })),
      });
    });
  };
  s.tricks.forEach((tr, i) => scan(tr, i));
  if (s.currentTrick) scan(s.currentTrick, s.tricks.length);
  return out;
}

// ─── زمینهٔ عمومی برای سیاست هر صندلی ──────────────────────────────
export interface PolicyCtx {
  trump: Suit;
  plays: { seat: number; cardId: number }[];
  leader: number;
  mySeat: number;
  partnerSeat: number | null;
  nPlayers: number;
  tricksByTeam: number[];
  scores: number[];
  hakimSeat: number;
  handSize: number;
  winTricks: number;
  /** خال‌های خالیِ قطعیِ عمومی به ازای هر صندلی (از بازیِ دیده‌شده) */
  voidSuits?: Suit[][];
  /** تعداد نسخه‌های حکم که تا این لحظه بازی شده‌اند (عمومی) */
  trumpPlayedCount?: number;
  /** کل نسخه‌های حکم در دسته‌ها */
  totalTrumpCopies?: number;
}

export interface HistoryPlay {
  seat: number;
  cardId: number;
  leader: number;
  trickIndex: number;
  playsBefore: { seat: number; cardId: number }[];
}

export function legalFromHand(hand: number[], lead: Suit | null): number[] {
  if (lead === null) return [...hand];
  const f = hand.filter((c) => cardSuit(c) === lead);
  return f.length ? f : [...hand];
}

function currentWinningPlay(plays: { seat: number; cardId: number }[], trump: Suit) {
  if (!plays.length) return null;
  const wSeat = trickWinner(plays, trump);
  const p = plays.find((x) => x.seat === wSeat);
  return p ? { seat: p.seat, cardId: p.cardId } : null;
}

/**
 * سیاست تاکتیکی صندلی: دست خودش + اطلاعات عمومی (زمین، خالی‌های قطعی،
 * حکم‌های بازی‌شده، امتیازها). از هیچ کارتِ نادیده‌ای استفاده نمی‌کند.
 */
export function tacticalMoveReference(hand: number[], ctx: PolicyCtx): number {
  const n = ctx.nPlayers;
  const lead: Suit | null = ctx.plays.length ? cardSuit(ctx.plays[0].cardId) : null;
  const legal = legalFromHand(hand, lead);
  const byStrength = (a: number, b: number) => rankStrength(cardRankIdxSafe(a)) - rankStrength(cardRankIdxSafe(b));
  const asc = [...legal].sort(byStrength);
  const voidsOf = (seat: number): Suit[] => ctx.voidSuits?.[seat] ?? [];
  const myTrumpCards = hand.filter((c) => cardSuit(c) === ctx.trump);
  const trumpUnseen = ctx.totalTrumpCopies !== undefined && ctx.trumpPlayedCount !== undefined
    ? Math.max(0, ctx.totalTrumpCopies - ctx.trumpPlayedCount - myTrumpCards.length + (lead === ctx.trump ? 0 : 0))
    : null;

  const chooseDiscard = (): number | null => {
    const side = asc.filter((c) => cardSuit(c) !== ctx.trump);
    if (!side.length) return null;
    // دور ریختن امن: از کوتاه‌ترین خالِ فرعی (ساختن خالی) با پایین‌ترین کارت؛ وگرنه پایین‌ترین کارت فرعی
    const suitLen = new Map<Suit, number>();
    for (const c of hand) suitLen.set(cardSuit(c), (suitLen.get(cardSuit(c)) ?? 0) + 1);
    const minLen = Math.min(...side.map((c) => suitLen.get(cardSuit(c)) ?? 99));
    const pool = minLen <= 2 ? side.filter((c) => (suitLen.get(cardSuit(c)) ?? 99) === minLen) : side;
    return [...pool].sort(byStrength)[0];
  };

  if (!ctx.plays.length) {
    // شروع دست
    const bySuit = new Map<Suit, number[]>();
    for (const c of hand) {
      const su = cardSuit(c);
      if (!bySuit.has(su)) bySuit.set(su, []);
      bySuit.get(su)!.push(c);
    }
    let bestSuit: Suit = cardSuit(asc[asc.length - 1]);
    let bestScore = -Infinity;
    for (const [su, cards] of bySuit) {
      const top = Math.max(...cards.map((c) => rankStrength(cardRankIdxSafe(c))));
      const hasAce = cards.some((c) => cardRankIdxSafe(c) === 12);
      let score = cards.length * 6 + top + (hasAce ? 8 : 0);
      if (cards.length >= 5) score += 4;
      if (su === ctx.trump) {
        score += myTrumpCards.length >= 3 ? 10 : myTrumpCards.length === 1 ? -6 : 0;
        if (top >= 12) score += 5;
      } else {
        if (ctx.partnerSeat !== null && voidsOf(ctx.partnerSeat).includes(su)) score -= 8 + cards.length * 5;
        let oppVoids = 0;
        for (let seat = 0; seat < n; seat++) {
          if (seat === ctx.mySeat || seat === ctx.partnerSeat) continue;
          if (voidsOf(seat).includes(su)) oppVoids++;
        }
        score -= oppVoids * 4;
      }
      if (score > bestScore) { bestScore = score; bestSuit = su; }
    }
    const suitCards = bySuit.get(bestSuit)!;
    return suitCards.reduce((a, b) => (byStrength(b, a) > 0 ? b : a));
  }

  const winPlay = currentWinningPlay(ctx.plays, ctx.trump)!;
  const winTeam = teamOfSeat(winPlay.seat, n);
  const myTeam = teamOfSeat(ctx.mySeat, n);
  const partnerWinning = ctx.partnerSeat !== null && winPlay.seat === ctx.partnerSeat;
  const lastToPlay = ctx.plays.length === n - 1;
  // این دست برای یکی از تیم‌ها «حیاتی» است اگر برنده‌اش به حد نصاب برسد
  const critical = (ctx.tricksByTeam[winTeam] ?? 0) + 1 >= ctx.winTricks
    || (ctx.tricksByTeam[myTeam] ?? 0) + 1 >= ctx.winTricks;

  const follow = legal.filter((c) => cardSuit(c) === lead);
  if (follow.length) {
    const fAsc = [...follow].sort(byStrength);
    if (partnerWinning) return fAsc[0];
    if (cardSuit(winPlay.cardId) === lead) {
      const beating = fAsc.filter((c) => byStrength(c, winPlay.cardId) > 0);
      if (beating.length) {
        const cheapest = beating[0];
        // هدر ندادن آس در برابر حکمِ احتمالیِ بازیکنان بعد (مگر حیاتی یا نفر آخریم)
        if (!lastToPlay && !critical && cardRankIdxSafe(cheapest) === 12 && trumpUnseen !== null && trumpUnseen >= 2) {
          return fAsc[0];
        }
        return cheapest;
      }
      return fAsc[0];
    }
    return fAsc[0];
  }

  // خالی از زمینه
  const trumps = asc.filter((c) => cardSuit(c) === ctx.trump);
  const discard = chooseDiscard();
  if (partnerWinning) return discard ?? trumps[0];
  if (trumps.length) {
    if (cardSuit(winPlay.cardId) === ctx.trump) {
      const beating = trumps.filter((c) => byStrength(c, winPlay.cardId) > 0);
      if (beating.length && (lastToPlay || critical || beating.length >= 2)) return beating[0];
      return discard ?? trumps[0];
    }
    // برنده غیرحکم است
    if (lastToPlay || critical) return trumps[0];
    if (myTrumpCards.length >= 3) return trumps[0];
    if (trumpUnseen !== null && trumpUnseen <= 1) return trumps[0];
    if (discard !== null && myTrumpCards.length === 1) return discard; // تک‌حکم را بی‌جهت خرج نکن
    return trumps[0];
  }
  return discard ?? asc[0];
}


// ─── سیاست تاکتیکی v3 (پارامتریک؛ قابل تنظیم با Self-Play/تکامل) ─────
// نسبت به v2: آگاهی از مسابقهٔ نزدیک (must-win-all)، تلاش برای کت،
// واگذاری ارزان به یارِ نفر بعد، پرهیز قوی از شروع خالِ خالیِ یار،
// و دورریختنِ کم‌هزینه‌تر. همهٔ پارامترها پیش‌فرض در DEFAULT_V3_PARAMS؛
// scripts/tune.ts آن‌ها را با مسابقه‌های جفت‌شده روی جمعیت حریفان تنظیم می‌کند.
export interface TacticalParams {
  leadLen: number;
  leadAce: number;
  leadTrumpMany: number;     // پاداش شروع با حکم وقتی حکم‌ها ≥۳ تا است
  leadTrumpOne: number;      // جریمهٔ شروع با حکم وقتی فقط یک حکم هست
  leadPartnerVoid: number;   // جریمهٔ شروع خالِ خالیِ قطعیِ یار
  leadOppVoid: number;       // به‌ازای هر حریفِ خالی از خال (می‌تواند منفی شود = پاداش فشار)
  leadMustWinAce: number;    // پاداش آس در must-win-all هنگام شروع
  trumpInMinCount: number;   // حداقل حکم برای بریدن (غیرحیاتی)
  overtrumpMinBeaters: number; // حداقل حکمِ برنده برای اوورترامپ روی حکمِ حریف (غیرحیاتی)
  aceSaveUnseen: number;     // آستانهٔ حکمِ نادیده برای نسوختن آسِ زمینه
  duckForPartnerAfter: number; // اگر ارزان‌ترین برنده از این قدرت بالاتر بود و یار بعد از من است، کم بده (۱۴ = خاموش)
  discardShortMaxLen: number;  // دورریختن از کوتاه‌ترین خال وقتی طولش ≤ این است
  discardHighPenalty: number;  // جریمهٔ دورریختن K/A از خال کوتاه
  katTrumpIn: number;        // ۱ = وقتی کت زنده است برای حفظ صفرِ حریفان حکم بزن/اوورترامپ کن
  leadTrumpHigh: number;     // ۱ = با حکمِ بالا شروع کن (کشیدن حکم‌ها)، ۰ = با پایین‌ترین حکم
}

export const DEFAULT_V3_PARAMS: TacticalParams = {
  // پارامترهای تنظیم‌شده با Self-Play تکاملی (scripts/tune.ts و docs/tuned-policy.json):
  // اعتبارسنجی held-out و ارزیابی نهایی با بذر جدا آن را بر v2 و v3-پیش‌فرض برتری داد.
  leadLen: 7.5,
  leadAce: 13,
  leadTrumpMany: 7.6,
  leadTrumpOne: 9.1,
  leadPartnerVoid: 23.8,
  leadOppVoid: 4,
  leadMustWinAce: 19.9,
  trumpInMinCount: 1,
  overtrumpMinBeaters: 1,
  aceSaveUnseen: 99,
  duckForPartnerAfter: 14,
  discardShortMaxLen: 2,
  discardHighPenalty: 6.7,
  katTrumpIn: 0,
  leadTrumpHigh: 1,
};

export function tacticalMoveV3Reference(hand: number[], ctx: PolicyCtx, P: TacticalParams = DEFAULT_V3_PARAMS): number {
  const n = ctx.nPlayers;
  const lead: Suit | null = ctx.plays.length ? cardSuit(ctx.plays[0].cardId) : null;
  const legal = legalFromHand(hand, lead);
  const byStrength = (a: number, b: number) => rankStrength(cardRankIdxSafe(a)) - rankStrength(cardRankIdxSafe(b));
  const asc = [...legal].sort(byStrength);
  const voidsOf = (seat: number): Suit[] => ctx.voidSuits?.[seat] ?? [];
  const myTrumpCards = hand.filter((c) => cardSuit(c) === ctx.trump);
  const trumpUnseen = ctx.totalTrumpCopies !== undefined && ctx.trumpPlayedCount !== undefined
    ? Math.max(0, ctx.totalTrumpCopies - ctx.trumpPlayedCount - myTrumpCards.length)
    : null;
  const myTeam = teamOfSeat(ctx.mySeat, n);
  const tricksDone = ctx.tricksByTeam.reduce((a, b) => a + b, 0);
  const tricksRemaining = Math.max(1, ctx.handSize - tricksDone);
  const myTeamTricks = ctx.tricksByTeam[myTeam] ?? 0;
  const mustWinAll = ctx.winTricks - myTeamTricks >= tricksRemaining;
  // کت زنده: تیم من دست برده و همهٔ تیم‌های دیگر صفرند (امتیاز اضافهٔ کت در خطر/فرصت است)
  const katAlive = myTeamTricks > 0 && ctx.tricksByTeam.every((t, ti) => ti === myTeam || t === 0);

  const chooseDiscard = (): number | null => {
    const side = asc.filter((c) => cardSuit(c) !== ctx.trump);
    if (!side.length) return null;
    const suitLen = new Map<Suit, number>();
    for (const c of hand) suitLen.set(cardSuit(c), (suitLen.get(cardSuit(c)) ?? 0) + 1);
    const minLen = Math.min(...side.map((c) => suitLen.get(cardSuit(c)) ?? 99));
    const pool = minLen <= P.discardShortMaxLen ? side.filter((c) => (suitLen.get(cardSuit(c)) ?? 99) === minLen) : side;
    // کمترین قدرت + جریمهٔ سوزاندن کارت‌های بزرگ از خال کوتاه
    return [...pool].sort((a, b) => {
      const cost = (c: number) => rankStrength(cardRankIdxSafe(c)) + (cardRankIdxSafe(c) >= 11 ? P.discardHighPenalty * (cardRankIdxSafe(c) - 10) : 0);
      return cost(a) - cost(b);
    })[0];
  };

  if (!ctx.plays.length) {
    const bySuit = new Map<Suit, number[]>();
    for (const c of hand) {
      const su = cardSuit(c);
      if (!bySuit.has(su)) bySuit.set(su, []);
      bySuit.get(su)!.push(c);
    }
    let bestSuit: Suit = cardSuit(asc[asc.length - 1]);
    let bestScore = -Infinity;
    for (const [su, cards] of bySuit) {
      const top = Math.max(...cards.map((c) => rankStrength(cardRankIdxSafe(c))));
      const hasAce = cards.some((c) => cardRankIdxSafe(c) === 12);
      const hasKing = cards.some((c) => cardRankIdxSafe(c) === 11);
      let score = cards.length * P.leadLen + top + (hasAce ? P.leadAce : 0) + (hasAce && hasKing ? 3 : 0);
      if (cards.length >= 5) score += 4;
      if (mustWinAll && hasAce) score += P.leadMustWinAce;
      if (su === ctx.trump) {
        if (myTrumpCards.length >= 3) score += P.leadTrumpMany;
        if (myTrumpCards.length === 1) score -= P.leadTrumpOne;
        if (top >= 12) score += 5;
      } else {
        if (ctx.partnerSeat !== null && voidsOf(ctx.partnerSeat).includes(su)) score -= P.leadPartnerVoid;
        let oppVoids = 0;
        for (let seat = 0; seat < n; seat++) {
          if (seat === ctx.mySeat || seat === ctx.partnerSeat) continue;
          if (voidsOf(seat).includes(su)) oppVoids++;
        }
        score += oppVoids * P.leadOppVoid;
      }
      if (score > bestScore) { bestScore = score; bestSuit = su; }
    }
    const suitCards = bySuit.get(bestSuit)!;
    if (bestSuit === ctx.trump && !P.leadTrumpHigh) {
      return [...suitCards].sort(byStrength)[0];
    }
    return suitCards.reduce((a, b) => (byStrength(b, a) > 0 ? b : a));
  }

  const winPlay = currentWinningPlay(ctx.plays, ctx.trump)!;
  const winTeam = teamOfSeat(winPlay.seat, n);
  const partnerWinning = ctx.partnerSeat !== null && winPlay.seat === ctx.partnerSeat;
  const lastToPlay = ctx.plays.length === n - 1;
  const critical = (ctx.tricksByTeam[winTeam] ?? 0) + 1 >= ctx.winTricks
    || myTeamTricks + 1 >= ctx.winTricks;
  const urgent = critical || mustWinAll || (P.katTrumpIn === 1 && katAlive);
  const playedSeats = new Set(ctx.plays.map((x) => x.seat));
  const partnerAfter = ctx.partnerSeat !== null && !playedSeats.has(ctx.partnerSeat);

  const follow = legal.filter((c) => cardSuit(c) === lead);
  if (follow.length) {
    const fAsc = [...follow].sort(byStrength);
    if (partnerWinning) return fAsc[0];
    if (cardSuit(winPlay.cardId) === lead) {
      const beating = fAsc.filter((c) => byStrength(c, winPlay.cardId) > 0);
      if (beating.length) {
        const cheapest = beating[0];
        // واگذاری به یارِ نفر بعد: اگر برندهٔ ارزانِ من کارت بزرگی است و یار بعد از من می‌تواند دست را بگیرد
        if (partnerAfter && !urgent && !lastToPlay
          && rankStrength(cardRankIdxSafe(cheapest)) >= P.duckForPartnerAfter) {
          return fAsc[0];
        }
        if (!lastToPlay && !critical && cardRankIdxSafe(cheapest) === 12 && trumpUnseen !== null && trumpUnseen >= P.aceSaveUnseen) {
          return fAsc[0];
        }
        return cheapest;
      }
      return fAsc[0];
    }
    return fAsc[0];
  }

  // خالی از زمینه
  const trumps = asc.filter((c) => cardSuit(c) === ctx.trump);
  const discard = chooseDiscard();
  if (partnerWinning) return discard ?? trumps[0];
  if (trumps.length) {
    if (cardSuit(winPlay.cardId) === ctx.trump) {
      const beating = trumps.filter((c) => byStrength(c, winPlay.cardId) > 0);
      if (beating.length && (urgent || lastToPlay || beating.length >= P.overtrumpMinBeaters)) return beating[0];
      return discard ?? trumps[0];
    }
    // برنده غیرحکم است
    if (urgent || lastToPlay) return trumps[0];
    if (myTrumpCards.length >= P.trumpInMinCount) return trumps[0];
    return discard ?? trumps[0];
  }
  return discard ?? asc[0];
}

// Public policy names now use the validated hot-path implementation.  The
// reference exports above remain available for parity tests and rollback.
export function tacticalMove(hand: number[], ctx: PolicyCtx): number {
  return tacticalMoveFast(hand, ctx);
}

export function tacticalMoveV3(hand: number[], ctx: PolicyCtx, P: TacticalParams = DEFAULT_V3_PARAMS): number {
  return tacticalMoveV3Fast(hand, ctx, P);
}

export function randomLegalMove(hand: number[], lead: Suit | null, rng: () => number): number {
  const legal = legalFromHand(hand, lead);
  return legal[Math.floor(rng() * legal.length)];
}

export function greedyLegalMove(hand: number[], ctx: PolicyCtx): number {
  const legal = legalFromHand(hand, ctx.plays.length ? cardSuit(ctx.plays[0].cardId) : null);
  return legal.reduce((a, b) => {
    const av = (cardSuit(a) === ctx.trump ? 100 : 0) + rankStrength(cardRankIdxSafe(a));
    const bv = (cardSuit(b) === ctx.trump ? 100 : 0) + rankStrength(cardRankIdxSafe(b));
    return bv > av ? b : a;
  });
}

export type BotPolicyName = 'random' | 'greedy' | 'tactical';

export function botMove(policy: BotPolicyName, hand: number[], ctx: PolicyCtx, rng: () => number): number {
  if (policy === 'random') return randomLegalMove(hand, ctx.plays.length ? cardSuit(ctx.plays[0].cardId) : null, rng);
  if (policy === 'greedy') return greedyLegalMove(hand, ctx);
  return tacticalMove(hand, ctx);
}

// ─── شبیه‌سازی ادامهٔ یک پخش تا پایان دور ───────────────────────────
export interface SimState {
  hands: number[][];
  plays: { seat: number; cardId: number }[];
  leader: number;
  tricksByTeam: number[];
  tricksPlayed: number;
  /** خالی‌های قطعیِ شناخته‌شده در طول شبیه‌سازی */
  voids?: Suit[][];
  /** نسخه‌های حکمِ بازی‌شده تا این لحظه در شبیه‌سازی */
  trumpPlayed?: number;
}

export interface SimMeta {
  teamCount: number;
  nDecks?: number;
  nPlayers: number;
  trump: Suit;
  handSize: number;
  winTricks: number;
  hakimSeat: number;
  userSeat: number;
  partnerOf: (seat: number) => number | null;
  scores: number[];
  rules: TableConfig['rules'];
}

export function metaFromObservable(o: Observable): SimMeta {
  return {
    teamCount: o.teamCount,
    nDecks: o.nDecks,
    nPlayers: o.nPlayers, trump: o.trump, handSize: o.handSize, winTricks: o.winTricks,
    hakimSeat: o.hakimSeat, userSeat: o.userSeat,
    partnerOf: (seat) => partnerSeat(seat, o.nPlayers),
    scores: o.scores, rules: o.rules,
  };
}

export function cloneSim(s: SimState): SimState {
  return {
    hands: s.hands.map((h) => [...h]),
    plays: s.plays.map((p) => ({ ...p })),
    leader: s.leader,
    tricksByTeam: [...s.tricksByTeam],
    tricksPlayed: s.tricksPlayed,
    voids: s.voids ? s.voids.map((v) => [...v]) : undefined,
    trumpPlayed: s.trumpPlayed ?? 0,
  };
}

export function roundFinished(tricksByTeam: number[], tricksPlayed: number, meta: SimMeta): boolean {
  return tricksPlayed >= meta.handSize || tricksByTeam.some((t) => t >= meta.winTricks);
}

/** نتیجهٔ نهایی دور از روی tricksByTeam (با قاعدهٔ رسیدن به W در میانه) */
export function finalRoundGains(tricksByTeam: number[], meta: SimMeta): { gains: number[]; winningTeam: number | null } {
  const hakimTeam = teamOfSeat(meta.hakimSeat, meta.nPlayers);
  const res = evaluateRound(tricksByTeam, hakimTeam, meta.rules, meta.handSize);
  const gains = new Array(meta.teamCount).fill(0);
  if (res.kind === 'win' && res.winningTeam !== null) gains[res.winningTeam] = res.points;
  return { gains, winningTeam: res.winningTeam };
}

type MoveChooser = (seat: number, hand: number[], ctx: PolicyCtx) => number;

export function simulateToEnd(sim: SimState, meta: SimMeta, choose: MoveChooser): number[] {
  const n = meta.nPlayers;
  if (!sim.voids) sim.voids = Array.from({ length: n }, () => []);
  if (sim.trumpPlayed === undefined) sim.trumpPlayed = 0;
  const totalTrumpCopies = (meta.nDecks ?? 1) * 13;
  // یک شیء ctx قابل‌استفادهٔ مجدد: سیاست در همان فراخوانی به‌صورت همزمان می‌خواندش
  const ctx: PolicyCtx = {
    trump: meta.trump, plays: sim.plays, leader: sim.leader, mySeat: sim.leader, partnerSeat: null,
    nPlayers: n, tricksByTeam: sim.tricksByTeam, scores: meta.scores,
    hakimSeat: meta.hakimSeat, handSize: meta.handSize, winTricks: meta.winTricks,
    voidSuits: sim.voids, trumpPlayedCount: sim.trumpPlayed, totalTrumpCopies,
  };
  let guard = 0;
  while (!roundFinished(sim.tricksByTeam, sim.tricksPlayed, meta) && guard++ < meta.handSize + 2) {
    const leader = sim.leader;
    const plays: { seat: number; cardId: number }[] = [...sim.plays];
    ctx.plays = plays;
    ctx.leader = leader;
    for (let off = 0; off < n; off++) {
      const seat = (leader + off) % n;
      if (plays.length > off && plays[off]?.seat === seat) continue;
      // ادامه از روی دستِ ناتمام: بازی‌های موجود را نگه می‌داریم
      if (plays.some((p) => p.seat === seat)) continue;
      ctx.mySeat = seat;
      ctx.partnerSeat = meta.partnerOf(seat);
      ctx.trumpPlayedCount = sim.trumpPlayed;
      const card = choose(seat, sim.hands[seat], ctx);
      const idx = sim.hands[seat].indexOf(card);
      if (idx >= 0) sim.hands[seat].splice(idx, 1);
      plays.push({ seat, cardId: card });
      if (cardSuit(card) === meta.trump) sim.trumpPlayed++;
      if (plays.length > 1) {
        const leadSuitNow = cardSuit(plays[0].cardId);
        if (cardSuit(card) !== leadSuitNow && !sim.voids[seat].includes(leadSuitNow)) sim.voids[seat].push(leadSuitNow);
      }
    }
    // plays ممکن است به ترتیب صندلی نباشد؛ برنده با ترتیب واقعیِ leader ساخته می‌شود
    const ordered: { seat: number; cardId: number }[] = [];
    for (let off = 0; off < n; off++) {
      const p = plays.find((x) => x.seat === (leader + off) % n);
      if (p) ordered.push(p);
    }
    const winner = trickWinner(ordered, meta.trump) ?? leader;
    sim.tricksByTeam[teamOfSeat(winner, n)]++;
    sim.tricksPlayed++;
    sim.plays = [];
    sim.leader = winner;
  }
  return sim.tricksByTeam;
}

// ─── نمونه‌گیری مقید جهان‌های پنهان (بدون نشت دست کامل به سیاست) ────
export interface World { hands: number[][] }

function knownListFor(seat: number, o: Observable): number[] {
  const out: number[] = [];
  const counts = o.knownOthers[seat] ?? [];
  for (let i = 0; i < 52; i++) for (let k = 0; k < (counts[i] ?? 0); k++) out.push(i);
  return out;
}

// استخر کارت‌های ناشناخته فقط به نمای ورودی وابسته است؛ در یک فراخوانی تحلیل
// همان نما بارها نمونه‌گیری می‌شود، پس نتیجه کش می‌شود (مصرف‌کننده کپی می‌گیرد).
const unknownPoolCache = new WeakMap<Observable, number[]>();

export function unknownPool(o: Observable): number[] {
  const hit = unknownPoolCache.get(o);
  if (hit) return hit;
  const pool: number[] = [];
  const mine = new Array(52).fill(0);
  for (const c of o.userHand) mine[c]++;
  for (let i = 0; i < 52; i++) {
    let known = 0;
    for (const k of o.knownOthers) known += k[i] ?? 0;
    const left = o.nDecks - o.playedCounts[i] - mine[i] - known - o.discardsKnown[i] - o.inferredDiscards[i];
    for (let k = 0; k < left; k++) pool.push(i);
  }
  unknownPoolCache.set(o, pool);
  return pool;
}

function violatesVoid(seat: number, cardId: number, o: Observable): boolean {
  return o.voidSuits[seat]?.includes(cardSuit(cardId)) ?? false;
}

/**
 * نمونه‌گیری یکنواختِ مشروط: جایگشت تصادفی کارت‌های ناشناخته روی جایگاه‌های خالی
 * و ردِ نمونه‌های ناسازگار با خالی‌های قطعی و ظرفیت‌ها (ردیابی رد/قبول).
 * در صورت شکست مکرر، ترمیم با جابه‌جایی انجام می‌شود.
 */
export function sampleWorld(o: Observable, rng: () => number): World | null {
  const n = o.nPlayers;
  const hands: number[][] = Array.from({ length: n }, () => []);
  hands[o.userSeat] = [...o.userHand];
  const unknownSlots: number[] = [];
  let unknownSlotCount = 0;
  for (let seat = 0; seat < n; seat++) {
    if (seat === o.userSeat) continue;
    const known = knownListFor(seat, o);
    hands[seat] = [...known];
    const free = Math.max(0, o.capacities[seat] - known.length);
    unknownSlotCount += free;
    for (let i = 0; i < free; i++) unknownSlots.push(seat);
  }
  const pool = unknownPool(o);
  const discardSlots = Math.max(0, pool.length - unknownSlotCount);
  const slots: number[] = [...unknownSlots];
  for (let i = 0; i < discardSlots; i++) slots.push(-1);
  if (slots.length !== pool.length) return null; // ناسازگاری حسابداری؛ نباید درصد ساخت

  const shuffledPool = [...pool];
  for (let attempt = 0; attempt < 80; attempt++) {
    shuffleInPlace(shuffledPool, rng);
    const shuffledSlots = [...slots];
    shuffleInPlace(shuffledSlots, rng);
    let ok = true;
    const trial: number[][] = hands.map((h) => [...h]);
    for (let i = 0; i < shuffledPool.length; i++) {
      const seat = shuffledSlots[i];
      if (seat < 0) continue;
      if (violatesVoid(seat, shuffledPool[i], o)) { ok = false; break; }
      trial[seat].push(shuffledPool[i]);
    }
    if (ok) return { hands: trial };
  }
  // ترمیم با جابه‌جایی روی یک تخصیص تصادفی (ظرفیت‌ها و چندمجموعه حفظ می‌شوند)
  for (let attempt = 0; attempt < 12; attempt++) {
    shuffleInPlace(shuffledPool, rng);
    const shuffledSlots = [...slots];
    shuffleInPlace(shuffledSlots, rng);
    const trial: number[][] = hands.map((h) => [...h]);
    const discardPile: number[] = [];
    for (let i = 0; i < shuffledPool.length; i++) {
      const seat = shuffledSlots[i];
      if (seat < 0) discardPile.push(shuffledPool[i]);
      else trial[seat].push(shuffledPool[i]);
    }
    let ok = true;
    for (let iterRepair = 0; iterRepair < 400; iterRepair++) {
      let fixedAny = false;
      outer: for (let seat = 0; seat < n; seat++) {
        if (seat === o.userSeat) continue;
        for (let i = 0; i < trial[seat].length; i++) {
          const card = trial[seat][i];
          if (!violatesVoid(seat, card, o)) continue;
          // جابه‌جایی با یک صندلی دیگر یا انبار حذفیِ نامعلوم
          for (let donor = -1; donor < n; donor++) {
            if (donor === seat || donor === o.userSeat) continue;
            const donorHand = donor < 0 ? discardPile : trial[donor];
            for (let j = 0; j < donorHand.length; j++) {
              const dc = donorHand[j];
              if (!violatesVoid(seat, dc, o) && (donor < 0 || !violatesVoid(donor, card, o))) {
                donorHand[j] = card;
                trial[seat][i] = dc;
                fixedAny = true;
                break outer;
              }
            }
          }
          if (!fixedAny) { ok = false; break outer; }
        }
      }
      if (!fixedAny) break;
    }
    if (ok) {
      const stillBad = trial.some((h, seat) => seat !== o.userSeat && h.some((c) => violatesVoid(seat, c, o)));
      if (!stillBad) return { hands: trial };
    }
  }
  return null;
}

// ─── حل دقیق پایان‌بازی (اطلاعات کامل در یک جهانِ نمونه‌شده) ─────────
interface ExactState {
  hands: number[][];
  plays: { seat: number; cardId: number }[];
  leader: number;
  tricksByTeam: number[];
  tricksPlayed: number;
}

export function exactSolve(state: ExactState, meta: SimMeta, rootSeat: number, nodeLimit = 80000): number[] | null {
  const rootTeam = teamOfSeat(rootSeat, meta.nPlayers);
  const memo = new Map<string, number[]>();
  let nodes = 0;

  const utilityFor = (seat: number, finalTricks: number[]): number => {
    const hakimTeam = teamOfSeat(meta.hakimSeat, meta.nPlayers);
    const res = evaluateRound(finalTricks, hakimTeam, meta.rules, meta.handSize);
    const team = teamOfSeat(seat, meta.nPlayers);
    const myPoints = res.kind === 'win' && res.winningTeam === team ? res.points : 0;
    let oppPoints = 0;
    if (res.kind === 'win' && res.winningTeam !== null && res.winningTeam !== team) oppPoints = res.points;
    return myPoints * 100 - oppPoints * 100 + finalTricks[team];
  };

  const keyOf = (st: ExactState, turnSeat: number, turnOffset: number): string => {
    // ترتیب هر دست در این جست‌وجو همیشه زیرترتیبِ ترتیب اولیه است (removeOne)،
    // پس نیازی به مرتب‌سازی در کلید نیست و حالت‌های یکسان همان کلید را می‌گیرند.
    const handsKey = st.hands.map((h) => h.join(',')).join('|');
    const playsKey = st.plays.map((p) => `${p.seat}:${p.cardId}`).join(',');
    return `${handsKey}#${playsKey}#${st.leader}#${turnSeat}#${turnOffset}#${st.tricksByTeam.join(',')}`;
  };

  const search = (st: ExactState): number[] | null => {
    if (++nodes > nodeLimit) return null;
    if (roundFinished(st.tricksByTeam, st.tricksPlayed, meta)) return [...st.tricksByTeam];
    // نوبت و ترتیب
    const turnOffset = st.plays.length;
    const turnSeat = (st.leader + turnOffset) % meta.nPlayers;
    const key = keyOf(st, turnSeat, turnOffset);
    const hit = memo.get(key);
    if (hit) return hit;

    const hand = st.hands[turnSeat];
    const lead = st.plays.length ? cardSuit(st.plays[0].cardId) : null;
    const legal = distinctSorted(legalFromHand(hand, lead));
    let best: number[] | null = null;
    let bestU = -Infinity;
    for (const card of legal) {
      const next: ExactState = {
        hands: st.hands.map((h, i) => (i === turnSeat ? h.filter((c) => c !== card) : [...h])),
        plays: [...st.plays, { seat: turnSeat, cardId: card }],
        leader: st.leader,
        tricksByTeam: [...st.tricksByTeam],
        tricksPlayed: st.tricksPlayed,
      };
      // filter فقط یک نسخه را حذف می‌کند چون filter روی یک مقدار است؛ برای نسخه‌های تکراری باید یکی حذف شود:
      next.hands[turnSeat] = removeOne(hand, card);
      let result: number[] | null;
      if (next.plays.length === meta.nPlayers) {
        const winner = trickWinner(next.plays, meta.trump) ?? next.leader;
        next.tricksByTeam[teamOfSeat(winner, meta.nPlayers)]++;
        next.tricksPlayed++;
        next.plays = [];
        next.leader = winner;
        result = roundFinished(next.tricksByTeam, next.tricksPlayed, meta) ? [...next.tricksByTeam] : search(next);
      } else {
        result = search(next);
      }
      if (result === null) return null;
      const u = utilityFor(turnSeat, result);
      if (u > bestU) { bestU = u; best = result; }
    }
    if (best) memo.set(key, best);
    void rootTeam;
    return best;
  };

  try {
    return search(state);
  } catch {
    return null;
  }
}

function removeOne(hand: number[], card: number): number[] {
  const out = [...hand];
  const i = out.indexOf(card);
  if (i >= 0) out.splice(i, 1);
  return out;
}

// ─── ارزش مسابقه با برنامه‌ریزی پویا روی توزیع نتایج دور ────────────
/**
 * Serialise one simulated round without discarding other teams' gains.
 * The legacy two-team key is retained so the frozen PIMC path stays identical.
 */
export function matchOutcomeKey(gains: number[], ourTeam: number, oppTeam: number): string {
  if (gains.length <= 2) {
    const gUs = gains[ourTeam] ?? 0;
    const gOpp = oppTeam >= 0 ? (gains[oppTeam] ?? 0) : 0;
    return `${gUs}|${gOpp}`;
  }
  return `v1:${gains.join(',')}`;
}

function decodeOutcomeKey(key: string, teamCount: number, ourTeam: number, oppTeam: number): number[] | null {
  if (key.startsWith('v1:')) {
    const parts = key.slice(3).split(',');
    if (parts.length !== teamCount) return null;
    const gains = parts.map(Number);
    return gains.every((g) => Number.isFinite(g) && g >= 0) ? gains : null;
  }
  // Backwards compatibility for existing two-team reports and callers. For a
  // multi-team map this explicitly means that unlisted teams gained zero.
  const parts = key.split('|');
  if (parts.length !== 2) return null;
  const gUs = Number(parts[0]);
  const gOpp = Number(parts[1]);
  if (!Number.isFinite(gUs) || !Number.isFinite(gOpp) || gUs < 0 || gOpp < 0) return null;
  const gains = new Array(teamCount).fill(0) as number[];
  if (ourTeam >= 0 && ourTeam < teamCount) gains[ourTeam] = gUs;
  if (oppTeam >= 0 && oppTeam < teamCount) gains[oppTeam] = gOpp;
  return gains;
}

export function matchValueDP(
  scores: number[],
  ourTeam: number,
  oppTeam: number,
  target: number,
  outcomeDist: Map<string, number>, // legacy `${gainUs}|${gainOpp}`, or v1 full gains vector
): number {
  if (!Number.isFinite(target) || target <= 0) return 0.5;
  const teamCount = scores.length;
  const legacyTwoTeam = teamCount === 2
    && [...outcomeDist.keys()].every((key) => {
      if (key.startsWith('v1:')) return false;
      const parts = key.split('|');
      return parts.length === 2 && parts.every((part) => Number.isFinite(Number(part)) && Number(part) >= 0);
    })
    && [...outcomeDist.values()].every((p) => Number.isFinite(p) && p >= 0);
  if (legacyTwoTeam) {
    // Keep the original two-team arithmetic and traversal order unchanged.
    const total = [...outcomeDist.values()].reduce((a, b) => a + b, 0);
    if (total <= 0) return 0.5;
    const memo = new Map<string, number>();
    const solve = (a: number, b: number): number => {
      if (a >= target) return 1;
      if (b >= target) return 0;
      const k = `${a},${b}`;
      const hit = memo.get(k);
      if (hit !== undefined) return hit;
      let selfP = 0;
      let acc = 0;
      for (const [key, p] of outcomeDist) {
        const [g1, g2] = key.split('|').map(Number);
        const na = a + g1; const nb = b + g2;
        if (na === a && nb === b) { selfP += p / total; continue; }
        acc += (p / total) * solve(na, nb);
      }
      const denom = 1 - selfP;
      const v = denom > 1e-9 ? acc / denom : 0.5;
      memo.set(k, v);
      return v;
    };
    return solve(scores[ourTeam] ?? 0, scores[oppTeam] ?? 0);
  }

  if (teamCount === 0 || ourTeam < 0 || ourTeam >= teamCount) return 0.5;
  const outcomes: { gains: number[]; p: number }[] = [];
  let total = 0;
  for (const [key, p] of outcomeDist) {
    if (!Number.isFinite(p) || p <= 0) continue;
    const gains = decodeOutcomeKey(key, teamCount, ourTeam, oppTeam);
    if (!gains) continue;
    outcomes.push({ gains, p });
    total += p;
  }
  if (total <= 0) return 0.5;

  const initial = scores.map((score) => Number.isFinite(score) ? Math.max(0, score) : 0);
  const memo = new Map<string, number>();
  // A full score vector is exponential in the number of teams. Never let a
  // large table hang the UI; 0.5 is a neutral "unknown" for this pathological
  // case, which also makes the move-ranking margin collapse to the tactical
  // fallback instead of inventing a strength estimate.
  const MAX_MULTI_TEAM_STATES = 50000;
  const boundedMultiTeam = teamCount > 2;
  let visited = 0;
  let exhausted = false;
  const solve = (state: number[]): number => {
    if (state[ourTeam] >= target) return 1;
    if (state.some((score, team) => team !== ourTeam && score >= target)) return 0;
    if (exhausted) return 0.5;
    const key = state.join(',');
    const hit = memo.get(key);
    if (hit !== undefined) return hit;
    if (boundedMultiTeam && ++visited > MAX_MULTI_TEAM_STATES) { exhausted = true; return 0.5; }
    let selfP = 0;
    let acc = 0;
    for (const outcome of outcomes) {
      if (exhausted) return 0.5;
      const next = state.map((score, team) => score + outcome.gains[team]);
      const changed = next.some((score, team) => score !== state[team]);
      if (!changed) { selfP += outcome.p / total; continue; }
      acc += (outcome.p / total) * solve(next);
    }
    if (exhausted) return 0.5;
    const denom = 1 - selfP;
    const value = denom > 1e-9 ? acc / denom : 0.5;
    memo.set(key, value);
    return value;
  };
  const value = solve(initial);
  return exhausted ? 0.5 : value;
}

// ─── توصیهٔ حرکت ────────────────────────────────────────────────────
export interface MoveOption {
  cardId: number;
  matchValue: number;
  roundWinProb: number;
  expectedTeamTricks: number;
  samples: number;
}

export interface Recommendation {
  kind: 'single' | 'mc' | 'exact-endgame' | 'ismcts';
  options: MoveOption[];
  best: number | null;
  second: number | null;
  immediate: boolean;
  samples: number;
  elapsedMs: number;
  confidenceTier: 'بالا' | 'متوسط' | 'پایین';
  confidenceNoteFa: string;
  trumpRemainingExpected: number;
  trumpProbBySeat: number[]; // احتمال داشتن حداقل یک حکم باقی‌مانده نزد هر صندلی (از نمونه‌ها)
  explanationFa: string;
  reasonShortFa: string;
  riskFa: string;
}

export interface RecommendOptions {
  budgetMs: number;
  seed: number;
  useExactEndgame?: boolean;
  /** تعداد ثابت تکرار (برای تکرارپذیری آزمایش)؛ اگر باشد بودجهٔ زمانی نادیده گرفته می‌شود */
  fixedSamples?: number;
  /** وزن‌دهی رفتاری ذرات بر اساس حرکت‌های مشاهده‌شده (SIR دسته‌ای) */
  useBehaviorWeights?: boolean;
}

function cardCost(cardId: number, trump: Suit): number {
  const s = rankStrength(cardRankIdxSafe(cardId));
  return s + (cardSuit(cardId) === trump ? 20 : 0);
}

/**
 * وزن رفتاری یک جهان نمونه: سازگاریِ حرکت‌های دیده‌شده با سیاست تاکتیکیِ همان صندلی
 * روی دستِ بازسازی‌شده در لحظهٔ حرکت. فقط اطلاعات عمومی استفاده می‌شود.
 * حرکتِ منطبق وزن ۱، حرکتِ ناهمخوان وزن `mismatch` می‌گیرد (هیچ مشاهده‌ای صفر مطلق نمی‌شود،
 * مگر کارتِ مشاهده‌شده اصلاً در دست بازسازی‌شده نباشد که یعنی جهان ناممکن است).
 */
export function worldBehaviorWeight(o: Observable, world: World, mismatch = 0.3): number {
  const hist = o.history;
  if (!hist || hist.length === 0) return 1;
  const winners = o.trickWinners ?? [];
  // دستِ هر صندلی در پایان هر لحظه = دست فعلی نمونه + کارت‌هایی که از آن لحظه به بعد بازی کرده است
  let weight = 1;
  const voidsSoFar: Suit[][] = Array.from({ length: o.nPlayers }, () => []);
  let trumpPlayedSoFar = 0;
  for (let i = 0; i < hist.length; i++) {
    const h = hist[i];
    const handAt: number[] = [...world.hands[h.seat]];
    for (let j = i; j < hist.length; j++) {
      if (hist[j].seat === h.seat) handAt.push(hist[j].cardId);
    }
    if (!handAt.includes(h.cardId)) return 0;
    const tricksAt: number[] = new Array(o.teamCount).fill(0);
    for (let wIdx = 0; wIdx < h.trickIndex && wIdx < winners.length; wIdx++) {
      if (winners[wIdx] >= 0) tricksAt[teamOfSeat(winners[wIdx], o.nPlayers)]++;
    }
    const ctx: PolicyCtx = {
      trump: o.trump, plays: h.playsBefore, leader: h.leader, mySeat: h.seat,
      partnerSeat: partnerSeat(h.seat, o.nPlayers), nPlayers: o.nPlayers,
      tricksByTeam: tricksAt, scores: o.scores, hakimSeat: o.hakimSeat,
      handSize: o.handSize, winTricks: o.winTricks,
      voidSuits: voidsSoFar.map((v) => [...v]),
      trumpPlayedCount: trumpPlayedSoFar, totalTrumpCopies: o.nDecks * 13,
    };
    let predicted: number | null = null;
    try { predicted = tacticalMove(handAt, ctx); } catch { predicted = null; }
    if (predicted !== h.cardId) weight *= mismatch;
    if (weight < 1e-12) return weight;
    // به‌روزرسانی دانش عمومی بعد از این حرکت
    if (cardSuit(h.cardId) === o.trump) trumpPlayedSoFar++;
    if (h.playsBefore.length > 0) {
      const leadSuitAt = cardSuit(h.playsBefore[0].cardId);
      if (cardSuit(h.cardId) !== leadSuitAt && !voidsSoFar[h.seat].includes(leadSuitAt)) {
        voidsSoFar[h.seat].push(leadSuitAt);
      }
    }
  }
  return weight;
}

export function recommendMove(o: Observable, opts: RecommendOptions): Recommendation {
  const t0 = performance.now();
  const rng = mulberry32(opts.seed);
  const meta = metaFromObservable(o);
  const myTeam = teamOfSeat(o.userSeat, o.nPlayers);
  let oppTeam = -1; let oppBest = -1;
  o.scores.forEach((sc, tIdx) => { if (tIdx !== myTeam && sc > oppBest) { oppBest = sc; oppTeam = tIdx; } });

  const lead = o.leadSuit;
  const legalTypes = distinctSorted(legalFromHand(o.userHand, lead));
  const remainingTotal = o.capacities.reduce((a, b) => a + b, 0);

  if (legalTypes.length === 0) return emptyRec(o, t0, 'دست من خالی است.');
  if (legalTypes.length === 1) {
    const c = legalTypes[0];
    return {
      kind: 'single', options: [{ cardId: c, matchValue: 0.5, roundWinProb: 0.5, expectedTeamTricks: 0, samples: 0 }],
      best: c, second: null, immediate: true, samples: 0, elapsedMs: performance.now() - t0,
      confidenceTier: 'بالا', confidenceNoteFa: 'فقط یک حرکت قانونی وجود دارد.',
      trumpRemainingExpected: -1, trumpProbBySeat: [],
      explanationFa: 'فقط یک حرکت قانونی دارید؛ همان را بزنید.',
      reasonShortFa: 'تنها حرکت قانونی.', riskFa: '',
    };
  }

  const useExact = (opts.useExactEndgame ?? true) && remainingTotal <= 14;
  const useWeights = !!opts.useBehaviorWeights && (o.history?.length ?? 0) >= 3;
  const acc = new Map<number, { gains: Map<string, number>; roundWins: number; tricksSum: number; n: number }>();
  for (const c of legalTypes) acc.set(c, { gains: new Map(), roundWins: 0, tricksSum: 0, n: 0 });

  const trumpProbSum = new Array(o.nPlayers).fill(0);
  const trumpCopiesSum = { v: 0 };
  let worldsUsed = 0;

  const deadline = t0 + Math.max(30, opts.budgetMs);
  let iter = 0;
  const tactCtx: PolicyCtx = {
    trump: o.trump, plays: [...o.currentPlays], leader: o.leader, mySeat: o.userSeat,
    partnerSeat: partnerSeat(o.userSeat, o.nPlayers), nPlayers: o.nPlayers,
    tricksByTeam: [...o.tricksByTeam], scores: [...o.scores], hakimSeat: o.hakimSeat,
    handSize: o.handSize, winTricks: o.winTricks,
    voidSuits: o.voidSuits, trumpPlayedCount: o.playedCounts.reduce((a, c, i) => a + (cardSuit(i) === o.trump ? c : 0), 0),
    totalTrumpCopies: o.nDecks * 13,
  };
  const tacticalCard = tacticalMove(o.userHand, tactCtx);
  let phase2Candidates: number[] | null = null;
  const phase2At = (): boolean => {
    if (opts.fixedSamples) return worldsUsed >= Math.max(12, Math.floor(opts.fixedSamples * 0.5));
    return worldsUsed >= 16 && performance.now() > t0 + (deadline - t0) * 0.45;
  };

  const trumpPlayedBase = o.playedCounts.reduce((a, c, i) => a + (cardSuit(i) === o.trump ? c : 0), 0);

  const evaluateWorld = (world: World) => {
    worldsUsed++;
    let trumpCopies = 0;
    for (let seat = 0; seat < o.nPlayers; seat++) {
      if (seat === o.userSeat) continue;
      if (world.hands[seat].some((c) => cardSuit(c) === o.trump)) trumpProbSum[seat]++;
      trumpCopies += world.hands[seat].filter((c) => cardSuit(c) === o.trump).length;
    }
    trumpCopiesSum.v += trumpCopies;

    const candidatesNow = phase2Candidates ?? legalTypes;
    for (const cand of candidatesNow) {
      const voidsInit = o.voidSuits.map((v) => [...v]);
      if (o.leadSuit !== null && cardSuit(cand) !== o.leadSuit && !voidsInit[o.userSeat].includes(o.leadSuit)) {
        voidsInit[o.userSeat].push(o.leadSuit);
      }
      const sim: SimState = {
        hands: world.hands.map((h) => [...h]),
        plays: [...o.currentPlays],
        leader: o.leader,
        tricksByTeam: [...o.tricksByTeam],
        tricksPlayed: o.tricksPlayed,
        voids: voidsInit,
        trumpPlayed: trumpPlayedBase + (cardSuit(cand) === o.trump ? 1 : 0),
      };
      const idx = sim.hands[o.userSeat].indexOf(cand);
      if (idx < 0) continue;
      sim.hands[o.userSeat].splice(idx, 1);
      sim.plays.push({ seat: o.userSeat, cardId: cand });
      if (sim.plays.length === o.nPlayers) {
        const ordered = [...sim.plays].sort((a, b) => {
          const oa2 = (a.seat - o.leader + o.nPlayers) % o.nPlayers;
          const ob2 = (b.seat - o.leader + o.nPlayers) % o.nPlayers;
          return oa2 - ob2;
        });
        const winner = trickWinner(ordered, o.trump) ?? o.leader;
        sim.tricksByTeam[teamOfSeat(winner, o.nPlayers)]++;
        sim.tricksPlayed++;
        sim.plays = [];
        sim.leader = winner;
      }
      const finalTricks = useExact
        ? (exactSolve({ hands: sim.hands, plays: sim.plays, leader: sim.leader, tricksByTeam: sim.tricksByTeam, tricksPlayed: sim.tricksPlayed }, meta, o.userSeat) ?? simulateToEndFast(cloneSim(sim), meta, (seat, hand, ctx) => tacticalMove(hand, ctx)))
        : simulateToEndFast(sim, meta, (seat, hand, ctx) => tacticalMove(hand, ctx));

      const { gains, winningTeam } = finalRoundGains(finalTricks, meta);
      const rec = acc.get(cand)!;
      rec.n++;
      rec.tricksSum += finalTricks[myTeam] - o.tricksByTeam[myTeam];
      if (winningTeam === myTeam) rec.roundWins++;
      const gk = matchOutcomeKey(gains, myTeam, oppTeam);
      rec.gains.set(gk, (rec.gains.get(gk) ?? 0) + 1);
    }
  };

  const maybeEnterPhase2 = () => {
    if (phase2Candidates === null && phase2At()) {
      const scored = legalTypes.map((c) => {
        const r = acc.get(c)!;
        const mv = matchValueDP(o.scores, myTeam, oppTeam, o.rules.targetScore, r.gains);
        return { c, mv };
      }).sort((a, b) => b.mv - a.mv);
      const keep = new Set<number>(scored.slice(0, 3).map((x) => x.c));
      keep.add(tacticalCard);
      phase2Candidates = [...keep].filter((c) => legalTypes.includes(c));
    }
  };

  let nullStreak = 0;
  while (true) {
    if (opts.fixedSamples) { if (worldsUsed >= opts.fixedSamples) break; }
    else if (performance.now() >= deadline && worldsUsed >= 16) break;
    iter++;
    maybeEnterPhase2();
    if (useWeights) {
      // دسته‌ای: نمونه‌گیری چند جهان، وزن‌دهی رفتاری، بازنمونه‌گیری تناسبی (SIR)
      const BATCH = 12;
      const worlds: World[] = [];
      const weights: number[] = [];
      let guardBatch = 0;
      while (worlds.length < BATCH && guardBatch++ < BATCH * 3) {
        const w = sampleWorld(o, rng);
        if (!w) continue;
        worlds.push(w);
        weights.push(worldBehaviorWeight(o, w));
      }
      if (!worlds.length) { if (++nullStreak > 20) break; continue; }
      nullStreak = 0;
      const totalW = weights.reduce((a, b) => a + b, 0);
      const pickIdx = (): number => {
        if (totalW <= 0) return Math.floor(rng() * worlds.length);
        let r = rng() * totalW;
        for (let i = 0; i < weights.length; i++) { r -= weights[i]; if (r <= 0) return i; }
        return worlds.length - 1;
      };
      for (let k = 0; k < BATCH; k++) {
        if (opts.fixedSamples && worldsUsed >= opts.fixedSamples) break;
        evaluateWorld(worlds[pickIdx()]);
      }
    } else {
      const world = sampleWorld(o, rng);
      if (!world) { if (++nullStreak > 60) break; continue; }
      nullStreak = 0;
      evaluateWorld(world);
    }
    if (iter > 4000) break;
  }

  const options: MoveOption[] = [];
  for (const cand of legalTypes) {
    const rec = acc.get(cand)!;
    const mv = matchValueDP(o.scores, myTeam, oppTeam, o.rules.targetScore, rec.gains);
    options.push({
      cardId: cand,
      matchValue: mv,
      roundWinProb: rec.n ? rec.roundWins / rec.n : 0,
      expectedTeamTricks: rec.n ? rec.tricksSum / rec.n : 0,
      samples: rec.n,
    });
  }
  options.sort((a, b) => b.matchValue - a.matchValue || a.cardId - b.cardId);

  const best = options[0];
  const se = best.samples > 1 ? Math.sqrt(Math.max(0.0001, best.matchValue * (1 - best.matchValue)) / best.samples) : 0.5;
  const near = options.filter((op) => best.matchValue - op.matchValue <= Math.max(0.01, 0.5 * se));
  near.sort((a, b) => cardCost(a.cardId, o.trump) - cardCost(b.cardId, o.trump));
  const tacticalOpt = near.find((op) => op.cardId === tacticalCard);
  const chosen = tacticalOpt ?? near[0];
  const second = options.find((op) => op.cardId !== chosen.cardId) ?? null;

  const margin = best.matchValue - (options[1]?.matchValue ?? 0);
  const tier: Recommendation['confidenceTier'] = worldsUsed >= 150 && margin > 2 * se ? 'بالا' : worldsUsed >= 40 && margin > se ? 'متوسط' : 'پایین';

  const trumpProbBySeat = worldsUsed ? trumpProbSum.map((v) => v / worldsUsed) : [];
  const explanation = buildExplanation(o, chosen.cardId, best, second, worldsUsed, useExact);
  return {
    kind: useExact ? 'exact-endgame' : 'mc',
    options,
    best: chosen.cardId,
    second: second?.cardId ?? null,
    immediate: false,
    samples: worldsUsed,
    elapsedMs: performance.now() - t0,
    confidenceTier: tier,
    confidenceNoteFa: tier === 'بالا' ? 'اختلاف با گزینهٔ دوم از خطای نمونه‌گیری بیشتر است.'
      : tier === 'متوسط' ? 'برتری محدود است؛ گزینه‌های نزدیک هم‌سطح‌اند.'
      : 'نمونه‌ها کم یا اختلاف نزدیک است؛ با احتیاط نگاه کنید.',
    trumpRemainingExpected: worldsUsed ? trumpCopiesSum.v / worldsUsed : -1,
    trumpProbBySeat,
    explanationFa: explanation.text,
    reasonShortFa: explanation.short,
    riskFa: explanation.risk,
  };
}

function emptyVoids(n: number): Suit[][] {
  return Array.from({ length: n }, () => []);
}

function buildExplanation(
  o: Observable, cardId: number, best: MoveOption, second: MoveOption | null,
  samples: number, exact: boolean,
): { text: string; short: string; risk: string } {
  const suit = cardSuit(cardId);
  const isTrump = suit === o.trump;
  const winPlay = o.currentPlays.length ? (() => {
    const w = trickWinner(o.currentPlays, o.trump);
    return o.currentPlays.find((p) => p.seat === w) ?? null;
  })() : null;
  const partner = partnerSeat(o.userSeat, o.nPlayers);
  const partnerWinning = !!winPlay && partner !== null && winPlay.seat === partner;
  const parts: string[] = [];
  let short = '';
  let risk = '';
  if (o.leadSuit !== null && suit === o.leadSuit && isTrump) {
    short = 'حکمِ زمینه را با ارزان‌ترین کارتِ کافی ادامه می‌دهد.';
    parts.push('کارت از خال زمینه و حکم است؛ فقط وقتی کافی است که روی برندهٔ فعلی بنشیند.');
  } else if (isTrump && o.leadSuit !== null && suit !== o.leadSuit) {
    short = 'بریدن با ارزان‌ترین حکمِ کافی است.';
    parts.push('با خالی از زمینه، بریدن با پایین‌ترین حکمِ کافی انجام می‌شود تا حکم‌های بالاتر حفظ شوند.');
    risk = 'اگر بعد از شما حکمِ بالاتری باشد، این دست می‌رود؛ اما حکم‌های بزرگ‌تر هنوز در دست می‌مانند.';
  } else if (partnerWinning) {
    short = 'یار برنده است؛ کارت پایین داده می‌شود.';
    parts.push('یار فعلاً برندهٔ دست است، پس مصرف کارتِ قوی لازم نیست.');
  } else if (o.leadSuit !== null && suit === o.leadSuit) {
    short = 'از زمینه با کمترین هزینهٔ لازم بازی می‌شود.';
    parts.push('کارت زمینه است و تلاش می‌کند دست را نگه دارد یا ارزان از دست برود.');
  } else if (o.currentPlays.length === 0) {
    short = isTrump ? 'شروع با حکم برای کشیدن حکم‌های حریف.' : 'شروع از خال بلند برای گرفتن کنترل.';
    parts.push(isTrump
      ? 'با شروع حکم، حکم‌های حریفان کشیده می‌شوند؛ اگر حکم‌های شما کافی نباشند این کار می‌تواند خطرناک باشد.'
      : 'شروع از خال بلندِ خودی، کنترل دست‌های بعدی را بهتر نگه می‌دارد.');
  } else {
    short = 'کارتِ کم‌مصرف برای رد شدن از این دست.';
    parts.push('در این موقعیت کارتِ ارزشمند مصرف نمی‌شود.');
  }
  if (second) {
    const diff = Math.abs(best.matchValue - second.matchValue);
    if (diff < 0.03) risk += ' گزینهٔ دوم تقریباً هم‌سطح است؛ این انتخاب قطعی نیست.';
  }
  if (exact) parts.push('پایان بازی با جست‌وجوی دقیق روی نمونه‌های ممکن بررسی شده است (تخمین، نه اثبات).');
  else if (samples > 0) parts.push(`این برآورد از ${samples} نمونهٔ ممکن ساخته شده و احتمال برد مسابقه و دور جدا محاسبه می‌شوند.`);
  return { text: parts.join(' '), short, risk: risk.trim() };
}

function emptyRec(o: Observable, t0: number, msg: string): Recommendation {
  void o;
  return {
    kind: 'single', options: [], best: null, second: null, immediate: true, samples: 0,
    elapsedMs: performance.now() - t0, confidenceTier: 'پایین', confidenceNoteFa: msg,
    trumpRemainingExpected: -1, trumpProbBySeat: [], explanationFa: msg, reasonShortFa: msg, riskFa: msg,
  };
}

// ─── پیشنهاد حکم و ده‌لو کم ──────────────────────────────────────────
export interface TrumpAdviceOption { suit: Suit; expectedTricks: number; strengthScore: number }
export interface TrumpAdvice {
  options: TrumpAdviceOption[];
  best: Suit;
  samples: number;
  elapsedMs: number;
  redealExpectedTricks: number | null; // اگر ده‌لو کم مجاز باشد
  explanationFa: string;
}

export function suitStrengthScore(fCards: number[], suit: Suit): number {
  let score = 0;
  for (const c of fCards) {
    const st = rankStrength(cardRankIdxSafe(c));
    if (cardSuit(c) === suit) score += st * 2 + 6;
    else if (cardRankIdxSafe(c) === 12) score += 10;
    else if (cardRankIdxSafe(c) >= 10) score += 4;
  }
  return score;
}

export function adviseTrump(input: {
  fCards: number[];
  nPlayers: number;
  nDecks: number;
  handSize: number;
  winTricks: number;
  hakimSeat: number;
  userSeat: number;
  scores: number[];
  discardsKnown: number[];
  rules: TableConfig['rules'];
  budgetMs: number;
  seed: number;
  dehlokamEligible: boolean;
}): TrumpAdvice {
  const t0 = performance.now();
  const rng = mulberry32(input.seed);
  const d = deriveTable({ nPlayers: input.nPlayers, nDecks: input.nDecks, rules: input.rules });
  const metaBase = {
    teamCount: d.teamCount,
    nDecks: input.nDecks,
    nPlayers: input.nPlayers, handSize: input.handSize, winTricks: input.winTricks,
    hakimSeat: input.hakimSeat, userSeat: input.userSeat,
    partnerOf: (seat: number) => partnerSeat(seat, input.nPlayers),
    scores: input.scores, rules: input.rules,
  };
  const fCounts = new Array(52).fill(0);
  for (const c of input.fCards) fCounts[c]++;
  const pool: number[] = [];
  for (let i = 0; i < 52; i++) {
    const left = input.nDecks - input.discardsKnown[i] - fCounts[i];
    for (let k = 0; k < left; k++) pool.push(i);
  }
  const hakimTeam = teamOfSeat(input.hakimSeat, input.nPlayers);
  const acc = new Map<Suit, { tricks: number; n: number }>();
  for (const su of [0, 1, 2, 3] as Suit[]) acc.set(su, { tricks: 0, n: 0 });
  const redealAcc = { tricks: 0, n: 0 };

  const deadline = t0 + Math.max(40, input.budgetMs);
  let worlds = 0;
  const simulateWithTrump = (trump: Suit, hands: number[][]): number => {
    const meta: SimMeta = { ...metaBase, trump };
    const sim: SimState = {
      hands: hands.map((h) => [...h]), plays: [], leader: input.hakimSeat,
      tricksByTeam: new Array(d.teamCount).fill(0), tricksPlayed: 0,
      voids: emptyVoids(input.nPlayers), trumpPlayed: 0,
    };
    simulateToEndFast(sim, meta, (seat, hand, ctx) => tacticalMove(hand, ctx));
    return sim.tricksByTeam[hakimTeam];
  };

  while (performance.now() < deadline || worlds < 12) {
    worlds++;
    // نمونهٔ کامل پخش: F کارت ثابت، بقیه از مخزن
    const rem = [...pool];
    shuffleInPlace(rem, rng);
    const hands: number[][] = Array.from({ length: input.nPlayers }, () => [] as number[]);
    hands[input.userSeat] = [...input.fCards];
    let ptr = 0;
    const take = (seat: number, count: number) => {
      for (let i = 0; i < count && ptr < rem.length; i++) hands[seat].push(rem[ptr++]);
    };
    take(input.userSeat, input.handSize - input.fCards.length);
    for (let seat = 0; seat < input.nPlayers; seat++) {
      if (seat !== input.userSeat) take(seat, input.handSize);
    }
    for (const su of [0, 1, 2, 3] as Suit[]) {
      const tricks = simulateWithTrump(su, hands);
      const a = acc.get(su)!;
      a.tricks += tricks; a.n++;
    }
    if (input.dehlokamEligible && performance.now() < deadline) {
      // پخش مجدد: F تازه از کل مخزن فعال (کارت‌های نشان‌داده‌شده هم برمی‌گردند)
      const fullPool: number[] = [];
      for (let i = 0; i < 52; i++) {
        const left = input.nDecks - input.discardsKnown[i];
        for (let k = 0; k < left; k++) fullPool.push(i);
      }
      shuffleInPlace(fullPool, rng);
      const newF = fullPool.slice(0, input.fCards.length);
      let bestSuit: Suit = 0; let bs = -Infinity;
      for (const su of [0, 1, 2, 3] as Suit[]) {
        const sc = suitStrengthScore(newF, su);
        if (sc > bs) { bs = sc; bestSuit = su; }
      }
      const rest = fullPool.slice(input.fCards.length);
      shuffleInPlace(rest, rng);
      const hands2: number[][] = Array.from({ length: input.nPlayers }, () => [] as number[]);
      hands2[input.userSeat] = [...newF];
      let p2 = 0;
      const take2 = (seat: number, count: number) => { for (let i = 0; i < count && p2 < rest.length; i++) hands2[seat].push(rest[p2++]); };
      take2(input.userSeat, input.handSize - newF.length);
      for (let seat = 0; seat < input.nPlayers; seat++) if (seat !== input.userSeat) take2(seat, input.handSize);
      redealAcc.tricks += simulateWithTrump(bestSuit, hands2);
      redealAcc.n++;
    }
    if (worlds > 300) break;
  }

  const options: TrumpAdviceOption[] = ([0, 1, 2, 3] as Suit[]).map((su) => {
    const a = acc.get(su)!;
    return { suit: su, expectedTricks: a.n ? a.tricks / a.n : 0, strengthScore: suitStrengthScore(input.fCards, su) };
  }).sort((a, b) => b.expectedTricks - a.expectedTricks || b.strengthScore - a.strengthScore);

  return {
    options,
    best: options[0].suit,
    samples: worlds,
    elapsedMs: performance.now() - t0,
    redealExpectedTricks: redealAcc.n ? redealAcc.tricks / redealAcc.n : null,
    explanationFa: input.dehlokamEligible
      ? 'چهار خال با شبیه‌سازی پخش‌های ممکن مقایسه شدند. پخش مجدد فقط وقتی می‌ارزد که از نگه‌داشتن بهتر باشد؛ تصمیم نهایی با شماست.'
      : 'چهار خال با شبیه‌سازی پخش‌های ممکن مقایسه شدند؛ هر انتخابی می‌تواند حکم باشد حتی اگر آن خال را ندارید.',
  };
}

// ─── ISMCTS: جست‌وجوی مونت‌کارلو روی مجموعه‌های اطلاعاتی ─────────────
// ایده (Cowling et al.): درخت روی «اطلاعات قابل دسترسِ بازیکنِ در نوبت» ساخته می‌شود،
// نه روی وضعیت کاملِ پنهان. هر شبیه‌سازی یک جهانِ مقید از همان نمای کاربر نمونه می‌گیرد،
// سپس در درخت ISM انتخاب/گسترش انجام می‌شود و ادامه با سیاست تاکتیکیِ همان صندلی پخش می‌شود.
// گره‌های بازیکنِ ریشه در همهٔ جهان‌ها مشترک‌اند (دست خودش ثابت است) و ارزش حرکت‌های ریشه
// روی همین گره‌های مشترک تجمیع می‌شود؛ این دقیقاً همان چیزی است که در PIMC با Strategy Fusion
// از دست می‌رود. برندهٔ نهایی ریشه با همان توزیع تجربی نتایج دور و DP مسابقه انتخاب می‌شود.
export interface IsmctsOptions {
  budgetMs: number;
  seed: number;
  /** تعداد ثابت تکرار (تکرارپذیری آزمایش) */
  fixedIterations?: number;
  useBehaviorWeights?: boolean;
}

interface IsmNode {
  seatToMove: number;
  visits: number;
  /** مجموع پاداش از دید بازیکنی که وارد این گره شده است */
  valueSum: number;
  untried: number[];
  children: Map<number, IsmNode>;
}

export function ismctsRecommend(o: Observable, opts: IsmctsOptions): Recommendation {
  return ismctsCore(o, opts, true);
}

/** نسخهٔ قبلی با کلید رشته‌ای ده‌دهی (فقط برای مقایسهٔ تجربی A/B سرعت؛ پیش‌فرض نیست) */
export function ismctsRecommendLegacy(o: Observable, opts: IsmctsOptions): Recommendation {
  return ismctsCore(o, opts, false);
}

function ismctsCore(o: Observable, opts: IsmctsOptions, fastKey: boolean): Recommendation {
  const t0 = performance.now();
  const rng = mulberry32(opts.seed);
  const meta = metaFromObservable(o);
  const myTeam = teamOfSeat(o.userSeat, o.nPlayers);
  let oppTeam = -1; let oppBest = -1;
  o.scores.forEach((sc, tIdx) => { if (tIdx !== myTeam && sc > oppBest) { oppBest = sc; oppTeam = tIdx; } });
  const legalTypes = distinctSorted(legalFromHand(o.userHand, o.leadSuit));
  if (legalTypes.length <= 1) {
    return recommendMove(o, { budgetMs: 1, seed: opts.seed });
  }
  const scale = Math.max(1, o.rules.normalPoints, o.rules.katPoints, o.rules.hakimKatPoints);
  const rewardFor = (gains: number[], team: number): number => {
    let maxOther = 0;
    gains.forEach((g, tIdx) => { if (tIdx !== team && g > maxOther) maxOther = g; });
    return Math.min(1, Math.max(0, ((gains[team] ?? 0) - maxOther + scale) / (2 * scale)));
  };

  const acc = new Map<number, { gains: Map<string, number>; roundWins: number; tricksSum: number; n: number }>();
  for (const c of legalTypes) acc.set(c, { gains: new Map(), roundWins: 0, tricksSum: 0, n: 0 });
  const trumpProbSum = new Array(o.nPlayers).fill(0);
  const trumpCopiesSum = { v: 0 };

  const trumpPlayedBase = o.playedCounts.reduce((a, c, i) => a + (cardSuit(i) === o.trump ? c : 0), 0);
  const nodes = new Map<string, IsmNode>();
  let nodeCount = 0;
  const NODE_CAP = 40000;

  // کلید سریع: رشته‌ای از کد کاراکترها به‌جای اعداد ده‌دهیِ جداشده با کاما.
  // تزریقی است (برخورد ندارد): بخش‌ها با ۰ جدا می‌شوند و کد بازی‌ها (≥۶۵) از مقادیر شمارشی (≤۵۳) متمایزند؛
  // در نتیجهٔ درخت و مصرف RNG دقیقاً مانند کلید رشته‌ای است، فقط ساخت و هشِ کلید ارزان‌تر است.
  const infoKey = (sim: SimState, seat: number): string => {
    if (!fastKey) {
      const hand = sim.hands[seat];
      const plays = sim.plays.map((p) => `${p.seat}:${p.cardId}`).join(',');
      const voids = (sim.voids?.[seat] ?? []).join('.');
      return `${seat}|${hand.join(',')}|${sim.leader}|${plays}|${sim.tricksByTeam.join(',')}|${sim.tricksPlayed}|${voids}`;
    }
    const parts: number[] = [seat + 1];
    for (const c of sim.hands[seat]) parts.push(c + 1);
    parts.push(0, sim.leader + 1);
    for (const p of sim.plays) parts.push((p.seat + 1) * 64 + p.cardId + 1);
    parts.push(0);
    for (const t of sim.tricksByTeam) parts.push(t + 1);
    parts.push((sim.tricksPlayed ?? 0) + 1, 0);
    for (const v of sim.voids?.[seat] ?? []) parts.push(v + 1);
    return String.fromCharCode(...parts);
  };

  const getNode = (sim: SimState, seat: number): IsmNode => {
    const key = infoKey(sim, seat);
    const hit = nodes.get(key);
    if (hit) return hit;
    const node: IsmNode = {
      seatToMove: seat, visits: 0, valueSum: 0,
      untried: distinctSorted(legalFromHand(sim.hands[seat], sim.plays.length ? cardSuit(sim.plays[0].cardId) : null)),
      children: new Map(),
    };
    nodes.set(key, node);
    nodeCount++;
    return node;
  };

  const applyToSim = (sim: SimState, seat: number, card: number): void => {
    const idx = sim.hands[seat].indexOf(card);
    if (idx >= 0) sim.hands[seat].splice(idx, 1);
    sim.plays.push({ seat, cardId: card });
    if (cardSuit(card) === o.trump) sim.trumpPlayed = (sim.trumpPlayed ?? 0) + 1;
    if (sim.plays.length > 1) {
      const leadSuitNow = cardSuit(sim.plays[0].cardId);
      if (cardSuit(card) !== leadSuitNow && sim.voids && !sim.voids[seat].includes(leadSuitNow)) {
        sim.voids[seat].push(leadSuitNow);
      }
    }
    if (sim.plays.length === o.nPlayers) {
      const ordered = [...sim.plays].sort((a, b) => {
        const oa2 = (a.seat - sim.leader + o.nPlayers) % o.nPlayers;
        const ob2 = (b.seat - sim.leader + o.nPlayers) % o.nPlayers;
        return oa2 - ob2;
      });
      const winner = trickWinner(ordered, o.trump) ?? sim.leader;
      sim.tricksByTeam[teamOfSeat(winner, o.nPlayers)]++;
      sim.tricksPlayed++;
      sim.plays = [];
      sim.leader = winner;
    }
  };

  const seatToMoveOf = (sim: SimState): number => (sim.leader + sim.plays.length) % o.nPlayers;
  const deadline = t0 + Math.max(30, opts.budgetMs);
  let iterations = 0;
  let nullStreak = 0;

  while (true) {
    if (opts.fixedIterations) { if (iterations >= opts.fixedIterations) break; }
    else if (performance.now() >= deadline && iterations >= 24) break;
    if (iterations > 200000) break;

    let world = sampleWorld(o, rng);
    if (!world) { if (++nullStreak > 60) break; continue; }
    if (opts.useBehaviorWeights && (o.history?.length ?? 0) >= 3) {
      // SIR سبک: چند نامزد بساز و متناسب با وزن رفتاری یکی را نگه دار
      let bestW = worldBehaviorWeight(o, world);
      for (let k = 0; k < 3; k++) {
        const w2 = sampleWorld(o, rng);
        if (!w2) break;
        const wt = worldBehaviorWeight(o, w2);
        if (rng() * (bestW + wt) < wt) { world = w2; bestW = wt; }
      }
    }
    nullStreak = 0;
    iterations++;

    // آمار حکم‌ها از همین جهان
    let trumpCopies = 0;
    for (let seat = 0; seat < o.nPlayers; seat++) {
      if (seat === o.userSeat) continue;
      if (world.hands[seat].some((c) => cardSuit(c) === o.trump)) trumpProbSum[seat]++;
      trumpCopies += world.hands[seat].filter((c) => cardSuit(c) === o.trump).length;
    }
    trumpCopiesSum.v += trumpCopies;

    const sim: SimState = {
      hands: world.hands.map((h) => [...h].sort((a, b) => a - b)),
      plays: [...o.currentPlays],
      leader: o.leader,
      tricksByTeam: [...o.tricksByTeam],
      tricksPlayed: o.tricksPlayed,
      voids: o.voidSuits.map((v) => [...v]),
      trumpPlayed: trumpPlayedBase,
    };
    if (!sim.voids) sim.voids = Array.from({ length: o.nPlayers }, () => []);

    const path: { node: IsmNode; moverSeat: number }[] = [];
    let rootAction: number | null = null;
    let expanded = false;

    // فاز انتخاب در درخت ISM
    let depth = 0;
    while (!roundFinished(sim.tricksByTeam, sim.tricksPlayed, meta) && depth++ < 64) {
      const seat = seatToMoveOf(sim);
      if (nodeCount > NODE_CAP) break;
      const node = getNode(sim, seat);
      let action: number;
      if (node.untried.length) {
        const pickIdx = Math.floor(rng() * node.untried.length);
        action = node.untried.splice(pickIdx, 1)[0];
        applyToSim(sim, seat, action);
        let child: IsmNode | null = null;
        if (!roundFinished(sim.tricksByTeam, sim.tricksPlayed, meta)) {
          child = getNode(sim, seatToMoveOf(sim));
        }
        node.children.set(action, child ?? node);
        if (child) path.push({ node: child, moverSeat: seat });
        if (rootAction === null && seat === o.userSeat && depth <= 2) rootAction = action;
        expanded = true;
        break;
      }
      // UCB روی فرزندان
      let bestAction: number | null = null;
      let bestScore = -Infinity;
      const logVisits = Math.log(Math.max(1, node.visits));
      for (const [act, child] of node.children) {
        if (act === child.seatToMove) continue;
        const mean = child.visits ? child.valueSum / child.visits : 0.5;
        const bonus = 0.7 * Math.sqrt(logVisits / Math.max(1, child.visits));
        const sc = mean + bonus;
        if (sc > bestScore) { bestScore = sc; bestAction = act; }
      }
      if (bestAction === null) break;
      applyToSim(sim, seat, bestAction);
      const child = node.children.get(bestAction)!;
      if (child !== node) path.push({ node: child, moverSeat: seat });
      if (rootAction === null && seat === o.userSeat && depth <= 2) rootAction = bestAction;
    }
    void expanded;

    // ادامهٔ تاکتیکی در جهان نمونه‌شده (سیاست هر صندلی فقط دست خودش را می‌بیند)
    const finalTricks = simulateToEndFast(cloneSim(sim), meta, (seat, hand, ctx) => tacticalMove(hand, ctx));
    const { gains, winningTeam } = finalRoundGains(finalTricks, meta);

    // پس‌انتشار
    for (const step of path) {
      step.node.visits++;
      const team = teamOfSeat(step.moverSeat, o.nPlayers);
      step.node.valueSum += rewardFor(gains, team);
    }
    if (rootAction !== null) {
      const rec = acc.get(rootAction);
      if (rec) {
        rec.n++;
        rec.tricksSum += finalTricks[myTeam] - o.tricksByTeam[myTeam];
        if (winningTeam === myTeam) rec.roundWins++;
        const gk = matchOutcomeKey(gains, myTeam, oppTeam);
        rec.gains.set(gk, (rec.gains.get(gk) ?? 0) + 1);
      }
    }
  }

  const options: MoveOption[] = [];
  for (const cand of legalTypes) {
    const rec = acc.get(cand)!;
    const mv = rec.n ? matchValueDP(o.scores, myTeam, oppTeam, o.rules.targetScore, rec.gains) : -1;
    options.push({
      cardId: cand, matchValue: mv,
      roundWinProb: rec.n ? rec.roundWins / rec.n : 0,
      expectedTeamTricks: rec.n ? rec.tricksSum / rec.n : 0,
      samples: rec.n,
    });
  }
  // نامزدهای بی‌نمونه (بودجهٔ خیلی کم) با پشتوانهٔ تاکتیکی پر می‌شوند تا انتخاب کور نشود
  const tactCtx: PolicyCtx = {
    trump: o.trump, plays: [...o.currentPlays], leader: o.leader, mySeat: o.userSeat,
    partnerSeat: partnerSeat(o.userSeat, o.nPlayers), nPlayers: o.nPlayers,
    tricksByTeam: [...o.tricksByTeam], scores: [...o.scores], hakimSeat: o.hakimSeat,
    handSize: o.handSize, winTricks: o.winTricks, voidSuits: o.voidSuits,
    trumpPlayedCount: trumpPlayedBase, totalTrumpCopies: o.nDecks * 13,
  };
  const tacticalCard = tacticalMove(o.userHand, tactCtx);
  const sampled = options.filter((op) => op.samples > 0);
  const pool = sampled.length ? sampled : options;
  pool.sort((a, b) => b.matchValue - a.matchValue || a.cardId - b.cardId);
  const best = pool[0];
  const se = best.samples > 1 ? Math.sqrt(Math.max(0.0001, best.matchValue * (1 - best.matchValue)) / best.samples) : 0.5;
  const near = pool.filter((op) => best.matchValue - op.matchValue <= Math.max(0.01, 0.5 * se));
  near.sort((a, b) => cardCost(a.cardId, o.trump) - cardCost(b.cardId, o.trump));
  const chosen = near.find((op) => op.cardId === tacticalCard) ?? near[0];
  const second = pool.find((op) => op.cardId !== chosen.cardId) ?? null;
  const margin = best.matchValue - (pool[1]?.matchValue ?? 0);
  const tier: Recommendation['confidenceTier'] = iterations >= 400 && margin > 2 * se ? 'بالا' : iterations >= 80 && margin > se ? 'متوسط' : 'پایین';
  const explanation = buildExplanation(o, chosen.cardId, best, second, iterations, false);
  return {
    kind: 'ismcts',
    options,
    best: chosen.cardId,
    second: second?.cardId ?? null,
    immediate: false,
    samples: iterations,
    elapsedMs: performance.now() - t0,
    confidenceTier: tier,
    confidenceNoteFa: 'جست‌وجو روی مجموعه‌های اطلاعاتی انجام شده است؛ اعداد تخمین نمونه‌ای‌اند، نه قطعیت.',
    trumpRemainingExpected: iterations ? trumpCopiesSum.v / iterations : -1,
    trumpProbBySeat: iterations ? trumpProbSum.map((v) => v / iterations) : [],
    explanationFa: `${explanation.text} روش: ISMCTS روی ${fa(iterations)} شبیه‌سازی.`,
    reasonShortFa: explanation.short,
    riskFa: explanation.risk,
  };
}

// ─── PIMC نسخهٔ ۲ (آزمایشی؛ فقط با اثبات آماری پیش‌فرض می‌شود) ──────
// تفاوت با خط مبنا (recommendMove): ۱) رول‌اوت با سیاست v3 (قابل انتخاب)،
// ۲) تخصیص ترتیبی: فاز اولِ کوتاه برای همهٔ نامزدها، سپس تمرکز بودجه روی
// نامزدهای نزدیک به صدر، ۳) امتیاز رتبه‌بندی = ارزش مسابقه + ترکیبِ کوچکِ
// دست‌های موردانتظار تا در ناحیهٔ اشباعِ ارزش مسابقه هم تمایز باشد.
// fields خروجی (matchValue/roundWinProb) مثل خط مبنا خالص می‌مانند تا
// نمایش و کالیبراسیون دست نخورد؛ ترکیب فقط در انتخاب نهایی اثر دارد.
export interface RecommendV2Options {
  budgetMs: number;
  seed: number;
  useExactEndgame?: boolean;
  fixedSamples?: number;
  rollout?: 'v2' | 'v3';
  trickBlend?: number;
  exactThreshold?: number;
}

export function recommendMoveV2(o: Observable, opts: RecommendV2Options): Recommendation {
  const t0 = performance.now();
  const rng = mulberry32(opts.seed);
  const meta = metaFromObservable(o);
  const myTeam = teamOfSeat(o.userSeat, o.nPlayers);
  let oppTeam = -1; let oppBest = -1;
  o.scores.forEach((sc, tIdx) => { if (tIdx !== myTeam && sc > oppBest) { oppBest = sc; oppTeam = tIdx; } });

  const legalTypes = distinctSorted(legalFromHand(o.userHand, o.leadSuit));
  const remainingTotal = o.capacities.reduce((a, b) => a + b, 0);
  if (legalTypes.length === 0) return emptyRec(o, t0, 'دست من خالی است.');
  if (legalTypes.length === 1) {
    const c = legalTypes[0];
    return {
      kind: 'single', options: [{ cardId: c, matchValue: 0.5, roundWinProb: 0.5, expectedTeamTricks: 0, samples: 0 }],
      best: c, second: null, immediate: true, samples: 0, elapsedMs: performance.now() - t0,
      confidenceTier: 'بالا', confidenceNoteFa: 'فقط یک حرکت قانونی وجود دارد.',
      trumpRemainingExpected: -1, trumpProbBySeat: [],
      explanationFa: 'فقط یک حرکت قانونی دارید؛ همان را بزنید.',
      reasonShortFa: 'تنها حرکت قانونی.', riskFa: '',
    };
  }

  const rolloutMove = opts.rollout === 'v2'
    ? (hand: number[], ctx: PolicyCtx) => tacticalMove(hand, ctx)
    : (hand: number[], ctx: PolicyCtx) => tacticalMoveV3(hand, ctx);
  const useExact = (opts.useExactEndgame ?? true) && remainingTotal <= (opts.exactThreshold ?? 14);
  const blend = opts.trickBlend ?? 0.03;
  interface Acc { gains: Map<string, number>; roundWins: number; tricksSum: number; n: number }
  const acc = new Map<number, Acc>();
  for (const c of legalTypes) acc.set(c, { gains: new Map(), roundWins: 0, tricksSum: 0, n: 0 });
  const rankScoreOf = (a: Acc): number => {
    if (!a.n) return -Infinity;
    const mv = matchValueDP(o.scores, myTeam, oppTeam, o.rules.targetScore, a.gains);
    return mv + blend * (a.tricksSum / a.n);
  };

  const trumpProbSum = new Array(o.nPlayers).fill(0);
  const trumpCopiesSum = { v: 0 };
  let worldsUsed = 0;
  const deadline = t0 + Math.max(30, opts.budgetMs);
  const trumpPlayedBase = o.playedCounts.reduce((a, c, i) => a + (cardSuit(i) === o.trump ? c : 0), 0);
  const tactCtx: PolicyCtx = {
    trump: o.trump, plays: [...o.currentPlays], leader: o.leader, mySeat: o.userSeat,
    partnerSeat: partnerSeat(o.userSeat, o.nPlayers), nPlayers: o.nPlayers,
    tricksByTeam: [...o.tricksByTeam], scores: [...o.scores], hakimSeat: o.hakimSeat,
    handSize: o.handSize, winTricks: o.winTricks, voidSuits: o.voidSuits,
    trumpPlayedCount: trumpPlayedBase, totalTrumpCopies: o.nDecks * 13,
  };
  const tacticalCard = tacticalMove(o.userHand, tactCtx);

  let activeCandidates: number[] | null = null;
  const maybePrune = () => {
    if (activeCandidates !== null) return;
    const phase1Done = opts.fixedSamples
      ? worldsUsed >= Math.max(10, Math.floor(opts.fixedSamples * 0.35))
      : worldsUsed >= 12 && performance.now() > t0 + (deadline - t0) * 0.35;
    if (!phase1Done) return;
    const scored = legalTypes
      .map((c) => ({ c, s: rankScoreOf(acc.get(c)!), n: acc.get(c)!.n }))
      .filter((x) => x.n > 0)
      .sort((a, b) => b.s - a.s);
    if (!scored.length) return;
    const top = scored[0].s;
    const keep = new Set<number>(scored.slice(0, 4).map((x) => x.c));
    for (const x of scored) if (top - x.s <= 0.03) keep.add(x.c);
    keep.add(tacticalCard);
    activeCandidates = legalTypes.filter((c) => keep.has(c));
  };

  const evaluateWorld = (world: World) => {
    worldsUsed++;
    let trumpCopies = 0;
    for (let seat = 0; seat < o.nPlayers; seat++) {
      if (seat === o.userSeat) continue;
      if (world.hands[seat].some((c) => cardSuit(c) === o.trump)) trumpProbSum[seat]++;
      trumpCopies += world.hands[seat].filter((c) => cardSuit(c) === o.trump).length;
    }
    trumpCopiesSum.v += trumpCopies;
    const candidatesNow = activeCandidates ?? legalTypes;
    for (const cand of candidatesNow) {
      const voidsInit = o.voidSuits.map((v) => [...v]);
      if (o.leadSuit !== null && cardSuit(cand) !== o.leadSuit && !voidsInit[o.userSeat].includes(o.leadSuit)) {
        voidsInit[o.userSeat].push(o.leadSuit);
      }
      const sim: SimState = {
        hands: world.hands.map((h) => [...h]),
        plays: [...o.currentPlays],
        leader: o.leader,
        tricksByTeam: [...o.tricksByTeam],
        tricksPlayed: o.tricksPlayed,
        voids: voidsInit,
        trumpPlayed: trumpPlayedBase + (cardSuit(cand) === o.trump ? 1 : 0),
      };
      const idx = sim.hands[o.userSeat].indexOf(cand);
      if (idx < 0) continue;
      sim.hands[o.userSeat].splice(idx, 1);
      sim.plays.push({ seat: o.userSeat, cardId: cand });
      if (sim.plays.length === o.nPlayers) {
        const ordered = [...sim.plays].sort((a, b) => {
          const oa2 = (a.seat - o.leader + o.nPlayers) % o.nPlayers;
          const ob2 = (b.seat - o.leader + o.nPlayers) % o.nPlayers;
          return oa2 - ob2;
        });
        const winner = trickWinner(ordered, o.trump) ?? o.leader;
        sim.tricksByTeam[teamOfSeat(winner, o.nPlayers)]++;
        sim.tricksPlayed++;
        sim.plays = [];
        sim.leader = winner;
      }
      const finalTricks = useExact
        ? (exactSolve({ hands: sim.hands, plays: sim.plays, leader: sim.leader, tricksByTeam: sim.tricksByTeam, tricksPlayed: sim.tricksPlayed }, meta, o.userSeat) ?? simulateToEndFast(cloneSim(sim), meta, (seat, hand, ctx) => rolloutMove(hand, ctx)))
        : simulateToEndFast(sim, meta, (seat, hand, ctx) => rolloutMove(hand, ctx));
      const { gains, winningTeam } = finalRoundGains(finalTricks, meta);
      const rec = acc.get(cand)!;
      rec.n++;
      rec.tricksSum += finalTricks[myTeam] - o.tricksByTeam[myTeam];
      if (winningTeam === myTeam) rec.roundWins++;
      const gk = matchOutcomeKey(gains, myTeam, oppTeam);
      rec.gains.set(gk, (rec.gains.get(gk) ?? 0) + 1);
    }
  };

  let nullStreak = 0;
  let iter = 0;
  while (true) {
    if (opts.fixedSamples) { if (worldsUsed >= opts.fixedSamples) break; }
    else if (performance.now() >= deadline && worldsUsed >= 16) break;
    iter++;
    maybePrune();
    const world = sampleWorld(o, rng);
    if (!world) { if (++nullStreak > 60) break; continue; }
    nullStreak = 0;
    evaluateWorld(world);
    if (iter > 6000) break;
  }

  const options: MoveOption[] = [];
  const rankOf = new Map<number, number>();
  for (const cand of legalTypes) {
    const a = acc.get(cand)!;
    const mv = matchValueDP(o.scores, myTeam, oppTeam, o.rules.targetScore, a.gains);
    options.push({
      cardId: cand, matchValue: mv,
      roundWinProb: a.n ? a.roundWins / a.n : 0,
      expectedTeamTricks: a.n ? a.tricksSum / a.n : 0,
      samples: a.n,
    });
    rankOf.set(cand, rankScoreOf(a));
  }
  const byRank = [...options].sort((a, b) => (rankOf.get(b.cardId)! - rankOf.get(a.cardId)!) || a.cardId - b.cardId);
  const best = byRank[0];
  const se = best.samples > 1 ? Math.sqrt(Math.max(0.0001, best.matchValue * (1 - best.matchValue)) / best.samples) : 0.5;
  const near = byRank.filter((op) => (rankOf.get(best.cardId)! - rankOf.get(op.cardId)!) <= Math.max(0.01, 0.5 * se));
  near.sort((a, b) => cardCost(a.cardId, o.trump) - cardCost(b.cardId, o.trump));
  const chosen = near.find((op) => op.cardId === tacticalCard) ?? near[0];
  const second = byRank.find((op) => op.cardId !== chosen.cardId) ?? null;
  const margin = (rankOf.get(best.cardId)! - (rankOf.get(byRank[1]?.cardId ?? -1) ?? 0));
  const tier: Recommendation['confidenceTier'] = worldsUsed >= 150 && margin > 2 * se ? 'بالا' : worldsUsed >= 40 && margin > se ? 'متوسط' : 'پایین';
  const explanation = buildExplanation(o, chosen.cardId, best, second, worldsUsed, useExact);
  return {
    kind: useExact ? 'exact-endgame' : 'mc',
    options,
    best: chosen.cardId,
    second: second?.cardId ?? null,
    immediate: false,
    samples: worldsUsed,
    elapsedMs: performance.now() - t0,
    confidenceTier: tier,
    confidenceNoteFa: 'نسخهٔ آزمایشی PIMC2: رول‌اوت v3 و تخصیص ترتیبی بودجه؛ اعداد تخمین نمونه‌ای‌اند.',
    trumpRemainingExpected: worldsUsed ? trumpCopiesSum.v / worldsUsed : -1,
    trumpProbBySeat: worldsUsed ? trumpProbSum.map((v) => v / worldsUsed) : [],
    explanationFa: `${explanation.text} روش: PIMC2 روی ${fa(worldsUsed)} نمونه.`,
    reasonShortFa: explanation.short,
    riskFa: explanation.risk,
  };
}

// ─── پیشنهاد حکم v2: انتخاب با ارزش مسابقه (نه فقط میانگین دست) ─────
export function adviseTrumpV2(input: Parameters<typeof adviseTrump>[0]): TrumpAdvice {
  const t0 = performance.now();
  const rng = mulberry32(input.seed);
  const d = deriveTable({ nPlayers: input.nPlayers, nDecks: input.nDecks, rules: input.rules });
  const metaBase = {
    teamCount: d.teamCount, nDecks: input.nDecks, nPlayers: input.nPlayers,
    handSize: input.handSize, winTricks: input.winTricks, hakimSeat: input.hakimSeat,
    userSeat: input.userSeat, partnerOf: (seat: number) => partnerSeat(seat, input.nPlayers),
    scores: input.scores, rules: input.rules,
  };
  const hakimTeam = teamOfSeat(input.hakimSeat, input.nPlayers);
  let oppTeam = -1; let oppBest = -1;
  input.scores.forEach((sc, tIdx) => { if (tIdx !== hakimTeam && sc > oppBest) { oppBest = sc; oppTeam = tIdx; } });
  const fCounts = new Array(52).fill(0);
  for (const c of input.fCards) fCounts[c]++;
  const pool: number[] = [];
  for (let i = 0; i < 52; i++) {
    const left = input.nDecks - input.discardsKnown[i] - fCounts[i];
    for (let k = 0; k < left; k++) pool.push(i);
  }
  interface TrumpAcc { tricks: number; n: number; gains: Map<string, number> }
  const acc = new Map<Suit, TrumpAcc>();
  for (const su of [0, 1, 2, 3] as Suit[]) acc.set(su, { tricks: 0, n: 0, gains: new Map() });
  const redealAcc: TrumpAcc = { tricks: 0, n: 0, gains: new Map() };
  const deadline = t0 + Math.max(40, input.budgetMs);
  let worlds = 0;

  const simWithTrump = (trump: Suit, hands: number[][]): { tricks: number; gk: string } => {
    const meta: SimMeta = { ...metaBase, trump };
    const sim: SimState = {
      hands: hands.map((h) => [...h]), plays: [], leader: input.hakimSeat,
      tricksByTeam: new Array(d.teamCount).fill(0), tricksPlayed: 0,
      voids: emptyVoids(input.nPlayers), trumpPlayed: 0,
    };
    simulateToEndFast(sim, meta, (seat, hand, ctx) => tacticalMoveV3(hand, ctx));
    const { gains } = finalRoundGains(sim.tricksByTeam, meta);
    return { tricks: sim.tricksByTeam[hakimTeam], gk: matchOutcomeKey(gains, hakimTeam, oppTeam) };
  };
  const addTo = (a: TrumpAcc, r: { tricks: number; gk: string }) => {
    a.tricks += r.tricks; a.n++;
    a.gains.set(r.gk, (a.gains.get(r.gk) ?? 0) + 1);
  };

  while (performance.now() < deadline || worlds < 10) {
    worlds++;
    const rem = [...pool];
    shuffleInPlace(rem, rng);
    const hands: number[][] = Array.from({ length: input.nPlayers }, () => [] as number[]);
    hands[input.userSeat] = [...input.fCards];
    let ptr = 0;
    const take = (seat: number, count: number) => {
      for (let i = 0; i < count && ptr < rem.length; i++) hands[seat].push(rem[ptr++]);
    };
    take(input.userSeat, input.handSize - input.fCards.length);
    for (let seat = 0; seat < input.nPlayers; seat++) if (seat !== input.userSeat) take(seat, input.handSize);
    for (const su of [0, 1, 2, 3] as Suit[]) addTo(acc.get(su)!, simWithTrump(su, hands));

    if (input.dehlokamEligible && performance.now() < deadline) {
      const fullPool: number[] = [];
      for (let i = 0; i < 52; i++) {
        const left = input.nDecks - input.discardsKnown[i];
        for (let k = 0; k < left; k++) fullPool.push(i);
      }
      shuffleInPlace(fullPool, rng);
      const newF = fullPool.slice(0, input.fCards.length);
      const rest = fullPool.slice(input.fCards.length);
      shuffleInPlace(rest, rng);
      const hands2: number[][] = Array.from({ length: input.nPlayers }, () => [] as number[]);
      hands2[input.userSeat] = [...newF];
      let p2 = 0;
      const take2 = (seat: number, count: number) => { for (let i = 0; i < count && p2 < rest.length; i++) hands2[seat].push(rest[p2++]); };
      take2(input.userSeat, input.handSize - newF.length);
      for (let seat = 0; seat < input.nPlayers; seat++) if (seat !== input.userSeat) take2(seat, input.handSize);
      // بهترین خالِ همین نمونه با شبیه‌سازی (نه هیوریستیک) — همان معیار انتخاب اصلی
      let bestR: { tricks: number; gk: string } | null = null;
      let bestMv = -Infinity;
      for (const su of [0, 1, 2, 3] as Suit[]) {
        const r = simWithTrump(su, hands2);
        const mv = r.tricks * 10 + (r.gk.split('|').map(Number)[0] ?? 0);
        if (mv > bestMv) { bestMv = mv; bestR = r; }
      }
      if (bestR) addTo(redealAcc, bestR);
    }
  }

  const options: TrumpAdviceOption[] = ([0, 1, 2, 3] as Suit[]).map((su) => {
    const a = acc.get(su)!;
    return { suit: su, expectedTricks: a.n ? a.tricks / a.n : 0, strengthScore: suitStrengthScore(input.fCards, su) };
  });
  let bestSuit: Suit = 0; let bestMv = -Infinity; let bestTricks = -Infinity;
  for (const su of [0, 1, 2, 3] as Suit[]) {
    const a = acc.get(su)!;
    const mv = matchValueDP(input.scores, hakimTeam, oppTeam, input.rules.targetScore, a.gains);
    const tr = options.find((o) => o.suit === su)!.expectedTricks;
    if (mv > bestMv + 1e-9 || (Math.abs(mv - bestMv) <= 1e-9 && tr > bestTricks)) {
      bestMv = mv; bestTricks = tr; bestSuit = su;
    }
  }
  const bestOpt = options.find((o) => o.suit === bestSuit)!;
  return {
    options,
    best: bestSuit,
    samples: worlds,
    elapsedMs: performance.now() - t0,
    redealExpectedTricks: redealAcc.n ? Math.round((redealAcc.tricks / redealAcc.n) * 10) / 10 : null,
    explanationFa: `چهار خال با شبیه‌سازی پخش‌های ممکن مقایسه شدند و بر اساس احتمال برد مسابقه (با درنظرگرفتن امتیاز فعلی و کت) انتخاب شد؛ بهترین خال: ${bestSuit} با تخمین ${fa(Math.round(bestOpt.expectedTricks * 10) / 10)} دست برای تیم حاکم در ${fa(worlds)} نمونه.`,
  };
}
