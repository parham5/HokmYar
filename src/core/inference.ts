// ─── استنتاج قطعی و آمار رفتاری محافظه‌کارانه ───────────────────────
import { cardRankIdxSafe, cardSuit, type Suit } from './ai-helpers';
import { rankStrength } from './cards';
import type { MatchState } from './engine';
import { capacities, inferredDiscardCounts, playedCounts, voidSuits } from './engine';
import { teamOfSeat, trickWinner } from './rules';

export interface PlayerBounds {
  seat: number;
  /** min/max ممکن کارت‌های باقی‌مانده در هر خال (با ظرفیت و خالی‌های قطعی) */
  suitMin: number[];
  suitMax: number[];
  knownCount: number;
  capacity: number;
  voidSuits: Suit[];
}

/** کران‌های طول خال هر بازیکن؛ وقتی تایم‌اوت شود چیزی قطعی خوانده نمی‌شود (اینجا کران امن داده می‌شود) */
export function playerBounds(s: MatchState): PlayerBounds[] {
  const voids = voidSuits(s);
  const caps = capacities(s);
  const played = playedCounts(s);
  const inferred = inferredDiscardCounts(s);
  const mine = new Array(52).fill(0);
  if (s.userHand) for (const c of s.userHand) mine[c]++;
  const knownSum = new Array(52).fill(0);
  for (const k of s.knownOthers) for (let i = 0; i < 52; i++) knownSum[i] += k[i] ?? 0;
  // کارت‌های ناشناختهٔ هر خال
  const unknownSuitCopies = [0, 0, 0, 0];
  for (let i = 0; i < 52; i++) {
    const left = s.config.nDecks - played[i] - mine[i] - knownSum[i] - s.discardsKnown[i] - inferred[i];
    if (left > 0) unknownSuitCopies[cardSuit(i)] += left;
  }
  const out: PlayerBounds[] = [];
  for (let seat = 0; seat < s.config.nPlayers; seat++) {
    const knownSuit = [0, 0, 0, 0];
    let knownCount = 0;
    for (let i = 0; i < 52; i++) {
      const c = s.knownOthers[seat][i] ?? 0;
      knownSuit[cardSuit(i)] += c;
      knownCount += c;
    }
    const suitMin = [0, 1, 2, 3].map((su) => (voids[seat].includes(su as Suit) ? 0 : knownSuit[su]));
    const suitMax = [0, 1, 2, 3].map((su) => {
      if (voids[seat].includes(su as Suit)) return knownSuit[su];
      if (seat === s.userSeat) {
        const mineSuit = (s.userHand ?? []).filter((c) => cardSuit(c) === su).length;
        return mineSuit;
      }
      return Math.min(caps[seat], knownSuit[su] + unknownSuitCopies[su]);
    });
    out.push({ seat, suitMin, suitMax, knownCount, capacity: caps[seat], voidSuits: voids[seat] });
  }
  return out;
}

export interface TrumpBounds { min: number; max: number; accounted: number }

/** کران قطعی تعداد حکم‌های باقی‌مانده نزد دیگران+ناشناخته */
export function trumpRemainingBounds(s: MatchState): TrumpBounds | null {
  if (s.trump === null) return null;
  const played = playedCounts(s);
  const inferred = inferredDiscardCounts(s);
  let total = 0; let accounted = 0;
  const mine = new Array(52).fill(0);
  if (s.userHand) for (const c of s.userHand) mine[c]++;
  for (let i = 0; i < 52; i++) {
    if (cardSuit(i) !== s.trump) continue;
    total += s.config.nDecks;
    accounted += played[i] + mine[i] + s.discardsKnown[i] + inferred[i];
    for (const k of s.knownOthers) accounted += k[i] ?? 0;
  }
  const unknownCopies = Math.max(0, total - accounted);
  const caps = capacities(s);
  let unknownSlots = 0;
  for (let seat = 0; seat < s.config.nPlayers; seat++) {
    if (seat === s.userSeat) continue;
    const known = s.knownOthers[seat].reduce((a, b) => a + b, 0);
    unknownSlots += Math.max(0, caps[seat] - known);
  }
  const knownOthersTrump = (() => {
    let v = 0;
    for (const k of s.knownOthers) for (let i = 0; i < 52; i++) if (cardSuit(i) === s.trump) v += k[i] ?? 0;
    return v;
  })();
  return {
    min: knownOthersTrump,
    max: knownOthersTrump + Math.min(unknownCopies, unknownSlots),
    accounted,
  };
}

export interface BehaviorStats {
  seat: number;
  ledTrump: number;
  ledAny: number;
  trumpedIn: number;
  voidEvents: number;
  partnerOvertakes: number;
  evidenceLevel: 'کم' | 'متوسط' | 'کافی';
  noteFa: string;
}

/**
 * آمار رفتاری فقط از فرصت‌های واقعی و عمومیِ مشاهده‌شده؛ کارتِ نادیده فرض نمی‌شود.
 * این آمار برای نمایش و توضیح است و هرگز به‌تنهایی مبنای تصمیم قطعی نیست.
 */
export function behaviorStats(s: MatchState): BehaviorStats[] {
  const n = s.config.nPlayers;
  const stats: BehaviorStats[] = Array.from({ length: n }, (_, seat) => ({
    seat, ledTrump: 0, ledAny: 0, trumpedIn: 0, voidEvents: 0, partnerOvertakes: 0,
    evidenceLevel: 'کم', noteFa: 'شواهد رفتاری کم است؛ برآورد اصلی همان سیاست عمومی است.',
  }));
  if (s.trump === null) return stats;
  const scanTrick = (plays: { seat: number; cardId: number }[]) => {
    if (!plays.length) return;
    const lead = cardSuit(plays[0].cardId);
    stats[plays[0].seat].ledAny++;
    if (lead === s.trump) stats[plays[0].seat].ledTrump++;
    for (let i = 1; i < plays.length; i++) {
      const p = plays[i];
      const su = cardSuit(p.cardId);
      if (su !== lead) {
        stats[p.seat].voidEvents++;
        if (su === s.trump) {
          const before = trickWinner(plays.slice(0, i), s.trump!);
          const partner = n % 2 === 0 ? (p.seat + n / 2) % n : -1;
          if (before !== partner) stats[p.seat].trumpedIn++;
        }
      }
      // گرفتن دست از یارِ برنده با کارت هم‌خالِ بالاتر: هدر دادنِ آشکار
      const before = trickWinner(plays.slice(0, i), s.trump!);
      const partnerSeatOf = n % 2 === 0 ? (p.seat + n / 2) % n : -1;
      if (su === lead && before === partnerSeatOf && partnerSeatOf >= 0) {
        const partnerCard = plays.find((x) => x.seat === before)?.cardId;
        if (partnerCard !== undefined && rankStrength(cardRankIdxSafe(p.cardId)) > rankStrength(cardRankIdxSafe(partnerCard)))
          stats[p.seat].partnerOvertakes++;
      }
    }
  };
  for (const t of s.tricks) scanTrick(t.plays);
  if (s.currentTrick) scanTrick(s.currentTrick.plays);
  for (const st of stats) {
    const total = st.ledAny + st.trumpedIn + st.voidEvents + st.partnerOvertakes;
    st.evidenceLevel = total >= 12 ? 'کافی' : total >= 5 ? 'متوسط' : 'کم';
    if (st.evidenceLevel !== 'کم') st.noteFa = 'برخی گرایش‌ها از فرصت‌های واقعی مشاهده شده‌اند؛ هنوز قطعی نیستند.';
    void teamOfSeat;
  }
  return stats;
}

export interface DecisionReview {
  roundNumber: number;
  trickIndex: number;
  chosenCardId: number | null;
  bestCardId: number | null;
  /** پشیمانی تخمینی در لحظهٔ تصمیم: ارزش بهترین گزینه منهای کارت بازی‌شده (از دامنهٔ احتمالات؛ null اگر نامعلوم) */
  regret: number | null;
  bestMatchValue: number | null;
  samples: number;
  confidence: string;
}

/**
 * بازبینی تصمیم‌ها فقط با تخمین‌های «همان لحظه» (ثبت‌شده در رخدادها)؛
 * اطلاعات آینده به تحلیل گذشته نشت نمی‌کند. باختن یک دست به‌تنهایی «اشتباه» حساب نمی‌شود —
 * فقط اختلاف ارزش تخمینیِ همان لحظه گزارش می‌شود.
 */
export function analyzeDecisions(events: { type: string; payload: Record<string, unknown> }[], userSeat: number): DecisionReview[] {
  const out: DecisionReview[] = [];
  if (!Array.isArray(events)) return out;
  const record = (value: unknown): value is Record<string, unknown> =>
    !!value && typeof value === 'object' && !Array.isArray(value);
  const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
  const card = (value: unknown): value is number => Number.isInteger(value) && (value as number) >= 0 && (value as number) < 52;
  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    if (!record(e) || e.type !== 'recommendation-shown') continue;
    const p = record(e.payload) ? e.payload : {};
    const opts = (Array.isArray(p.options) ? p.options : []).flatMap((value) => {
      if (!record(value) || !card(value.cardId) || !finite(value.matchValue)) return [];
      return [{ cardId: value.cardId, matchValue: value.matchValue }];
    });
    const best = card(p.best) ? p.best : null;
    let chosen: number | null = null;
    for (let j = i + 1; j < events.length; j++) {
      const next = events[j];
      if (!record(next) || next.type === 'recommendation-shown') {
        if (record(next) && next.type === 'recommendation-shown') break;
        continue;
      }
      const payload = record(next.payload) ? next.payload : {};
      if (next.type === 'play' && payload.seat === userSeat && card(payload.cardId)) {
        chosen = payload.cardId;
        break;
      }
    }
    const bestOpt = opts.find((o) => o.cardId === best) ?? (opts[0] ?? null);
    const chosenOpt = chosen !== null ? opts.find((o) => o.cardId === chosen) : undefined;
    const regret = bestOpt && chosen !== null && chosenOpt
      ? Math.max(0, bestOpt.matchValue - chosenOpt.matchValue)
      : chosen !== null && best === chosen ? 0 : null;
    out.push({
      roundNumber: finite(p.roundNumber) ? p.roundNumber : 1,
      trickIndex: finite(p.trickIndex) ? p.trickIndex : 0,
      chosenCardId: chosen,
      bestCardId: best,
      regret,
      bestMatchValue: bestOpt?.matchValue ?? null,
      samples: finite(p.samples) ? p.samples : 0,
      confidence: typeof p.confidence === 'string' ? p.confidence : '',
    });
  }
  return out;
}
