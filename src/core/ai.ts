// ─── مغز حکم‌یار: استنتاج، نمونه‌گیری مقید، مونت‌کارو و حل پایان ────
// اصل طلایی: تحلیلگرِ کاربر فقط داده‌های قابل دسترس کاربر را می‌بیند.
// هر سیاستِ صندلی فقط دستِ خودش و اطلاعات عمومی را دارد.
import { cardSuit, rankStrength, type Suit } from './cards';
import { cardRankIdxSafe, distinctSorted } from './ai-helpers';
import { deriveTable, evaluateRound, partnerSeat, teamOfSeat, trickWinner, type TableConfig } from './rules';
import type { MatchState } from './engine';
import { capacities, inferredDiscardCounts, leaderSeat, leadSuit, playedCounts, voidSuits } from './engine';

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
  };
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

/** سیاست تاکتیکی صندلی: فقط دست خودش + زمین عمومی */
export function tacticalMove(hand: number[], ctx: PolicyCtx): number {
  const legal = legalFromHand(hand, ctx.plays.length ? cardSuit(ctx.plays[0].cardId) : null);
  const asc = [...legal].sort((a, b) => rankStrength(cardRankIdxSafe(a)) - rankStrength(cardRankIdxSafe(b)));
  if (ctx.plays.length === 0) {
    // شروع دست: قوی‌ترین خال بلند؛ با حکم‌های زیاد، کشیدن حکم هم بررسی می‌شود
    const bySuit = new Map<Suit, number[]>();
    for (const c of hand) {
      const su = cardSuit(c);
      if (!bySuit.has(su)) bySuit.set(su, []);
      bySuit.get(su)!.push(c);
    }
    let bestSuit: Suit = cardSuit(asc[asc.length - 1]);
    let bestScore = -Infinity;
    const trumpCount = (bySuit.get(ctx.trump) ?? []).length;
    for (const [su, cards] of bySuit) {
      const top = Math.max(...cards.map((c) => rankStrength(cardRankIdxSafe(c))));
      const hasAce = cards.some((c) => cardRankIdxSafe(c) === 12);
      let score = cards.length * 6 + top + (hasAce ? 8 : 0);
      if (su === ctx.trump) score += trumpCount >= 3 ? 10 : -6;
      if (score > bestScore) { bestScore = score; bestSuit = su; }
    }
    const suitCards = bySuit.get(bestSuit)!;
    return suitCards.reduce((a, b) => (rankStrength(cardRankIdxSafe(b)) > rankStrength(cardRankIdxSafe(a)) ? b : a));
  }
  const lead = cardSuit(ctx.plays[0].cardId);
  const winPlay = currentWinningPlay(ctx.plays, ctx.trump)!;
  const partnerWinning = ctx.partnerSeat !== null && winPlay.seat === ctx.partnerSeat;
  const follow = legal.filter((c) => cardSuit(c) === lead);
  if (follow.length) {
    const fAsc = [...follow].sort((a, b) => rankStrength(cardRankIdxSafe(a)) - rankStrength(cardRankIdxSafe(b)));
    if (partnerWinning) return fAsc[0];
    const winSuit = cardSuit(winPlay.cardId);
    if (winSuit === lead) {
      const beating = fAsc.filter((c) => rankStrength(cardRankIdxSafe(c)) > rankStrength(cardRankIdxSafe(winPlay.cardId)));
      return beating.length ? beating[0] : fAsc[0];
    }
    // یار یا حریف با حکم برنده است؛ از زمینه پایین بده
    return fAsc[0];
  }
  // خالی از زمینه
  const trumps = asc.filter((c) => cardSuit(c) === ctx.trump);
  const sideAsc = asc.filter((c) => cardSuit(c) !== ctx.trump);
  const lowestSide = sideAsc.length ? sideAsc[0] : null;
  if (partnerWinning) return lowestSide ?? trumps[0];
  if (trumps.length) {
    const winSuit = cardSuit(winPlay.cardId);
    if (winSuit === ctx.trump) {
      const beating = trumps.filter((c) => rankStrength(cardRankIdxSafe(c)) > rankStrength(cardRankIdxSafe(winPlay.cardId)));
      if (beating.length) return beating[0];
      return lowestSide ?? trumps[0];
    }
    // برنده غیرحکم است: ارزان‌ترین حکم را برای بریدن می‌اندازیم (مگر دست‌های پایانیِ بی‌ارزش)
    return trumps[0];
  }
  return lowestSide ?? asc[0];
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
}

export interface SimMeta {
  teamCount: number;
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
  let guard = 0;
  while (!roundFinished(sim.tricksByTeam, sim.tricksPlayed, meta) && guard++ < meta.handSize + 2) {
    const leader = sim.leader;
    const plays: { seat: number; cardId: number }[] = [...sim.plays];
    for (let off = 0; off < n; off++) {
      const seat = (leader + off) % n;
      if (plays.length > off && plays[off]?.seat === seat) continue;
      // ادامه از روی دستِ ناتمام: بازی‌های موجود را نگه می‌داریم
      if (plays.some((p) => p.seat === seat)) continue;
      const ctx: PolicyCtx = {
        trump: meta.trump, plays, leader, mySeat: seat, partnerSeat: meta.partnerOf(seat),
        nPlayers: n, tricksByTeam: sim.tricksByTeam, scores: meta.scores,
        hakimSeat: meta.hakimSeat, handSize: meta.handSize, winTricks: meta.winTricks,
      };
      const card = choose(seat, sim.hands[seat], ctx);
      const idx = sim.hands[seat].indexOf(card);
      if (idx >= 0) sim.hands[seat].splice(idx, 1);
      plays.push({ seat, cardId: card });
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

export function unknownPool(o: Observable): number[] {
  const pool: number[] = [];
  const mine = new Array(52).fill(0);
  for (const c of o.userHand) mine[c]++;
  for (let i = 0; i < 52; i++) {
    let known = 0;
    for (const k of o.knownOthers) known += k[i] ?? 0;
    const left = o.nDecks - o.playedCounts[i] - mine[i] - known - o.discardsKnown[i] - o.inferredDiscards[i];
    for (let k = 0; k < left; k++) pool.push(i);
  }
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
    const handsKey = st.hands.map((h) => [...h].sort((a, b) => a - b).join(',')).join('|');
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
export function matchValueDP(
  scores: number[],
  ourTeam: number,
  oppTeam: number,
  target: number,
  outcomeDist: Map<string, number>, // کلید `${gainUs}|${gainOpp}` احتمال
): number {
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
  const our = scores[ourTeam] ?? 0;
  const opp = scores[oppTeam] ?? 0;
  return solve(our, opp);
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
  kind: 'single' | 'mc' | 'exact-endgame';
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
}

function cardCost(cardId: number, trump: Suit): number {
  const s = rankStrength(cardRankIdxSafe(cardId));
  return s + (cardSuit(cardId) === trump ? 20 : 0);
}

export function recommendMove(o: Observable, opts: RecommendOptions): Recommendation {
  const t0 = performance.now();
  const rng = mulberry32(opts.seed);
  const meta = metaFromObservable(o);
  const myTeam = teamOfSeat(o.userSeat, o.nPlayers);
  // بهترین حریف از نظر امتیاز مسابقه
  let oppTeam = -1; let oppBest = -1;
  o.scores.forEach((sc, t) => { if (t !== myTeam && sc > oppBest) { oppBest = sc; oppTeam = t; } });

  const lead = o.leadSuit;
  const legalTypes = distinctSorted(legalFromHand(o.userHand, lead));
  const remainingTotal = o.capacities.reduce((a, b) => a + b, 0);

  if (legalTypes.length === 0) {
    return emptyRec(o, t0, 'دست من خالی است.');
  }
  if (legalTypes.length === 1) {
    const c = legalTypes[0];
    return {
      kind: 'single', options: [{ cardId: c, matchValue: 0.5, roundWinProb: 0.5, expectedTeamTricks: 0, samples: 0 }],
      best: c, second: null, immediate: true, samples: 0, elapsedMs: performance.now() - t0,
      confidenceTier: 'بالا', confidenceNoteFa: 'فقط یک حرکت قانونی وجود دارد.',
      trumpRemainingExpected: -1, trumpProbBySeat: [],
      explanationFa: 'فقط یک حرکت قانونی دارید؛ همان را بزنید.',
      reasonShortFa: 'تنها حرکت قانونی.',
      riskFa: '',
    };
  }

  const useExact = (opts.useExactEndgame ?? true) && remainingTotal <= 12;
  const acc = new Map<number, { values: number[]; gains: Map<string, number>; roundWins: number; tricksSum: number; n: number }>();
  for (const c of legalTypes) acc.set(c, { values: [], gains: new Map(), roundWins: 0, tricksSum: 0, n: 0 });

  const gainKeys: Map<string, number> = new Map();
  const trumpProbSum = new Array(o.nPlayers).fill(0);
  const trumpCopiesSum = { v: 0 };
  let worldsUsed = 0;

  const deadline = t0 + Math.max(30, opts.budgetMs);
  let iter = 0;
  let nullStreak = 0;
  // تخصیص دو مرحله‌ای: ابتدا همهٔ نامزدها روی جهان‌های مشترک،
  // سپس تمرکز نمونه‌ها روی گزینه‌های نزدیک و انتخاب تاکتیکی (انقباض به پیش‌فرض قوی)
  const tactCtx: PolicyCtx = {
    trump: o.trump, plays: [...o.currentPlays], leader: o.leader, mySeat: o.userSeat,
    partnerSeat: partnerSeat(o.userSeat, o.nPlayers), nPlayers: o.nPlayers,
    tricksByTeam: [...o.tricksByTeam], scores: [...o.scores], hakimSeat: o.hakimSeat,
    handSize: o.handSize, winTricks: o.winTricks,
  };
  const tacticalCard = tacticalMove(o.userHand, tactCtx);
  let phase2Candidates: number[] | null = null;
  const phase2At = (): boolean => {
    if (opts.fixedSamples) return worldsUsed >= Math.max(12, Math.floor(opts.fixedSamples * 0.5));
    return worldsUsed >= 16 && performance.now() > t0 + (deadline - t0) * 0.45;
  };
  while (true) {
    if (opts.fixedSamples) { if (worldsUsed >= opts.fixedSamples) break; }
    else if (performance.now() >= deadline && worldsUsed >= 16) break;
    iter++;
    const world = sampleWorld(o, rng);
    if (!world) { if (++nullStreak > 60) break; continue; }
    nullStreak = 0;
    worldsUsed++;
    // آمار حکم‌های باقی‌مانده
    let trumpCopies = 0;
    for (let seat = 0; seat < o.nPlayers; seat++) {
      if (seat === o.userSeat) continue;
      const has = world.hands[seat].some((c) => cardSuit(c) === o.trump);
      if (has) trumpProbSum[seat]++;
      trumpCopies += world.hands[seat].filter((c) => cardSuit(c) === o.trump).length;
    }
    trumpCopiesSum.v += trumpCopies;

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
    for (const cand of (phase2Candidates ?? legalTypes)) {
      const sim: SimState = {
        hands: world.hands.map((h) => [...h]),
        plays: [...o.currentPlays],
        leader: o.leader,
        tricksByTeam: [...o.tricksByTeam],
        tricksPlayed: o.tricksPlayed,
      };
      // اعمال کارت نامزد
      const idx = sim.hands[o.userSeat].indexOf(cand);
      if (idx < 0) continue;
      sim.hands[o.userSeat].splice(idx, 1);
      sim.plays.push({ seat: o.userSeat, cardId: cand });
      const needsAdvance = sim.plays.length === o.nPlayers;
      let finalTricks: number[] | null = null;
      if (needsAdvance) {
        const winner = trickWinner([...sim.plays].sort((a, b) => {
          const oa = (a.seat - o.leader + o.nPlayers) % o.nPlayers;
          const ob = (b.seat - o.leader + o.nPlayers) % o.nPlayers;
          return oa - ob;
        }), o.trump) ?? o.leader;
        sim.tricksByTeam[teamOfSeat(winner, o.nPlayers)]++;
        sim.tricksPlayed++;
        sim.plays = [];
        sim.leader = winner;
      }
      finalTricks = useExact
        ? (exactSolve({ hands: sim.hands, plays: sim.plays, leader: sim.leader, tricksByTeam: sim.tricksByTeam, tricksPlayed: sim.tricksPlayed }, meta, o.userSeat) ?? simulateToEnd(cloneSim(sim), meta, (seat, hand, ctx) => tacticalMove(hand, ctx)))
        : simulateToEnd(sim, meta, (seat, hand, ctx) => tacticalMove(hand, ctx));

      const { gains, winningTeam } = finalRoundGains(finalTricks, meta);
      const rec = acc.get(cand)!;
      rec.n++;
      rec.tricksSum += finalTricks[myTeam] - o.tricksByTeam[myTeam];
      if (winningTeam === myTeam) rec.roundWins++;
      const gUs = gains[myTeam] ?? 0;
      const gOpp = oppTeam >= 0 ? (gains[oppTeam] ?? 0) : 0;
      const gk = `${gUs}|${gOpp}`;
      rec.gains.set(gk, (rec.gains.get(gk) ?? 0) + 1);
      gainKeys.set(gk, (gainKeys.get(gk) ?? 0) + 1);
      rec.values.push(0); // مقدار نهایی پس از تجمیع توزیع محاسبه می‌شود
    }
    if (iter > 4000) break;
  }

  // ارزش مسابقه برای هر نامزد با توزیع مشترک تجربی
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

  // انتخاب کم‌ریسک‌تر درون حاشیهٔ خطا: ارزان‌ترین کارت بین گزینه‌های هم‌سطح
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
    };
    simulateToEnd(sim, meta, (seat, hand, ctx) => tacticalMove(hand, ctx));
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
