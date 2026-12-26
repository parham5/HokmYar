// ─── Project Omega: موتور کاندید نسل بعد (آزمایشی تا اثبات آماری) ─────
// چارچوب: PIMC روی جهان‌های نمونه‌گیری‌شدهٔ مقید (همان قرارداد عدم نشت
// ai.ts) با سه ارتقای قابل اندازه‌گیری:
//  ۱) رول‌اوت آلفا-بتای تعیین‌شده: در هر جهان نمونه، پس از حرکت کاندید،
//     هر دو تیم در جست‌وجوی درخت کوتاه بهینه بازی می‌کنند (برگ = تاکتیکی v3)
//     به‌جای اینکه همهٔ صندلی‌ها تاکتیکیِ ضعیف بازی کنند.
//  ۲) تخصیص ترتیبی نمونه‌ها: حذف تدریجی نامزدهایی که با فاصلهٔ اطمینان از
//     بهترین عقب‌اند (Sequential elimination) تا بهترین‌ها نمونهٔ بیشتری بگیرند.
//  ۳) وزن‌دهی رفتاری نرم با آمیختهٔ سیاست‌های zoo (احتمال حرکت مشاهده‌شده
//     زیر چند سیاست متنوع)، با محافظ ESS تا فروپاشی وزن‌ها رخ ندهد.
// همهٔ گزینه‌ها از طریق OmegaOptions قابل خاموش/روشن‌اند تا هر ارتقا جداگانه
// A/B شود. پیش‌فرض‌ها محافظه‌کارانه‌اند و خروجی همیشه قانونی است.
import {
  cloneSim, exactSolve, finalRoundGains, legalFromHand, matchOutcomeKey, matchValueDP,
  metaFromObservable, sampleWorld, tacticalMove, tacticalMoveV3,
  type Observable, type PolicyCtx, type Recommendation, type SimState, type World,
} from './ai';
import { aggressiveMove, conservativeMove } from './zoo';
import { distinctSorted, mulberry32 } from './ai-helpers';
import { cardSuit, rankStrength, type Suit } from './cards';
import { partnerSeat, teamOfSeat, trickWinner } from './rules';
import { simulateToEndFast } from './sim-fast';

export interface OmegaOptions {
  budgetMs: number;
  seed: number;
  /** تعداد ثابت جهان (برای مقایسهٔ برابر-محاسبه در آزمایش) */
  fixedSamples?: number;
  rollout?: 'v2' | 'v3' | 'ab4' | 'ab8' | 'abFull';
  /** سقف گره برای هر فراخوانی AB در هر (جهان، نامزد) */
  abNodeLimit?: number;
  /** AB فقط وقتی مجموع کارت‌های باقی‌مانده ≤ این مقدار باشد (پیش‌فرض ۳۲) */
  abMaxRemaining?: number;
  allocation?: 'all' | 'seq' | 'topk';
  /** حاشیهٔ حذف ترتیبی (بر حسب SE) */
  seqZ?: number;
  trickBlend?: number;
  behavior?: 'off' | 'zoo';
  behaviorEps?: number;
  exactThreshold?: number;
  useExactEndgame?: boolean;
  /** اولویت‌بندی تساوی: کارت تاکتیکی v3 یا ارزان‌ترین */
  tiebreak?: 'v3' | 'cheap';
  /** امتیاز بیرونی هر کارت (مثلاً Q شبکهٔ DeepHokm) برای محافظت از نامزد برتر prior در حذف */
  priorScores?: Map<number, number> | null;
}

const AB_DEPTH: Record<string, number> = { ab4: 4, ab8: 8, abFull: 999 };

interface ABState {
  hands: number[][];
  plays: { seat: number; cardId: number }[];
  leader: number;
  tricksByTeam: number[];
  tricksPlayed: number;
  voids: Suit[][];
}

/**
 * جست‌وجوی آلفا-بتای تعیین‌شده در یک جهان نمونه (فقط برای تیم‌های دوقلو:
 * utility صفر-جمع تیم ریشه در برابر بهترین تیم حریف). در مرز عمق/گره با
 * رول‌اوت تاکتیکی v3 ادامه می‌یابد. خروجی: بردار دست‌های نهاییِ تخمینی.
 */
function determinizedAB(
  init: ABState,
  meta: ReturnType<typeof metaFromObservable>,
  rootSeat: number,
  maxPlies: number,
  nodeLimit: number,
  deadlineAbs = Infinity,
): number[] {
  const n = meta.nPlayers;
  const rootTeam = teamOfSeat(rootSeat, n);
  let oppTeam = -1; let oppBest = -1;
  meta.scores.forEach((sc, ti) => { if (ti !== rootTeam && sc > oppBest) { oppBest = sc; oppTeam = ti; } });
  const utility = (finalTricks: number[]): number => {
    const { gains, winningTeam } = finalRoundGains(finalTricks, meta);
    const myP = winningTeam === rootTeam ? (gains[rootTeam] ?? 0) : 0;
    const oppP = winningTeam !== null && winningTeam !== rootTeam ? (gains[winningTeam] ?? 0) : 0;
    return (myP - oppP) * 100 + (finalTricks[rootTeam] - (oppTeam >= 0 ? finalTricks[oppTeam] : 0));
  };
  const finished = (st: ABState) => st.tricksPlayed >= meta.handSize || st.tricksByTeam.some((t) => t >= meta.winTricks);
  const leafRollout = (st: ABState): number[] => {
    const sim: SimState = {
      hands: st.hands.map((h) => [...h]), plays: st.plays.map((x) => ({ ...x })), leader: st.leader,
      tricksByTeam: [...st.tricksByTeam], tricksPlayed: st.tricksPlayed,
      voids: st.voids.map((v) => [...v]), trumpPlayed: 0,
    };
    return simulateToEndFast(sim, meta, (seat, hand, ctx) => tacticalMoveV3(hand, ctx));
  };
  let nodes = 0;
  let aborted = false;
  const search = (st: ABState, plies: number, alpha: number, beta: number): { u: number; final: number[] } => {
    if (finished(st)) { const f = [...st.tricksByTeam]; return { u: utility(f), final: f }; }
    nodes++;
    if (!aborted && (nodes & 31) === 0 && performance.now() > deadlineAbs) aborted = true;
    if (aborted || plies <= 0 || nodes > nodeLimit) { const f = leafRollout(st); return { u: utility(f), final: f }; }
    const off = st.plays.length;
    const turnSeat = (st.leader + off) % n;
    const maximizing = teamOfSeat(turnSeat, n) === rootTeam;
    const hand = st.hands[turnSeat];
    const lead = st.plays.length ? cardSuit(st.plays[0].cardId) : null;
    const legal = distinctSorted(legalFromHand(hand, lead));
    // ترتیب حرکت: برنده‌های فعلی ارزان اول (هرس آلفا-بتا بهتر)
    legal.sort((a, b) => {
      const wa = trickWinner([...st.plays, { seat: turnSeat, cardId: a }], meta.trump) === turnSeat ? 0 : 1;
      const wb = trickWinner([...st.plays, { seat: turnSeat, cardId: b }], meta.trump) === turnSeat ? 0 : 1;
      if (wa !== wb) return wa - wb;
      return (rankStrength(a % 13) + (cardSuit(a) === meta.trump ? 20 : 0)) - (rankStrength(b % 13) + (cardSuit(b) === meta.trump ? 20 : 0));
    });
    let best: { u: number; final: number[] } | null = null;
    let aBound = alpha; let bBound = beta;
    for (const card of legal) {
      const idx = hand.indexOf(card);
      const nhands = st.hands.map((h, i) => {
        if (i !== turnSeat) return [...h];
        const copy = [...h]; copy.splice(idx, 1); return copy;
      });
      let nvoids = st.voids;
      if (st.plays.length > 0 && cardSuit(card) !== cardSuit(st.plays[0].cardId)
        && !st.voids[turnSeat].includes(cardSuit(st.plays[0].cardId))) {
        nvoids = st.voids.map((v) => [...v]);
        nvoids[turnSeat].push(cardSuit(st.plays[0].cardId));
      }
      const nst: ABState = {
        hands: nhands, plays: [...st.plays, { seat: turnSeat, cardId: card }],
        leader: st.leader, tricksByTeam: [...st.tricksByTeam], tricksPlayed: st.tricksPlayed, voids: nvoids,
      };
      if (nst.plays.length === n) {
        const winner = trickWinner(nst.plays, meta.trump) ?? nst.leader;
        nst.tricksByTeam[teamOfSeat(winner, n)]++;
        nst.tricksPlayed++; nst.plays = []; nst.leader = winner;
      }
      const res = search(nst, plies - 1, aBound, bBound);
      if (!best || (maximizing ? res.u > best.u : res.u < best.u)) best = res;
      if (maximizing) { if (best.u > aBound) aBound = best.u; } else if (best.u < bBound) bBound = best.u;
      if (bBound <= aBound) break;
    }
    return best ?? (() => { const f = leafRollout(st); return { u: utility(f), final: f }; })();
  };
  return search(init, maxPlies, -Infinity, Infinity).final;
}

type ZooPolicy = (hand: number[], ctx: PolicyCtx) => number;
const ZOO_BEHAVIOR_POLICIES: ZooPolicy[] = [
  (h, c) => tacticalMoveV3(h, c),
  (h, c) => tacticalMove(h, c),
  (h, c) => conservativeMove(h, c),
  (h, c) => aggressiveMove(h, c),
];

/**
 * وزن رفتاری نرم یک جهان: حاصل‌ضرب نسبت درست‌نمایی آمیختهٔ سیاست‌ها به
 * توزیع یکنواختِ حرکت‌های قانونی، برای حرکت‌های مشاهده‌شدهٔ دیگران.
 * با کف eps هیچ مشاهده‌ای حذف مطلق نمی‌شود؛ بازهٔ لگاریتمی وزن بسته است.
 */
export function zooWorldWeight(o: Observable, world: World, eps = 0.3): number {
  const hist = o.history;
  if (!hist || hist.length === 0) return 1;
  const winners = o.trickWinners ?? [];
  let logW = 0;
  const voidsSoFar: Suit[][] = Array.from({ length: o.nPlayers }, () => []);
  let trumpPlayedSoFar = 0;
  for (let i = 0; i < hist.length; i++) {
    const h = hist[i];
    const handAt: number[] = [...world.hands[h.seat]];
    for (let j = i; j < hist.length; j++) if (hist[j].seat === h.seat) handAt.push(hist[j].cardId);
    if (!handAt.includes(h.cardId)) return 0;
    if (h.seat !== o.userSeat) {
      const leadAt: Suit | null = h.playsBefore.length ? cardSuit(h.playsBefore[0].cardId) : null;
      const legalDistinct = distinctSorted(legalFromHand(handAt, leadAt)).length;
      if (legalDistinct > 1) {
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
        let lik = 0;
        for (const pol of ZOO_BEHAVIOR_POLICIES) {
          let pred: number | null = null;
          try { pred = pol(handAt, ctx); } catch { pred = null; }
          lik += pred === h.cardId ? (1 - eps) : eps / Math.max(1, legalDistinct - 1);
        }
        lik /= ZOO_BEHAVIOR_POLICIES.length;
        logW += Math.log(Math.max(1e-12, lik * legalDistinct));
        if (logW < -10) return Math.exp(-10);
        if (logW > 6) logW = 6;
      }
    }
    if (cardSuit(h.cardId) === o.trump) trumpPlayedSoFar++;
    if (h.playsBefore.length > 0) {
      const leadSuitAt = cardSuit(h.playsBefore[0].cardId);
      if (cardSuit(h.cardId) !== leadSuitAt && !voidsSoFar[h.seat].includes(leadSuitAt)) voidsSoFar[h.seat].push(leadSuitAt);
    }
  }
  return Math.exp(logW);
}

function cardCost(cardId: number, trump: Suit): number {
  return rankStrength(cardId % 13) + (cardSuit(cardId) === trump ? 20 : 0);
}

function emptyOmegaRec(o: Observable, t0: number, msg: string): Recommendation {
  void o;
  return {
    kind: 'single', options: [], best: null, second: null, immediate: true, samples: 0,
    elapsedMs: performance.now() - t0, confidenceTier: 'پایین', confidenceNoteFa: msg,
    trumpRemainingExpected: -1, trumpProbBySeat: [], explanationFa: msg, reasonShortFa: msg, riskFa: msg,
  };
}

export function recommendOmega(o: Observable, opts: OmegaOptions): Recommendation {
  const t0 = performance.now();
  const rng = mulberry32(opts.seed);
  const meta = metaFromObservable(o);
  const myTeam = teamOfSeat(o.userSeat, o.nPlayers);
  let oppTeam = -1; let oppBest = -1;
  o.scores.forEach((sc, tIdx) => { if (tIdx !== myTeam && sc > oppBest) { oppBest = sc; oppTeam = tIdx; } });

  const legalTypes = distinctSorted(legalFromHand(o.userHand, o.leadSuit));
  const remainingTotal = o.capacities.reduce((a, b) => a + b, 0);
  if (legalTypes.length === 0) return emptyOmegaRec(o, t0, 'دست من خالی است.');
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

  const rollout = opts.rollout ?? 'v3';
  const abDepth = rollout.startsWith('ab') ? (AB_DEPTH[rollout] ?? 8) : 0;
  const abNodeLimit = opts.abNodeLimit ?? 2500;
  const abMaxRemaining = opts.abMaxRemaining ?? 32;
  const useAB = abDepth > 0 && meta.teamCount === 2 && remainingTotal <= abMaxRemaining;
  const abDeadlineAbs = opts.fixedSamples ? Infinity : t0 + Math.max(30, opts.budgetMs);
  const exactThreshold = opts.exactThreshold ?? 14;
  const useExact = (opts.useExactEndgame ?? true) && remainingTotal <= exactThreshold;
  const blend = opts.trickBlend ?? 0.03;
  const allocation = opts.allocation ?? 'seq';
  const seqZ = opts.seqZ ?? 2.0;
  const useBehavior = opts.behavior === 'zoo' && (o.history?.length ?? 0) >= 3;
  const behaviorEps = opts.behaviorEps ?? 0.3;

  const rolloutChooser = rollout === 'v2'
    ? (seat: number, hand: number[], ctx: PolicyCtx) => tacticalMove(hand, ctx)
    : (seat: number, hand: number[], ctx: PolicyCtx) => tacticalMoveV3(hand, ctx);
  void rolloutChooser;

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
    handSize: o.handSize, winTricks: o.winTricks,
    voidSuits: o.voidSuits, trumpPlayedCount: trumpPlayedBase, totalTrumpCopies: o.nDecks * 13,
  };
  const tacticalV3Card = tacticalMoveV3(o.userHand, tactCtx);
  const priorTop = (() => {
    if (!opts.priorScores) return null;
    let bestCard: number | null = null; let bestVal = -Infinity;
    for (const c of legalTypes) {
      const v = opts.priorScores.get(c);
      if (v !== undefined && v > bestVal) { bestVal = v; bestCard = c; }
    }
    return bestCard;
  })();

  let active: number[] = [...legalTypes];
  const protectedCards = new Set<number>([tacticalV3Card]);
  if (priorTop !== null) protectedCards.add(priorTop);
  if (opts.priorScores) {
    // سه نامزد برتر prior هرگز در حذف ترتیبی کنار گذاشته نمی‌شوند (اعتماد مشروط به شبکه).
    const byPrior = [...legalTypes].sort((a, b) => (opts.priorScores!.get(b) ?? -Infinity) - (opts.priorScores!.get(a) ?? -Infinity));
    for (const c of byPrior.slice(0, 3)) protectedCards.add(c);
  }

  const maybeEliminateSeq = () => {
    if (allocation !== 'seq' || active.length <= 2) return;
    const scored = active.map((c) => {
      const a = acc.get(c)!;
      const mv = a.n ? matchValueDP(o.scores, myTeam, oppTeam, o.rules.targetScore, a.gains) : 0.5;
      const se = a.n > 1 ? Math.sqrt(Math.max(0.0001, mv * (1 - mv)) / a.n) : 0.5;
      return { c, rank: rankScoreOf(a), mv, se, n: a.n };
    }).filter((x) => x.n > 0);
    if (!scored.length) return;
    scored.sort((x, y) => y.rank - x.rank);
    const best = scored[0];
    const keepFloor = Math.max(2, Math.ceil(active.length / 2));
    const survivors: number[] = [];
    for (const x of scored) {
      const protectedCard = protectedCards.has(x.c);
      const eliminated = !protectedCard && survivors.length >= 0
        && x.rank < best.rank - seqZ * (x.se + best.se) - 0.005
        && active.length - (scored.length - survivors.length - 1) > keepFloor;
      if (!eliminated) survivors.push(x.c);
    }
    if (survivors.length >= 2 && survivors.length < active.length) active = legalTypes.filter((c) => survivors.includes(c));
  };

  const maybePruneTopk = () => {
    if (allocation !== 'topk' || active.length === legalTypes.length) return;
    // handled in main loop via world counter
  };
  void maybePruneTopk;

  const finishRollout = (sim: SimState, worldHands: number[][]): number[] => {
    if (useExact) {
      const exact = exactSolve(
        { hands: sim.hands, plays: sim.plays, leader: sim.leader, tricksByTeam: sim.tricksByTeam, tricksPlayed: sim.tricksPlayed },
        meta, o.userSeat,
      );
      if (exact) return exact;
      return simulateToEndFast(cloneSim(sim), meta, rolloutChooser);
    }
    if (useAB) {
      return determinizedAB({
        hands: sim.hands.map((h) => [...h]), plays: sim.plays.map((p) => ({ ...p })),
        leader: sim.leader, tricksByTeam: [...sim.tricksByTeam], tricksPlayed: sim.tricksPlayed,
        voids: (sim.voids ?? o.voidSuits).map((v) => [...v]),
      }, meta, o.userSeat, abDepth, abNodeLimit, abDeadlineAbs);
    }
    void worldHands;
    return simulateToEndFast(sim, meta, rolloutChooser);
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
    for (const cand of active) {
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
      const finalTricks = finishRollout(sim, world.hands);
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
  let sinceElimination = 0;
  const SEQ_BATCH = 8;
  let topkDone = false;
  while (true) {
    if (opts.fixedSamples) { if (worldsUsed >= opts.fixedSamples) break; }
    else if (performance.now() >= deadline && worldsUsed >= 16) break;
    iter++;
    if (allocation === 'seq') {
      sinceElimination++;
      if (sinceElimination >= SEQ_BATCH && worldsUsed >= SEQ_BATCH) { maybeEliminateSeq(); sinceElimination = 0; }
    } else if (allocation === 'topk' && !topkDone) {
      const phase1Done = opts.fixedSamples
        ? worldsUsed >= Math.max(10, Math.floor(opts.fixedSamples * 0.35))
        : worldsUsed >= 12 && performance.now() > t0 + (deadline - t0) * 0.35;
      if (phase1Done) {
        const scored = legalTypes.map((c) => ({ c, s: rankScoreOf(acc.get(c)!), n: acc.get(c)!.n }))
          .filter((x) => x.n > 0).sort((a, b) => b.s - a.s);
        if (scored.length) {
          const top = scored[0].s;
          const keep = new Set<number>(scored.slice(0, 4).map((x) => x.c));
          for (const x of scored) if (top - x.s <= 0.03) keep.add(x.c);
          keep.add(tacticalV3Card);
          if (priorTop !== null) keep.add(priorTop);
          active = legalTypes.filter((c) => keep.has(c));
          topkDone = true;
        }
      }
    }
    if (useBehavior) {
      const BATCH = 12;
      const worlds: World[] = [];
      const weights: number[] = [];
      let guardBatch = 0;
      while (worlds.length < BATCH && guardBatch++ < BATCH * 3) {
        const w = sampleWorld(o, rng);
        if (!w) continue;
        worlds.push(w);
        weights.push(zooWorldWeight(o, w, behaviorEps));
      }
      if (!worlds.length) { if (++nullStreak > 20) break; continue; }
      nullStreak = 0;
      // Tempering برای حفظ ESS: توان را آن‌قدر کم کن که وزن‌ها فرو نریزند.
      let tempered = weights;
      const essOf = (ws: number[]) => {
        const s = ws.reduce((a, b) => a + b, 0);
        if (s <= 0) return 0;
        const sq = ws.reduce((a, b) => a + b * b, 0);
        return (s * s) / Math.max(1e-300, sq);
      };
      for (const power of [1, 0.5, 0.25, 0]) {
        const cand = power === 1 ? weights : weights.map((w) => Math.pow(Math.max(w, 0), power));
        if (essOf(cand) >= Math.max(3, BATCH * 0.35) || power === 0) { tempered = cand; break; }
      }
      const totalW = tempered.reduce((a, b) => a + b, 0);
      const pickIdx = (): number => {
        if (totalW <= 0) return Math.floor(rng() * tempered.length);
        let r = rng() * totalW;
        for (let i = 0; i < tempered.length; i++) { r -= tempered[i]; if (r <= 0) return i; }
        return tempered.length - 1;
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
    if (iter > 6000) break;
  }

  const options = legalTypes.map((cand) => {
    const a = acc.get(cand)!;
    const mv = matchValueDP(o.scores, myTeam, oppTeam, o.rules.targetScore, a.gains);
    return {
      cardId: cand, matchValue: mv,
      roundWinProb: a.n ? a.roundWins / a.n : 0,
      expectedTeamTricks: a.n ? a.tricksSum / a.n : 0,
      samples: a.n,
    };
  });
  const rankOf = new Map<number, number>();
  for (const op of options) rankOf.set(op.cardId, rankScoreOf(acc.get(op.cardId)!));
  const byRank = [...options].sort((a, b) => (rankOf.get(b.cardId)! - rankOf.get(a.cardId)!) || a.cardId - b.cardId);
  const best = byRank[0];
  const se = best.samples > 1 ? Math.sqrt(Math.max(0.0001, best.matchValue * (1 - best.matchValue)) / best.samples) : 0.5;
  const near = byRank.filter((op) => (rankOf.get(best.cardId)! - rankOf.get(op.cardId)!) <= Math.max(0.01, 0.5 * se));
  let chosen = near[0];
  if ((opts.tiebreak ?? 'v3') === 'v3') {
    const t = near.find((op) => op.cardId === tacticalV3Card);
    if (t) chosen = t;
  }
  if ((opts.tiebreak ?? 'v3') === 'cheap') {
    chosen = [...near].sort((a, b) => cardCost(a.cardId, o.trump) - cardCost(b.cardId, o.trump))[0];
  }
  const second = byRank.find((op) => op.cardId !== chosen.cardId) ?? null;
  const margin = rankOf.get(best.cardId)! - (rankOf.get(byRank[1]?.cardId ?? -1) ?? 0);
  const tier: Recommendation['confidenceTier'] = worldsUsed >= 150 && margin > 2 * se ? 'بالا' : worldsUsed >= 40 && margin > se ? 'متوسط' : 'پایین';
  const trumpProbBySeat = worldsUsed ? trumpProbSum.map((v) => v / worldsUsed) : [];
  return {
    kind: useExact ? 'exact-endgame' : 'mc',
    options,
    best: chosen.cardId,
    second: second?.cardId ?? null,
    immediate: false,
    samples: worldsUsed,
    elapsedMs: performance.now() - t0,
    confidenceTier: tier,
    confidenceNoteFa: 'موتور Omega (آزمایشی): برآورد نمونه‌ای با جهان‌های مشترک؛ اختلاف نزدیک = هم‌سطح.',
    trumpRemainingExpected: worldsUsed ? trumpCopiesSum.v / worldsUsed : -1,
    trumpProbBySeat,
    explanationFa: `موتور Omega روی ${worldsUsed} نمونه این حرکت را بهترین یافت.`,
    reasonShortFa: 'پیشنهاد Omega.',
    riskFa: '',
  };
}
