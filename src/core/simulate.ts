// ─── محیط شبیه‌سازی مستقل برای آموزش/ارزیابی (Self-Play) ───────────
// یک دور/مسابقهٔ کامل را بدون انسان و بدون رابط اجرا می‌کند.
// قانون طلاییِ عدم نشت: هر سیاست فقط دستِ خودش و اطلاعات عمومی
// (کارت‌های بازی‌شده، خالی‌های قطعی، امتیازها) را می‌بیند؛ Observable
// کاندیدِ مونت‌کارلو هم فقط از اطلاعات عمومی + دست همان صندلی ساخته
// می‌شود. حقیقت کامل (دست همه) فقط در اختیار داورِ محیط است.
import {
  recommendMove, recommendMoveV2, suitStrengthScore, tacticalMoveV3,
  type Observable, type PolicyCtx, type Recommendation,
} from './ai';
import { mulberry32, shuffleInPlace } from './ai-helpers';
import type { Suit } from './cards';
import {
  DEFAULT_RULES, deriveTable, evaluateRound, nextHakim,
  isDehlokam, partnerSeat, teamOfSeat, trickWinner, type RulesConfig, type TableConfig,
} from './rules';
import { ZOO, type ZooPolicyName } from './zoo';
import { neuralRecommend, neuralAvailable, type NeuralPowerMode } from './neural';

export interface SeatInfo {
  seat: number;
  hand: number[];
  ctx: PolicyCtx;
  rng: () => number;
  roundAttempt: number;
  trickIndex: number;
  buildObservable: () => Observable;
}
export type SeatPolicy = (info: SeatInfo) => number;

export interface DealResult {
  hands: number[][];
  fCards: number[];
  discardsCount: number;
}

/** پخش یک دور با بذر داده‌شده؛ حذفی‌ها اول کنار می‌روند و پخش از چپِ حاکم است. */
export function dealRound(nPlayers: number, nDecks: number, rules: RulesConfig, seed: number, hakimSeat: number): DealResult {
  const d = deriveTable({ nPlayers, nDecks, rules });
  const rng = mulberry32(seed);
  const pool: number[] = [];
  for (let i = 0; i < 52; i++) for (let k = 0; k < nDecks; k++) pool.push(i);
  shuffleInPlace(pool, rng);
  let ptr = d.discards;
  const hands: number[][] = Array.from({ length: nPlayers }, () => []);
  for (let off = 1; off <= nPlayers; off++) {
    const seat = (hakimSeat + off) % nPlayers;
    hands[seat] = pool.slice(ptr, ptr + d.handSize);
    ptr += d.handSize;
  }
  return { hands, fCards: hands[hakimSeat].slice(0, d.initialCount), discardsCount: d.discards };
}

export interface DecisionRecord2 {
  seat: number;
  team: number;
  roundAttempt: number;
  trickIndex: number;
  cardId: number;
  predictedRoundWin: number | null;
  samples: number;
}

export interface RoundOutcome {
  tricksByTeam: number[];
  winningTeam: number | null;
  points: number;
  draw: boolean;
  illegalMoves: number;
  decisions: DecisionRecord2[];
}

interface PlayRoundOpts {
  nPlayers: number;
  nDecks: number;
  rules: RulesConfig;
  trump: Suit;
  hakimSeat: number;
  scores: number[];
  hands: number[][];
  policies: SeatPolicy[];
  matchSeed: number;
  roundAttempt: number;
  collectDecisionsFor?: Set<number>;
    onDecision?: (d: DecisionRecord2) => void;
}

/** یک دور کامل با دست‌های داده‌شده و حکمِ مشخص (داور محیط). */
export function playRoundWithHands(opts: PlayRoundOpts): RoundOutcome {
  const { nPlayers: n, nDecks, rules, trump, hakimSeat, hands, policies } = opts;
  const d = deriveTable({ nPlayers: n, nDecks, rules });
  const remaining = hands.map((h) => [...h]);
  const tricksByTeam = new Array(d.teamCount).fill(0);
  const voids: Suit[][] = Array.from({ length: n }, () => []);
  const playedCounts = new Array(52).fill(0);
  const history: Observable['history'] = [];
  const trickWinners: number[] = [];
  const decisions: DecisionRecord2[] = [];
  let trumpPlayed = 0;
  let illegalMoves = 0;
  let leader = hakimSeat;
  let tricksPlayed = 0;
  const policyRngs = policies.map((_, seat) => mulberry32((opts.matchSeed * 2654435761 + seat * 40503 + opts.roundAttempt * 97) | 0));

  const finished = () => tricksPlayed >= d.handSize || tricksByTeam.some((t) => t >= d.winTricks);

  while (!finished()) {
    const plays: { seat: number; cardId: number }[] = [];
    const trickIndex = tricksPlayed;
    for (let off = 0; off < n; off++) {
      const seat = (leader + off) % n;
      const hand = [...remaining[seat]];
      const ctx: PolicyCtx = {
        trump, plays: plays.map((p) => ({ ...p })), leader, mySeat: seat,
        partnerSeat: partnerSeat(seat, n), nPlayers: n,
        tricksByTeam: [...tricksByTeam], scores: [...opts.scores], hakimSeat,
        handSize: d.handSize, winTricks: d.winTricks,
        voidSuits: voids.map((v) => [...v]),
        trumpPlayedCount: trumpPlayed, totalTrumpCopies: nDecks * 13,
      };
      const snapshot = {
        voids: voids.map((v) => [...v]),
        playedCounts: [...playedCounts],
        history: history!.map((h) => ({ ...h, playsBefore: h.playsBefore.map((x) => ({ ...x })) })),
        trickWinners: [...trickWinners],
        tricksByTeam: [...tricksByTeam],
        currentPlays: plays.map((p) => ({ ...p })),
        handLens: remaining.map((h) => h.length),
        trumpPlayed,
      };
      const buildObservable = (): Observable => ({
        nPlayers: n, nDecks, handSize: d.handSize, winTricks: d.winTricks, teamCount: d.teamCount,
        userSeat: seat, hakimSeat, trump,
        scores: [...opts.scores], tricksByTeam: [...snapshot.tricksByTeam], rules: structuredClone(rules),
        leader, leadSuit: snapshot.currentPlays.length ? (Math.floor(snapshot.currentPlays[0].cardId / 13) as Suit) : null,
        currentPlays: snapshot.currentPlays.map((p) => ({ ...p })),
        tricksPlayed: snapshot.trickWinners.length,
        userHand: [...hand],
        knownOthers: Array.from({ length: n }, () => new Array(52).fill(0)),
        discardsKnown: new Array(52).fill(0),
        inferredDiscards: new Array(52).fill(0),
        voidSuits: snapshot.voids.map((v) => [...v]),
        capacities: [...snapshot.handLens],
        playedCounts: [...snapshot.playedCounts],
        history: snapshot.history.map((h) => ({ ...h, playsBefore: h.playsBefore.map((x) => ({ ...x })) })),
        trickWinners: [...snapshot.trickWinners],
      });
      const info: SeatInfo = {
        seat, hand, ctx, rng: policyRngs[seat], roundAttempt: opts.roundAttempt, trickIndex,
        buildObservable,
      };
      let card = -1;
      try { card = policies[seat](info); } catch { card = -1; }
      const leadSuitNow: Suit | null = plays.length ? (Math.floor(plays[0].cardId / 13) as Suit) : null;
      const hasLead = leadSuitNow !== null && hand.some((c) => Math.floor(c / 13) === leadSuitNow);
      const legalNow = hasLead ? hand.filter((c) => Math.floor(c / 13) === leadSuitNow) : hand;
      if (!hand.includes(card) || !legalNow.includes(card)) {
        illegalMoves++;
        card = [...legalNow].sort((a, b) => a - b)[0];
      }
      const predicted = (info as unknown as { _predicted?: number | null; _samples?: number })._predicted;
      if (opts.collectDecisionsFor?.has(seat)) {
        const rec: DecisionRecord2 = {
          seat, team: teamOfSeat(seat, n), roundAttempt: opts.roundAttempt, trickIndex,
          cardId: card, predictedRoundWin: predicted ?? null,
          samples: (info as unknown as { _samples?: number })._samples ?? 0,
        };
        decisions.push(rec);
        opts.onDecision?.(rec);
      }
      const idx = remaining[seat].indexOf(card);
      remaining[seat].splice(idx, 1);
      playedCounts[card]++;
      history!.push({
        seat, cardId: card, leader, trickIndex,
        playsBefore: plays.map((p) => ({ ...p })),
      });
      if (Math.floor(card / 13) === trump) trumpPlayed++;
      plays.push({ seat, cardId: card });
      if (plays.length > 1) {
        const ls = Math.floor(plays[0].cardId / 13) as Suit;
        if (Math.floor(card / 13) !== ls && !voids[seat].includes(ls)) voids[seat].push(ls);
      }
    }
    const winner = trickWinner(plays, trump) ?? leader;
    tricksByTeam[teamOfSeat(winner, n)]++;
    trickWinners.push(winner);
    tricksPlayed++;
    leader = winner;
  }

  const hakimTeam = teamOfSeat(hakimSeat, n);
  const res = evaluateRound(tricksByTeam, hakimTeam, rules, d.handSize);
  return {
    tricksByTeam,
    winningTeam: res.kind === 'win' ? res.winningTeam : null,
    points: res.points,
    draw: res.kind === 'draw',
    illegalMoves,
    decisions,
  };
}

export type TrumpChoice = Suit | 'redeal';

export interface MatchOptions {
  nPlayers: number;
  nDecks: number;
  rules?: RulesConfig;
  seed: number;
  hakimSeat?: number;
  policies: SeatPolicy[];
  collectDecisionsFor?: Set<number>;
  onDecision?: (d: DecisionRecord2) => void;
  trumpChooser?: (args: { fCards: number[]; hakimSeat: number; seed: number }) => TrumpChoice;
  /** آستانهٔ ده‌لو کم برای انتخاب‌گر پیش‌فرض (امتیاز بهترین خال کمتر از این ⟹ پخش مجدد) */
  redealThreshold?: number;
  maxRoundAttempts?: number;
  decisionTimesMs?: number[]; // پر می‌شود اگر سیاست PIMC زمان‌ها را با برچسب _elapsedMs بگذارد
}

export interface MatchOutcome {
  winnerTeam: number;
  roundsPlayed: number;
  roundAttempts: number;
  illegalMoves: number;
  scores: number[];
  decisions: DecisionRecord2[];
  /** نتیجهٔ هر دور (attempt): تیم برنده یا null در تساوی */
  roundResults: { attempt: number; winningTeam: number | null; points: number }[];
  roundsWonByTeam: number[];
}

export function playMatch(opts: MatchOptions): MatchOutcome {
  const rules = opts.rules ?? { ...DEFAULT_RULES };
  const n = opts.nPlayers;
  const d = deriveTable({ nPlayers: n, nDecks: opts.nDecks, rules });
  const scores = new Array(d.teamCount).fill(0);
  let hakimSeat = opts.hakimSeat ?? 0;
  const decisions: DecisionRecord2[] = [];
  let illegalMoves = 0;
  let roundsPlayed = 0;
  const roundResults: MatchOutcome['roundResults'] = [];
  const roundsWonByTeam = new Array(d.teamCount).fill(0);
  const maxAttempts = opts.maxRoundAttempts ?? 80;
  const chooser = opts.trumpChooser ?? (({ fCards }: { fCards: number[] }) => {
    let best: Suit = 0; let bs = -Infinity;
    for (const su of [0, 1, 2, 3] as Suit[]) {
      const sc = suitStrengthScore(fCards, su);
      if (sc > bs) { bs = sc; best = su; }
    }
    if (rules.allowDehlokam && isDehlokam(fCards) && bs < (opts.redealThreshold ?? 22)) return 'redeal';
    return best;
  });

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const roundSeed = (opts.seed * 1000003 + attempt * 7919 + hakimSeat * 131) | 0;
    let deal = dealRound(n, opts.nDecks, rules, roundSeed, hakimSeat);
    let trump: TrumpChoice = chooser({ fCards: deal.fCards, hakimSeat, seed: roundSeed });
    let redeals = 0;
    while (trump === 'redeal' && redeals++ < 5) {
      deal = dealRound(n, opts.nDecks, rules, (roundSeed + redeals * 104729) | 0, hakimSeat);
      trump = chooser({ fCards: deal.fCards, hakimSeat, seed: roundSeed + redeals });
    }
    if (trump === 'redeal') trump = 0;
    const outcome = playRoundWithHands({
      nPlayers: n, nDecks: opts.nDecks, rules, trump: trump as Suit, hakimSeat,
      scores: [...scores], hands: deal.hands, policies: opts.policies,
      matchSeed: opts.seed, roundAttempt: attempt,
      collectDecisionsFor: opts.collectDecisionsFor,
      onDecision: (rec) => { decisions.push(rec); opts.onDecision?.(rec); },
    });
    illegalMoves += outcome.illegalMoves;
    roundsPlayed++;
    roundResults.push({ attempt, winningTeam: outcome.winningTeam, points: outcome.points });
    if (outcome.winningTeam !== null) roundsWonByTeam[outcome.winningTeam]++;
    if (outcome.draw || outcome.winningTeam === null) {
      // تساوی: امتیاز و حاکم ثابت، دور تکرار می‌شود
      continue;
    }
    scores[outcome.winningTeam] += outcome.points;
    if (scores[outcome.winningTeam] >= rules.targetScore) {
      return { winnerTeam: outcome.winningTeam, roundsPlayed, roundAttempts: attempt + 1, illegalMoves, scores, decisions, roundResults, roundsWonByTeam };
    }
    const hakimTeam = teamOfSeat(hakimSeat, n);
    hakimSeat = nextHakim(hakimSeat, outcome.winningTeam, hakimTeam, n);
  }
  // سقف تلاش: برندهٔ فعلیِ امتیازی (برای جلوگیری از حلقهٔ بی‌نهایت در ارزیابی)
  const bestTeam = scores.indexOf(Math.max(...scores));
  return { winnerTeam: bestTeam, roundsPlayed, roundAttempts: maxAttempts, illegalMoves, scores, decisions, roundResults, roundsWonByTeam };
}

// ─── کارخانه‌های سیاست ──────────────────────────────────────────────
export function zooPolicy(name: ZooPolicyName): SeatPolicy {
  const fn = ZOO[name];
  return (info) => fn(info.hand, info.ctx, info.rng);
}

export interface PimcPolicyOpts {
  budgetMs: number;
  variant: 'v1' | 'v2';
  v2TrickBlend?: number;
  v2Rollout?: 'v2' | 'v3';
  fixedSamples?: number;
  record?: (d: { predictedRoundWin: number | null; samples: number; elapsedMs: number; best: number | null }) => void;
}

export function pimcPolicy(opts: PimcPolicyOpts): SeatPolicy {
  return (info) => {
    const t0 = performance.now();
    let rec: Recommendation;
    const obs = info.buildObservable();
    const seed = (Math.floor(info.rng() * 1e9) | 0);
    if (opts.variant === 'v2') {
      rec = recommendMoveV2(obs, {
        budgetMs: opts.budgetMs, seed, useExactEndgame: true,
        rollout: opts.v2Rollout ?? 'v3', trickBlend: opts.v2TrickBlend ?? 0.03,
        ...(opts.fixedSamples ? { fixedSamples: opts.fixedSamples } : {}),
      });
    } else {
      rec = recommendMove(obs, {
        budgetMs: opts.budgetMs, seed, useExactEndgame: true,
        ...(opts.fixedSamples ? { fixedSamples: opts.fixedSamples } : {}),
      });
    }
    const elapsedMs = performance.now() - t0;
    const opt = rec.best !== null ? rec.options.find((o) => o.cardId === rec.best) : undefined;
    (info as unknown as { _predicted?: number | null })._predicted = opt?.roundWinProb ?? null;
    (info as unknown as { _samples?: number })._samples = rec.samples;
    opts.record?.({ predictedRoundWin: opt?.roundWinProb ?? null, samples: rec.samples, elapsedMs, best: rec.best });
    if (rec.best !== null && info.hand.includes(rec.best)) return rec.best;
    return tacticalMoveV3(info.hand, info.ctx);
  };
}

/** سیاست تاکتیکی v3 با پارامتر دلخواه (برای Tuning) */
export function tacticalV3Policy(params?: Parameters<typeof tacticalMoveV3>[2]): SeatPolicy {
  return (info) => tacticalMoveV3(info.hand, info.ctx, params);
}

/** فاصلهٔ اطمینان ویلسون ۹۵٪ برای نرخ برد */
export function wilsonCI95(wins: number, n: number): [number, number] {
  if (n <= 0) return [0, 1];
  const z = 1.96;
  const p = wins / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

export interface TableConfigLike { nPlayers: number; nDecks: number }

/** سیاست شبکهٔ عصبی (از نمای قابل مشاهدهٔ همان صندلی؛ بدون نشت) */
export function neuralPolicy(opts: { budgetMs: number; powerMode?: NeuralPowerMode | 'raw'; seedBase?: number }): SeatPolicy {
  let call = 0;
  return (info) => {
    if (!neuralAvailable() && opts.powerMode !== 'raw') {
      // بدون وزن: سقوط به تاکتیکی (ارزیابی باید از نبود وزن آگاه باشد؛ اینجا فقط برای ایمنی)
      return tacticalMoveV3(info.hand, info.ctx);
    }
    const obs = info.buildObservable();
    try {
      const rec = neuralRecommend(obs, {
        budgetMs: opts.budgetMs, seed: (opts.seedBase ?? 777) + (call++),
        powerMode: opts.powerMode === 'raw' ? 'fast' : opts.powerMode,
      });
      (info as unknown as { _predicted?: number | null })._predicted = rec.options.find((o) => o.cardId === rec.best)?.roundWinProb ?? null;
      (info as unknown as { _samples?: number })._samples = rec.samples;
      if (rec.best !== null && info.hand.includes(rec.best)) return rec.best;
    } catch { /* fallback below */ }
    return tacticalMoveV3(info.hand, info.ctx);
  };
}
