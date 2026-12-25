// ─── سنجش تجربی موتورها (خارج از رابط؛ نتایج واقعی، بدون عددسازی) ────
// اجرا: npm run benchmark -- --matches=10 --budget=60
// هر مسابقه با بذرهای جفت‌شده تکرار می‌شود و سیاست کاندید بین دو تیم جابه‌جا می‌شود.
// سیاست کاندید در هر صندلی فقط دست همان صندلی و اطلاعات عمومی را می‌بیند.
import {
  buildObservable, greedyLegalMove, ismctsRecommend, ismctsRecommendLegacy, recommendMove, randomLegalMove, suitStrengthScore,
  tacticalMove, type PolicyCtx,
} from '../src/core/ai';
import { mulberry32, shuffleInPlace } from '../src/core/ai-helpers';
import { beginDeal, createMatch, currentSeat, leaderSeat, playCard, playedCounts, voidSuits, type MatchState } from '../src/core/engine';
import { DEFAULT_RULES, deriveTable, partnerSeat, teamOfSeat } from '../src/core/rules';
import type { Suit } from '../src/core/cards';
import { mkdirSync, writeFileSync } from 'node:fs';

type PolicyName = 'random' | 'greedy' | 'tactical' | 'mc' | 'mcB' | 'ismcts' | 'ismctsL';
const ALL_CANDIDATES: PolicyName[] = ['random', 'greedy', 'tactical', 'mc', 'mcB', 'ismcts', 'ismctsL'];

interface Args { matches: number; budgetMs: number; seed: number; configs: string[]; out: string; candidates: PolicyName[] }
function parseArgs(): Args {
  const a: Args = { matches: 8, budgetMs: 60, seed: 20241225, configs: ['4x1', '4x2', '6x1'], out: 'docs/benchmark-results.json', candidates: [...ALL_CANDIDATES] };
  for (const raw of process.argv.slice(2)) {
    const m = raw.match(/^--([^=]+)=(.*)$/);
    if (!m) continue;
    const [, k, v] = m;
    if (k === 'matches') a.matches = Math.max(1, parseInt(v, 10) || 8);
    else if (k === 'budget') a.budgetMs = Math.max(10, parseInt(v, 10) || 60);
    else if (k === 'seed') a.seed = parseInt(v, 10) || a.seed;
    else if (k === 'configs') a.configs = v.split(',').map((s) => s.trim()).filter(Boolean);
    else if (k === 'out') a.out = v;
    else if (k === 'candidates') a.candidates = (v.split(',').map((s) => s.trim()).filter((s): s is PolicyName => ALL_CANDIDATES.includes(s as PolicyName)));
  }
  return a;
}

interface DecisionRecord { predictedRoundWin: number; candidateTeamWonRound: boolean }
interface MatchStats {
  candidate: PolicyName;
  matchesPlayed: number;
  candidateMatchWins: number;
  candidateRoundWins: number;
  roundsPlayed: number;
  illegalMoves: number;
  mcDecisionMs: number[];
  calibration: DecisionRecord[];
}

function dealForRound(nPlayers: number, nDecks: number, seed: number, hakimSeat: number): { hands: number[][]; trump: Suit; hakimSeat: number } {
  const d = deriveTable({ nPlayers, nDecks, rules: DEFAULT_RULES });
  const rng = mulberry32(seed);
  const pool: number[] = [];
  for (let i = 0; i < 52; i++) for (let k = 0; k < nDecks; k++) pool.push(i);
  shuffleInPlace(pool, rng);
  let ptr = d.discards;
  const hands: number[][] = [];
  for (let seat = 0; seat < nPlayers; seat++) {
    hands.push(pool.slice(ptr, ptr + d.handSize));
    ptr += d.handSize;
  }
  const hakimF = hands[hakimSeat].slice(0, d.initialCount);
  let trump: Suit = 0; let bs = -Infinity;
  for (const su of [0, 1, 2, 3] as Suit[]) {
    const sc = suitStrengthScore(hakimF, su);
    if (sc > bs) { bs = sc; trump = su; }
  }
  return { hands, trump, hakimSeat };
}

function ctxFor(s: MatchState, seat: number): PolicyCtx {
  return {
    trump: s.trump ?? 0,
    plays: s.currentTrick?.plays.map((p) => ({ seat: p.seat, cardId: p.cardId })) ?? [],
    leader: leaderSeat(s), mySeat: seat, partnerSeat: partnerSeat(seat, s.config.nPlayers),
    nPlayers: s.config.nPlayers, tricksByTeam: [...s.tricksByTeam], scores: [...s.scores],
    hakimSeat: s.hakimSeat, handSize: deriveTable(s.config).handSize, winTricks: deriveTable(s.config).winTricks,
  };
}

function chooseMove(
  policy: PolicyName, s: MatchState, seat: number, hands: number[][],
  rng: () => number, budgetMs: number, stats: MatchStats, pending: { predicted: number; team: number }[],
): number {
  const hand = [...hands[seat]];
  const ctx = ctxFor(s, seat);
  if (policy === 'random') {
    return randomLegalMove(hand, ctx.plays.length ? (Math.floor(ctx.plays[0].cardId / 13) as Suit) : null, rng);
  }
  if (policy === 'greedy') return greedyLegalMove(hand, ctx);
  if (policy === 'tactical') return tacticalMove(hand, ctx);
  // mc: فقط نمای قابل مشاهدهٔ همان صندلی
  const t0 = performance.now();
  const fake = structuredClone(s) as MatchState;
  fake.userSeat = seat;
  fake.userHand = [...hand];
  const obs = buildObservable(fake);
  if (!obs) return tacticalMove(hand, ctx);
  const rec = policy === 'ismcts'
    ? ismctsRecommend(obs, { budgetMs, seed: (Math.floor(rng() * 1e9) | 0) })
    : policy === 'ismctsL'
      ? ismctsRecommendLegacy(obs, { budgetMs, seed: (Math.floor(rng() * 1e9) | 0) })
      : recommendMove(obs, { budgetMs, seed: (Math.floor(rng() * 1e9) | 0), useExactEndgame: true, useBehaviorWeights: policy === 'mcB' });
  stats.mcDecisionMs.push(performance.now() - t0);
  if (rec.best !== null && hand.includes(rec.best)) {
    const opt = rec.options.find((o) => o.cardId === rec.best);
    pending.push({ predicted: opt?.roundWinProb ?? 0.5, team: teamOfSeat(seat, s.config.nPlayers) });
    return rec.best;
  }
  return tacticalMove(hand, ctx);
}

function playMatch(
  candidate: PolicyName, candidateTeam: number, nPlayers: number, nDecks: number,
  matchSeed: number, budgetMs: number, stats: MatchStats,
): { winnerTeam: number; rounds: number } {
  const cfg = { nPlayers, nDecks, rules: { ...DEFAULT_RULES } };
  const s = createMatch({
    config: cfg,
    players: Array.from({ length: nPlayers }, (_, i) => ({ name: `صندلی ${i + 1}` })),
    userSeat: 0, hakimSeat: 0,
  });
  const rng = mulberry32(matchSeed);
  let rounds = 0;
  while (s.phase !== 'match-ended' && rounds < 60) {
    rounds++;
    stats.roundsPlayed++;
    const hakimNow = s.hakimSeat;
    beginDeal(s);
    const roundSeed = (matchSeed * 1000003 + rounds * 7919) | 0;
    const { hands, trump } = dealForRound(nPlayers, nDecks, roundSeed, hakimNow);
    s.trump = trump;
    s.userHand = [...hands[0]];
    s.phase = 'playing';
    const remaining = hands.map((h) => [...h]);
    const pending: { predicted: number; team: number }[] = [];
    let guard = 0;
    let illegalThisRound = false;
    while (s.phase === 'playing' && guard++ < 1000) {
      const seat = currentSeat(s);
      if (seat === null) break;
      const team = teamOfSeat(seat, nPlayers);
      const policy: PolicyName = team === candidateTeam ? candidate : 'tactical';
      let card: number;
      try {
        card = chooseMove(policy, s, seat, remaining, rng, budgetMs, stats, pending);
      } catch {
        stats.illegalMoves++;
        illegalThisRound = true;
        card = remaining[seat][0];
      }
      if (!remaining[seat].includes(card)) {
        stats.illegalMoves++;
        illegalThisRound = true;
        const lead = s.currentTrick?.plays[0] ? (Math.floor(s.currentTrick.plays[0].cardId / 13) as Suit) : null;
        const legal = remaining[seat].filter((c) => lead === null || Math.floor(c / 13) === lead);
        card = (legal.length ? legal : remaining[seat])[0];
      }
      remaining[seat] = remaining[seat].filter((c, idx, arr) => !(idx === arr.indexOf(card)));
      try {
        playCard(s, seat, card);
      } catch {
        stats.illegalMoves++;
        illegalThisRound = true;
        break;
      }
      void illegalThisRound;
    }
    const res = s.roundResult;
    if (res && res.kind === 'win' && res.winningTeam !== null) {
      if (res.winningTeam === candidateTeam) stats.candidateRoundWins++;
      for (const p of pending) {
        if (p.team === candidateTeam) {
          stats.calibration.push({ predictedRoundWin: p.predicted, candidateTeamWonRound: res.winningTeam === candidateTeam });
        }
      }
    }
    if ((s.phase as string) === 'match-ended') break;
    // حاکم بعدی طبق قانون موتور
    s.hakimSeat = s.nextHakimSeat ?? s.hakimSeat;
  }
  return { winnerTeam: s.matchWinnerTeam ?? -1, rounds };
}

function percentile(sorted: number[], q: number): number {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor(q * sorted.length));
  return sorted[idx];
}

function main(): void {
  const args = parseArgs();
  const report: Record<string, unknown> = {
    generatedAt: new Date().toISOString(),
    args,
    noteFa: 'نتایج واقعی همین اجراهاست؛ هر مسابقه با بذر جفت‌شده و جابه‌جایی تیم کاندید تکرار شده است.',
    configs: {},
  };
  const configsOut: Record<string, unknown> = {};

  for (const cfgStr of args.configs) {
    const [ns, ds] = cfgStr.split('x');
    const nPlayers = parseInt(ns, 10); const nDecks = parseInt(ds, 10);
    if (!nPlayers || !nDecks) continue;
    const perCandidate: Record<string, unknown> = {};
    for (const candidate of args.candidates) {
      const stats: MatchStats = {
        candidate, matchesPlayed: 0, candidateMatchWins: 0, candidateRoundWins: 0,
        roundsPlayed: 0, illegalMoves: 0, mcDecisionMs: [], calibration: [],
      };
      const t0 = performance.now();
      for (let mIdx = 0; mIdx < args.matches; mIdx++) {
        // هر شمارهٔ مسابقه دو بار: کاندید تیم ۰ و تیم ۱ (جفت‌شده با همان بذر دورها)
        for (const candidateTeam of [0, 1]) {
          const matchSeed = (args.seed + mIdx * 1009 + candidateTeam * 17) | 0;
          const { winnerTeam } = playMatch(candidate, candidateTeam, nPlayers, nDecks, matchSeed, args.budgetMs, stats);
          stats.matchesPlayed++;
          if (winnerTeam === candidateTeam) stats.candidateMatchWins++;
        }
      }
      const sortedMs = [...stats.mcDecisionMs].sort((a, b) => a - b);
      const brier = stats.calibration.length
        ? stats.calibration.reduce((a, c) => a + (c.predictedRoundWin - (c.candidateTeamWonRound ? 1 : 0)) ** 2, 0) / stats.calibration.length
        : null;
      const wr = stats.matchesPlayed ? stats.candidateMatchWins / stats.matchesPlayed : 0;
      const z = 1.96; const nn = Math.max(1, stats.matchesPlayed);
      const denomW = 1 + (z * z) / nn;
      const centerW = (wr + (z * z) / (2 * nn)) / denomW;
      const halfW = (z * Math.sqrt((wr * (1 - wr)) / nn + (z * z) / (4 * nn * nn))) / denomW;
      perCandidate[candidate] = {
        matchWinRateWilson95: [Math.round(Math.max(0, centerW - halfW) * 1000) / 1000, Math.round(Math.min(1, centerW + halfW) * 1000) / 1000],
        matchesPlayed: stats.matchesPlayed,
        candidateMatchWins: stats.candidateMatchWins,
        candidateMatchWinRate: stats.matchesPlayed ? stats.candidateMatchWins / stats.matchesPlayed : 0,
        candidateRoundWinRate: stats.roundsPlayed ? stats.candidateRoundWins / stats.roundsPlayed : 0,
        roundsPlayed: stats.roundsPlayed,
        illegalMoves: stats.illegalMoves,
        mcDecisions: stats.mcDecisionMs.length,
        mcMedianMs: Math.round(percentile(sortedMs, 0.5) * 10) / 10,
        mcP95Ms: Math.round(percentile(sortedMs, 0.95) * 10) / 10,
        brierRoundWin: brier === null ? null : Math.round(brier * 1000) / 1000,
        elapsedMs: Math.round(performance.now() - t0),
      };
      console.log(`[${cfgStr}] ${candidate}: برد مسابقه ${stats.candidateMatchWins}/${stats.matchesPlayed} • خطای قانونی ${stats.illegalMoves} • Brier=${brier === null ? '—' : brier.toFixed(3)}`);
    }
    configsOut[cfgStr] = perCandidate;
  }

  report.configs = configsOut;
  mkdirSync('docs', { recursive: true });
  writeFileSync(args.out, JSON.stringify(report, null, 2), 'utf-8');
  console.log(`\nگزارش در ${args.out} ذخیره شد.`);
}

main();
