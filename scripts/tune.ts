// ─── تنظیم تکاملی/تصادفی سیاست تاکتیکی v3 با Self-Play ──────────────
// اجرا: npm run tune -- --iterations=140 --seeds=24
// جست‌وجوی تصادفی + جهش موضعی روی پارامترهای TacticalParams؛ هر نامزد با
// بذرهای جفت‌شدهٔ ثابت در برابر جمعیت حریفان (zoo) بازی می‌کند. بهترین
// پارامتر فقط وقتی پذیرفته می‌شود که روی بذرهای اعتبارسنجیِ جدا (held-out)
// از پیش‌فرض v3 و از v2 بهتر باشد. نتیجه در docs/tuned-policy.json می‌نشیند
// و evaluate.ts روی بذرهای دیگری آن را دوباره می‌سنجد.
import { DEFAULT_V3_PARAMS, type TacticalParams } from '../src/core/ai';
import { mulberry32 } from '../src/core/ai-helpers';
import { playMatch, tacticalV3Policy, zooPolicy, type SeatPolicy } from '../src/core/simulate';
import { EVALUATION_OPPONENTS, type ZooPolicyName } from '../src/core/zoo';
import { DEFAULT_RULES, teamOfSeat } from '../src/core/rules';
import { writeFileSync } from 'node:fs';

interface Args { iterations: number; seeds: number; seedBase: number; configs: string[]; out: string; validateSeeds: number }
function parseArgs(): Args {
  const a: Args = { iterations: 140, seeds: 24, seedBase: 700001, configs: ['4x1', '6x1'], out: 'docs/tuned-policy.json', validateSeeds: 60 };
  for (const raw of process.argv.slice(2)) {
    const m = raw.match(/^--([^=]+)=(.*)$/);
    if (!m) continue;
    const [, k, v] = m;
    if (k === 'iterations') a.iterations = Math.max(10, parseInt(v, 10) || a.iterations);
    else if (k === 'seeds') a.seeds = Math.max(4, parseInt(v, 10) || a.seeds);
    else if (k === 'seed-base') a.seedBase = parseInt(v, 10) || a.seedBase;
    else if (k === 'configs') a.configs = v.split(',').map((s) => s.trim()).filter(Boolean);
    else if (k === 'out') a.out = v;
    else if (k === 'validate-seeds') a.validateSeeds = Math.max(10, parseInt(v, 10) || a.validateSeeds);
  }
  return a;
}

function evalCandidate(makePolicy: () => SeatPolicy, configs: string[], seeds: number, seedBase: number): { wins: number; played: number; roundWins: number; roundsDecided: number; illegal: number } {
  let wins = 0; let played = 0; let roundWins = 0; let roundsDecided = 0; let illegal = 0;
  for (const cfgStr of configs) {
    const [ns, ds] = cfgStr.split('x');
    const nPlayers = parseInt(ns, 10); const nDecks = parseInt(ds, 10);
    const cfgHash = (nPlayers * 131 + nDecks * 17) | 0;
    for (let s = 0; s < seeds; s++) {
      const opponent = EVALUATION_OPPONENTS[s % EVALUATION_OPPONENTS.length];
      for (const swap of [0, 1]) {
        const seed = (seedBase + s * 1009 + cfgHash * 7919 + swap * 1013904223) | 0;
        let candidateSeats: Set<number>; let candidateTeam: number;
        if (nPlayers % 2 === 0) {
          candidateTeam = swap;
          candidateSeats = new Set([...Array(nPlayers).keys()].filter((x) => teamOfSeat(x, nPlayers) === candidateTeam));
        } else {
          const seat = (s + swap) % nPlayers;
          candidateSeats = new Set([seat]);
          candidateTeam = teamOfSeat(seat, nPlayers);
        }
        const cand = makePolicy();
        const opp = zooPolicy(opponent as ZooPolicyName);
        const policies: SeatPolicy[] = Array.from({ length: nPlayers }, (_, seat) => (candidateSeats.has(seat) ? cand : opp));
        const out = playMatch({ nPlayers, nDecks, rules: { ...DEFAULT_RULES }, seed, hakimSeat: s % nPlayers, policies });
        played++;
        illegal += out.illegalMoves;
        if (out.winnerTeam === candidateTeam) wins++;
        roundWins += out.roundsWonByTeam[candidateTeam] ?? 0;
        roundsDecided += out.roundsWonByTeam.reduce((x, y) => x + y, 0);
      }
    }
  }
  return { wins, played, roundWins, roundsDecided, illegal };
}

function scoreOf(r: ReturnType<typeof evalCandidate>): number {
  const wr = r.played ? r.wins / r.played : 0;
  const rr = r.roundsDecided ? r.roundWins / r.roundsDecided : 0;
  return wr + 0.08 * rr - r.illegal * 0.01;
}

function sampleParams(rng: () => number): TacticalParams {
  const pick = <T,>(arr: T[]) => arr[Math.floor(rng() * arr.length)];
  const range = (lo: number, hi: number) => Math.round((lo + rng() * (hi - lo)) * 10) / 10;
  return {
    leadLen: range(0, 10), leadAce: range(0, 16), leadTrumpMany: range(0, 20),
    leadTrumpOne: range(0, 14), leadPartnerVoid: range(0, 60), leadOppVoid: range(-12, 12),
    leadMustWinAce: range(0, 30), trumpInMinCount: pick([1, 2, 3]),
    overtrumpMinBeaters: pick([1, 2, 3, 4]), aceSaveUnseen: pick([1, 2, 3, 99]),
    duckForPartnerAfter: pick([11, 12, 13, 14]), discardShortMaxLen: pick([1, 2, 3, 99]),
    discardHighPenalty: range(0, 8), katTrumpIn: pick([0, 1]), leadTrumpHigh: pick([0, 1]),
  };
}

function mutate(p: TacticalParams, rng: () => number): TacticalParams {
  const q = { ...p };
  const numericKeys = ['leadLen', 'leadAce', 'leadTrumpMany', 'leadTrumpOne', 'leadPartnerVoid', 'leadOppVoid', 'leadMustWinAce', 'discardHighPenalty'] as const;
  const key = numericKeys[Math.floor(rng() * numericKeys.length)];
  q[key] = Math.round((q[key] * (0.7 + rng() * 0.6) + (rng() - 0.5) * 2) * 10) / 10;
  if (rng() < 0.4) {
    const disc: (keyof TacticalParams)[] = ['trumpInMinCount', 'overtrumpMinBeaters', 'aceSaveUnseen', 'duckForPartnerAfter', 'discardShortMaxLen', 'katTrumpIn', 'leadTrumpHigh'];
    const dk = disc[Math.floor(rng() * disc.length)];
    q[dk] = (dk === 'trumpInMinCount' ? [1, 2, 3]
      : dk === 'overtrumpMinBeaters' ? [1, 2, 3, 4]
      : dk === 'aceSaveUnseen' ? [1, 2, 3, 99]
      : dk === 'duckForPartnerAfter' ? [11, 12, 13, 14]
      : dk === 'discardShortMaxLen' ? [1, 2, 3, 99]
      : [0, 1])[Math.floor(rng() * 4)] as never;
  }
  return q;
}

function main(): void {
  const args = parseArgs();
  const t0 = performance.now();
  const rng = mulberry32(424242);
  const history: { iter: number; score: number; wins: number; played: number; params: TacticalParams }[] = [];

  const evalParams = (p: TacticalParams) => evalCandidate(() => tacticalV3Policy(p), args.configs, args.seeds, args.seedBase);

  let best: { score: number; params: TacticalParams; wins: number; played: number } | null = null;
  const consider = (iter: number, p: TacticalParams) => {
    const r = evalParams(p);
    const score = scoreOf(r);
    history.push({ iter, score, wins: r.wins, played: r.played, params: p });
    if (!best || score > best.score) best = { score, params: p, wins: r.wins, played: r.played };
    if (iter % 10 === 0 || iter < 3) console.log(`iter ${iter}: برد ${r.wins}/${r.played} — بهترین تا حالا ${best!.wins}/${best!.played}`);
    return score;
  };

  consider(0, DEFAULT_V3_PARAMS);
  const half = Math.floor(args.iterations / 2);
  for (let i = 1; i <= half; i++) consider(i, sampleParams(rng));
  for (let i = half + 1; i <= args.iterations; i++) consider(i, mutate(best!.params, rng));

  // اعتبارسنجی held-out: v2، پیش‌فرض v3، و بهترینِ آموزش
  const heldBase = args.seedBase + 500000;
  const v2Res = evalCandidate(() => zooPolicy('tactical-v2'), args.configs, args.validateSeeds, heldBase);
  const v3Res = evalParamsHeldout(args, DEFAULT_V3_PARAMS, heldBase);
  const tunedRes = evalParamsHeldout(args, best!.params, heldBase);
  const validated = scoreOf(tunedRes) > scoreOf(v3Res) && scoreOf(tunedRes) > scoreOf(v2Res);
  console.log(`held-out: v2 ${v2Res.wins}/${v2Res.played} • v3-default ${v3Res.wins}/${v3Res.played} • tuned ${tunedRes.wins}/${tunedRes.played} => ${validated ? 'پذیرفته شد' : 'پذیرفته نشد (پیش‌فرض می‌ماند)'}`);

  const report = {
    generatedAt: new Date().toISOString(),
    args,
    tuneSeedBase: args.seedBase,
    validationSeedBase: heldBase,
    bestTune: best,
    heldOut: { v2: v2Res, v3Default: v3Res, tuned: tunedRes },
    validated,
    validatedParams: validated ? best!.params : DEFAULT_V3_PARAMS,
    elapsedMs: Math.round(performance.now() - t0),
    historyTop: [...history].sort((a, b) => b.score - a.score).slice(0, 8),
  };
  writeFileSync(args.out, JSON.stringify(report, null, 2), 'utf-8');
  console.log(`گزارش در ${args.out} ذخیره شد.`);
}

function evalParamsHeldout(args: Args, p: TacticalParams, base: number) {
  return evalCandidate(() => tacticalV3Policy(p), args.configs, args.validateSeeds, base);
}

main();
