// ─── ارزیابی جفت‌شدهٔ سیاست‌ها در محیط شبیه‌سازی ────────────────────
// اجرا: npm run evaluate -- --candidates=tactical-v2,tactical-v3,pimc,pimc2 --opponents=tactical-v3,conservative --configs=4x1 --seeds=10 --budget=60
// هر مسابقه با بذرِ یکسان برای همهٔ کاندیدها تکرار می‌شود (جفت‌شده) و تیم‌ها
// جابه‌جا می‌شوند؛ خروجی هر مسابقه ذخیره می‌شود تا مقایسهٔ McNemar ممکن باشد.
// بذرهای آموزش (tune) و ارزیابی (evaluate) جدا هستند و در فایل JSON ثبت می‌شوند.
import { DEFAULT_V3_PARAMS, type TacticalParams } from '../src/core/ai';
import {
  playMatch, pimcPolicy, tacticalV3Policy, wilsonCI95, zooPolicy,
  type SeatPolicy,
} from '../src/core/simulate';
import { EVALUATION_OPPONENTS, type ZooPolicyName } from '../src/core/zoo';
import { DEFAULT_RULES, teamOfSeat } from '../src/core/rules';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';

interface Args {
  candidates: string[]; opponents: string[]; configs: string[];
  seeds: number; seedBase: number; budget: number; out: string;
}
function parseArgs(): Args {
  const a: Args = {
    candidates: ['tactical-v2', 'tactical-v3'], opponents: [...EVALUATION_OPPONENTS],
    configs: ['4x1'], seeds: 10, seedBase: 900001, budget: 60,
    out: 'docs/eval-results.json',
  };
  for (const raw of process.argv.slice(2)) {
    const m = raw.match(/^--([^=]+)=(.*)$/);
    if (!m) continue;
    const [, k, v] = m;
    if (k === 'candidates') a.candidates = v.split(',').map((s) => s.trim()).filter(Boolean);
    else if (k === 'opponents') a.opponents = v.split(',').map((s) => s.trim()).filter(Boolean);
    else if (k === 'configs') a.configs = v.split(',').map((s) => s.trim()).filter(Boolean);
    else if (k === 'seeds') a.seeds = Math.max(1, parseInt(v, 10) || 10);
    else if (k === 'seed-base') a.seedBase = parseInt(v, 10) || a.seedBase;
    else if (k === 'budget') a.budget = Math.max(10, parseInt(v, 10) || 60);
    else if (k === 'out') a.out = v;
  }
  return a;
}

function tunedParams(): TacticalParams {
  const path = 'docs/tuned-policy.json';
  if (!existsSync(path)) return DEFAULT_V3_PARAMS;
  try {
    const j = JSON.parse(readFileSync(path, 'utf-8')) as { params?: TacticalParams; validatedParams?: TacticalParams };
    return j.validatedParams ?? j.params ?? DEFAULT_V3_PARAMS;
  } catch { return DEFAULT_V3_PARAMS; }
}

interface CandidateRuntime { name: string; make: () => SeatPolicy; decisionMs: number[] }
function candidateRuntime(name: string, budgetMs: number): CandidateRuntime {
  const decisionMs: number[] = [];
  const record = (d: { elapsedMs: number }) => { decisionMs.push(d.elapsedMs); };
  let make: () => SeatPolicy;
  switch (name) {
    case 'pimc':
      make = () => pimcPolicy({ budgetMs, variant: 'v1', record });
      break;
    case 'pimc2':
      make = () => pimcPolicy({ budgetMs, variant: 'v2', v2Rollout: 'v3', v2TrickBlend: 0.03, record });
      break;
    case 'pimc2r3b0':
      make = () => pimcPolicy({ budgetMs, variant: 'v2', v2Rollout: 'v3', v2TrickBlend: 0, record });
      break;
    case 'pimc2r2':
      make = () => pimcPolicy({ budgetMs, variant: 'v2', v2Rollout: 'v2', v2TrickBlend: 0.03, record });
      break;
    case 'tactical-v3-tuned':
      make = () => tacticalV3Policy(tunedParams());
      break;
    default:
      make = () => zooPolicy(name as ZooPolicyName);
  }
  return { name, make, decisionMs };
}

interface MatchRecord {
  key: string; candidate: string; config: string; opponent: string;
  seedIdx: number; swap: number; win: boolean; rounds: number; illegal: number;
  brierSum: number; brierN: number; roundWins: number; roundsDecided: number;
}

function percentile(sorted: number[], q: number): number {
  if (!sorted.length) return 0;
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
}

/** McNemar دقیق (اگر discordant کم) یا تقریب نرمال */
function mcnemar(b: number, c: number): { p: number; method: string } {
  const n = b + c;
  if (n === 0) return { p: 1, method: 'exact' };
  if (n <= 60) {
    const k = Math.min(b, c);
    let term = Math.pow(0.5, n);
    let cum = term;
    for (let i = 1; i <= k; i++) { term *= (n - i + 1) / i; cum += term; }
    return { p: Math.min(1, 2 * cum), method: 'exact' };
  }
  const z = Math.abs(b - c) / Math.sqrt(n);
  // تقریب تابع خطای نرمال (Abramowitz-Stegun 7.1.26)
  const t = 1 / (1 + 0.2316419 * z);
  const phi = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
  const tail = phi * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return { p: Math.max(0, Math.min(1, 2 * tail)), method: 'normal-approx' };
}

function main(): void {
  const args = parseArgs();
  const t0 = performance.now();
  const records: MatchRecord[] = [];
  const runtimes = new Map<string, CandidateRuntime>();
  for (const c of args.candidates) runtimes.set(c, candidateRuntime(c, args.budget));

  for (const cfgStr of args.configs) {
    const [ns, ds] = cfgStr.split('x');
    const nPlayers = parseInt(ns, 10); const nDecks = parseInt(ds, 10);
    if (!nPlayers || !nDecks) continue;
    const cfgHash = (nPlayers * 131 + nDecks * 17) | 0;
    for (const opponent of args.opponents) {
      for (let seedIdx = 0; seedIdx < args.seeds; seedIdx++) {
        for (const swap of [0, 1]) {
          const seed = (args.seedBase + seedIdx * 1009 + cfgHash * 7919 + swap * 1013904223) | 0;
          // جای صندلی‌های کاندید
          let candidateSeats: Set<number>;
          let candidateTeam: number;
          if (nPlayers % 2 === 0) {
            candidateTeam = swap;
            candidateSeats = new Set([...Array(nPlayers).keys()].filter((s) => teamOfSeat(s, nPlayers) === candidateTeam));
          } else {
            const seat = (seedIdx + swap) % nPlayers;
            candidateSeats = new Set([seat]);
            candidateTeam = teamOfSeat(seat, nPlayers);
          }
          const hakimSeat = seedIdx % nPlayers;
          for (const candName of args.candidates) {
            const rt = runtimes.get(candName)!;
            const candPolicy = rt.make();
            const oppPolicy: SeatPolicy = opponent === 'pimc'
              ? pimcPolicy({ budgetMs: args.budget, variant: 'v1' })
              : opponent === 'pimc2'
                ? pimcPolicy({ budgetMs: args.budget, variant: 'v2', v2Rollout: 'v3', v2TrickBlend: 0.03 })
                : zooPolicy(opponent as ZooPolicyName);
            const policies: SeatPolicy[] = Array.from({ length: nPlayers }, (_, s) => (candidateSeats.has(s) ? candPolicy : oppPolicy));
            const out = playMatch({
              nPlayers, nDecks, rules: { ...DEFAULT_RULES }, seed, hakimSeat, policies,
              collectDecisionsFor: candidateSeats,
            });
            let brierSum = 0; let brierN = 0;
            for (const dec of out.decisions) {
              if (dec.predictedRoundWin === null) continue;
              const rr = out.roundResults.find((r) => r.attempt === dec.roundAttempt);
              if (!rr || rr.winningTeam === null) continue;
              const y = rr.winningTeam === dec.team ? 1 : 0;
              brierSum += (dec.predictedRoundWin - y) ** 2;
              brierN++;
            }
            const roundsDecided = out.roundsWonByTeam.reduce((a, b) => a + b, 0);
            const candRoundWins = out.roundsWonByTeam[candidateTeam] ?? 0;
            records.push({
              key: `${cfgStr}|${opponent}|${seedIdx}|${swap}`,
              candidate: candName, config: cfgStr, opponent,
              seedIdx, swap,
              win: out.winnerTeam === candidateTeam,
              rounds: out.roundsPlayed, illegal: out.illegalMoves,
              brierSum, brierN, roundWins: candRoundWins, roundsDecided,
            });
          }
          const done = records.filter((r) => r.config === cfgStr).length;
          void done;
        }
      }
      console.log(`[${cfgStr}] حریف ${opponent}: انجام شد (${Math.round(performance.now() - t0)}ms)`);
    }
  }

  // تجمیع
  const summary: Record<string, unknown> = {};
  for (const cand of args.candidates) {
    const mine = records.filter((r) => r.candidate === cand);
    const wins = mine.filter((r) => r.win).length;
    const brierN = mine.reduce((a, r) => a + r.brierN, 0);
    const brier = brierN ? mine.reduce((a, r) => a + r.brierSum, 0) / brierN : null;
    const perOpponent: Record<string, unknown> = {};
    for (const opp of args.opponents) {
      const sub = mine.filter((r) => r.opponent === opp);
      const w = sub.filter((r) => r.win).length;
      perOpponent[opp] = {
        wins: w, played: sub.length, winRate: sub.length ? w / sub.length : 0,
        ci95: wilsonCI95(w, sub.length).map((v) => Math.round(v * 1000) / 1000),
        roundWinRate: sub.reduce((a, r) => a + r.roundsDecided, 0)
          ? Math.round((sub.reduce((a, r) => a + r.roundWins, 0) / sub.reduce((a, r) => a + r.roundsDecided, 0)) * 1000) / 1000 : null,
      };
    }
    const rt = runtimes.get(cand)!;
    const sortedMs = [...rt.decisionMs].sort((a, b) => a - b);
    summary[cand] = {
      wins, played: mine.length,
      winRate: mine.length ? wins / mine.length : 0,
      ci95: wilsonCI95(wins, mine.length).map((v) => Math.round(v * 1000) / 1000),
      illegalMoves: mine.reduce((a, r) => a + r.illegal, 0),
      brierRoundWin: brier === null ? null : Math.round(brier * 1000) / 1000,
      decisionMedianMs: Math.round(percentile(sortedMs, 0.5) * 10) / 10,
      decisionP95Ms: Math.round(percentile(sortedMs, 0.95) * 10) / 10,
      decisionsTimed: rt.decisionMs.length,
      perOpponent,
    };
  }

  // مقایسهٔ جفت‌شدهٔ McNemar هر کاندید با اولین کاندید (خط مبنا)
  const paired: Record<string, unknown> = {};
  const base = args.candidates[0];
  const byKeyBase = new Map(records.filter((r) => r.candidate === base).map((r) => [r.key, r.win]));
  for (const cand of args.candidates.slice(1)) {
    let b = 0; let c = 0; let both = 0;
    for (const r of records.filter((x) => x.candidate === cand)) {
      const bw = byKeyBase.get(r.key);
      if (bw === undefined) continue;
      both++;
      if (r.win && !bw) b++;
      if (!r.win && bw) c++;
    }
    const { p, method } = mcnemar(b, c);
    paired[`${cand} vs ${base}`] = { candWinsDiscordant: b, baseWinsDiscordant: c, pairs: both, mcnemarP: Math.round(p * 10000) / 10000, method };
  }

  const report = {
    generatedAt: new Date().toISOString(),
    args, elapsedMs: Math.round(performance.now() - t0),
    noteFa: 'هر مسابقه با بذر یکسان برای همهٔ کاندیدها (جفت‌شده) و با جابه‌جایی تیم اجرا شد؛ بذرها از مجموعهٔ آموزش جدا هستند.',
    summary, paired,
    matches: records,
  };
  writeFileSync(args.out, JSON.stringify(report, null, 2), 'utf-8');
  console.log(`\nگزارش در ${args.out} ذخیره شد.`);
  for (const cand of args.candidates) {
    const s = summary[cand] as { wins: number; played: number; winRate: number; brierRoundWin: number | null; illegalMoves: number };
    console.log(`${cand}: برد ${s.wins}/${s.played} (${(s.winRate * 100).toFixed(1)}٪) • خطای قانونی ${s.illegalMoves} • Brier=${s.brierRoundWin ?? '—'}`);
  }
  for (const [k, v] of Object.entries(paired)) {
    const p = v as { candWinsDiscordant: number; baseWinsDiscordant: number; mcnemarP: number };
    console.log(`${k}: بردهای ناهمخوان ${p.candWinsDiscordant} در برابر ${p.baseWinsDiscordant} • p=${p.mcnemarP}`);
  }
}

main();
