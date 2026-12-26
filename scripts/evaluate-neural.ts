// ─── ارزیابی شبکهٔ عصبی در برابر PIMC (قوی‌ترین موتور فعلی) ─────────
// اجرا: npm run evaluate-neural -- --seeds=20 --budget=250 --mode=pro --seed-base=150000001
// بذرها مستقل از آموزش‌اند (رجوع به TRAINING_STATUS.md).
import { playMatch, pimcPolicy, tacticalV3Policy, wilsonCI95, type SeatPolicy } from '../src/core/simulate';
import { neuralAvailable, neuralPolicyCard, type NeuralPowerMode } from '../src/core/neural';
import { DEFAULT_RULES, teamOfSeat } from '../src/core/rules';
import { writeFileSync } from 'node:fs';

interface Args { seeds: number; seedBase: number; budget: number; mode: NeuralPowerMode; out: string; config: string; protocol: string }
function parseArgs(): Args {
  const a: Args = { seeds: 20, seedBase: 150000001, budget: 250, mode: 'pro', out: 'docs/eval-neural.json', config: '4x1', protocol: '2v2' };
  for (const raw of process.argv.slice(2)) {
    const m = raw.match(/^--([^=]+)=(.*)$/); if (!m) continue;
    const [, k, v] = m;
    if (k === 'seeds') a.seeds = Math.max(1, parseInt(v, 10) || 20);
    if (k === 'seed-base') a.seedBase = parseInt(v, 10) || a.seedBase;
    if (k === 'budget') a.budget = Math.max(10, parseInt(v, 10) || 250);
    if (k === 'mode') a.mode = v as NeuralPowerMode;
    if (k === 'out') a.out = v;
    if (k === 'config') a.config = v;
    if (k === 'protocol') a.protocol = v;
  }
  return a;
}
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1; const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sign * y;
}
function mcnemar(b: number, c: number): number {
  const n = b + c; if (n === 0) return 1;
  if (n <= 60) { const k = Math.min(b, c); let term = Math.pow(0.5, n); let cum = term; for (let i = 1; i <= k; i++) { term *= (n - i + 1) / i; cum += term; } return Math.min(1, 2 * cum); }
  const z = Math.abs(b - c) / Math.sqrt(n);
  return Math.min(1, 2 * (1 - 0.5 * (1 + erf(z / Math.SQRT2))));
}

interface Rec { key: string; candidate: string; win: boolean; rounds: number; illegal: number; pairedKey: string }

function main(): void {
  const args = parseArgs();
  if (!neuralAvailable()) { console.error('وزن عصبی موجود نیست — ابتدا مدل را export کنید.'); process.exit(2); }
  const [ns, ds] = args.config.split('x'); const nPlayers = parseInt(ns, 10); const nDecks = parseInt(ds, 10);
  const cfgHash = (nPlayers * 131 + nDecks * 17) | 0;
  const records: Rec[] = [];
  const t0 = performance.now();
  const makeNeural = (): SeatPolicy => (info) => neuralPolicyCard(info.buildObservable(), { budgetMs: args.budget, seed: (Math.floor(info.rng() * 1e9) | 0), powerMode: args.mode });
  const makePimc = () => pimcPolicy({ budgetMs: args.budget, variant: 'v1' });
  for (let seedIdx = 0; seedIdx < args.seeds; seedIdx++) {
    for (const swap of [0, 1]) {
      const seed = (args.seedBase + seedIdx * 1009 + cfgHash * 7919 + swap * 1013904223) | 0;
      const candTeam = swap;
      const hakimSeat = seedIdx % nPlayers;
      const agentSeat = [...Array(nPlayers).keys()].filter((s) => teamOfSeat(s, nPlayers) === candTeam)[0];
      for (const cand of ['neural', 'pimc'] as const) {
        const policies: SeatPolicy[] = Array.from({ length: nPlayers }, (_, s) => {
          const inTeam = teamOfSeat(s, nPlayers) === candTeam;
          if (args.protocol === '1fixed' && inTeam && s !== agentSeat) return tacticalV3Policy();
          if (inTeam) return cand === 'neural' ? makeNeural() : makePimc();
          return makePimc();
        });
        const out = playMatch({ nPlayers, nDecks, rules: { ...DEFAULT_RULES }, seed, hakimSeat, policies });
        records.push({
          key: `${seedIdx}|${swap}`, candidate: cand, win: out.winnerTeam === candTeam,
          rounds: out.roundsPlayed, illegal: out.illegalMoves, pairedKey: `${seedIdx}|${swap}`,
        });
      }
    }
    if ((seedIdx + 1) % 5 === 0) console.log(`seed ${seedIdx + 1}/${args.seeds} (${Math.round(performance.now() - t0)}ms)`);
  }
  const summary: Record<string, unknown> = {};
  for (const cand of ['neural', 'pimc']) {
    const mine = records.filter((r) => r.candidate === cand);
    const wins = mine.filter((r) => r.win).length;
    summary[cand] = {
      wins, played: mine.length, winRate: mine.length ? wins / mine.length : 0,
      ci95: wilsonCI95(wins, mine.length).map((v) => Math.round(v * 1000) / 1000),
      illegalMoves: mine.reduce((a, r) => a + r.illegal, 0),
    };
  }
  const pimcMap = new Map(records.filter((r) => r.candidate === 'pimc').map((r) => [r.pairedKey, r.win]));
  let b = 0, c = 0;
  for (const r of records.filter((x) => x.candidate === 'neural')) {
    const bw = pimcMap.get(r.pairedKey); if (bw === undefined) continue;
    if (r.win && !bw) b++; if (!r.win && bw) c++;
  }
  const report = {
    generatedAt: new Date().toISOString(), args, elapsedMs: Math.round(performance.now() - t0),
    noteFa: 'مسابقات جفت‌شده با بذر یکسان و جابه‌جایی تیم؛ بذرها مستقل از آموزش. PIMC حریف با همان بودجهٔ زمانی کاندید است.',
    summary, paired: { 'neural vs pimc': { candWinsDiscordant: b, baseWinsDiscordant: c, mcnemarP: Math.round(mcnemar(b, c) * 10000) / 10000 } },
    matches: records,
  };
  writeFileSync(args.out, JSON.stringify(report, null, 2), 'utf-8');
  console.log(`\nگزارش در ${args.out} ذخیره شد.`);
  console.log(JSON.stringify(summary, null, 1));
  console.log('paired:', JSON.stringify(report.paired));
}
main();
