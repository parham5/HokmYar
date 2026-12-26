// Independent paired evaluation against the archived frozen engine.
//
// The frozen archive is both the policy baseline and the common referee. A
// precomputed round plan supplies identical hands, trump choices, round seeds,
// and hakim seats to the X/Y runs. This is important: playMatch derives later
// deals from the previous winner, so equal initial seeds alone do not guarantee
// equal deals after the policies diverge.
//
// Smoke:
//   npx tsx scripts/evaluate-independent.ts --protocol=both --seeds=1 --fixed-samples=12
// Fixed-compute screen:
//   npx tsx scripts/evaluate-independent.ts --protocol=both --seeds=20 --candidate=pimc --fixed-samples=12
// Equal-wall-clock screen:
//   npx tsx scripts/evaluate-independent.ts --protocol=both --seeds=20 --candidate=pimc --mode=latency --budget=50
// Neural + search against the same frozen referee/PIMC baseline:
//   npx tsx scripts/evaluate-independent.ts --protocol=both --seeds=20 --candidate=neural --mode=latency --budget=250 --power-mode=pro
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, totalmem } from 'node:os';
import { dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import type { Suit } from '../src/core/cards';
import type { MatchOutcome, SeatPolicy, TrumpChoice } from '../src/core/simulate';
import type { RulesConfig } from '../src/core/rules';
import type { DHWeights } from '../src/core/deephokm';

type SimModule = typeof import('../src/core/simulate');
type RulesModule = typeof import('../src/core/rules');
type AiModule = typeof import('../src/core/ai');
type NeuralModule = typeof import('../src/core/neural');
type OmegaModule = typeof import('../src/core/omega');
type DhModule = typeof import('../src/core/deephokm');
type CouncilModule = typeof import('../src/core/council');
interface EngineApi { simulate: SimModule; rules: RulesModule; ai: AiModule; neural: NeuralModule; omega?: OmegaModule; deephokm?: DhModule; council?: CouncilModule }
interface Args {
  protocol: 'A' | 'B' | 'both'; seeds: number; seedBase: number; config: string;
  mode: 'fixed' | 'latency'; budget: number; fixedSamples: number; frozenDir: string; out: string;
  candidate: 'pimc' | 'pimc2' | 'tactical' | 'neural' | 'omega' | 'council' | 'adjudicator'; delta: number; experts: string; vote: 'majority' | 'calibrated' | 'rank'; maxAttempts: number; stage: 'screen' | 'final' | 'confirmation';
  powerMode: 'fast' | 'balanced' | 'pro' | 'ultimate'; weights: string;
  /** Omega variant spec, e.g. rollout=ab8,alloc=seq,behavior=off,blend=0.03,exact=14,nodes=2500 */
  omega: string;
  /** External DeepHokm Q weights (JSON converted from .npz) for omega prior; never committed to git */
  dhWeights: string;
}
interface PlannedRound {
  attempt: number; hakimSeat: number; roundSeed: number; trump: Suit; hands: number[][];
}
interface RoundPlan {
  matchSeed: number; initialHakimSeat: number; nPlayers: number; nDecks: number;
  rules: RulesConfig; rounds: PlannedRound[]; hash: string;
}
interface MatchRecord {
  protocol: 'A' | 'B'; seedIdx: number; swap: number; run: 'X' | 'Y';
  matchSeed: number; planHash: string; plannedRounds: number; initialHakimSeat: number;
  candidateTeam: number; baselineTeam: number; candidateSeats: number[]; baselineSeats: number[];
  partnerSeat: number | null; opponentSeats: number[];
  candidateWin: boolean | null; baselineWin: boolean | null; winnerTeam: number;
  roundsPlayed: number; illegalMoves: number; scores: number[];
  roundResults: { attempt: number; winningTeam: number | null; points: number }[];
  error?: string; policyErrors: string[];
}
interface PolicyTimes { candidate: number[]; baseline: number[]; opponent: number[] }

function parseArgs(): Args {
  const a: Args = {
    protocol: 'both', seeds: 1, seedBase: 140000001, config: '4x1', mode: 'fixed',
    budget: 50, fixedSamples: 12, frozenDir: '/tmp/hokm-frozen',
    out: 'docs/eval-independent-smoke.json', candidate: 'pimc', maxAttempts: 80, stage: 'screen', powerMode: 'pro', weights: '', omega: '', dhWeights: '', experts: '', vote: 'calibrated', delta: 0.05,
  };
  for (const raw of process.argv.slice(2)) {
    const m = raw.match(/^--([^=]+)=(.*)$/); if (!m) continue;
    const [, k, v] = m;
    if (k === 'protocol') {
      const p = v.toLowerCase();
      if (!['a', 'b', 'both'].includes(p)) throw new Error('protocol must be A, B, or both');
      a.protocol = p === 'both' ? 'both' : p.toUpperCase() as 'A' | 'B';
    } else if (k === 'seeds') a.seeds = Math.max(1, parseInt(v, 10) || 1);
    else if (k === 'seed-base') a.seedBase = parseInt(v, 10) || a.seedBase;
    else if (k === 'config') a.config = v;
    else if (k === 'mode') {
      if (!['fixed', 'latency'].includes(v)) throw new Error('mode must be fixed or latency');
      a.mode = v as Args['mode'];
    } else if (k === 'budget') a.budget = Math.max(30, parseInt(v, 10) || 50);
    else if (k === 'fixed-samples') a.fixedSamples = Math.max(12, parseInt(v, 10) || 12);
    else if (k === 'frozen-dir') a.frozenDir = v;
    else if (k === 'out') a.out = v;
    else if (k === 'candidate') {
      if (!['pimc', 'pimc2', 'tactical', 'neural', 'omega', 'council', 'adjudicator'].includes(v)) throw new Error('candidate must be pimc, pimc2, tactical, neural, omega, or council');
      a.candidate = v as Args['candidate'];
    } else if (k === 'omega') a.omega = v;
    else if (k === 'experts') a.experts = v;
    else if (k === 'delta') a.delta = Number(v);
    else if (k === 'vote') {
      if (!['majority', 'calibrated', 'rank'].includes(v)) throw new Error('vote must be majority, calibrated, or rank');
      a.vote = v as Args['vote'];
    }
    else if (k === 'dh-weights') a.dhWeights = v;
    else if (k === 'power-mode') {
      if (!['fast', 'balanced', 'pro', 'ultimate'].includes(v)) throw new Error('invalid neural power mode');
      a.powerMode = v as Args['powerMode'];
    } else if (k === 'weights') a.weights = v;
    else if (k === 'max-attempts') a.maxAttempts = Math.max(1, Math.min(80, parseInt(v, 10) || 80));
    else if (k === 'stage') {
      if (!['screen', 'final', 'confirmation'].includes(v)) throw new Error('stage must be screen, final, or confirmation');
      a.stage = v as Args['stage'];
    }
  }
  return a;
}

function percentile(values: number[], q: number): number {
  if (!values.length) return 0;
  const a = [...values].sort((x, y) => x - y);
  return a[Math.min(a.length - 1, Math.floor(q * a.length))];
}
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1; const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sign * y;
}
function normalCdf(x: number): number { return 0.5 * (1 + erf(x / Math.SQRT2)); }
function mcnemar(b: number, c: number): { p: number; method: string } {
  const n = b + c; if (n === 0) return { p: 1, method: 'exact' };
  if (n <= 60) {
    const k = Math.min(b, c); let term = 0.5 ** n; let cumulative = term;
    for (let i = 1; i <= k; i++) { term *= (n - i + 1) / i; cumulative += term; }
    return { p: Math.min(1, 2 * cumulative), method: 'exact' };
  }
  // Continuity-corrected normal approximation for larger screens.
  const z = Math.max(0, (Math.abs(b - c) - 1) / Math.sqrt(n));
  return { p: Math.min(1, 2 * (1 - normalCdf(z))), method: 'normal-approx-continuity' };
}
function currentHead(): string {
  try { return execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(); }
  catch { return 'unknown'; }
}
async function loadEngine(directory: string): Promise<EngineApi> {
  const simulate = await import(pathToFileURL(join(directory, 'src/core/simulate.ts')).href) as SimModule;
  const rules = await import(pathToFileURL(join(directory, 'src/core/rules.ts')).href) as RulesModule;
  const ai = await import(pathToFileURL(join(directory, 'src/core/ai.ts')).href) as AiModule;
  const neural = await import(pathToFileURL(join(directory, 'src/core/neural.ts')).href) as NeuralModule;
  let omega: OmegaModule | undefined;
  if (existsSync(join(directory, 'src/core/omega.ts'))) {
    omega = await import(pathToFileURL(join(directory, 'src/core/omega.ts')).href) as OmegaModule;
  }
  let deephokm: DhModule | undefined;
  if (existsSync(join(directory, 'src/core/deephokm.ts'))) {
    deephokm = await import(pathToFileURL(join(directory, 'src/core/deephokm.ts')).href) as DhModule;
  }
  let council: CouncilModule | undefined;
  if (existsSync(join(directory, 'src/core/council.ts'))) {
    council = await import(pathToFileURL(join(directory, 'src/core/council.ts')).href) as CouncilModule;
  }
  return { simulate, rules, ai, neural, omega, deephokm, council };
}

/** Parse --omega=rollout=ab8,alloc=seq,behavior=zoo,blend=0.03,exact=16,nodes=2500,tiebreak=cheap,seqz=2,eps=0.3 */
let dhModeGlobal: 'pure' | 'prior' | null = null;
function parseOmegaVariant(spec: string): Partial<Parameters<OmegaModule['recommendOmega']>[1]> {
  dhModeGlobal = null;
  const out: Partial<Parameters<OmegaModule['recommendOmega']>[1]> = {};
  if (!spec) return out;
  for (const pair of spec.split(',')) {
    const [k, v] = pair.split('=');
    if (!k || v === undefined) throw new Error(`invalid omega option: ${pair}`);
    else if (k === 'rollout') out.rollout = v as NonNullable<typeof out.rollout>;
    else if (k === 'alloc') out.allocation = v as NonNullable<typeof out.allocation>;
    else if (k === 'behavior') out.behavior = v as NonNullable<typeof out.behavior>;
    else if (k === 'blend') out.trickBlend = Number(v);
    else if (k === 'exact') out.exactThreshold = Number(v);
    else if (k === 'nodes') out.abNodeLimit = Number(v);
    else if (k === 'seqz') out.seqZ = Number(v);
    else if (k === 'tiebreak') out.tiebreak = v as NonNullable<typeof out.tiebreak>;
    else if (k === 'eps') out.behaviorEps = Number(v);
    else if (k === 'dh') {
      if (v !== 'pure' && v !== 'prior') throw new Error('dh must be pure or prior');
      dhModeGlobal = v;
    }
    else throw new Error(`unknown omega option: ${k}`);
  }
  return out;
}
type PackedPolicy = Parameters<NeuralModule['decodePackedPolicy']>[0];

function readPackedPolicy(path: string): PackedPolicy {
  const text = readFileSync(path, 'utf8');
  let document: { policy?: PackedPolicy };
  try {
    document = JSON.parse(text) as { policy?: PackedPolicy };
  } catch {
    const match = text.match(/export const NEURAL_PACKED:\s*PackedNet\s*=\s*(\{.*\});\s*;?\s*$/s);
    if (!match) throw new Error(`no NEURAL_PACKED object in ${path}`);
    document = JSON.parse(match[1]) as { policy?: PackedPolicy };
  }
  if (!document.policy) throw new Error(`no policy weights in ${path}`);
  return document.policy;
}

function verifyFrozen(frozenDir: string, repoRoot: string): { revision: string; files: number } {
  const manifest = JSON.parse(readFileSync(join(repoRoot, 'docs/BASELINE-FREEZE.json'), 'utf8')) as {
    frozenRevision: string; sourceSha256: Record<string, string>;
  };
  let files = 0;
  for (const [file, expected] of Object.entries(manifest.sourceSha256)) {
    const path = join(frozenDir, file);
    if (!existsSync(path)) throw new Error(`frozen source missing: ${path}`);
    const actual = createHash('sha256').update(readFileSync(path)).digest('hex');
    if (actual !== expected) throw new Error(`frozen source hash mismatch: ${file}`);
    files++;
  }
  return { revision: manifest.frozenRevision, files };
}

function chooseTrump(api: EngineApi, fCards: number[], rules: RulesConfig): TrumpChoice {
  let best: Suit = 0; let bestScore = -Infinity;
  for (const suit of [0, 1, 2, 3] as Suit[]) {
    const score = api.ai.suitStrengthScore(fCards, suit);
    if (score > bestScore) { bestScore = score; best = suit; }
  }
  if (rules.allowDehlokam && api.rules.isDehlokam(fCards) && bestScore < 22) return 'redeal';
  return best;
}
function hashPlan(plan: Omit<RoundPlan, 'hash'>): string {
  return createHash('sha256').update(JSON.stringify({
    matchSeed: plan.matchSeed, initialHakimSeat: plan.initialHakimSeat,
    nPlayers: plan.nPlayers, nDecks: plan.nDecks, rules: plan.rules,
    rounds: plan.rounds.map((r) => ({
      attempt: r.attempt, hakimSeat: r.hakimSeat, roundSeed: r.roundSeed,
      trump: r.trump, hands: r.hands,
    })),
  })).digest('hex');
}
function makeRoundPlan(
  api: EngineApi, a: Args, nPlayers: number, nDecks: number, matchSeed: number, initialHakimSeat: number,
): RoundPlan {
  const rules = { ...api.rules.DEFAULT_RULES };
  const rounds: PlannedRound[] = [];
  for (let attempt = 0; attempt < a.maxAttempts; attempt++) {
    // A fixed hakim rotation is deliberate. It prevents an earlier different
    // winner from changing the next paired deal or hakim.
    const hakimSeat = (initialHakimSeat + attempt) % nPlayers;
    const roundSeed = (matchSeed * 1000003 + attempt * 7919 + hakimSeat * 131) | 0;
    let deal = api.simulate.dealRound(nPlayers, nDecks, rules, roundSeed, hakimSeat);
    let trump = chooseTrump(api, deal.fCards, rules);
    let redeals = 0;
    while (trump === 'redeal' && redeals++ < 5) {
      deal = api.simulate.dealRound(nPlayers, nDecks, rules, (roundSeed + redeals * 104729) | 0, hakimSeat);
      trump = chooseTrump(api, deal.fCards, rules);
    }
    if (trump === 'redeal') trump = 0;
    rounds.push({
      attempt, hakimSeat, roundSeed, trump,
      hands: deal.hands.map((hand) => [...hand]),
    });
  }
  const plan: Omit<RoundPlan, 'hash'> = {
    matchSeed, initialHakimSeat, nPlayers, nDecks, rules, rounds,
  };
  return { ...plan, hash: hashPlan(plan) };
}

/** Run a match with a frozen referee and an immutable, precomputed round plan. */
function playControlledMatch(
  api: EngineApi, plan: RoundPlan, policies: SeatPolicy[],
): MatchOutcome {
  const { nPlayers, nDecks, rules } = plan;
  const d = api.rules.deriveTable({ nPlayers, nDecks, rules });
  const scores = new Array(d.teamCount).fill(0) as number[];
  const roundsWonByTeam = new Array(d.teamCount).fill(0) as number[];
  const roundResults: MatchOutcome['roundResults'] = [];
  let illegalMoves = 0; let roundsPlayed = 0;
  const finish = (winnerTeam: number): MatchOutcome => ({
    winnerTeam, roundsPlayed, roundAttempts: roundsPlayed, illegalMoves, scores,
    decisions: [], roundResults, roundsWonByTeam,
  });
  for (const round of plan.rounds) {
    const outcome = api.simulate.playRoundWithHands({
      nPlayers, nDecks, rules, trump: round.trump, hakimSeat: round.hakimSeat,
      scores: [...scores], hands: round.hands.map((hand) => [...hand]), policies,
      matchSeed: plan.matchSeed, roundAttempt: round.attempt,
    });
    illegalMoves += outcome.illegalMoves;
    roundsPlayed++;
    roundResults.push({ attempt: round.attempt, winningTeam: outcome.winningTeam, points: outcome.points });
    if (outcome.winningTeam === null) continue;
    roundsWonByTeam[outcome.winningTeam]++;
    scores[outcome.winningTeam] += outcome.points;
    if (scores[outcome.winningTeam] >= rules.targetScore) return finish(outcome.winningTeam);
  }
  // Match the existing referee's bounded-attempt fallback.
  return finish(scores.indexOf(Math.max(...scores)));
}

function timedPolicy(policy: SeatPolicy, times: number[], errors: string[]): SeatPolicy {
  return (info) => {
    const start = performance.now();
    try { return policy(info); }
    catch (error) {
      errors.push(error instanceof Error ? error.message : String(error));
      throw error;
    } finally { times.push(performance.now() - start); }
  };
}
function pimcPolicy(api: EngineApi, times: number[], errors: string[], variant: 'v1' | 'v2' = 'v1', a?: Args): SeatPolicy {
  const policy = api.simulate.pimcPolicy({
    budgetMs: a?.budget ?? 50, variant,
    ...(variant === 'v2' ? { v2Rollout: 'v3' as const, v2TrickBlend: 0.03 } : {}),
    ...(a?.mode === 'fixed' ? { fixedSamples: a.fixedSamples } : {}),
  });
  return timedPolicy(policy, times, errors);
}
function candidatePolicy(api: EngineApi, times: number[], errors: string[], a: Args): SeatPolicy {
  if (a.candidate === 'tactical') return timedPolicy(api.simulate.tacticalV3Policy(), times, errors);
  if (a.candidate === 'neural') {
    if (!api.neural.neuralAvailable()) throw new Error('neural weights unavailable for independent evaluation');
    const policy: SeatPolicy = (info) => api.neural.neuralPolicyCard(info.buildObservable(), {
      budgetMs: a.budget, seed: Math.floor(info.rng() * 1e9) | 0, powerMode: a.powerMode,
      // Let the wall-clock deadline, rather than the UI preset cap, bound this
      // evaluation.  Ordinary application calls do not pass this override.
      maxWorlds: a.powerMode === 'fast' ? 0 : Number.POSITIVE_INFINITY,
    });
    return timedPolicy(policy, times, errors);
  }
  if (a.candidate === 'adjudicator') {
    if (!api.council) throw new Error('council module unavailable in candidate engine');
    const policy: SeatPolicy = (info) => {
      const r = api.council!.adjudicatedRecommend(info.buildObservable(), {
        budgetMs: a.budget, seed: Math.floor(info.rng() * 1e9) | 0, marginTrigger: a.delta,
        ...(a.mode === 'fixed' ? { fixedSamples: a.fixedSamples } : {}),
      });
      if (r.best !== null && info.hand.includes(r.best)) return r.best;
      return api.simulate.tacticalV3Policy()(info);
    };
    return timedPolicy(policy, times, errors);
  }
  if (a.candidate === 'council') {
    if (!api.council) throw new Error('council module unavailable in candidate engine');
    // --experts=pimc,omega,ismcts:0.2  (optional :weight per expert)
    const parsed = a.experts ? a.experts.split(',').map((x) => x.trim()).filter(Boolean).map((tok) => {
      const [id, w] = tok.split(':');
      return { id: id as import('../src/core/council').ExpertId, w: w === undefined ? 1 : Number(w) };
    }) : [];
    const experts = parsed.length ? parsed.map((x) => x.id) : undefined;
    const expertWeights = Object.fromEntries(parsed.map((x) => [x.id, x.w]));
    const voteRule = a.vote;
    const policy: SeatPolicy = (info) => {
      const obs = info.buildObservable();
      const res = api.council!.councilRecommend(obs, {
        budgetMs: a.budget, seed: Math.floor(info.rng() * 1e9) | 0,
        ...(a.mode === 'fixed' ? { fixedSamples: a.fixedSamples } : {}),
        ...(experts ? { experts } : {}),
        expertWeights,
        ...(voteRule ? { vote: { rule: voteRule } } : {}),
      });
      const best = res.decision.best;
      if (best !== null && info.hand.includes(best)) return best;
      return api.simulate.tacticalV3Policy()(info);
    };
    return timedPolicy(policy, times, errors);
  }
  if (a.candidate === 'omega') {
    if (!api.omega) throw new Error('omega module unavailable in candidate engine');
    const ov = parseOmegaVariant(a.omega);
    const dhMode = dhModeGlobal;
    const policy: SeatPolicy = (info) => {
      const obs = info.buildObservable();
      if (dhMode === 'pure') {
        if (!api.deephokm || !dhWeightsGlobal) throw new Error('DeepHokm weights unavailable for dh=pure');
        const rec = api.deephokm.dhRecommend(obs, dhWeightsGlobal);
        if (rec.best !== null && info.hand.includes(rec.best)) return rec.best;
        return api.simulate.tacticalV3Policy()(info);
      }
      const priorScores = (dhMode === 'prior' && api.deephokm && dhWeightsGlobal && api.deephokm.dhSupported(obs))
        ? api.deephokm.dhLegalQValues(obs, dhWeightsGlobal)
        : undefined;
      const rec = api.omega!.recommendOmega(obs, {
        budgetMs: a.budget, seed: Math.floor(info.rng() * 1e9) | 0,
        ...(a.mode === 'fixed' ? { fixedSamples: a.fixedSamples } : {}),
        ...ov,
        ...(priorScores ? { priorScores } : {}),
      });
      (info as unknown as { _predicted?: number | null })._predicted = rec.options.find((o) => o.cardId === rec.best)?.roundWinProb ?? null;
      (info as unknown as { _samples?: number })._samples = rec.samples;
      if (rec.best !== null && info.hand.includes(rec.best)) return rec.best;
      return api.simulate.tacticalV3Policy()(info);
    };
    return timedPolicy(policy, times, errors);
  }
  return pimcPolicy(api, times, errors, a.candidate === 'pimc2' ? 'v2' : 'v1', a);
}
function isValid(record: MatchRecord): boolean {
  return !record.error && record.policyErrors.length === 0 && record.illegalMoves === 0;
}
function rate(records: MatchRecord[], engine: 'candidate' | 'baseline', times: number[]): Record<string, unknown> {
  const field = engine === 'candidate' ? 'candidateWin' : 'baselineWin';
  const primaryRun = engine === 'candidate' ? 'X' : 'Y';
  const valid = records.filter(isValid);
  const primary = valid.filter((r) => r.run === primaryRun && r[field] !== null);
  const all = valid.filter((r) => r[field] !== null);
  const wins = (rows: MatchRecord[]) => rows.filter((r) => r[field]).length;
  const primaryWins = wins(primary); const allWins = wins(all);
  return {
    primary: {
      wins: primaryWins, losses: primary.length - primaryWins, played: primary.length,
      winRate: primary.length ? primaryWins / primary.length : 0,
      ci95: apiWilson(primaryWins, primary.length),
    },
    allRuns: {
      wins: allWins, losses: all.length - allWins, played: all.length,
      winRate: all.length ? allWins / all.length : 0,
      ci95: apiWilson(allWins, all.length),
    },
    decisionMedianMs: percentile(times, 0.5), decisionP95Ms: percentile(times, 0.95), decisionsTimed: times.length,
  };
}
// Kept as a local wrapper so the report's CI implementation is explicit.
function apiWilson(wins: number, n: number): [number, number] {
  if (n <= 0) return [0, 1];
  const z = 1.96; const p = wins / n; const denominator = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denominator;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denominator;
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

let dhWeightsGlobal: DHWeights | null = null;
let dhWeightsSha256: string | null = null;
async function main(): Promise<void> {
  const a = parseArgs();
  if (a.candidate === 'neural' && a.mode !== 'latency') {
    throw new Error('neural evaluation uses power-preset search; use --mode=latency for an explicit wall-clock budget');
  }
  if (a.stage === 'screen' && a.seedBase >= 150000000) {
    throw new Error('screening must use a seed base below 150000000; use --stage=final or confirmation for reserved ranges');
  }
  if (a.stage === 'final' && (a.seedBase < 150000000 || a.seedBase >= 260000000)) {
    throw new Error('final evaluation must use the reserved 150000000..259999999 seed range');
  }
  if (a.stage === 'confirmation' && a.seedBase < 260000000) {
    throw new Error('confirmation evaluation must use a seed base >= 260000000');
  }
  const repoRoot = process.cwd();
  const frozen = verifyFrozen(a.frozenDir, repoRoot);
  if (a.dhWeights) {
    // بارگذاری وزن‌های خارجی DeepHokm (هرگز داخل گیت نیستند) + ثبت هش در گزارش
    const text = readFileSync(a.dhWeights, 'utf8');
    dhWeightsSha256 = createHash('sha256').update(text).digest('hex');
  }
  const frozenApi = await loadEngine(a.frozenDir);
  const currentApi = await loadEngine(repoRoot);
  if (a.dhWeights) {
    if (!currentApi.deephokm) throw new Error('deephokm module unavailable in candidate engine');
    dhWeightsGlobal = currentApi.deephokm.decodeDHWeights(JSON.parse(readFileSync(a.dhWeights, 'utf8')));
  }
  let weightsSha256: string | null = null;
  if (a.weights && a.candidate !== 'neural') throw new Error('--weights is only valid with --candidate=neural');
  if (a.omega && a.candidate !== 'omega') throw new Error('--omega is only valid with --candidate=omega');
  if (a.dhWeights && a.candidate !== 'omega') throw new Error('--dh-weights requires --candidate=omega');
  if (a.dhWeights && a.mode !== 'latency') throw new Error('DeepHokm prior evaluation uses latency mode (forward-pass cost counts)');
  if (a.candidate === 'neural' && a.weights) {
    weightsSha256 = createHash('sha256').update(readFileSync(a.weights)).digest('hex');
    currentApi.neural.setNeuralWeightsForTest({ policy: currentApi.neural.decodePackedPolicy(readPackedPolicy(a.weights)), trump: null });
  } else if (a.candidate === 'neural') {
    weightsSha256 = createHash('sha256').update(readFileSync(join(repoRoot, 'src/core/neural-weights.ts'))).digest('hex');
  }
  const configMatch = a.config.match(/^(\d+)x(\d+)$/);
  if (!configMatch) throw new Error('config must look like 4x1');
  const nPlayers = parseInt(configMatch[1], 10); const nDecks = parseInt(configMatch[2], 10);
  if (nPlayers < 4 || nPlayers % 2 !== 0 || nDecks < 1) throw new Error('independent harness requires an even player count >= 4 and at least one deck');
  if (a.protocol === 'A' && nPlayers !== 4) throw new Error('Protocol A currently requires 4 players (two teams)');
  const cfgHash = (nPlayers * 131 + nDecks * 17) | 0;
  const teamCount = nPlayers / 2;
  const seatsForTeam = (team: number) => Array.from({ length: nPlayers }, (_, s) => s)
    .filter((s) => frozenApi.rules.teamOfSeat(s, nPlayers) === team);
  const records: MatchRecord[] = [];
  const timesByProtocol: Record<'A' | 'B', PolicyTimes> = {
    A: { candidate: [], baseline: [], opponent: [] },
    B: { candidate: [], baseline: [], opponent: [] },
  };
  const planCache = new Map<string, RoundPlan>();
  const getPlan = (matchSeed: number, hakimSeat: number): RoundPlan => {
    const key = `${matchSeed}|${hakimSeat}|${nPlayers}|${nDecks}`;
    let plan = planCache.get(key);
    if (!plan) { plan = makeRoundPlan(frozenApi, a, nPlayers, nDecks, matchSeed, hakimSeat); planCache.set(key, plan); }
    return plan;
  };
  const execute = (spec: {
    protocol: 'A' | 'B'; seedIdx: number; swap: number; run: 'X' | 'Y';
    matchSeed: number; plan: RoundPlan; candidateTeam: number; baselineTeam: number;
    candidateSeats: number[]; baselineSeats: number[]; partnerSeat: number | null; opponentSeats: number[];
    policies: SeatPolicy[]; policyErrors: string[];
  }): MatchRecord => {
    const { protocol, seedIdx, swap, run, matchSeed, plan, candidateTeam, baselineTeam,
      candidateSeats, baselineSeats, partnerSeat, opponentSeats, policies, policyErrors } = spec;
    let outcome: MatchOutcome; let error: string | undefined;
    try { outcome = playControlledMatch(frozenApi, plan, policies); }
    catch (caught) {
      error = caught instanceof Error ? caught.message : String(caught);
      outcome = { winnerTeam: -1, roundsPlayed: 0, roundAttempts: 0, illegalMoves: 0, scores: [], decisions: [], roundResults: [], roundsWonByTeam: [] };
    }
    const candidateWin = candidateSeats.length ? outcome.winnerTeam === candidateTeam : null;
    const baselineWin = baselineSeats.length ? outcome.winnerTeam === baselineTeam : null;
    return {
      protocol, seedIdx, swap, run, matchSeed, planHash: plan.hash, plannedRounds: plan.rounds.length,
      initialHakimSeat: plan.initialHakimSeat, candidateTeam, baselineTeam, candidateSeats, baselineSeats,
      partnerSeat, opponentSeats, candidateWin, baselineWin, winnerTeam: outcome.winnerTeam,
      roundsPlayed: outcome.roundsPlayed, illegalMoves: outcome.illegalMoves, scores: outcome.scores,
      roundResults: outcome.roundResults, ...(error ? { error } : {}), policyErrors,
    };
  };

  const started = performance.now(); const cpuStart = process.cpuUsage(); const memoryStart = process.memoryUsage();
  const protocols = a.protocol === 'both' ? ['A', 'B'] as const : [a.protocol];
  for (const protocol of protocols) {
    for (let seedIdx = 0; seedIdx < a.seeds; seedIdx++) {
      for (let swap = 0; swap < teamCount; swap++) {
        // The freeze contract requires swap to change seats only. In particular,
        // do not salt the deal seed or initial hakim with swap.
        const matchSeed = (a.seedBase + seedIdx * 1009 + cfgHash * 7919) | 0;
        const initialHakimSeat = seedIdx % nPlayers;
        const plan = getPlan(matchSeed, initialHakimSeat);
        if (protocol === 'A') {
          // X: candidate team=swap, baseline team=1-swap.
          // Y: reverse those roles. Thus X candidate and Y baseline occupy the
          // same physical team/seats, while the other team is also reversed.
          for (const run of ['X', 'Y'] as const) {
            const candidateTeam = run === 'X' ? swap : 1 - swap;
            const baselineTeam = 1 - candidateTeam;
            const candidateSeats = seatsForTeam(candidateTeam);
            const baselineSeats = seatsForTeam(baselineTeam);
            const policyErrors: string[] = []; const times = timesByProtocol.A;
            const policies = Array.from({ length: nPlayers }, (_, seat) => {
              if (candidateSeats.includes(seat)) return candidatePolicy(currentApi, times.candidate, policyErrors, a);
              return pimcPolicy(frozenApi, times.baseline, policyErrors, 'v1', a);
            });
            records.push(execute({ protocol, seedIdx, swap, run, matchSeed, plan, candidateTeam, baselineTeam,
              candidateSeats, baselineSeats, partnerSeat: null, opponentSeats: [], policies, policyErrors }));
          }
        } else {
          const team = swap;
          const teamSeats = seatsForTeam(team);
          const candidateSeat = teamSeats[(seedIdx + swap) % teamSeats.length];
          const partnerSeat = frozenApi.rules.partnerSeat(candidateSeat, nPlayers);
          if (partnerSeat === null) throw new Error('Protocol B requires a fixed partner seat');
          const opponentSeats = Array.from({ length: nPlayers }, (_, s) => s)
            .filter((s) => frozenApi.rules.teamOfSeat(s, nPlayers) !== team);
          for (const run of ['X', 'Y'] as const) {
            const policyErrors: string[] = []; const times = timesByProtocol.B;
            const policies = Array.from({ length: nPlayers }, (_, seat) => {
              if (seat === candidateSeat) {
                return run === 'X'
                  ? candidatePolicy(currentApi, times.candidate, policyErrors, a)
                  : pimcPolicy(frozenApi, times.baseline, policyErrors, 'v1', a);
              }
              if (seat === partnerSeat) return timedPolicy(frozenApi.simulate.tacticalV3Policy(), [], policyErrors);
              return pimcPolicy(frozenApi, times.opponent, policyErrors, 'v1', a);
            });
            records.push(execute({
              protocol, seedIdx, swap, run, matchSeed, plan, candidateTeam: team, baselineTeam: team,
              candidateSeats: run === 'X' ? [candidateSeat] : [], baselineSeats: run === 'Y' ? [candidateSeat] : [],
              partnerSeat, opponentSeats, policies, policyErrors,
            }));
          }
        }
      }
      console.log(`${protocol}: seed ${seedIdx + 1}/${a.seeds} (${Math.round(performance.now() - started)} ms)`);
    }
  }

  const summary: Record<string, unknown> = {};
  for (const protocol of protocols) {
    const rs = records.filter((r) => r.protocol === protocol);
    const byPair = new Map<string, { X?: MatchRecord; Y?: MatchRecord }>();
    for (const r of rs) {
      const key = `${r.seedIdx}|${r.swap}`; const pair = byPair.get(key) ?? {}; pair[r.run] = r; byPair.set(key, pair);
    }
    let b = 0; let c = 0; let paired = 0;
    for (const pair of byPair.values()) {
      if (!pair.X || !pair.Y || !isValid(pair.X) || !isValid(pair.Y)) continue;
      if (pair.X.candidateWin === null || pair.Y.baselineWin === null) continue;
      paired++;
      if (pair.X.candidateWin && !pair.Y.baselineWin) b++;
      if (!pair.X.candidateWin && pair.Y.baselineWin) c++;
    }
    const test = mcnemar(b, c); const times = timesByProtocol[protocol];
    const candidatePrimary = rate(rs, 'candidate', times.candidate).primary as { ci95: [number, number] };
    summary[protocol] = {
      matches: rs.length, validMatches: rs.filter(isValid).length, pairedObservations: paired,
      candidate: rate(rs, 'candidate', times.candidate), baseline: rate(rs, 'baseline', times.baseline),
      paired: { candidateWinsDiscordant: b, baselineWinsDiscordant: c, mcnemarP: test.p, method: test.method },
      illegalMoves: rs.reduce((n, r) => n + r.illegalMoves, 0),
      failures: rs.filter((r) => r.error || r.policyErrors.length > 0).length,
      invalidMatches: rs.filter((r) => r.illegalMoves > 0).length,
      candidateSeats: [...new Set(rs.flatMap((r) => r.candidateSeats))].sort((x, y) => x - y),
      partnerSeats: [...new Set(rs.map((r) => r.partnerSeat).filter((s): s is number => s !== null))].sort((x, y) => x - y),
      opponentDecisionMedianMs: percentile(times.opponent, 0.5), opponentDecisionP95Ms: percentile(times.opponent, 0.95),
      screeningTarget80LowerBoundMet: candidatePrimary.ci95[0] >= 0.8,
    };
  }
  const report = {
    generatedAt: new Date().toISOString(), args: a, stage: a.stage, frozen, currentRevision: currentHead(),
    modelWeights: a.candidate === 'neural'
      ? { source: a.weights || 'checked-in src/core/neural-weights.ts', sha256: weightsSha256 }
      : a.dhWeights
        ? { source: 'external DeepHokm qhybrid_k6144 (converted JSON, not committed)', sha256: dhWeightsSha256, npzSha256: '6dbc75e4bc98752a46b8549ba2b604f8e5c10893fe2a85aaefddb4c0c4170986', revision: '029facfea6f1779d572a4f93d38f1e0d1504dfac' }
        : null,
    modeNote: a.mode === 'fixed'
      ? 'Equal fixed sampled-world budget; recommendMove enforces a minimum of 12 worlds.'
      : a.candidate === 'neural'
        ? `Equal wall-clock budget for neural (${a.powerMode}) and frozen PIMC; different search algorithms may sample different world counts. This is not an equal-compute comparison.`
        : 'Equal wall-clock budget; the optimized engine may sample more worlds. This is not an equal-compute comparison.',
    refereeNote: 'Both X/Y runs use the frozen archive as referee and the same precomputed round plan (hands, trump, round seeds, and hakim seats). Hakim rotates by round index so later deals do not depend on divergent earlier winners.',
    pairingNote: 'Protocol A reverses candidate/baseline teams in Y. Protocol B replaces only the candidate policy at the same seat in Y, with the same fixed tactical-v3 partner and frozen PIMC opponents. Primary McNemar compares X candidate with Y baseline on the same physical team/seat.',
    protocols: summary, matches: records,
    resources: {
      elapsedMs: Math.round(performance.now() - started), cpuUsage: process.cpuUsage(cpuStart),
      memoryStart, memoryEnd: process.memoryUsage(), logicalCpus: cpus().length,
      totalMemoryBytes: totalmem(), node: process.version, browserLatencyMeasured: false,
    },
    note: `Raw outcomes are retained for independent aggregation. Stage: ${a.stage}. Simulation results only; browser latency was not measured. Final and confirmation seed ranges are reserved separately from screening.`, 
  };
  mkdirSync(dirname(a.out), { recursive: true });
  writeFileSync(a.out, JSON.stringify(report, null, 2), 'utf8');
  console.log(JSON.stringify({ frozen, protocols: summary, resources: report.resources }, null, 2));
  console.log(`Wrote ${a.out}`);
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
