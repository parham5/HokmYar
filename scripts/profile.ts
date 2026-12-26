// Reproducible CPU profile for the current simulation/search implementation.
// Run: npx tsx scripts/profile.ts --matches=4 --samples=16 --out=docs/profile-before.json
import { mkdirSync, writeFileSync } from 'node:fs';
import {
  DEFAULT_V3_PARAMS, buildObservable, metaFromObservable, recommendMove, sampleWorld, simulateToEnd,
  tacticalMoveV3, tacticalMoveV3Reference, type Observable, type SimState,
} from '../src/core/ai';
import { tacticalMoveV3Fast } from '../src/core/tactical-fast';
import { mulberry32 } from '../src/core/ai-helpers';
import { simulateToEndFast } from '../src/core/sim-fast';
import { DEFAULT_RULES, deriveTable } from '../src/core/rules';
import { dealRound, playMatch, pimcPolicy, tacticalV3Policy, type SeatPolicy } from '../src/core/simulate';

interface Args { matches: number; samples: number; out: string }
function args(): Args {
  const out: Args = { matches: 4, samples: 16, out: 'docs/profile.json' };
  for (const raw of process.argv.slice(2)) {
    const m = raw.match(/^--([^=]+)=(.*)$/); if (!m) continue;
    if (m[1] === 'matches') out.matches = Math.max(1, Number(m[2]) || 4);
    if (m[1] === 'samples') out.samples = Math.max(1, Number(m[2]) || 16);
    if (m[1] === 'out') out.out = m[2];
  }
  return out;
}
function percentile(values: number[], q: number): number {
  if (!values.length) return 0;
  const a = [...values].sort((x, y) => x - y);
  return a[Math.min(a.length - 1, Math.floor(q * a.length))];
}
function makeObservable(): Observable {
  const rules = { ...DEFAULT_RULES };
  const nPlayers = 4; const nDecks = 1;
  const d = deriveTable({ nPlayers, nDecks, rules });
  const { hands } = dealRound(nPlayers, nDecks, rules, 123456789, 0);
  return {
    nPlayers, nDecks, handSize: d.handSize, winTricks: d.winTricks, teamCount: d.teamCount,
    userSeat: 0, hakimSeat: 0, trump: 0, scores: [0, 0], tricksByTeam: [0, 0], rules,
    leader: 0, leadSuit: null, currentPlays: [], tricksPlayed: 0,
    userHand: [...hands[0]], knownOthers: Array.from({ length: nPlayers }, () => new Array(52).fill(0)),
    discardsKnown: new Array(52).fill(0), inferredDiscards: new Array(52).fill(0),
    voidSuits: Array.from({ length: nPlayers }, () => []), capacities: new Array(nPlayers).fill(d.handSize),
    playedCounts: new Array(52).fill(0), history: [], trickWinners: [],
  };
}
function time(label: string, iterations: number, fn: () => void): { label: string; iterations: number; totalMs: number; perIterationMs: number } {
  // Warm up once so JIT compilation is not mistaken for steady-state cost.
  fn();
  const t0 = performance.now();
  for (let i = 0; i < iterations; i++) fn();
  const totalMs = performance.now() - t0;
  const row = { label, iterations, totalMs, perIterationMs: totalMs / iterations };
  console.log(`${label}: ${row.perIterationMs.toFixed(3)} ms/iteration (${iterations} iterations)`);
  return row;
}

function main(): void {
  const a = args();
  const o = makeObservable();
  const rows: unknown[] = [];
  rows.push(time('sampleWorld', 500, () => { sampleWorld(o, mulberry32(1)); }));
  const rollout = (fast: boolean, fastTactical: boolean) => {
    const world = sampleWorld(o, mulberry32(2))!;
    const d = deriveTable({ nPlayers: o.nPlayers, nDecks: o.nDecks, rules: o.rules });
    const sim: SimState = {
      hands: world.hands, plays: [], leader: o.hakimSeat,
      tricksByTeam: [0, 0], tricksPlayed: 0, voids: Array.from({ length: o.nPlayers }, () => []), trumpPlayed: 0,
    };
    const meta = metaFromObservable({ ...o, handSize: d.handSize, winTricks: d.winTricks });
    const choose = (_seat: number, hand: number[], ctx: Parameters<typeof tacticalMoveV3>[1]) => fastTactical
      ? tacticalMoveV3Fast(hand, ctx, DEFAULT_V3_PARAMS) : tacticalMoveV3Reference(hand, ctx);
    if (fast) simulateToEndFast(sim, meta, choose); else simulateToEnd(sim, meta, choose);
  };
  rows.push(time('rollout reference + tactical reference', 100, () => rollout(false, false)));
  rows.push(time('rollout reference + tactical fast', 100, () => rollout(false, true)));
  rows.push(time('rollout fast + tactical reference', 100, () => rollout(true, false)));
  rows.push(time('rollout fast + tactical fast', 100, () => rollout(true, true)));
  const recommendations: number[] = [];
  for (let i = 0; i < 3; i++) {
    const t0 = performance.now();
    recommendMove(o, { budgetMs: 1000, seed: 1000 + i, fixedSamples: a.samples, useExactEndgame: false });
    recommendations.push(performance.now() - t0);
  }
  rows.push({ label: 'recommendMove fixed worlds', iterations: recommendations.length, medianMs: percentile(recommendations, 0.5), valuesMs: recommendations });
  console.log(`recommendMove fixed worlds: median ${percentile(recommendations, 0.5).toFixed(3)} ms`);

  const matchRows: unknown[] = [];
  const runMatches = (name: string, makePolicies: () => SeatPolicy[]) => {
    const times: number[] = [];
    let illegal = 0; let rounds = 0;
    for (let i = 0; i < a.matches; i++) {
      const t0 = performance.now();
      const result = playMatch({ nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES }, seed: 700000001 + i * 1009, hakimSeat: i % 4, policies: makePolicies() });
      times.push(performance.now() - t0); illegal += result.illegalMoves; rounds += result.roundsPlayed;
    }
    const row = { label: name, matches: a.matches, rounds, illegalMoves: illegal, medianMatchMs: percentile(times, 0.5), p95MatchMs: percentile(times, 0.95), valuesMs: times };
    matchRows.push(row); console.log(`${name}: median ${row.medianMatchMs.toFixed(1)} ms/match, ${illegal} illegal moves`);
  };
  runMatches('tactical-v3 all seats', () => Array.from({ length: 4 }, () => tacticalV3Policy()));
  runMatches('PIMC v1 fixed worlds + tactical opponents', () => [
    pimcPolicy({ budgetMs: 1000, variant: 'v1', fixedSamples: a.samples }),
    tacticalV3Policy(),
    pimcPolicy({ budgetMs: 1000, variant: 'v1', fixedSamples: a.samples }),
    tacticalV3Policy(),
  ]);

  const report = {
    generatedAt: new Date().toISOString(), args: a,
    hardware: { platform: process.platform, arch: process.arch, cpus: (globalThis as unknown as { navigator?: { hardwareConcurrency?: number } }).navigator?.hardwareConcurrency ?? null, memoryUsage: process.memoryUsage() },
    note: 'Local CPU measurements only; not browser or physical-device results. Fixed-sample PIMC avoids wall-clock budget noise.',
    micro: rows, matches: matchRows,
  };
  mkdirSync(a.out.split('/').slice(0, -1).join('/') || '.', { recursive: true });
  writeFileSync(a.out, JSON.stringify(report, null, 2), 'utf8');
  console.log(`Wrote ${a.out}`);
}
main();
