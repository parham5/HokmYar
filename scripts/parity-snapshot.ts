// Deterministic cross-revision parity snapshot.  Run in two checkouts and diff
// the JSON; no wall-clock budget is used for the recorded decisions.
import { writeFileSync } from 'node:fs';
import { makeCard } from '../src/core/cards';
import { DEFAULT_RULES, deriveTable, partnerSeat } from '../src/core/rules';
import { beginDeal, createMatch, currentSeat, playCard, type MatchState } from '../src/core/engine';
import {
  buildObservable, ismctsRecommend, recommendMove, recommendMoveV2, tacticalMove,
} from '../src/core/ai';
import { mulberry32, shuffleInPlace } from '../src/core/ai-helpers';
import { playMatch, pimcPolicy, tacticalV3Policy } from '../src/core/simulate';

function state(seed: number): { s: MatchState; hands: number[][] } {
  const config = { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } };
  const d = deriveTable(config);
  const pool = Array.from({ length: 52 }, (_, i) => i);
  shuffleInPlace(pool, mulberry32(seed));
  const hands = Array.from({ length: 4 }, (_, i) => pool.slice(i * d.handSize, (i + 1) * d.handSize));
  const s = createMatch({ config, players: [0, 1, 2, 3].map((i) => ({ name: `n${i}` })), userSeat: 0, hakimSeat: 0 });
  beginDeal(s); s.trump = 0; s.userHand = [...hands[0]]; s.phase = 'playing';
  return { s, hands };
}
function recView(rec: ReturnType<typeof recommendMove>) {
  return { best: rec.best, options: rec.options.map((o) => ({ cardId: o.cardId, matchValue: o.matchValue, roundWinProb: o.roundWinProb, expectedTeamTricks: o.expectedTeamTricks, samples: o.samples })), samples: rec.samples };
}
const output: { recommendations: unknown[]; matches: unknown[] } = { recommendations: [], matches: [] };
for (const seed of [11, 23, 37, 55, 101, 777]) {
  const { s, hands } = state(seed); const remaining = hands.map((h) => [...h]);
  for (let step = 0; step < 8 && s.phase === 'playing'; step++) {
    const seat = currentSeat(s)!;
    if (seat === s.userSeat) {
      const obs = buildObservable(s)!;
      const a = recommendMove(obs, { budgetMs: 1000, seed: 9000 + seed * 10 + step, fixedSamples: 24, useExactEndgame: false });
      const b = recommendMoveV2(obs, { budgetMs: 1000, seed: 9000 + seed * 10 + step, fixedSamples: 24, rollout: 'v3', useExactEndgame: false });
      const c = ismctsRecommend(obs, { budgetMs: 1000, seed: 9000 + seed * 10 + step, fixedIterations: 24 });
      (output.recommendations as unknown[]).push({ seed, step, pimc: recView(a), pimc2: recView(b), ismcts: recView(c) });
    }
    const lead = s.currentTrick?.plays[0] ? Math.floor(s.currentTrick.plays[0].cardId / 13) as 0 | 1 | 2 | 3 : null;
    const legal = remaining[seat].filter((c) => lead === null || Math.floor(c / 13) === lead);
    const card = seat === s.userSeat ? recommendMove(buildObservable(s)!, { budgetMs: 1000, seed: 9000 + seed * 10 + step, fixedSamples: 12, useExactEndgame: false }).best! : tacticalMove(remaining[seat], {
      trump: 0, plays: s.currentTrick?.plays ?? [], leader: s.currentTrick?.leader ?? seat, mySeat: seat,
      partnerSeat: partnerSeat(seat, 4), nPlayers: 4, tricksByTeam: [...s.tricksByTeam], scores: [...s.scores],
      hakimSeat: 0, handSize: 13, winTricks: 7, voidSuits: [[], [], [], []], trumpPlayedCount: 0, totalTrumpCopies: 13,
    });
    remaining[seat] = remaining[seat].filter((c) => c !== card); playCard(s, seat, card);
  }
}
for (const seed of [9090, 9191, 9292]) {
  const makePimc = () => pimcPolicy({ budgetMs: 1000, variant: 'v1', fixedSamples: 12 });
  const out = playMatch({ nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES }, seed, hakimSeat: seed % 4,
    policies: [makePimc(), tacticalV3Policy(), makePimc(), tacticalV3Policy()], collectDecisionsFor: new Set([0, 2]) });
  (output.matches as unknown[]).push({ seed, winnerTeam: out.winnerTeam, roundsPlayed: out.roundsPlayed, illegalMoves: out.illegalMoves,
    scores: out.scores, decisions: out.decisions.map((d) => ({ seat: d.seat, roundAttempt: d.roundAttempt, trickIndex: d.trickIndex, cardId: d.cardId, predictedRoundWin: d.predictedRoundWin, samples: d.samples })) });
}
writeFileSync(process.argv[2] ?? '/tmp/hokm-parity.json', JSON.stringify(output, null, 2), 'utf8');
console.log(`wrote ${process.argv[2] ?? '/tmp/hokm-parity.json'}`);
