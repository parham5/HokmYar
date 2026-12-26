import { describe, expect, it } from 'vitest';
import {
  simulateToEnd, tacticalMove, tacticalMoveV3,
  type PolicyCtx, type SimMeta, type SimState,
} from '../src/core/ai';
import { mulberry32 } from '../src/core/ai-helpers';
import { DEFAULT_RULES, deriveTable, partnerSeat } from '../src/core/rules';
import { simulateToEndFast } from '../src/core/sim-fast';
import { dealRound } from '../src/core/simulate';

function cloneState(s: SimState): SimState {
  return {
    hands: s.hands.map((h) => [...h]), plays: s.plays.map((p) => ({ ...p })),
    leader: s.leader, tricksByTeam: [...s.tricksByTeam], tricksPlayed: s.tricksPlayed,
    voids: s.voids?.map((v) => [...v]), trumpPlayed: s.trumpPlayed,
  };
}

function makeMeta(n: number, decks: number, trump: number, hakim: number, handSize: number, winTricks: number): SimMeta {
  const rules = { ...DEFAULT_RULES };
  return {
    teamCount: n % 2 === 0 ? n / 2 : n, nDecks: decks, nPlayers: n, trump: trump as 0 | 1 | 2 | 3,
    handSize, winTricks, hakimSeat: hakim, userSeat: 0,
    partnerOf: (seat) => partnerSeat(seat, n), scores: [0, 0], rules,
  };
}

describe('fast rollout equivalence', () => {
  it('does not mutate play objects shared with a caller observable', () => {
    const rules = { ...DEFAULT_RULES };
    const { hands } = dealRound(4, 1, rules, 123456, 0);
    const sharedPlays = [{ seat: 1, cardId: hands[1][0] }, { seat: 2, cardId: hands[2][0] }];
    const sharedCopy = sharedPlays.map((p) => ({ ...p }));
    const remaining = hands.map((h) => [...h]);
    for (const p of sharedPlays) remaining[p.seat].splice(remaining[p.seat].indexOf(p.cardId), 1);
    const sim: SimState = {
      hands: remaining, plays: [...sharedPlays], leader: 0, tricksByTeam: [0, 0], tricksPlayed: 0,
      voids: [[], [], [], []], trumpPlayed: 0,
    };
    const meta = makeMeta(4, 1, 0, 0, 13, 7);
    simulateToEndFast(sim, meta, (_seat, hand, ctx) => tacticalMove(hand, ctx));
    expect(sharedPlays).toEqual(sharedCopy);
  });

  it('matches the reference state and final tricks on deterministic varied states', () => {
    let cases = 0;
    for (const [n, decks] of [[3, 1], [4, 1], [5, 1], [6, 1], [4, 2]] as const) {
      for (let seed = 0; seed < 12; seed++) {
        const rules = { ...DEFAULT_RULES };
        const d = deriveTable({ nPlayers: n, nDecks: decks, rules });
        const hakim = seed % n;
        const trump = (seed * 3 + 1) % 4 as 0 | 1 | 2 | 3;
        const { hands } = dealRound(n, decks, rules, 800000 + seed * 1009 + n * 17 + decks, hakim);
        const done = seed % 4;
        const remaining = hands.map((h) => [...h]);
        // Remove a deterministic number of cards from each seat to model an
        // already-played prefix; the rollout itself only needs legal hands.
        for (let seat = 0; seat < n; seat++) {
          for (let k = 0; k < done; k++) remaining[seat].splice((seed + k * 3 + seat) % remaining[seat].length, 1);
        }
        const partial = seed % 3 === 0 ? Math.min(2, n - 1) : 0;
        const plays: { seat: number; cardId: number }[] = [];
        for (let off = 0; off < partial; off++) {
          const seat = (hakim + off) % n;
          if (remaining[seat].length) plays.push({ seat, cardId: remaining[seat].shift()! });
        }
        const tricksByTeam = new Array(d.teamCount).fill(0);
        for (let k = 0; k < done; k++) tricksByTeam[(seed + k) % d.teamCount]++;
        const initial: SimState = {
          hands: remaining, plays, leader: plays.length ? plays[0].seat : hakim,
          tricksByTeam, tricksPlayed: done,
          voids: Array.from({ length: n }, (_, seat) => seed % 5 === 0 && seat !== 0 ? [(seed + seat) % 4 as 0 | 1 | 2 | 3] : []),
          trumpPlayed: done * n,
        };
        const meta = makeMeta(n, decks, trump, hakim, d.handSize, d.winTricks);
        for (const version of ['v2', 'v3'] as const) {
          const choose = (seat: number, hand: number[], ctx: PolicyCtx) => version === 'v2'
            ? tacticalMove(hand, ctx) : tacticalMoveV3(hand, ctx);
          const a = simulateToEnd(cloneState(initial), meta, choose);
          const b = simulateToEndFast(cloneState(initial), meta, choose);
          expect(b).toEqual(a);
          const sa = cloneState(initial); const sb = cloneState(initial);
          simulateToEnd(sa, meta, choose); simulateToEndFast(sb, meta, choose);
          expect(sb.hands).toEqual(sa.hands);
          expect(sb.plays).toEqual(sa.plays);
          expect(sb.leader).toBe(sa.leader);
          expect(sb.tricksPlayed).toBe(sa.tricksPlayed);
          expect(sb.tricksByTeam).toEqual(sa.tricksByTeam);
          expect(sb.voids).toEqual(sa.voids);
          expect(sb.trumpPlayed).toBe(sa.trumpPlayed);
          cases++;
        }
      }
    }
    expect(cases).toBeGreaterThan(100);
  }, 120000);
});
