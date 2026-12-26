import { describe, expect, it } from 'vitest';
import {
  DEFAULT_V3_PARAMS, tacticalMoveReference, tacticalMoveV3Reference,
  type PolicyCtx, type TacticalParams,
} from '../src/core/ai';
import { mulberry32 } from '../src/core/ai-helpers';
import { partnerSeat } from '../src/core/rules';
import { tacticalMoveFast, tacticalMoveV3Fast } from '../src/core/tactical-fast';

describe('tactical fast-path parity', () => {
  it('returns the identical card on varied legal observations and parameters', () => {
    const rng = mulberry32(0x51a7c0de);
    let checked = 0;
    for (let trial = 0; trial < 5000; trial++) {
      const n = 3 + Math.floor(rng() * 5); // 3..7 players
      const decks = trial % 7 === 0 ? 2 : 1;
      const handSize = 3 + Math.floor(rng() * 10);
      const hand: number[] = [];
      const used = new Set<number>();
      for (let i = 0; i < handSize; i++) {
        let c = Math.floor(rng() * 52);
        if (decks === 1 && used.has(c)) c = (c + 1 + Math.floor(rng() * 51)) % 52;
        hand.push(c); used.add(c);
      }
      const trump = Math.floor(rng() * 4) as 0 | 1 | 2 | 3;
      const mySeat = Math.floor(rng() * n);
      const playCount = Math.floor(rng() * n); // includes leading and partial tricks
      const plays: { seat: number; cardId: number }[] = [];
      const leader = Math.floor(rng() * n);
      for (let k = 0; k < playCount; k++) {
        const seat = (leader + k) % n;
        let card = Math.floor(rng() * 52);
        // Keep the current trick's cards distinct from the acting hand when
        // possible; this is only a policy-input parity test, not a referee.
        if (hand.includes(card)) card = (card + 7) % 52;
        plays.push({ seat, cardId: card });
      }
      const lead = plays.length ? Math.floor(plays[0].cardId / 13) as 0 | 1 | 2 | 3 : null;
      const voidSuits = Array.from({ length: n }, () => Array.from({ length: 4 }, () => rng() < 0.15 ? (Math.floor(rng() * 4) as 0 | 1 | 2 | 3) : null).filter((x): x is 0 | 1 | 2 | 3 => x !== null));
      const teamCount = n % 2 === 0 ? n / 2 : n;
      const tricksByTeam = Array.from({ length: teamCount }, () => Math.floor(rng() * 4));
      const handSizeCtx = Math.max(handSize, tricksByTeam.reduce((a, b) => a + b, 0) + 1);
      const winTricks = Math.max(1, Math.floor(handSizeCtx / 2) + 1);
      const ctx: PolicyCtx = {
        trump, plays, leader, mySeat, partnerSeat: partnerSeat(mySeat, n), nPlayers: n,
        tricksByTeam, scores: Array.from({ length: teamCount }, () => Math.floor(rng() * 4)), hakimSeat: Math.floor(rng() * n),
        handSize: handSizeCtx, winTricks, voidSuits,
        trumpPlayedCount: Math.floor(rng() * 14 * decks), totalTrumpCopies: 13 * decks,
      };
      void lead;
      expect(tacticalMoveFast(hand, ctx)).toBe(tacticalMoveReference(hand, ctx));
      const params: TacticalParams = { ...DEFAULT_V3_PARAMS };
      if (trial % 3 === 0) {
        params.leadLen = 4 + rng() * 8;
        params.leadAce = rng() * 20;
        params.leadTrumpMany = rng() * 12;
        params.leadTrumpOne = rng() * 12;
        params.leadPartnerVoid = rng() * 30;
        params.leadOppVoid = rng() * 8;
        params.leadMustWinAce = rng() * 25;
        params.trumpInMinCount = 1 + Math.floor(rng() * 4);
        params.overtrumpMinBeaters = 1 + Math.floor(rng() * 3);
        params.aceSaveUnseen = Math.floor(rng() * 5);
        params.duckForPartnerAfter = 8 + Math.floor(rng() * 8);
        params.discardShortMaxLen = Math.floor(rng() * 4);
        params.discardHighPenalty = rng() * 10;
        params.katTrumpIn = rng() < 0.5 ? 0 : 1;
        params.leadTrumpHigh = rng() < 0.5 ? 0 : 1;
      }
      expect(tacticalMoveV3Fast(hand, ctx, params)).toBe(tacticalMoveV3Reference(hand, ctx, params));
      checked++;
    }
    expect(checked).toBe(5000);
  }, 120000);
});
