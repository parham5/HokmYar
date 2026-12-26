// Allocation-conscious rollout engine.  This module deliberately has no
// runtime dependency on ai.ts: ai.ts may use it without creating a cycle.
// The public, reference implementation remains in ai.ts; this fast path is
// used by search after equivalence tests prove identical rollouts.
import { cardSuit } from './cards';
import { teamOfSeat, trickWinner } from './rules';
import type { PolicyCtx, SimMeta, SimState } from './ai';

interface Play {
  seat: number;
  cardId: number;
}

/**
 * Same rules and guard as ai.ts:simulateToEnd, but reuses the play objects,
 * context, ordered-play scratch array, and seat mask.  Callbacks are synchronous
 * and must not retain/mutate the supplied PolicyCtx (the tactical policies in
 * this repository already satisfy that contract).
 */
export function simulateToEndFast(
  sim: SimState,
  meta: SimMeta,
  choose: (seat: number, hand: number[], ctx: PolicyCtx) => number,
): number[] {
  const n = meta.nPlayers;
  if (!sim.voids) sim.voids = Array.from({ length: n }, () => []);
  if (sim.trumpPlayed === undefined) sim.trumpPlayed = 0;
  const totalTrumpCopies = (meta.nDecks ?? 1) * 13;
  // Never mutate play objects owned by an Observable or a caller.  The
  // reference copies the array but not its objects; this path must also copy
  // the objects before putting them in its reusable pool.
  const plays = sim.plays.map((p) => ({ seat: p.seat, cardId: p.cardId }));
  sim.plays = plays;
  const ordered: Play[] = [];
  const playPool: Play[] = [];
  for (let i = 0; i < plays.length; i++) playPool[i] = plays[i];
  const played = new Array<boolean>(n).fill(false);
  const ctx: PolicyCtx = {
    trump: meta.trump, plays, leader: sim.leader, mySeat: sim.leader, partnerSeat: null,
    nPlayers: n, tricksByTeam: sim.tricksByTeam, scores: meta.scores,
    hakimSeat: meta.hakimSeat, handSize: meta.handSize, winTricks: meta.winTricks,
    voidSuits: sim.voids, trumpPlayedCount: sim.trumpPlayed, totalTrumpCopies,
  };
  const finished = (): boolean => {
    if (sim.tricksPlayed >= meta.handSize) return true;
    for (let i = 0; i < sim.tricksByTeam.length; i++) {
      if (sim.tricksByTeam[i] >= meta.winTricks) return true;
    }
    return false;
  };
  let guard = 0;
  while (!finished() && guard++ < meta.handSize + 2) {
    const leader = sim.leader;
    ctx.plays = plays;
    ctx.leader = leader;
    played.fill(false);
    for (let i = 0; i < plays.length; i++) {
      const seat = plays[i].seat;
      if (seat >= 0 && seat < n) played[seat] = true;
    }
    for (let off = 0; off < n; off++) {
      const seat = (leader + off) % n;
      if (played[seat]) continue;
      ctx.mySeat = seat;
      ctx.partnerSeat = meta.partnerOf(seat);
      ctx.trumpPlayedCount = sim.trumpPlayed;
      const card = choose(seat, sim.hands[seat], ctx);
      const idx = sim.hands[seat].indexOf(card);
      if (idx >= 0) sim.hands[seat].splice(idx, 1);
      const playIndex = plays.length;
      let play = playPool[playIndex];
      if (!play) {
        play = { seat, cardId: card };
        playPool[playIndex] = play;
      } else {
        play.seat = seat;
        play.cardId = card;
      }
      plays.push(play);
      played[seat] = true;
      if (cardSuit(card) === meta.trump) sim.trumpPlayed++;
      if (plays.length > 1) {
        const leadSuitNow = cardSuit(plays[0].cardId);
        if (cardSuit(card) !== leadSuitNow && !sim.voids[seat].includes(leadSuitNow)) {
          sim.voids[seat].push(leadSuitNow);
        }
      }
    }
    // The reference builds this ordered view with find(); reuse both arrays
    // and object identities instead of allocating a new array per trick.
    ordered.length = 0;
    for (let off = 0; off < n; off++) {
      const seat = (leader + off) % n;
      for (let i = 0; i < plays.length; i++) {
        if (plays[i].seat === seat) { ordered.push(plays[i]); break; }
      }
    }
    const winner = trickWinner(ordered, meta.trump) ?? leader;
    sim.tricksByTeam[teamOfSeat(winner, n)]++;
    sim.tricksPlayed++;
    plays.length = 0;
    sim.leader = winner;
  }
  return sim.tricksByTeam;
}
