// Hot-path tactical policies.  The original implementations remain exported
// from ai.ts as tacticalMoveReference/tacticalMoveV3Reference.  Fixed card
// lookup tables and direct scans avoid temporary collections while preserving
// the original stable ordering and tie-breaking rules.
import { teamOfSeat, trickWinner } from './rules';
import type { PolicyCtx, TacticalParams } from './ai';
import type { Suit } from './cards';

const CARD_SUIT = Array.from({ length: 52 }, (_, c) => Math.floor(c / 13) as Suit);
const CARD_RANK = Array.from({ length: 52 }, (_, c) => c % 13);
const suitOf = (c: number): Suit => CARD_SUIT[c];
const rankOf = (c: number): number => CARD_RANK[c];
const strengthOf = (c: number): number => CARD_RANK[c] + 1;

function sortedLegalFromHandFast(hand: number[], lead: Suit | null): number[] {
  let hasLead = false;
  if (lead !== null) {
    for (const c of hand) if (suitOf(c) === lead) { hasLead = true; break; }
  }
  const out: number[] = [];
  for (const c of hand) {
    if (lead === null || !hasLead || suitOf(c) === lead) out.push(c);
  }
  out.sort((a, b) => rankOf(a) - rankOf(b));
  return out;
}

function currentWinningPlayFast(plays: { seat: number; cardId: number }[], trump: Suit) {
  if (!plays.length) return null;
  const wSeat = trickWinner(plays, trump);
  return plays.find((x) => x.seat === wSeat) ?? null;
}

function firstSuit(cards: number[], suit: Suit): number | undefined {
  for (const c of cards) if (suitOf(c) === suit) return c;
  return undefined;
}

function firstBeating(cards: number[], suit: Suit, rank: number): number | undefined {
  for (const c of cards) if (suitOf(c) === suit && rankOf(c) > rank) return c;
  return undefined;
}

function countBeating(cards: number[], suit: Suit, rank: number): number {
  let count = 0;
  for (const c of cards) if (suitOf(c) === suit && rankOf(c) > rank) count++;
  return count;
}

function chooseDiscardFast(
  asc: number[], hand: number[], trump: Suit, shortMaxLen: number, highPenalty: number,
): number | null {
  const suitLen = [0, 0, 0, 0];
  for (const c of hand) suitLen[suitOf(c)]++;
  let hasSide = false;
  let minLen = Infinity;
  for (const c of asc) {
    const su = suitOf(c);
    if (su === trump) continue;
    hasSide = true;
    if (suitLen[su] < minLen) minLen = suitLen[su];
  }
  if (!hasSide) return null;
  let best = -1;
  let bestCost = Infinity;
  for (const c of asc) {
    const su = suitOf(c);
    if (su === trump) continue;
    if (minLen <= shortMaxLen && suitLen[su] !== minLen) continue;
    const rank = rankOf(c);
    const cost = rank + 1 + (rank >= 11 ? highPenalty * (rank - 10) : 0);
    // asc is already in the same stable order as the reference's final sort;
    // strict improvement therefore preserves its first-on-tie behavior.
    if (cost < bestCost) { best = c; bestCost = cost; }
  }
  return best >= 0 ? best : null;
}

function leadMoveFast(
  hand: number[], asc: number[], ctx: PolicyCtx, myTrumpCount: number,
  P: TacticalParams | null, mustWinAll: boolean,
): number {
  const suitOrder: Suit[] = [];
  let seenMask = 0;
  for (const c of hand) {
    const su = suitOf(c);
    const bit = 1 << su;
    if ((seenMask & bit) === 0) { seenMask |= bit; suitOrder.push(su); }
  }
  let bestSuit: Suit = suitOf(asc[asc.length - 1]);
  let bestScore = -Infinity;
  for (const su of suitOrder) {
    let count = 0; let top = 0; let hasAce = false; let hasKing = false;
    for (const c of hand) {
      if (suitOf(c) !== su) continue;
      count++;
      const strength = strengthOf(c);
      if (strength > top) top = strength;
      if (rankOf(c) === 12) hasAce = true;
      if (rankOf(c) === 11) hasKing = true;
    }
    let score: number;
    if (P === null) score = count * 6 + top + (hasAce ? 8 : 0);
    else score = count * P.leadLen + top + (hasAce ? P.leadAce : 0) + (hasAce && hasKing ? 3 : 0);
    if (count >= 5) score += 4;
    if (P !== null && mustWinAll && hasAce) score += P.leadMustWinAce;
    if (su === ctx.trump) {
      if (P === null) {
        score += myTrumpCount >= 3 ? 10 : myTrumpCount === 1 ? -6 : 0;
      } else {
        if (myTrumpCount >= 3) score += P.leadTrumpMany;
        if (myTrumpCount === 1) score -= P.leadTrumpOne;
      }
      if (top >= 12) score += 5;
    } else {
      const partnerVoid = ctx.partnerSeat !== null && (ctx.voidSuits?.[ctx.partnerSeat] ?? []).includes(su);
      let oppVoids = 0;
      for (let seat = 0; seat < ctx.nPlayers; seat++) {
        if (seat === ctx.mySeat || seat === ctx.partnerSeat) continue;
        if ((ctx.voidSuits?.[seat] ?? []).includes(su)) oppVoids++;
      }
      if (P === null) {
        if (partnerVoid) score -= 8 + count * 5;
        score -= oppVoids * 4;
      } else {
        if (partnerVoid) score -= P.leadPartnerVoid;
        score += oppVoids * P.leadOppVoid;
      }
    }
    if (score > bestScore) { bestScore = score; bestSuit = su; }
  }
  let best = -1;
  let bestRank = -1;
  const low = P !== null && bestSuit === ctx.trump && !P.leadTrumpHigh;
  for (const c of hand) {
    if (suitOf(c) !== bestSuit) continue;
    const rank = rankOf(c);
    if (best < 0 || (low ? rank < bestRank : rank > bestRank)) { best = c; bestRank = rank; }
  }
  return best;
}

export function tacticalMoveFast(hand: number[], ctx: PolicyCtx): number {
  const n = ctx.nPlayers;
  const lead: Suit | null = ctx.plays.length ? suitOf(ctx.plays[0].cardId) : null;
  const asc = sortedLegalFromHandFast(hand, lead);
  let myTrumpCount = 0;
  for (const c of hand) if (suitOf(c) === ctx.trump) myTrumpCount++;
  const trumpUnseen = ctx.totalTrumpCopies !== undefined && ctx.trumpPlayedCount !== undefined
    ? Math.max(0, ctx.totalTrumpCopies - ctx.trumpPlayedCount - myTrumpCount)
    : null;

  if (!ctx.plays.length) return leadMoveFast(hand, asc, ctx, myTrumpCount, null, false);

  const winPlay = currentWinningPlayFast(ctx.plays, ctx.trump)!;
  const winTeam = teamOfSeat(winPlay.seat, n);
  const myTeam = teamOfSeat(ctx.mySeat, n);
  const partnerWinning = ctx.partnerSeat !== null && winPlay.seat === ctx.partnerSeat;
  const lastToPlay = ctx.plays.length === n - 1;
  const critical = (ctx.tricksByTeam[winTeam] ?? 0) + 1 >= ctx.winTricks
    || (ctx.tricksByTeam[myTeam] ?? 0) + 1 >= ctx.winTricks;
  const leadSuit = lead!;
  const firstFollow = firstSuit(asc, leadSuit);
  if (firstFollow !== undefined) {
    if (partnerWinning) return firstFollow;
    if (suitOf(winPlay.cardId) === leadSuit) {
      const cheapest = firstBeating(asc, leadSuit, rankOf(winPlay.cardId));
      if (cheapest !== undefined) {
        if (!lastToPlay && !critical && rankOf(cheapest) === 12 && trumpUnseen !== null && trumpUnseen >= 2) {
          return firstFollow;
        }
        return cheapest;
      }
      return firstFollow;
    }
    return firstFollow;
  }

  const firstTrump = firstSuit(asc, ctx.trump);
  const discard = chooseDiscardFast(asc, hand, ctx.trump, 2, 0);
  if (partnerWinning) return discard ?? firstTrump!;
  if (firstTrump !== undefined) {
    if (suitOf(winPlay.cardId) === ctx.trump) {
      const beating = firstBeating(asc, ctx.trump, rankOf(winPlay.cardId));
      if (beating !== undefined && (lastToPlay || critical || countBeating(asc, ctx.trump, rankOf(winPlay.cardId)) >= 2)) {
        return beating;
      }
      return discard ?? firstTrump;
    }
    if (lastToPlay || critical) return firstTrump;
    if (myTrumpCount >= 3) return firstTrump;
    if (trumpUnseen !== null && trumpUnseen <= 1) return firstTrump;
    if (discard !== null && myTrumpCount === 1) return discard;
    return firstTrump;
  }
  return discard ?? asc[0];
}

export function tacticalMoveV3Fast(hand: number[], ctx: PolicyCtx, P: TacticalParams): number {
  const n = ctx.nPlayers;
  const lead: Suit | null = ctx.plays.length ? suitOf(ctx.plays[0].cardId) : null;
  const asc = sortedLegalFromHandFast(hand, lead);
  let myTrumpCount = 0;
  for (const c of hand) if (suitOf(c) === ctx.trump) myTrumpCount++;
  const trumpUnseen = ctx.totalTrumpCopies !== undefined && ctx.trumpPlayedCount !== undefined
    ? Math.max(0, ctx.totalTrumpCopies - ctx.trumpPlayedCount - myTrumpCount)
    : null;
  const myTeam = teamOfSeat(ctx.mySeat, n);
  let tricksDone = 0;
  for (const t of ctx.tricksByTeam) tricksDone += t;
  const tricksRemaining = Math.max(1, ctx.handSize - tricksDone);
  const myTeamTricks = ctx.tricksByTeam[myTeam] ?? 0;
  const mustWinAll = ctx.winTricks - myTeamTricks >= tricksRemaining;
  let katAlive = myTeamTricks > 0;
  if (katAlive) {
    for (let ti = 0; ti < ctx.tricksByTeam.length; ti++) {
      if (ti !== myTeam && ctx.tricksByTeam[ti] !== 0) { katAlive = false; break; }
    }
  }

  if (!ctx.plays.length) return leadMoveFast(hand, asc, ctx, myTrumpCount, P, mustWinAll);

  const winPlay = currentWinningPlayFast(ctx.plays, ctx.trump)!;
  const winTeam = teamOfSeat(winPlay.seat, n);
  const partnerWinning = ctx.partnerSeat !== null && winPlay.seat === ctx.partnerSeat;
  const lastToPlay = ctx.plays.length === n - 1;
  const critical = (ctx.tricksByTeam[winTeam] ?? 0) + 1 >= ctx.winTricks
    || myTeamTricks + 1 >= ctx.winTricks;
  const urgent = critical || mustWinAll || (P.katTrumpIn === 1 && katAlive);
  let partnerAfter = ctx.partnerSeat !== null;
  if (partnerAfter) {
    for (const p of ctx.plays) if (p.seat === ctx.partnerSeat) { partnerAfter = false; break; }
  }
  const leadSuit = lead!;
  const firstFollow = firstSuit(asc, leadSuit);
  if (firstFollow !== undefined) {
    if (partnerWinning) return firstFollow;
    if (suitOf(winPlay.cardId) === leadSuit) {
      const cheapest = firstBeating(asc, leadSuit, rankOf(winPlay.cardId));
      if (cheapest !== undefined) {
        if (partnerAfter && !urgent && !lastToPlay && strengthOf(cheapest) >= P.duckForPartnerAfter) return firstFollow;
        if (!lastToPlay && !critical && rankOf(cheapest) === 12 && trumpUnseen !== null && trumpUnseen >= P.aceSaveUnseen) {
          return firstFollow;
        }
        return cheapest;
      }
      return firstFollow;
    }
    return firstFollow;
  }

  const firstTrump = firstSuit(asc, ctx.trump);
  const discard = chooseDiscardFast(asc, hand, ctx.trump, P.discardShortMaxLen, P.discardHighPenalty);
  if (partnerWinning) return discard ?? firstTrump!;
  if (firstTrump !== undefined) {
    if (suitOf(winPlay.cardId) === ctx.trump) {
      const beating = firstBeating(asc, ctx.trump, rankOf(winPlay.cardId));
      if (beating !== undefined && (urgent || lastToPlay || countBeating(asc, ctx.trump, rankOf(winPlay.cardId)) >= P.overtrumpMinBeaters)) {
        return beating;
      }
      return discard ?? firstTrump;
    }
    if (urgent || lastToPlay) return firstTrump;
    if (myTrumpCount >= P.trumpInMinCount) return firstTrump;
    return discard ?? firstTrump;
  }
  return discard ?? asc[0];
}
