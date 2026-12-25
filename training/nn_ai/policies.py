"""Faithful ports of TS tactical v2/v3 (ai.ts) and zoo policies (zoo.ts).
Verified card-for-card against TS on ~10k random decisions (bridge cases)."""
from __future__ import annotations
import math
from .hokm_env import Ctx, suit_of, rank_of, strength, legal_from_hand, partner_of, team_of, trick_winner

def _win_play(plays, trump):
    if not plays: return None
    w = trick_winner(list(plays), trump)
    for p in plays:
        if p[0] == w: return p
    return None

def _by_strength(c): return strength(c)

# ─── tacticalMove (v2) ───────────────────────────────────────────────
def tactical_move(hand, ctx: Ctx):
    n = ctx.nPlayers
    lead = suit_of(ctx.plays[0][1]) if ctx.plays else None
    legal = legal_from_hand(hand, lead)
    asc = sorted(legal, key=key_strength)
    voidsOf = lambda s: ctx.voidSuits[s] if ctx.voidSuits and s < len(ctx.voidSuits) else []
    my_trumps = [c for c in hand if suit_of(c) == ctx.trump]
    trump_unseen = None
    if ctx.totalTrumpCopies is not None and ctx.trumpPlayedCount is not None:
        trump_unseen = max(0, ctx.totalTrumpCopies - ctx.trumpPlayedCount - len(my_trumps))

    def choose_discard():
        side = [c for c in asc if suit_of(c) != ctx.trump]
        if not side: return None
        suit_len = {}
        for c in hand: suit_len[suit_of(c)] = suit_len.get(suit_of(c), 0) + 1
        min_len = min(suit_len.get(suit_of(c), 99) for c in side)
        pool = [c for c in side if suit_len.get(suit_of(c), 99) == min_len] if min_len <= 2 else side
        return sorted(pool, key=key_strength)[0]

    if not ctx.plays:
        by_suit = {}
        for c in hand: by_suit.setdefault(suit_of(c), []).append(c)
        best_suit = suit_of(asc[-1]); best_score = -1e18
        for su, cards in by_suit.items():
            top = max(strength(c) for c in cards)
            has_ace = any(rank_of(c) == 12 for c in cards)
            score = len(cards) * 6 + top + (8 if has_ace else 0)
            if len(cards) >= 5: score += 4
            if su == ctx.trump:
                score += 10 if len(my_trumps) >= 3 else (-6 if len(my_trumps) == 1 else 0)
                if top >= 12: score += 5
            else:
                if ctx.partnerSeat is not None and su in voidsOf(ctx.partnerSeat):
                    score -= 8 + len(cards) * 5
                opp_voids = sum(1 for s in range(n) if s != ctx.mySeat and s != ctx.partnerSeat and su in voidsOf(s))
                score -= opp_voids * 4
            if score > best_score: best_score, best_suit = score, su
        return max(by_suit[best_suit], key=key_strength)

    win_play = _win_play(ctx.plays, ctx.trump)
    win_team = team_of(win_play[0], n)
    my_team = team_of(ctx.mySeat, n)
    partner_winning = ctx.partnerSeat is not None and win_play[0] == ctx.partnerSeat
    last = len(ctx.plays) == n - 1
    critical = (ctx.tricksByTeam[win_team] if win_team < len(ctx.tricksByTeam) else 0) + 1 >= ctx.winTricks or \
               (ctx.tricksByTeam[my_team] if my_team < len(ctx.tricksByTeam) else 0) + 1 >= ctx.winTricks
    follow = [c for c in legal if suit_of(c) == lead]
    if follow:
        f_asc = sorted(follow, key=key_strength)
        if partner_winning: return f_asc[0]
        if suit_of(win_play[1]) == lead:
            beating = [c for c in f_asc if strength(c) > strength(win_play[1])]
            if beating:
                cheapest = beating[0]
                if not last and not critical and rank_of(cheapest) == 12 and trump_unseen is not None and trump_unseen >= 2:
                    return f_asc[0]
                return cheapest
            return f_asc[0]
        return f_asc[0]
    trumps = [c for c in asc if suit_of(c) == ctx.trump]
    discard = choose_discard()
    if partner_winning: return discard if discard is not None else trumps[0]
    if trumps:
        if suit_of(win_play[1]) == ctx.trump:
            beating = [c for c in trumps if strength(c) > strength(win_play[1])]
            if beating and (last or critical or len(beating) >= 2): return beating[0]
            return discard if discard is not None else trumps[0]
        if last or critical: return trumps[0]
        if len(my_trumps) >= 3: return trumps[0]
        if trump_unseen is not None and trump_unseen <= 1: return trumps[0]
        if discard is not None and len(my_trumps) == 1: return discard
        return trumps[0]
    return discard if discard is not None else asc[0]

def key_strength(c): return strength(c)

# ─── tactical v3 (params tuned in TS) ────────────────────────────────
DEFAULT_V3 = dict(leadLen=7.5, leadAce=13, leadTrumpMany=7.6, leadTrumpOne=9.1,
                  leadPartnerVoid=23.8, leadOppVoid=4, leadMustWinAce=19.9,
                  trumpInMinCount=1, overtrumpMinBeaters=1, aceSaveUnseen=99,
                  duckForPartnerAfter=14, discardShortMaxLen=2, discardHighPenalty=6.7,
                  katTrumpIn=0, leadTrumpHigh=1)

def tactical_v3(hand, ctx: Ctx, P=DEFAULT_V3):
    n = ctx.nPlayers
    lead = suit_of(ctx.plays[0][1]) if ctx.plays else None
    legal = legal_from_hand(hand, lead)
    asc = sorted(legal, key=key_strength)
    voidsOf = lambda s: ctx.voidSuits[s] if ctx.voidSuits and s < len(ctx.voidSuits) else []
    my_trumps = [c for c in hand if suit_of(c) == ctx.trump]
    trump_unseen = None
    if ctx.totalTrumpCopies is not None and ctx.trumpPlayedCount is not None:
        trump_unseen = max(0, ctx.totalTrumpCopies - ctx.trumpPlayedCount - len(my_trumps))
    my_team = team_of(ctx.mySeat, n)
    tricks_done = sum(ctx.tricksByTeam)
    tricks_remaining = max(1, ctx.handSize - tricks_done)
    my_team_tricks = ctx.tricksByTeam[my_team] if my_team < len(ctx.tricksByTeam) else 0
    must_win_all = ctx.winTricks - my_team_tricks >= tricks_remaining
    kat_alive = my_team_tricks > 0 and all(t == 0 for ti, t in enumerate(ctx.tricksByTeam) if ti != my_team)

    def choose_discard():
        side = [c for c in asc if suit_of(c) != ctx.trump]
        if not side: return None
        suit_len = {}
        for c in hand: suit_len[suit_of(c)] = suit_len.get(suit_of(c), 0) + 1
        min_len = min(suit_len.get(suit_of(c), 99) for c in side)
        pool = [c for c in side if suit_len.get(suit_of(c), 99) == min_len] if min_len <= P['discardShortMaxLen'] else side
        def cost(c):
            return strength(c) + (P['discardHighPenalty'] * (rank_of(c) - 10) if rank_of(c) >= 11 else 0)
        return min(pool, key=cost)

    if not ctx.plays:
        by_suit = {}
        for c in hand: by_suit.setdefault(suit_of(c), []).append(c)
        best_suit = suit_of(asc[-1]); best_score = -1e18
        for su, cards in by_suit.items():
            top = max(strength(c) for c in cards)
            has_ace = any(rank_of(c) == 12 for c in cards)
            has_king = any(rank_of(c) == 11 for c in cards)
            score = len(cards) * P['leadLen'] + top + (P['leadAce'] if has_ace else 0) + (3 if (has_ace and has_king) else 0)
            if len(cards) >= 5: score += 4
            if must_win_all and has_ace: score += P['leadMustWinAce']
            if su == ctx.trump:
                if len(my_trumps) >= 3: score += P['leadTrumpMany']
                if len(my_trumps) == 1: score -= P['leadTrumpOne']
                if top >= 12: score += 5
            else:
                if ctx.partnerSeat is not None and su in voidsOf(ctx.partnerSeat):
                    score -= P['leadPartnerVoid']
                opp_voids = sum(1 for s in range(n) if s != ctx.mySeat and s != ctx.partnerSeat and su in voidsOf(s))
                score += opp_voids * P['leadOppVoid']
            if score > best_score: best_score, best_suit = score, su
        suit_cards = by_suit[best_suit]
        if best_suit == ctx.trump and not P['leadTrumpHigh']:
            return min(suit_cards, key=key_strength)
        return max(suit_cards, key=key_strength)

    win_play = _win_play(ctx.plays, ctx.trump)
    win_team = team_of(win_play[0], n)
    partner_winning = ctx.partnerSeat is not None and win_play[0] == ctx.partnerSeat
    last = len(ctx.plays) == n - 1
    critical = (ctx.tricksByTeam[win_team] if win_team < len(ctx.tricksByTeam) else 0) + 1 >= ctx.winTricks or \
               my_team_tricks + 1 >= ctx.winTricks
    urgent = critical or must_win_all or (P['katTrumpIn'] == 1 and kat_alive)
    played_seats = {p[0] for p in ctx.plays}
    partner_after = ctx.partnerSeat is not None and ctx.partnerSeat not in played_seats
    follow = [c for c in legal if suit_of(c) == lead]
    if follow:
        f_asc = sorted(follow, key=key_strength)
        if partner_winning: return f_asc[0]
        if suit_of(win_play[1]) == lead:
            beating = [c for c in f_asc if strength(c) > strength(win_play[1])]
            if beating:
                cheapest = beating[0]
                if partner_after and not urgent and not last and strength(cheapest) >= P['duckForPartnerAfter']:
                    return f_asc[0]
                if not last and not critical and rank_of(cheapest) == 12 and trump_unseen is not None and trump_unseen >= P['aceSaveUnseen']:
                    return f_asc[0]
                return cheapest
            return f_asc[0]
        return f_asc[0]
    trumps = [c for c in asc if suit_of(c) == ctx.trump]
    discard = choose_discard()
    if partner_winning: return discard if discard is not None else trumps[0]
    if trumps:
        if suit_of(win_play[1]) == ctx.trump:
            beating = [c for c in trumps if strength(c) > strength(win_play[1])]
            if beating and (urgent or last or len(beating) >= P['overtrumpMinBeaters']): return beating[0]
            return discard if discard is not None else trumps[0]
        if urgent or last: return trumps[0]
        if len(my_trumps) >= P['trumpInMinCount']: return trumps[0]
        return discard if discard is not None else trumps[0]
    return discard if discard is not None else asc[0]

# ─── zoo policies ────────────────────────────────────────────────────
def random_legal(hand, lead, rng):
    legal = legal_from_hand(hand, lead)
    return legal[int(rng() * len(legal))]

def greedy_legal(hand, ctx):
    lead = suit_of(ctx.plays[0][1]) if ctx.plays else None
    legal = legal_from_hand(hand, lead)
    return max(legal, key=lambda c: (100 if suit_of(c) == ctx.trump else 0) + strength(c))

def conservative_move(hand, ctx):
    n = ctx.nPlayers
    lead = suit_of(ctx.plays[0][1]) if ctx.plays else None
    legal = legal_from_hand(hand, lead)
    trumps = [c for c in hand if suit_of(c) == ctx.trump]
    if not ctx.plays:
        side = [c for c in legal if suit_of(c) != ctx.trump]
        pool = legal if (len(trumps) >= 4 and not side) else (side if side else legal)
        ace = next((c for c in pool if rank_of(c) == 12), None)
        if ace is not None: return ace
        return max(pool, key=key_strength)
    win = _win_play(ctx.plays, ctx.trump)
    partner_winning = ctx.partnerSeat is not None and win[0] == ctx.partnerSeat
    my_team = team_of(ctx.mySeat, n)
    wt = team_of(win[0], n)
    critical = ((ctx.tricksByTeam[wt] if wt < len(ctx.tricksByTeam) else 0) + 1 >= ctx.winTricks or
                (ctx.tricksByTeam[my_team] if my_team < len(ctx.tricksByTeam) else 0) + 1 >= ctx.winTricks)
    last = len(ctx.plays) == n - 1
    asc = sorted(legal, key=key_strength)
    if partner_winning: return asc[0]
    follow = [c for c in legal if suit_of(c) == lead]
    if follow:
        f_asc = sorted(follow, key=key_strength)
        if suit_of(win[1]) == lead:
            beating = [c for c in f_asc if strength(c) > strength(win[1]) and strength(c) <= 11]
            if beating and (last or critical): return beating[0]
            if beating and beating[0] == f_asc[0]: return beating[0]
        return f_asc[0]
    if (last or critical) and trumps: return min(trumps, key=key_strength)
    side = [c for c in asc if suit_of(c) != ctx.trump]
    return side[0] if side else asc[0]

def aggressive_move(hand, ctx):
    n = ctx.nPlayers
    lead = suit_of(ctx.plays[0][1]) if ctx.plays else None
    legal = legal_from_hand(hand, lead)
    if not ctx.plays:
        trumps = [c for c in legal if suit_of(c) == ctx.trump]
        if trumps: return max(trumps, key=key_strength)
        return max(legal, key=key_strength)
    win = _win_play(ctx.plays, ctx.trump)
    partner_winning = ctx.partnerSeat is not None and win[0] == ctx.partnerSeat
    asc = sorted(legal, key=key_strength)
    if partner_winning:
        side = [c for c in asc if suit_of(c) != ctx.trump]
        return side[0] if side else asc[0]
    winners = [c for c in legal if trick_winner(list(ctx.plays) + [(ctx.mySeat, c)], ctx.trump) == ctx.mySeat]
    if winners:
        side_w = [c for c in winners if suit_of(c) != ctx.trump]
        pool = side_w if side_w else [c for c in winners if suit_of(c) == ctx.trump]
        return min(pool, key=key_strength)
    side = [c for c in asc if suit_of(c) != ctx.trump]
    return side[0] if side else asc[0]

def inference_move(hand, ctx):
    n = ctx.nPlayers
    partner = ctx.partnerSeat
    voidsOf = lambda s: ctx.voidSuits[s] if ctx.voidSuits and s < len(ctx.voidSuits) else []
    if not ctx.plays:
        by_suit = {}
        for c in hand: by_suit.setdefault(suit_of(c), []).append(c)
        best_suit = suit_of(hand[0]); best_score = -1e18
        for su, cards in by_suit.items():
            top = max(strength(c) for c in cards)
            score = len(cards) * 5 + top
            if partner is not None and su in voidsOf(partner): score -= 60
            for s in range(n):
                if s == ctx.mySeat or s == partner: continue
                if su in voidsOf(s): score += 14 if su == ctx.trump else 9
            if su == ctx.trump: score += 8 if len(cards) >= 3 else -8
            if score > best_score: best_score, best_suit = score, su
        return max(by_suit[best_suit], key=key_strength)
    return tactical_v3(hand, ctx, DEFAULT_V3)

def probabilistic_move(hand, ctx, rng):
    lead = suit_of(ctx.plays[0][1]) if ctx.plays else None
    legal = legal_from_hand(hand, lead)
    if len(legal) == 1: return legal[0]
    win = _win_play(ctx.plays, ctx.trump) if ctx.plays else None
    scores = []
    for c in legal:
        s = 0.0; st = strength(c); is_trump = suit_of(c) == ctx.trump
        if win and win[0] != ctx.mySeat:
            would_win = trick_winner(list(ctx.plays) + [(ctx.mySeat, c)], ctx.trump) == ctx.mySeat
            partner_winning = ctx.partnerSeat is not None and win[0] == ctx.partnerSeat
            if partner_winning: s -= 3 if is_trump else 0
            elif would_win: s += 3 - st * 0.08
            else: s -= 0.4
        if not ctx.plays: s += st * 0.1
        s -= (1.2 if is_trump else 0) + st * 0.045
        scores.append(s)
    T = 0.55
    weights = [math.exp(s / T) for s in scores]
    total = sum(weights); r = rng() * total
    for i, c in enumerate(legal):
        r -= weights[i]
        if r <= 0: return c
    return legal[-1]

ZOO = {
    'tactical-v2': lambda h, c, r: tactical_move(h, c),
    'tactical-v3': lambda h, c, r: tactical_v3(h, c),
    'conservative': lambda h, c, r: conservative_move(h, c),
    'aggressive': lambda h, c, r: aggressive_move(h, c),
    'inference': lambda h, c, r: inference_move(h, c),
    'probabilistic': lambda h, c, r: probabilistic_move(h, c, r),
    'greedy': lambda h, c, r: greedy_legal(h, c),
    'random': lambda h, c, r: random_legal(h, suit_of(c.plays[0][1]) if c.plays else None, r),
}

def zoo_policy(name):
    fn = ZOO[name]
    return lambda obs, ctx, rng: fn(list(obs().userHand) if callable(obs) else list(obs.userHand), ctx, rng)
