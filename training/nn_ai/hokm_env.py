"""Faithful Python port of the TS simulation environment (src/core/simulate.ts,
rules.ts, cards.ts, ai-helpers.ts) for 3+ players / any decks.
Verified equivalent to TS by training/tests/test_equivalence.py (bridge cases).

Leak-safety contract: policies only ever receive an `Obs` built from public
information + their own hand. The full hands live only in the referee state.
"""
from __future__ import annotations
from dataclasses import dataclass, field

MASK = 0xFFFFFFFF

def suit_of(c: int) -> int: return c // 13
def rank_of(c: int) -> int: return c % 13
def strength(c: int) -> int: return rank_of(c) + 1  # 2=1 .. A=13

class Mulberry32:
    """Bit-exact port of TS mulberry32 (ai-helpers.ts)."""
    def __init__(self, seed: int):
        self.a = seed & MASK
    def __call__(self) -> float:
        self.a = (self.a + 0x6D2B79F5) & MASK
        a = self.a
        t = ((a ^ (a >> 15)) * (a | 1)) & MASK
        t2 = (t + (((t ^ (t >> 7)) * (t | 61)) & MASK)) & MASK
        t = (t2 ^ t) & MASK
        return (((t ^ (t >> 14)) & MASK) / 4294967296.0)

def shuffle_in_place(arr: list, rng) -> None:
    for i in range(len(arr) - 1, 0, -1):
        j = int(rng() * (i + 1))
        arr[i], arr[j] = arr[j], arr[i]

# ─── rules (rules.ts) ────────────────────────────────────────────────
@dataclass
class Rules:
    targetScore: int = 3
    normalPoints: int = 1
    katPoints: int = 2
    hakimKatPoints: int = 3
    initialCount: int = 5
    allowDehlokam: bool = True
    specialScoreSingleTrick: bool = True
    winTricksOverride: int | None = None

DEFAULT_RULES = Rules()

@dataclass
class Derived:
    totalCards: int; handSize: int; discards: int; winTricks: int; initialCount: int; teamCount: int

def derive(nPlayers: int, nDecks: int, rules: Rules) -> Derived:
    total = 52 * nDecks
    handSize = total // nPlayers
    discards = total % nPlayers
    winTricks = rules.winTricksOverride if rules.winTricksOverride is not None else handSize // 2 + 1
    teamCount = nPlayers // 2 if nPlayers % 2 == 0 else nPlayers
    return Derived(total, handSize, discards, winTricks, min(rules.initialCount, handSize), teamCount)

def team_of(seat: int, n: int) -> int:
    if n % 2 == 1: return seat
    return seat % (n // 2)

def partner_of(seat: int, n: int) -> int | None:
    if n % 2 == 1: return None
    return (seat + n // 2) % n

def trick_winner(plays: list[tuple[int, int]], trump: int) -> int | None:
    if not plays: return None
    lead_suit = suit_of(plays[0][1])
    best_seat, best_card = plays[0]
    for seat, card in plays[1:]:
        ps, bs = suit_of(card), suit_of(best_card)
        p_trump, b_trump = ps == trump, bs == trump
        if p_trump and not b_trump: best_seat, best_card = seat, card; continue
        if not p_trump and b_trump: continue
        if p_trump and b_trump:
            if strength(card) > strength(best_card): best_seat, best_card = seat, card
            continue
        if ps == lead_suit and bs == lead_suit:
            if strength(card) > strength(best_card): best_seat, best_card = seat, card
        elif ps == lead_suit and bs != lead_suit:
            best_seat, best_card = seat, card
    return best_seat

def evaluate_round(tricks_by_team: list[int], hakim_team: int, rules: Rules, hand_size: int):
    mx = max(tricks_by_team)
    winners = [i for i, t in enumerate(tricks_by_team) if t == mx]
    if len(winners) > 1:
        return ('draw', None, 0, None)
    wt = winners[0]
    others_zero = all(t == 0 for i, t in enumerate(tricks_by_team) if i != wt)
    single_block = hand_size == 1 and not rules.specialScoreSingleTrick
    if others_zero and not single_block:
        if wt == hakim_team: return ('win', wt, rules.katPoints, 'kat')
        return ('win', wt, rules.hakimKatPoints, 'hakimKat')
    return ('win', wt, rules.normalPoints, 'normal')

def next_hakim(current: int, winning_team: int, hakim_team: int, n: int) -> int:
    if winning_team == hakim_team: return current
    return (current + 1) % n

def is_dehlokam(initial: list[int]) -> bool:
    return all(rank_of(c) <= 8 for c in initial)

def distinct_sorted(hand) -> list[int]:
    return sorted(set(hand), key=lambda c: -rank_of(c))

def legal_from_hand(hand: list[int], lead: int | None) -> list[int]:
    if lead is None: return list(hand)
    f = [c for c in hand if suit_of(c) == lead]
    return f if f else list(hand)

# ─── observation (public info + own hand ONLY) ───────────────────────
@dataclass
class Obs:
    nPlayers: int; nDecks: int; handSize: int; winTricks: int; teamCount: int
    userSeat: int; hakimSeat: int; trump: int
    scores: tuple; tricksByTeam: tuple; rules: Rules
    leader: int; leadSuit: int | None
    currentPlays: tuple  # tuple[(seat, card)]
    tricksPlayed: int
    userHand: tuple  # own hand cards
    voidSuits: tuple  # tuple[tuple[int,...]] per seat
    capacities: tuple  # cards remaining per seat
    playedCounts: tuple  # 52 public played counts
    history: tuple  # tuple[(seat, card, leader, trickIndex, playsBefore tuple[(seat,card)])]
    trickWinners: tuple
    knownOthers: tuple = ()  # always zeros in sim; kept for parity
    discardsKnown: tuple = ()
    inferredDiscards: tuple = ()

def unseen_counts(obs: Obs) -> list[int]:
    """Cards that could still be in others' hands or the discard pile (public deduction)."""
    mine = [0] * 52
    for c in obs.userHand: mine[c] += 1
    out = []
    for i in range(52):
        known = 0
        for k in obs.knownOthers: known += k[i] if i < len(k) else 0
        dk = obs.discardsKnown[i] if obs.discardsKnown else 0
        inf = obs.inferredDiscards[i] if obs.inferredDiscards else 0
        out.append(max(0, obs.nDecks - obs.playedCounts[i] - mine[i] - known - dk - inf))
    return out

def unknown_pool(obs: Obs) -> list[int]:
    pool: list[int] = []
    for i, cnt in enumerate(unseen_counts(obs)):
        pool.extend([i] * cnt)
    return pool

# ─── dealing (simulate.ts dealRound, bit-exact) ──────────────────────
def deal_round(nPlayers: int, nDecks: int, rules: Rules, seed: int, hakimSeat: int):
    d = derive(nPlayers, nDecks, rules)
    rng = Mulberry32(seed)
    pool = [i for i in range(52) for _ in range(nDecks)]
    shuffle_in_place(pool, rng)
    ptr = d.discards
    hands: list[list[int]] = [[] for _ in range(nPlayers)]
    for off in range(1, nPlayers + 1):
        seat = (hakimSeat + off) % nPlayers
        hands[seat] = pool[ptr:ptr + d.handSize]
        ptr += d.handSize
    return hands, list(hands[hakimSeat][:d.initialCount]), d.discards

# ─── round / match playing with referee-held hands ───────────────────
@dataclass
class Ctx:
    trump: int; plays: list; leader: int; mySeat: int; partnerSeat: int | None
    nPlayers: int; tricksByTeam: list; scores: list; hakimSeat: int
    handSize: int; winTricks: int; voidSuits: list
    trumpPlayedCount: int; totalTrumpCopies: int

def play_round(nPlayers, nDecks, rules, trump, hakimSeat, scores, hands, policies,
               matchSeed=0, roundAttempt=0, collect=None):
    """policies[seat](obs, ctx, rng) -> cardId. collect(obs, ctx, history_snapshot)->record|None via callback attr."""
    d = derive(nPlayers, nDecks, rules)
    remaining = [list(h) for h in hands]
    tricks_by_team = [0] * d.teamCount
    voids: list[list[int]] = [[] for _ in range(nPlayers)]
    played_counts = [0] * 52
    history: list[tuple] = []
    trick_winners: list[int] = []
    decisions: list = []
    trump_played = 0
    illegal = 0
    leader = hakimSeat
    tricks_played = 0
    policy_rngs = [Mulberry32((matchSeed * 2654435761 + seat * 40503 + roundAttempt * 97) & MASK) for seat in range(nPlayers)]

    def finished():
        return tricks_played >= d.handSize or any(t >= d.winTricks for t in tricks_by_team)

    while not finished():
        plays: list[tuple[int, int]] = []
        trick_index = tricks_played
        for off in range(nPlayers):
            seat = (leader + off) % nPlayers
            hand = list(remaining[seat])
            ctx = Ctx(trump=trump, plays=list(plays), leader=leader, mySeat=seat,
                      partnerSeat=partner_of(seat, nPlayers), nPlayers=nPlayers,
                      tricksByTeam=list(tricks_by_team), scores=list(scores), hakimSeat=hakimSeat,
                      handSize=d.handSize, winTricks=d.winTricks,
                      voidSuits=[list(v) for v in voids], trumpPlayedCount=trump_played,
                      totalTrumpCopies=nDecks * 13)
            snapshot = {
                'voids': [list(v) for v in voids], 'playedCounts': list(played_counts),
                'history': list(history), 'trickWinners': list(trick_winners),
                'tricksByTeam': list(tricks_by_team), 'currentPlays': list(plays),
                'handLens': [len(x) for x in remaining], 'trumpPlayed': trump_played,
            }
            def build_obs(seat=seat, hand=hand, snapshot=snapshot):
                return Obs(nPlayers=nPlayers, nDecks=nDecks, handSize=d.handSize, winTricks=d.winTricks,
                           teamCount=d.teamCount, userSeat=seat, hakimSeat=hakimSeat, trump=trump,
                           scores=tuple(scores), tricksByTeam=tuple(snapshot['tricksByTeam']), rules=rules,
                           leader=leader, leadSuit=(suit_of(snapshot['currentPlays'][0][1]) if snapshot['currentPlays'] else None),
                           currentPlays=tuple(snapshot['currentPlays']), tricksPlayed=len(snapshot['trickWinners']),
                           userHand=tuple(hand), voidSuits=tuple(tuple(v) for v in snapshot['voids']),
                           capacities=tuple(snapshot['handLens']), playedCounts=tuple(snapshot['playedCounts']),
                           history=tuple(snapshot['history']), trickWinners=tuple(snapshot['trickWinners']),
                           knownOthers=tuple(tuple([0]*52) for _ in range(nPlayers)),
                           discardsKnown=tuple([0]*52), inferredDiscards=tuple([0]*52))
            obs = build_obs
            card = -1
            try:
                card = policies[seat](obs, ctx, policy_rngs[seat])
            except Exception:
                card = -1
            lead_now = suit_of(plays[0][1]) if plays else None
            legal_now = legal_from_hand(hand, lead_now)
            if card not in hand or card not in legal_now:
                illegal += 1
                card = sorted(legal_now)[0]
            if collect is not None:
                rec = collect(seat, ctx, snapshot, hand, card)
                if rec is not None: decisions.append(rec)
            remaining[seat].remove(card)
            played_counts[card] += 1
            history.append((seat, card, leader, trick_index, tuple(plays)))
            if suit_of(card) == trump: trump_played += 1
            plays.append((seat, card))
            if len(plays) > 1:
                ls = suit_of(plays[0][1])
                if suit_of(card) != ls and ls not in voids[seat]: voids[seat].append(ls)
        winner = trick_winner(plays, trump)
        if winner is None: winner = leader
        tricks_by_team[team_of(winner, nPlayers)] += 1
        trick_winners.append(winner)
        tricks_played += 1
        leader = winner
    hakim_team = team_of(hakimSeat, nPlayers)
    kind, wt, points, pk = evaluate_round(tricks_by_team, hakim_team, rules, d.handSize)
    return {'tricksByTeam': tricks_by_team, 'winningTeam': wt if kind == 'win' else None,
            'points': points, 'draw': kind == 'draw', 'illegalMoves': illegal, 'decisions': decisions,
            'kind': kind, 'pointsKind': pk}

def suit_strength_score(fCards, suit) -> float:
    score = 0.0
    for c in fCards:
        st = strength(c)
        if suit_of(c) == suit: score += st * 2 + 6
        elif rank_of(c) == 12: score += 10
        elif rank_of(c) >= 10: score += 4
    return score

def default_trump_chooser(fCards, hakimSeat, seed, rules, redealThreshold=22):
    best, bs = 0, -1e18
    for su in range(4):
        sc = suit_strength_score(fCards, su)
        if sc > bs: bs, best = sc, su
    if rules.allowDehlokam and is_dehlokam(fCards) and bs < redealThreshold:
        return 'redeal'
    return best

def play_match(nPlayers, nDecks, rules, seed, hakimSeat, policies, trumpChooser=None,
               collect=None, maxAttempts=80, redealThreshold=22):
    rules = rules
    d = derive(nPlayers, nDecks, rules)
    scores = [0] * d.teamCount
    decisions: list = []
    illegal = 0; rounds_played = 0
    round_results = []
    rounds_won = [0] * d.teamCount
    chooser = trumpChooser or (lambda fCards, hs, sd: default_trump_chooser(fCards, hs, sd, rules, redealThreshold))
    for attempt in range(maxAttempts):
        roundSeed = (seed * 1000003 + attempt * 7919 + hakimSeat * 131) & MASK
        hands, fCards, _ = deal_round(nPlayers, nDecks, rules, roundSeed, hakimSeat)
        trump = chooser(fCards, hakimSeat, roundSeed)
        redeals = 0
        while trump == 'redeal' and redeals < 5:
            redeals += 1
            hands, fCards, _ = deal_round(nPlayers, nDecks, rules, (roundSeed + redeals * 104729) & MASK, hakimSeat)
            trump = chooser(fCards, hakimSeat, (roundSeed + redeals) & MASK)
        if trump == 'redeal': trump = 0
        outcome = play_round(nPlayers, nDecks, rules, trump, hakimSeat, list(scores), hands, policies,
                             matchSeed=seed, roundAttempt=attempt, collect=collect)
        illegal += outcome['illegalMoves']; rounds_played += 1
        round_results.append({'attempt': attempt, 'winningTeam': outcome['winningTeam'], 'points': outcome['points'],
                              'trump': trump, 'hakimSeat': hakimSeat, 'tricksByTeam': outcome['tricksByTeam'],
                              'pointsKind': outcome['pointsKind']})
        if outcome['winningTeam'] is not None: rounds_won[outcome['winningTeam']] += 1
        decisions.extend(outcome['decisions'])
        if outcome['draw'] or outcome['winningTeam'] is None:
            continue
        scores[outcome['winningTeam']] += outcome['points']
        if scores[outcome['winningTeam']] >= rules.targetScore:
            return {'winnerTeam': outcome['winningTeam'], 'roundsPlayed': rounds_played, 'illegalMoves': illegal,
                    'scores': scores, 'decisions': decisions, 'roundResults': round_results, 'roundsWonByTeam': rounds_won}
        hakim_team = team_of(hakimSeat, nPlayers)
        hakimSeat = next_hakim(hakimSeat, outcome['winningTeam'], hakim_team, nPlayers)
    best_team = scores.index(max(scores))
    return {'winnerTeam': best_team, 'roundsPlayed': rounds_played, 'illegalMoves': illegal, 'scores': scores,
            'decisions': decisions, 'roundResults': round_results, 'roundsWonByTeam': rounds_won}
