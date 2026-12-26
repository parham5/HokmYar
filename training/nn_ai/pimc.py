"""Python PIMC (teacher + faithful baseline port) over Obs.
Baseline mode mirrors TS recommendMove: consistent worlds, tactical-v2 rollouts,
exact endgame <=14 remaining cards, match-value DP, near-tie cheap-card choice.
Teacher mode: v3 rollouts (or supplied rollout policy), more worlds, optional
behavior-weighted (SIR) sampling using tactical likelihood of history."""
from __future__ import annotations
import random, time, math
from .hokm_env import (Obs, Ctx, suit_of, rank_of, strength, team_of, partner_of,
                       trick_winner, legal_from_hand, distinct_sorted, unknown_pool,
                       evaluate_round, Rules)
from .policies import tactical_move, tactical_v3

def sample_world(obs: Obs, rng: random.Random):
    n = obs.nPlayers
    hands = [[] for _ in range(n)]
    hands[obs.userSeat] = list(obs.userHand)
    slots: list[int] = []
    for seat in range(n):
        if seat == obs.userSeat: continue
        free = max(0, obs.capacities[seat])
        slots += [seat] * free
    pool = unknown_pool(obs)
    discard_slots = len(pool) - len(slots)
    if discard_slots < 0: return None
    slot_list = slots + [-1] * discard_slots
    def violates(seat, card):
        return seat >= 0 and suit_of(card) in obs.voidSuits[seat]
    for _attempt in range(60):
        p = list(pool); rng.shuffle(p)
        s = list(slot_list); rng.shuffle(s)
        trial = [list(h) for h in hands]
        ok = True
        for card, seat in zip(p, s):
            if seat < 0: continue
            if violates(seat, card): ok = False; break
            trial[seat].append(card)
        if ok: return trial
    # repair by swaps
    for _attempt in range(10):
        p = list(pool); rng.shuffle(p)
        s = list(slot_list); rng.shuffle(s)
        trial = [list(h) for h in hands]
        discards = []
        for card, seat in zip(p, s):
            if seat < 0: discards.append(card)
            else: trial[seat].append(card)
        for _rep in range(400):
            fixed = False
            stop = False
            for seat in range(n):
                if seat == obs.userSeat: continue
                for i, card in enumerate(trial[seat]):
                    if not violates(seat, card): continue
                    done = False
                    for donor in range(-1, n):
                        if donor == seat or donor == obs.userSeat: continue
                        dh = discards if donor < 0 else trial[donor]
                        for j, dc in enumerate(dh):
                            if not violates(seat, dc) and (donor < 0 or not violates(donor, card)):
                                dh[j] = card; trial[seat][i] = dc; fixed = True; done = True; break
                        if done: break
                    if not done: stop = True; break
                if stop: break
            if not fixed: break
        if not any(violates(s2, c) for s2 in range(n) if s2 != obs.userSeat for c in trial[s2]):
            return trial
    return None

def _ctx_for(state, seat, meta):
    return Ctx(trump=meta['trump'], plays=list(state['plays']), leader=state['leader'], mySeat=seat,
               partnerSeat=partner_of(seat, meta['nPlayers']), nPlayers=meta['nPlayers'],
               tricksByTeam=state['tricksByTeam'], scores=meta['scores'], hakimSeat=meta['hakimSeat'],
               handSize=meta['handSize'], winTricks=meta['winTricks'], voidSuits=state['voids'],
               trumpPlayedCount=state['trumpPlayed'], totalTrumpCopies=meta['nDecks'] * 13)

def round_finished(tricks_by_team, tricks_played, meta):
    return tricks_played >= meta['handSize'] or any(t >= meta['winTricks'] for t in tricks_by_team)

def simulate_to_end(state, meta, choose):
    """choose(seat, hand, ctx)->card. Mutates state (hands copied by caller)."""
    n = meta['nPlayers']
    guard = 0
    while not round_finished(state['tricksByTeam'], state['tricksPlayed'], meta) and guard < meta['handSize'] + 2:
        guard += 1
        leader = state['leader']
        plays = list(state['plays'])
        for off in range(n):
            seat = (leader + off) % n
            if any(p[0] == seat for p in plays): continue
            ctx = _ctx_for({**state, 'plays': plays}, seat, meta)
            card = choose(seat, state['hands'][seat], ctx)
            hand = state['hands'][seat]
            if card in hand: hand.remove(card)
            elif hand: card = hand[0]; hand.remove(card)
            plays.append((seat, card))
            if suit_of(card) == meta['trump']: state['trumpPlayed'] += 1
            if len(plays) > 1:
                ls = suit_of(plays[0][1])
                if suit_of(card) != ls and ls not in state['voids'][seat]: state['voids'][seat].append(ls)
        ordered = [next(p for p in plays if p[0] == (leader + off) % n) for off in range(n) if any(p[0] == (leader + off) % n for p in plays)]
        winner = trick_winner(ordered, meta['trump'])
        if winner is None: winner = leader
        state['tricksByTeam'][team_of(winner, n)] += 1
        state['tricksPlayed'] += 1
        state['plays'] = []
        state['leader'] = winner
    return state['tricksByTeam']

def final_gains(tricks_by_team, meta):
    hakim_team = team_of(meta['hakimSeat'], meta['nPlayers'])
    kind, wt, points, _pk = evaluate_round(list(tricks_by_team), hakim_team, meta['rules'], meta['handSize'])
    gains = [0] * meta['teamCount']
    if kind == 'win' and wt is not None: gains[wt] = points
    return gains, (wt if kind == 'win' else None)

def exact_solve(hands, plays, leader, tricks_by_team, tricks_played, meta, node_limit=80000):
    """Perfect-info minimax in one sampled world (TS exactSolve port). Returns final tricks or None."""
    n = meta['nPlayers']
    nodes = [0]
    memo = {}
    def utility(seat, final_tricks):
        gains, wt = final_gains(final_tricks, meta)
        team = team_of(seat, n)
        my_p = gains[team] if wt == team else 0
        opp_p = 0
        if wt is not None and wt != team: opp_p = gains[wt]
        return my_p * 100 - opp_p * 100 + final_tricks[team]
    def key(hs, pl, ld, tbt, turn_seat, off):
        return (tuple(tuple(sorted(h)) for h in hs), tuple(pl), ld, tuple(tbt), turn_seat, off)
    def search(hs, pl, ld, tbt, tp):
        nodes[0] += 1
        if nodes[0] > node_limit: return None
        if round_finished(tbt, tp, meta): return list(tbt)
        off = len(pl)
        turn_seat = (ld + off) % n
        k = key(hs, pl, ld, tbt, turn_seat, off)
        if k in memo: return memo[k]
        hand = hs[turn_seat]
        lead = suit_of(pl[0][1]) if pl else None
        legal = distinct_sorted(legal_from_hand(list(hand), lead))
        best = None; best_u = -1e18
        for card in legal:
            nhs = [list(h) for h in hs]
            nhs[turn_seat].remove(card)
            npl = pl + [(turn_seat, card)]
            ntbt = list(tbt); ntp = tp; nld = ld
            if len(npl) == n:
                winner = trick_winner(npl, meta['trump'])
                if winner is None: winner = ld
                ntbt[team_of(winner, n)] += 1
                ntp += 1; nld = winner; npl = []
                result = list(ntbt) if round_finished(ntbt, ntp, meta) else search(nhs, npl, nld, ntbt, ntp)
            else:
                result = search(nhs, npl, nld, ntbt, ntp)
            if result is None: return None
            u = utility(turn_seat, result)
            if u > best_u: best_u, best = u, result
        if best is not None: memo[k] = best
        return best
    try:
        return search([list(h) for h in hands], list(plays), leader, list(tricks_by_team), tricks_played)
    except RecursionError:
        return None

def match_value_dp(scores, our_team, opp_team, target, outcome_dist):
    total = sum(outcome_dist.values())
    if total <= 0: return 0.5
    memo = {}
    def solve(a, b):
        if a >= target: return 1.0
        if b >= target: return 0.0
        k = (a, b)
        if k in memo: return memo[k]
        self_p = 0.0; acc = 0.0
        for (g1, g2), p in outcome_dist.items():
            na, nb = a + g1, b + g2
            if na == a and nb == b: self_p += p / total; continue
            acc += (p / total) * solve(na, nb)
        v = acc / (1 - self_p) if (1 - self_p) > 1e-9 else 0.5
        memo[k] = v
        return v
    return solve(scores[our_team], scores[opp_team])

def world_behavior_weight(obs: Obs, world_hands, rollout_fn, mismatch=0.3):
    hist = obs.history
    if not hist: return 1.0
    winners = obs.trickWinners
    voids_so_far = [[] for _ in range(obs.nPlayers)]
    trump_played = 0
    weight = 1.0
    # rebuilt hands at time i: current world hand + cards that seat plays at/after i
    for i, (seat, card_id, leader_i, trick_idx, plays_before) in enumerate(hist):
        hand_at = list(world_hands[seat])
        for j in range(i, len(hist)):
            if hist[j][0] == seat: hand_at.append(hist[j][1])
        if card_id not in hand_at: return 0.0
        tricks_at = [0] * obs.teamCount
        for wi in range(min(trick_idx, len(winners))):
            w = winners[wi]
            if w >= 0: tricks_at[team_of(w, obs.nPlayers)] += 1
        ctx = Ctx(trump=obs.trump, plays=list(plays_before), leader=leader_i, mySeat=seat,
                  partnerSeat=partner_of(seat, obs.nPlayers), nPlayers=obs.nPlayers,
                  tricksByTeam=tricks_at, scores=list(obs.scores), hakimSeat=obs.hakimSeat,
                  handSize=obs.handSize, winTricks=obs.winTricks,
                  voidSuits=[list(v) for v in voids_so_far], trumpPlayedCount=trump_played,
                  totalTrumpCopies=obs.nDecks * 13)
        try: predicted = rollout_fn(hand_at, ctx)
        except Exception: predicted = None
        if predicted != card_id: weight *= mismatch
        if weight < 1e-12: return weight
        if suit_of(card_id) == obs.trump: trump_played += 1
        if len(plays_before) > 0:
            ls = suit_of(plays_before[0][1])
            if suit_of(card_id) != ls and ls not in voids_so_far[seat]: voids_so_far[seat].append(ls)
    return weight

class PimcAgent:
    def __init__(self, n_worlds=48, rollout='v3', exact_max=14, behavior_weights=False,
                 candidates=None, seed=0):
        self.n_worlds = n_worlds
        self.rollout_name = rollout
        self.exact_max = exact_max
        self.behavior_weights = behavior_weights
        self.candidates_fn = candidates  # fn(obs, tactical_card)->list|None
        self.rng = random.Random(seed)
        self.fixed_seed = seed
    def _rollout_fn(self, name):
        if callable(name): return name
        return tactical_move if name == 'v2' else tactical_v3
    def decide(self, obs: Obs, seed=None):
        rng = random.Random(seed) if seed is not None else self.rng
        n = obs.nPlayers
        meta = {'teamCount': obs.teamCount, 'nDecks': obs.nDecks, 'nPlayers': n, 'trump': obs.trump,
                'handSize': obs.handSize, 'winTricks': obs.winTricks, 'hakimSeat': obs.hakimSeat,
                'scores': list(obs.scores), 'rules': obs.rules}
        my_team = team_of(obs.userSeat, n)
        opp_team = -1; opp_best = -1
        for ti, sc in enumerate(obs.scores):
            if ti != my_team and sc > opp_best: opp_best, opp_team = sc, ti
        lead = obs.leadSuit
        legal_types = distinct_sorted(legal_from_hand(list(obs.userHand), lead))
        if len(legal_types) == 1:
            c = legal_types[0]
            return {'best': c, 'options': {c: {'matchValue': 0.5, 'roundWinProb': 0.5, 'expTricks': 0.0, 'n': 0}},
                    'worlds': 0, 'tactical': c, 'legal': legal_types}
        rollout_fn = self._rollout_fn(self.rollout_name)
        tact_ctx = Ctx(trump=obs.trump, plays=list(obs.currentPlays), leader=obs.leader, mySeat=obs.userSeat,
                       partnerSeat=partner_of(obs.userSeat, n), nPlayers=n, tricksByTeam=list(obs.tricksByTeam),
                       scores=list(obs.scores), hakimSeat=obs.hakimSeat, handSize=obs.handSize,
                       winTricks=obs.winTricks, voidSuits=[list(v) for v in obs.voidSuits],
                       trumpPlayedCount=sum(obs.playedCounts[i] for i in range(52) if suit_of(i) == obs.trump),
                       totalTrumpCopies=obs.nDecks * 13)
        tactical_card = tactical_move(list(obs.userHand), tact_ctx)
        candidates = legal_types
        if self.candidates_fn is not None:
            cand = self.candidates_fn(obs, tactical_card)
            if cand: candidates = [c for c in cand if c in legal_types]
        remaining_total = sum(obs.capacities)
        use_exact = remaining_total <= self.exact_max
        trump_base = sum(obs.playedCounts[i] for i in range(52) if suit_of(i) == obs.trump)
        acc = {c: {'gains': {}, 'roundWins': 0, 'tricksSum': 0, 'n': 0} for c in candidates}
        def evaluate_world(world_hands):
            for cand in candidates:
                voids_init = [list(v) for v in obs.voidSuits]
                if obs.leadSuit is not None and suit_of(cand) != obs.leadSuit and obs.leadSuit not in voids_init[obs.userSeat]:
                    voids_init[obs.userSeat].append(obs.leadSuit)
                st = {'hands': [list(h) for h in world_hands], 'plays': list(obs.currentPlays),
                      'leader': obs.leader, 'tricksByTeam': list(obs.tricksByTeam),
                      'tricksPlayed': obs.tricksPlayed, 'voids': voids_init,
                      'trumpPlayed': trump_base + (1 if suit_of(cand) == obs.trump else 0)}
                if cand not in st['hands'][obs.userSeat]: continue
                st['hands'][obs.userSeat].remove(cand)
                st['plays'].append((obs.userSeat, cand))
                if len(st['plays']) == n:
                    ordered = sorted(st['plays'], key=lambda p: (p[0] - obs.leader) % n)
                    winner = trick_winner(ordered, obs.trump)
                    if winner is None: winner = obs.leader
                    st['tricksByTeam'][team_of(winner, n)] += 1
                    st['tricksPlayed'] += 1
                    st['plays'] = []; st['leader'] = winner
                final = None
                if use_exact:
                    final = exact_solve(st['hands'], st['plays'], st['leader'], st['tricksByTeam'], st['tricksPlayed'], meta)
                if final is None:
                    final = simulate_to_end(st, meta, lambda seat, hand, ctx: rollout_fn(hand, ctx))
                gains, wt = final_gains(final, meta)
                rec = acc[cand]; rec['n'] += 1
                rec['tricksSum'] += final[my_team] - obs.tricksByTeam[my_team]
                if wt == my_team: rec['roundWins'] += 1
                gk = (gains[my_team], gains[opp_team] if opp_team >= 0 else 0)
                rec['gains'][gk] = rec['gains'].get(gk, 0) + 1
        worlds_used = 0
        null_streak = 0
        use_weights = self.behavior_weights and len(obs.history) >= 3
        while worlds_used < self.n_worlds:
            if use_weights:
                batch = []
                weights = []
                guard = 0
                while len(batch) < 12 and guard < 36:
                    guard += 1
                    w = sample_world(obs, rng)
                    if w is None: continue
                    batch.append(w)
                    weights.append(world_behavior_weight(obs, w, tactical_move))
                if not batch:
                    null_streak += 1
                    if null_streak > 20: break
                    continue
                null_streak = 0
                tot = sum(weights)
                def pick():
                    if tot <= 0: return batch[rng.randrange(len(batch))]
                    r = rng.random() * tot
                    for i, wt2 in enumerate(weights):
                        r -= wt2
                        if r <= 0: return batch[i]
                    return batch[-1]
                for _ in range(12):
                    if worlds_used >= self.n_worlds: break
                    evaluate_world(pick()); worlds_used += 1
            else:
                w = sample_world(obs, rng)
                if w is None:
                    null_streak += 1
                    if null_streak > 60: break
                    continue
                null_streak = 0
                evaluate_world(w); worlds_used += 1
        options = {}
        for cand in candidates:
            rec = acc[cand]
            mv = match_value_dp(list(obs.scores), my_team, opp_team, obs.rules.targetScore, rec['gains']) if opp_team >= 0 else 0.5
            options[cand] = {'matchValue': mv, 'roundWinProb': rec['roundWins'] / rec['n'] if rec['n'] else 0.0,
                             'expTricks': rec['tricksSum'] / rec['n'] if rec['n'] else 0.0, 'n': rec['n']}
        ranked = sorted(options.items(), key=lambda kv: (-kv[1]['matchValue'], kv[0]))
        best_card, best_opt = ranked[0]
        se = math.sqrt(max(0.0001, best_opt['matchValue'] * (1 - best_opt['matchValue'])) / max(1, best_opt['n']))
        near = [c for c, o in options.items() if best_opt['matchValue'] - o['matchValue'] <= max(0.01, 0.5 * se)]
        def card_cost(c): return strength(c) + (20 if suit_of(c) == obs.trump else 0)
        near_sorted = sorted(near, key=card_cost)
        chosen = tactical_card if tactical_card in near else near_sorted[0]
        return {'best': chosen, 'options': options, 'worlds': worlds_used, 'tactical': tactical_card,
                'legal': legal_types, 'seconds': [c for c, _ in ranked]}
