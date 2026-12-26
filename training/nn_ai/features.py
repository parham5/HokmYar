"""Leak-safe observation encoder (Python reference; mirrored in src/core/neural.ts).
Input is Obs ONLY (own hand + public info). Hidden hands never enter.
Feature order is fixed by FEATURE_NAMES; TS parity test compares vectors."""
from __future__ import annotations
import numpy as np
from .hokm_env import Obs, suit_of, rank_of, strength, team_of, partner_of, trick_winner, legal_from_hand, unseen_counts

MAXP = 8

def _build_names():
    names = []
    names += [f'hand_{i}' for i in range(52)]
    names += [f'unseen_{i}' for i in range(52)]
    names += [f'played_{i}' for i in range(52)]
    for su in range(4):
        names += [f'hs{su}_cnt', f'hs{su}_top', f'hs{su}_sum', f'hs{su}_ace', f'hs{su}_king', f'hs{su}_high']
    names += [f'trump_is_{i}' for i in range(4)]
    for rel in range(MAXP):
        names += [f'seat{rel}_present', f'seat{rel}_cap', f'seat{rel}_void0', f'seat{rel}_void1',
                  f'seat{rel}_void2', f'seat{rel}_void3', f'seat{rel}_partner', f'seat{rel}_hakim',
                  f'seat{rel}_leader_now', f'seat{rel}_trumpplayed', f'seat{rel}_playedfrac',
                  f'seat{rel}_teamtricks']
    for pos in range(MAXP):
        names += [f'trick{pos}_present', f'trick{pos}_relseat', f'trick{pos}_partner',
                  f'trick{pos}_suit0', f'trick{pos}_suit1', f'trick{pos}_suit2', f'trick{pos}_suit3',
                  f'trick{pos}_rank', f'trick{pos}_istrump', f'trick{pos}_islead', f'trick{pos}_winning']
    names += [f'lead_is_{i}' for i in range(4)] + ['no_lead']
    names += ['tricks_played_frac', 'tricks_remaining_frac', 'my_team_tricks_frac', 'opp_best_tricks_frac',
              'need_me_frac', 'need_opp_frac', 'my_score_frac', 'opp_score_frac', 'score_diff_frac',
              'my_team_is_hakim', 'i_am_hakim', 'leader_is_me', 'leader_is_partner', 'pos_in_trick',
              'i_am_last', 'partner_after_me', 'must_follow', 'n_legal_frac', 'trump_played_frac',
              'trump_in_hand_frac', 'unseen_trump_frac', 'kat_alive_me', 'kat_alive_opp',
              'need_me_one', 'need_opp_one', 'cards_remaining_frac', 'has_trump_ace', 'has_trump_king',
              'hand_size_frac', 'n_decks_frac', 'n_players_frac', 'team_count_frac']
    return names

FEATURE_NAMES = _build_names()
DIM = len(FEATURE_NAMES)

def encode(obs: Obs) -> np.ndarray:
    n = obs.nPlayers; me = obs.userSeat; D = obs.nDecks
    H0 = obs.handSize; W = obs.winTricks; target = obs.rules.targetScore
    x = np.zeros(DIM, dtype=np.float32)
    idx = 0
    def put(vals):
        nonlocal idx
        for v in vals:
            x[idx] = v; idx += 1
    hand_counts = np.zeros(52)
    for c in obs.userHand: hand_counts[c] += 1
    put(hand_counts / D)
    put(np.array(unseen_counts(obs), dtype=np.float32) / D)
    put(np.array(obs.playedCounts, dtype=np.float32) / D)
    for su in range(4):
        cards = [c for c in obs.userHand if suit_of(c) == su]
        put([len(cards) / max(1, H0),
             (max(strength(c) for c in cards) / 13.0) if cards else 0.0,
             sum(strength(c) for c in cards) / 169.0,
             1.0 if any(rank_of(c) == 12 for c in cards) else 0.0,
             1.0 if any(rank_of(c) == 11 for c in cards) else 0.0,
             sum(1 for c in cards if rank_of(c) >= 10) / max(1, H0)])
    put([1.0 if obs.trump == i else 0.0 for i in range(4)])
    partner = partner_of(me, n)
    my_team = team_of(me, n)
    # history aggregates per seat
    trump_played_by = [0] * n
    played_by = [0] * n
    for (seat, card, *_rest) in obs.history:
        played_by[seat] += 1
        if suit_of(card) == obs.trump: trump_played_by[seat] += 1
    for rel in range(MAXP):
        if rel < n:
            seat = (me + rel) % n
            voids = obs.voidSuits[seat] if seat < len(obs.voidSuits) else ()
            team = team_of(seat, n)
            put([1.0, obs.capacities[seat] / max(1, H0),
                 1.0 if 0 in voids else 0.0, 1.0 if 1 in voids else 0.0,
                 1.0 if 2 in voids else 0.0, 1.0 if 3 in voids else 0.0,
                 1.0 if seat == partner else 0.0,
                 1.0 if seat == obs.hakimSeat else 0.0,
                 1.0 if seat == obs.leader and len(obs.currentPlays) > 0 else 0.0,
                 trump_played_by[seat] / (13.0 * D),
                 played_by[seat] / max(1, H0),
                 (obs.tricksByTeam[team] / W) if team < len(obs.tricksByTeam) else 0.0])
        else:
            put([0.0] * 12)
    # current trick
    cur = list(obs.currentPlays)
    lead_suit = suit_of(cur[0][1]) if cur else None
    win_seat = trick_winner(cur, obs.trump) if cur else None
    for pos in range(MAXP):
        if pos < len(cur):
            seat, card = cur[pos]
            rel = (seat - me) % n
            su = suit_of(card)
            suits = [1.0 if su == k else 0.0 for k in range(4)]
            put([1.0, rel / 7.0, 1.0 if seat == partner else 0.0] + suits +
                [strength(card) / 13.0, 1.0 if su == obs.trump else 0.0,
                 1.0 if lead_suit is not None and su == lead_suit else 0.0,
                 1.0 if seat == win_seat else 0.0])
        else:
            put([0.0] * 11)
    put([(1.0 if lead_suit == i else 0.0) for i in range(4)] + [1.0 if lead_suit is None else 0.0])
    my_tricks = obs.tricksByTeam[my_team] if my_team < len(obs.tricksByTeam) else 0
    opp_tricks = [t for ti, t in enumerate(obs.tricksByTeam) if ti != my_team]
    opp_best_tricks = max(opp_tricks) if opp_tricks else 0
    my_score = obs.scores[my_team] if my_team < len(obs.scores) else 0
    opp_scores = [s for ti, s in enumerate(obs.scores) if ti != my_team]
    opp_best_score = max(opp_scores) if opp_scores else 0
    tricks_remaining = max(0, H0 - obs.tricksPlayed)
    legal = legal_from_hand(list(obs.userHand), lead_suit)
    n_legal_distinct = len(set(legal))
    trump_in_hand = sum(1 for c in obs.userHand if suit_of(c) == obs.trump)
    trump_played_total = sum(obs.playedCounts[i] for i in range(52) if suit_of(i) == obs.trump)
    unseen_trump = sum(unseen_counts(obs)[i] for i in range(52) if suit_of(i) == obs.trump)
    played_seats_now = {s for s, _ in cur}
    kat_me = 1.0 if (my_tricks > 0 and all(t == 0 for ti, t in enumerate(obs.tricksByTeam) if ti != my_team)) else 0.0
    kat_opp = 1.0 if (my_tricks == 0 and any(t > 0 for t in opp_tricks)) else 0.0
    put([
        obs.tricksPlayed / max(1, H0), tricks_remaining / max(1, H0),
        my_tricks / W, opp_best_tricks / W,
        max(0, W - my_tricks) / W, max(0, W - opp_best_tricks) / W,
        my_score / target, opp_best_score / target, (my_score - opp_best_score) / target,
        1.0 if team_of(obs.hakimSeat, n) == my_team else 0.0,
        1.0 if obs.hakimSeat == me else 0.0,
        1.0 if obs.leader == me else 0.0,
        1.0 if obs.leader == partner else 0.0,
        len(cur) / max(1, n),
        1.0 if len(cur) == n - 1 else 0.0,
        1.0 if (partner is not None and partner not in played_seats_now and partner != me) else 0.0,
        1.0 if (lead_suit is not None and any(suit_of(c) == lead_suit for c in obs.userHand)) else 0.0,
        n_legal_distinct / max(1, H0),
        trump_played_total / (13.0 * D), trump_in_hand / (13.0 * D), unseen_trump / (13.0 * D),
        kat_me, kat_opp,
        1.0 if W - my_tricks == 1 else 0.0, 1.0 if W - opp_best_tricks == 1 else 0.0,
        (sum(obs.capacities) / max(1, n)) / max(1, H0),
        1.0 if any(suit_of(c) == obs.trump and rank_of(c) == 12 for c in obs.userHand) else 0.0,
        1.0 if any(suit_of(c) == obs.trump and rank_of(c) == 11 for c in obs.userHand) else 0.0,
        H0 / 26.0, D / 2.0, n / 8.0, obs.teamCount / 4.0,
    ])
    assert idx == DIM, (idx, DIM)
    return x

def legal_mask(obs: Obs) -> np.ndarray:
    """Mask over 52 card types: 1 if playable (in hand & follows suit rule)."""
    lead = suit_of(obs.currentPlays[0][1]) if obs.currentPlays else None
    legal = set(legal_from_hand(list(obs.userHand), lead))
    m = np.zeros(52, dtype=np.float32)
    for c in legal: m[c] = 1.0
    return m

# ─── trump-choice features (hakim sees only first F cards) ───────────
def trump_feature_names():
    names = [f'f_{i}' for i in range(52)]
    for su in range(4):
        names += [f'fs{su}_cnt', f'fs{su}_top', f'fs{su}_sum', f'fs{su}_ace', f'fs{su}_king', f'fs{su}_high']
    names += [f'strength_{i}' for i in range(4)]
    names += ['my_score_frac', 'opp_score_frac', 'score_diff_frac', 'n_players_frac', 'n_decks_frac',
              'hand_size_frac', 'win_tricks_frac', 'dehlokam', 'f_count_frac', 'mean_strength']
    return names

TRUMP_FEATURE_NAMES = trump_feature_names()
TRUMP_DIM = len(TRUMP_FEATURE_NAMES)

def encode_trump(fCards, nPlayers, nDecks, handSize, winTricks, scores, hakimSeat, target=3):
    from .hokm_env import team_of as _team_of
    x = np.zeros(TRUMP_DIM, dtype=np.float32)
    idx = 0
    def put(vals):
        nonlocal idx
        for v in vals: x[idx] = v; idx += 1
    counts = np.zeros(52)
    for c in fCards: counts[c] += 1
    put(counts / max(1, nDecks))
    F = max(1, len(fCards))
    for su in range(4):
        cards = [c for c in fCards if suit_of(c) == su]
        put([len(cards) / F, (max(strength(c) for c in cards) / 13.0) if cards else 0.0,
             sum(strength(c) for c in cards) / 169.0,
             1.0 if any(rank_of(c) == 12 for c in cards) else 0.0,
             1.0 if any(rank_of(c) == 11 for c in cards) else 0.0,
             sum(1 for c in cards if rank_of(c) >= 10) / F])
    from .hokm_env import suit_strength_score
    put([suit_strength_score(fCards, su) / 200.0 for su in range(4)])
    ht = team_of(hakimSeat, nPlayers)
    my_s = scores[ht] if ht < len(scores) else 0
    opp = [s for ti, s in enumerate(scores) if ti != ht]
    opp_s = max(opp) if opp else 0
    dehlokam = 1.0 if all(rank_of(c) <= 8 for c in fCards) else 0.0
    put([my_s / target, opp_s / target, (my_s - opp_s) / target, nPlayers / 8.0, nDecks / 2.0,
         handSize / 26.0, winTricks / 13.0, dehlokam, len(fCards) / 13.0,
         (sum(strength(c) for c in fCards) / F / 13.0) if fCards else 0.0])
    assert idx == TRUMP_DIM, (idx, TRUMP_DIM)
    return x
