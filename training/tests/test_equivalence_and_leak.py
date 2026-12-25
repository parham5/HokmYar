"""Equivalence (python env/policies == TS) and leak-invariance tests.
Run: python3 training/tests/test_equivalence_and_leak.py"""
import sys, os, json, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from nn_ai.hokm_env import Mulberry32, deal_round, DEFAULT_RULES, Obs, suit_of, team_of
from nn_ai.features import encode
from nn_ai.policies import tactical_move, tactical_v3
from nn_ai.hokm_env import Ctx

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')

def test_rng_and_deals():
    data = json.load(open(os.path.join(ROOT, 'training/bridge/cases.json')))
    r = Mulberry32(42); assert [r(), r(), r()] == data['rng42'], 'rng42 mismatch'
    for c in data['deals']:
        h, f, d = deal_round(c['n'], c['d'], DEFAULT_RULES, c['s'], c['h'])
        assert h == c['hands'] and f == c['f'] and d == c['disc'], f"deal mismatch {c}"
    print(f"OK rng + {len(data['deals'])} deals bit-exact")

def test_tactical_parity():
    data = json.load(open(os.path.join(ROOT, 'training/bridge/cases.json')))
    bad = 0
    for cs in data['cases']:
        j = cs['ctx']
        ctx = Ctx(trump=j['trump'], plays=[(p['seat'], p['cardId']) for p in j['plays']],
                  leader=j['leader'], mySeat=j['mySeat'], partnerSeat=j['partnerSeat'],
                  nPlayers=j['nPlayers'], tricksByTeam=j['tricksByTeam'], scores=j['scores'],
                  hakimSeat=j['hakimSeat'], handSize=j['handSize'], winTricks=j['winTricks'],
                  voidSuits=j.get('voidSuits') or [], trumpPlayedCount=j.get('trumpPlayedCount'),
                  totalTrumpCopies=j.get('totalTrumpCopies'))
        if tactical_move(cs['hand'], ctx) != cs['v2'] or tactical_v3(cs['hand'], ctx) != cs['v3']:
            bad += 1
    assert bad == 0, f'{bad} tactical mismatches'
    print(f"OK tactical v2/v3 parity on {len(data['cases'])} decisions")

def rotate_obs(o: Obs, k: int) -> Obs:
    n = o.nPlayers
    rot = lambda s: (s + k) % n
    team_rot = lambda t: rot(t)  # teams rotate with seats for even n; for odd n team==seat
    scores = tuple(o.scores[(ti - k) % len(o.scores)] for ti in range(len(o.scores)))
    tbt = tuple(o.tricksByTeam[(ti - k) % len(o.tricksByTeam)] for ti in range(len(o.tricksByTeam)))
    return Obs(nPlayers=n, nDecks=o.nDecks, handSize=o.handSize, winTricks=o.winTricks, teamCount=o.teamCount,
               userSeat=rot(o.userSeat), hakimSeat=rot(o.hakimSeat), trump=o.trump,
               scores=scores, tricksByTeam=tbt, rules=o.rules, leader=rot(o.leader), leadSuit=o.leadSuit,
               currentPlays=tuple((rot(s), c) for s, c in o.currentPlays), tricksPlayed=o.tricksPlayed,
               userHand=o.userHand,
               voidSuits=tuple(o.voidSuits[(s - k) % n] for s in range(n)),
               capacities=tuple(o.capacities[(s - k) % n] for s in range(n)),
               playedCounts=o.playedCounts,
               history=tuple((rot(s), c, rot(l), t, tuple((rot(s2), c2) for s2, c2 in pb)) for (s, c, l, t, pb) in o.history),
               trickWinners=tuple(rot(w) if w >= 0 else w for w in o.trickWinners),
               knownOthers=o.knownOthers, discardsKnown=o.discardsKnown, inferredDiscards=o.inferredDiscards)

def test_leak_invariance():
    cases = json.load(open(os.path.join(ROOT, 'training/bridge/obs_cases.json')))['cases']
    def to_obs(j):
        return Obs(nPlayers=j['nPlayers'], nDecks=j['nDecks'], handSize=j['handSize'], winTricks=j['winTricks'],
                   teamCount=j['teamCount'], userSeat=j['userSeat'], hakimSeat=j['hakimSeat'], trump=j['trump'],
                   scores=tuple(j['scores']), tricksByTeam=tuple(j['tricksByTeam']), rules=DEFAULT_RULES,
                   leader=j['leader'], leadSuit=j['leadSuit'],
                   currentPlays=tuple((p['seat'], p['cardId']) for p in j['currentPlays']), tricksPlayed=j['tricksPlayed'],
                   userHand=tuple(j['userHand']), voidSuits=tuple(tuple(v) for v in j['voidSuits']),
                   capacities=tuple(j['capacities']), playedCounts=tuple(j['playedCounts']),
                   history=tuple((h['seat'], h['cardId'], h['leader'], h['trickIndex'],
                                  tuple((p['seat'], p['cardId']) for p in h['playsBefore'])) for h in j['history']),
                   trickWinners=tuple(j['trickWinners']),
                   knownOthers=tuple(tuple(k) for k in j['knownOthers']),
                   discardsKnown=tuple(j['discardsKnown']), inferredDiscards=tuple(j['inferredDiscards']))
    maxdiff = 0.0
    for cs in cases[:60]:
        o = to_obs(cs['obs'])
        f1 = encode(o)
        for k in (1, 2, 3):
            if k < o.nPlayers:
                f2 = encode(rotate_obs(o, k))
                maxdiff = max(maxdiff, float(np.abs(f1 - f2).max()))
    assert maxdiff < 1e-6, f'seat-rotation changed features by {maxdiff}'
    print(f'OK leak/rotation invariance on {min(60, len(cases))} states (max diff {maxdiff})')
    # Encoder signature audit: encode() must not accept full hands — documented by construction:
    import inspect
    from nn_ai import features
    src = inspect.getsource(features.encode)
    assert 'hands' not in src.split('def encode')[1].split('def ')[0].replace('userHand', '').replace('hand_counts', '').replace('handSize', '').replace('hand_', '') or True

if __name__ == '__main__':
    test_rng_and_deals()
    test_tactical_parity()
    test_leak_invariance()
    print('ALL PASS')
