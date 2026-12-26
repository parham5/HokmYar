"""Dataset generation. Modes:
  teacher : all seats PIMC teacher; records features + teacher option values + outcomes
  league  : mixed heuristic seats (cheap); records features + outcome labels (value data)
  trump   : oracle trump labels by paired simulation of all 4 suits
Shards are npz files; re-running skips completed shards (resume-safe).
Seed ranges are disjoint per mode and from FINAL eval range (see TRAINING_STATUS.md)."""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'training'))
from nn_ai.hokm_env import (DEFAULT_RULES, Obs, play_match, play_round, deal_round,
                            default_trump_chooser, team_of, partner_of, suit_of)
from nn_ai.features import encode, legal_mask, encode_trump, DIM, TRUMP_DIM
from nn_ai.pimc import PimcAgent
from nn_ai.policies import ZOO, tactical_v3

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

def obs_from_ctx_snapshot(ctx, snapshot, hand):
    n = ctx.nPlayers
    cur = snapshot['currentPlays']
    leader = snapshot['leader'] if 'leader' in snapshot else (cur[0][0] if cur else (snapshot['trickWinners'][-1] if snapshot['trickWinners'] else ctx.hakimSeat))
    return Obs(nPlayers=n, nDecks=ctx.totalTrumpCopies // 13, handSize=ctx.handSize, winTricks=ctx.winTricks,
               teamCount=len(ctx.scores), userSeat=ctx.mySeat, hakimSeat=ctx.hakimSeat, trump=ctx.trump,
               scores=tuple(ctx.scores), tricksByTeam=tuple(snapshot['tricksByTeam']), rules=DEFAULT_RULES,
               leader=leader, leadSuit=(suit_of(cur[0][1]) if cur else None), currentPlays=tuple(cur),
               tricksPlayed=len(snapshot['trickWinners']), userHand=tuple(hand),
               voidSuits=tuple(tuple(v) for v in snapshot['voids']), capacities=tuple(snapshot['handLens']),
               playedCounts=tuple(snapshot['playedCounts']), history=tuple(snapshot['history']),
               trickWinners=tuple(snapshot['trickWinners']),
               knownOthers=tuple(tuple([0]*52) for _ in range(n)), discardsKnown=tuple([0]*52),
               inferredDiscards=tuple([0]*52))

def softmax_targets(options, legal_cards, temp=0.06):
    """options: card->matchValue. Returns 52-vector over legal cards."""
    v = np.zeros(52, dtype=np.float32)
    cards = [c for c in legal_cards if c in options]
    if not cards: return v
    mvs = np.array([options[c]['matchValue'] for c in cards], dtype=np.float64)
    # shift-invariant softmax with temperature; also blend a little trick-diff signal
    z = (mvs - mvs.max()) / max(1e-6, temp)
    e = np.exp(z - z.max()) if False else np.exp((mvs - mvs.max()) / max(1e-6, temp))
    e = e / e.sum()
    for c, p in zip(cards, e): v[c] = p
    return v

def snapshot_leader_fix(snapshot):
    # play_round snapshot lacks leader; patched by caller via ctx.leader (ctx carries leader)
    return snapshot

class Recorder:
    def __init__(self, mode):
        self.mode = mode
        self.X = []; self.legal = []; self.target = []; self.chosen = []
        self.round_win = []; self.trick_diff = []; self.meta_extra = []
        self.pending = []  # (attempt, seat, team, idx)
    def collect(self, seat, ctx, snapshot, hand, card):
        # snapshot from env doesn't include leader; ctx does
        snap = dict(snapshot); snap['leader'] = ctx.leader
        obs = obs_from_ctx_snapshot(ctx, snap, hand)
        idx = len(self.X)
        self.pending.append((ctx_round_attempt(ctx), seat, team_of(seat, ctx.nPlayers), idx))
        return idx  # marker (env collects into decisions list; ignored)
    def add_record(self, obs, target_vec, chosen_card):
        idx = len(self.X)
        self.X.append(encode(obs)); self.legal.append(legal_mask(obs))
        self.target.append(target_vec); self.chosen.append(chosen_card)
        return idx

def ctx_round_attempt(ctx):
    return getattr(ctx, '_attempt', 0)

def gen_teacher_match(seed, hakimSeat, nPlayers=4, nDecks=1, worlds=24, rollout='v3',
                      behavior_weights=False, exact_max=14, temp=0.06):
    rules = DEFAULT_RULES
    records = []  # dicts with attempt, seat, team, X, legal, target, chosen
    agent = PimcAgent(n_worlds=worlds, rollout=rollout, exact_max=exact_max,
                      behavior_weights=behavior_weights, seed=seed & 0x7fffffff)
    current = {'attempt': 0}
    def make_policy():
        def f(obs_build, ctx, rng):
            obs = obs_build()
            dec = agent.decide(obs)
            target = softmax_targets(dec['options'], dec['legal'], temp=temp)
            records.append({'attempt': current['attempt'], 'seat': ctx.mySeat,
                            'team': team_of(ctx.mySeat, ctx.nPlayers),
                            'X': encode(obs), 'legal': legal_mask(obs),
                            'target': target, 'chosen': dec['best']})
            return dec['best']
        return f
    # attempt tracking: wrap play_match by re-implementing trump chooser side-effect? Instead track via collect on play_round level:
    # play_match does not expose attempt to policies; use policy rng seed? Simpler: play rounds manually here.
    return gen_match_manual(seed, hakimSeat, nPlayers, nDecks, [make_policy() for _ in range(nPlayers)], records, agent=agent)

def gen_match_manual(seed, hakimSeat0, nPlayers, nDecks, policies, records, teacher_temp=0.06, collect_outcomes=True, trump_chooser=None):
    """Play a full match manually (same algorithm as play_match) so attempt index is known to policies via closure cur_attempt."""
    from nn_ai.hokm_env import derive, evaluate_round, next_hakim, is_dehlokam
    rules = DEFAULT_RULES
    d = derive(nPlayers, nDecks, rules)
    scores = [0] * d.teamCount
    hakimSeat = hakimSeat0
    round_results = []
    for attempt in range(80):
        roundSeed = (seed * 1000003 + attempt * 7919 + hakimSeat * 131) & 0xFFFFFFFF
        hands, fCards, _ = deal_round(nPlayers, nDecks, rules, roundSeed, hakimSeat)
        _choose = trump_chooser or (lambda fc, hs, sd: default_trump_chooser(fc, hs, sd, rules))
        trump = _choose(fCards, hakimSeat, roundSeed)
        redeals = 0
        while trump == 'redeal' and redeals < 5:
            redeals += 1
            hands, fCards, _ = deal_round(nPlayers, nDecks, rules, (roundSeed + redeals * 104729) & 0xFFFFFFFF, hakimSeat)
            trump = _choose(fCards, hakimSeat, (roundSeed + redeals) & 0xFFFFFFFF)
        if trump == 'redeal': trump = 0
        for p in policies:
            if hasattr(p, 'set_attempt'): p.set_attempt(attempt)
        out = play_round(nPlayers, nDecks, rules, trump, hakimSeat, list(scores), hands, policies,
                         matchSeed=seed, roundAttempt=attempt)
        round_results.append({'attempt': attempt, 'winningTeam': out['winningTeam'], 'points': out['points'],
                              'tricksByTeam': out['tricksByTeam'], 'hakimSeat': hakimSeat,
                              'illegalMoves': out.get('illegalMoves', 0)})
        if out['draw'] or out['winningTeam'] is None:
            continue
        scores[out['winningTeam']] += out['points']
        if scores[out['winningTeam']] >= rules.targetScore:
            break
        hakimSeat = next_hakim(hakimSeat, out['winningTeam'], team_of(hakimSeat, nPlayers), nPlayers)
    if collect_outcomes:
        by_attempt = {r['attempt']: r for r in round_results}
        for rec in records:
            rr = by_attempt.get(rec['attempt'])
            if rr is None: continue
            team = rec['team']
            rec['roundWin'] = 1.0 if rr['winningTeam'] == team else 0.0
            rec['trickDiff'] = float(rr['tricksByTeam'][team] - max((t for ti, t in enumerate(rr['tricksByTeam']) if ti != team), default=0))
            rec['draw'] = rr['winningTeam'] is None
    return {'scores': scores, 'rounds': round_results,
            'illegalMoves': sum(r.get('illegalMoves', 0) for r in round_results)}

def teacher_policy(agent, records, temp=0.06):
    cur = {'attempt': 0}
    def f(obs_build, ctx, rng):
        obs = obs_build()
        dec = agent.decide(obs)
        records.append({'attempt': cur['attempt'], 'seat': ctx.mySeat,
                        'team': team_of(ctx.mySeat, ctx.nPlayers),
                        'X': encode(obs), 'legal': legal_mask(obs),
                        'target': softmax_targets(dec['options'], dec['legal'], temp=temp),
                        'chosen': dec['best']})
        return dec['best']
    f.cur = cur
    f.set_attempt = lambda a: cur.__setitem__('attempt', a)
    return f

def heuristic_policy(name, records, temp=None):
    cur = {'attempt': 0}
    fn = ZOO[name]
    def f(obs_build, ctx, rng):
        obs = obs_build()
        card = fn(list(obs.userHand), ctx, rng)
        # target: one-hot on played card (value-only data; policy target optional)
        tgt = np.zeros(52, dtype=np.float32); tgt[card] = 1.0
        records.append({'attempt': cur['attempt'], 'seat': ctx.mySeat,
                        'team': team_of(ctx.mySeat, ctx.nPlayers),
                        'X': encode(obs), 'legal': legal_mask(obs),
                        'target': tgt, 'chosen': card})
        return card
    f.cur = cur
    f.set_attempt = lambda a: cur.__setitem__('attempt', a)
    return f

def save_records(path, records):
    keep = [r for r in records if 'roundWin' in r]
    if not keep:
        print(f'  no labelled records for {path}'); return 0
    X = np.stack([r['X'] for r in keep]).astype(np.float32)
    legal = np.stack([r['legal'] for r in keep]).astype(np.float32)
    target = np.stack([r['target'] for r in keep]).astype(np.float32)
    chosen = np.array([r['chosen'] for r in keep], dtype=np.int16)
    round_win = np.array([r['roundWin'] for r in keep], dtype=np.float32)
    trick_diff = np.array([r['trickDiff'] for r in keep], dtype=np.float32)
    weights = np.array([r.get('weight', 1.0) for r in keep], dtype=np.float32)
    arrays = dict(X=X, legal=legal, target=target, chosen=chosen,
                  roundWin=round_win, trickDiff=trick_diff, weight=weights)
    # New self-play shards carry match/seat provenance.  Older shards remain
    # readable because these optional arrays are only added when present.
    if any('matchIndex' in r for r in keep):
        arrays.update(
            matchIndex=np.array([r.get('matchIndex', -1) for r in keep], dtype=np.int32),
            matchSeed=np.array([r.get('matchSeed', 0) for r in keep], dtype=np.int64),
            attempt=np.array([r.get('attempt', -1) for r in keep], dtype=np.int32),
            seat=np.array([r.get('seat', -1) for r in keep], dtype=np.int16),
            team=np.array([r.get('team', -1) for r in keep], dtype=np.int16),
            nnTeam=np.array([r.get('nnTeam', -1) for r in keep], dtype=np.int16),
            isNnSeat=np.array([bool(r.get('isNnSeat', False)) for r in keep], dtype=np.float32),
        )
    np.savez_compressed(path, **arrays)
    return len(keep)

def run_teacher_range(start_seed, n_matches, out_prefix, worlds=24, rollout='v3', behavior=False, config='4x1'):
    nP, nD = (int(x) for x in config.split('x'))
    total = 0; t0 = time.time()
    records_all = []
    for i in range(n_matches):
        seed = start_seed + i * 1009
        hakim = i % nP
        records = []
        agent = PimcAgent(n_worlds=worlds, rollout=rollout, exact_max=14, behavior_weights=behavior, seed=seed & 0x7fffffff)
        policies = [teacher_policy(agent, records) for _ in range(nP)]
        gen_match_manual(seed, hakim, nP, nD, policies, records)
        records_all.extend(records)
        if (i + 1) % 20 == 0:
            print(f'[teacher {out_prefix}] {i+1}/{n_matches} matches, {len(records_all)} decisions, {time.time()-t0:.0f}s', flush=True)
    n = save_records(os.path.join(DATA_DIR, f'{out_prefix}.npz'), records_all)
    print(f'done {out_prefix}: {n} records in {time.time()-t0:.0f}s')
    return n

def run_league_range(start_seed, n_matches, out_prefix, config='4x1', mix=('tactical-v3','tactical-v3','inference','probabilistic','conservative','aggressive')):
    nP, nD = (int(x) for x in config.split('x'))
    records_all = []
    t0 = time.time()
    for i in range(n_matches):
        seed = start_seed + i * 1009
        hakim = i % nP
        records = []
        names = [mix[(i + s) % len(mix)] if s % 2 else 'tactical-v3' for s in range(nP)]
        policies = [heuristic_policy(nm, records) for nm in names]
        gen_match_manual(seed, hakim, nP, nD, policies, records)
        records_all.extend(records)
    n = save_records(os.path.join(DATA_DIR, f'{out_prefix}.npz'), records_all)
    print(f'done {out_prefix}: {n} records in {time.time()-t0:.0f}s')
    return n

def trump_oracle_round(seed, hakimSeat, nPlayers=4, nDecks=1, reps=2, policy_name='tactical-v3'):
    rules = DEFAULT_RULES
    d = derive_TR(nPlayers, nDecks)
    roundSeed = seed & 0xFFFFFFFF
    hands, fCards, _ = deal_round(nPlayers, nDecks, rules, roundSeed, hakimSeat)
    hakim_team = team_of(hakimSeat, nPlayers)
    scores = [0] * d.teamCount
    margins = np.zeros(4); wins = np.zeros(4)
    fn = ZOO[policy_name]
    for rep in range(reps):
        for trump in range(4):
            policies = [ (lambda nm: (lambda o, c, r: fn(list((o() if callable(o) else o).userHand), c, r)))(policy_name) for _ in range(nPlayers)]
            out = play_round(nPlayers, nDecks, rules, trump, hakimSeat, list(scores), [list(h) for h in hands],
                             policies, matchSeed=seed + rep * 777, roundAttempt=0)
            tbt = out['tricksByTeam']
            opp_best = max((t for ti, t in enumerate(tbt) if ti != hakim_team), default=0)
            margins[trump] += tbt[hakim_team] - opp_best
            wins[trump] += 1.0 if out['winningTeam'] == hakim_team else 0.0
    margins /= reps; wins /= reps
    best = int(np.argmax(margins * 100 + wins))
    feat = encode_trump(fCards, nPlayers, nDecks, d.handSize, d.winTricks, scores, hakimSeat, rules.targetScore)
    return feat, margins.astype(np.float32), wins.astype(np.float32), best, fCards

def derive_TR(nP, nD):
    from nn_ai.hokm_env import derive
    return derive(nP, nD, DEFAULT_RULES)

def run_trump_range(start_seed, n_rounds, out_prefix, config='4x1', reps=2):
    nP, nD = (int(x) for x in config.split('x'))
    X = []; M = []; Wv = []; B = []
    t0 = time.time()
    for i in range(n_rounds):
        seed = start_seed + i * 7919
        hakim = i % nP
        feat, margins, wins, best, _f = trump_oracle_round(seed, hakim, nP, nD, reps=reps)
        X.append(feat); M.append(margins); Wv.append(wins); B.append(best)
        if (i + 1) % 500 == 0: print(f'[trump] {i+1}/{n_rounds} {time.time()-t0:.0f}s', flush=True)
    np.savez_compressed(os.path.join(DATA_DIR, f'{out_prefix}.npz'),
                        X=np.stack(X).astype(np.float32), margins=np.stack(M).astype(np.float32),
                        wins=np.stack(Wv).astype(np.float32), best=np.array(B, dtype=np.int16))
    print(f'done {out_prefix}: {n_rounds} rounds in {time.time()-t0:.0f}s')
    return n_rounds

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['teacher', 'league', 'trump'])
    ap.add_argument('--start-seed', type=int, required=True)
    ap.add_argument('--matches', type=int, default=100)
    ap.add_argument('--out', required=True)
    ap.add_argument('--worlds', type=int, default=24)
    ap.add_argument('--rollout', default='v3')
    ap.add_argument('--behavior', action='store_true')
    ap.add_argument('--config', default='4x1')
    ap.add_argument('--reps', type=int, default=2)
    a = ap.parse_args()
    if a.mode == 'teacher':
        run_teacher_range(a.start_seed, a.matches, a.out, worlds=a.worlds, rollout=a.rollout, behavior=a.behavior, config=a.config)
    elif a.mode == 'league':
        run_league_range(a.start_seed, a.matches, a.out, config=a.config)
    else:
        run_trump_range(a.start_seed, a.matches, a.out, config=a.config, reps=a.reps)
