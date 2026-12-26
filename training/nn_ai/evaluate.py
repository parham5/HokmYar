"""Paired python-side evaluation (2v2 and 1+fixedPartner protocols, reported separately).
Seeds are disjoint from all training ranges (see TRAINING_STATUS.md seed registry)."""
from __future__ import annotations
import os, sys, json, time, argparse, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'training'))
from nn_ai.hokm_env import DEFAULT_RULES, play_match, team_of, derive, default_trump_chooser
from nn_ai.agents import make_agent, NNPolicy, NNSearchAgent
from nn_ai.model import PolicyNet, TrumpNet
from nn_ai.features import encode_trump
from nn_ai.hokm_env import is_dehlokam

def wilson(wins, n):
    if n <= 0: return [0.0, 1.0]
    z = 1.96; p = wins / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]

def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    if n <= 60:
        k = min(b, c); term = 0.5 ** n; cum = term
        for i in range(1, k + 1):
            term *= (n - i + 1) / i; cum += term
        return min(1.0, 2 * cum)
    z = abs(b - c) / math.sqrt(n)
    return float(math.erfc(z / math.sqrt(2)))

def trump_chooser_factory(mode, trump_net=None, redeal_threshold=None, team_agent=None):
    """mode: heuristic | nn (global) | per-team (team_agent: dict team->'nn'|'heuristic')"""
    rules = DEFAULT_RULES
    def choose(fCards, hakimSeat, seed):
        use_nn = False
        if mode == 'nn': use_nn = True
        elif mode == 'per-team':
            use_nn = team_agent.get(team_of(hakimSeat, 4), 'heuristic') == 'nn'
        if use_nn and trump_net is not None:
            d = derive(4, 1, rules)
            x = encode_trump(fCards, 4, 1, d.handSize, d.winTricks, [0, 0], hakimSeat, rules.targetScore)
            margins = trump_net.predict(x)[0] * 13.0
            best = int(np.argmax(margins))
            if redeal_threshold is not None and rules.allowDehlokam and is_dehlokam(fCards) and margins[best] < redeal_threshold:
                return 'redeal'
            return best
        return default_trump_chooser(fCards, hakimSeat, seed, rules)
    return choose

def run_eval(candidates, opponents, seeds, seed_base, worlds=32, net=None, trump_net=None,
             trump_mode='heuristic', protocol='2v2', config='4x1', redeal_threshold=None):
    nP, nD = (int(x) for x in config.split('x'))
    cfg_hash = (nP * 131 + nD * 17) & 0xFFFFFFFF
    records = []
    t0 = time.time()
    factories = {}
    def get_factory(name, seat_offset=0):
        # fresh agent instance per match for search agents (rng state), NN shared weights fine
        return make_agent(name, net=net, seed=1000 + seat_offset, worlds=worlds)
    for opponent in opponents:
        for seed_idx in range(seeds):
            for swap in (0, 1):
                seed = (seed_base + seed_idx * 1009 + cfg_hash * 7919 + swap * 1013904223) & 0xFFFFFFFF
                cand_team = swap if nP % 2 == 0 else (seed_idx + swap) % nP
                hakim = seed_idx % nP
                cand_seats = {s for s in range(nP) if team_of(s, nP) == cand_team}
                for cand_name in candidates:
                    if protocol == '2v2':
                        policies = []
                        for s in range(nP):
                            policies.append(get_factory(cand_name, s) if s in cand_seats else get_factory(opponent, s + 50))
                    elif protocol == '1fixed':
                        # one candidate seat (lowest in team) agent; partner fixed tactical-v3; opponents = opponent team
                        my_seats_sorted = sorted(cand_seats)
                        agent_seat = my_seats_sorted[0]
                        policies = []
                        for s in range(nP):
                            if s == agent_seat:
                                policies.append(get_factory(cand_name, s))
                            elif s in cand_seats:
                                policies.append(get_factory('tactical-v3', s))
                            else:
                                policies.append(get_factory(opponent, s + 50))
                    else:
                        raise ValueError(protocol)
                    if trump_mode == 'per-team':
                        team_agent = {cand_team: ('nn' if cand_name.startswith('nn') else 'heuristic'),
                                      1 - cand_team: ('nn' if opponent.startswith('nn') else 'heuristic')}
                        chooser = trump_chooser_factory('per-team', trump_net, redeal_threshold, team_agent)
                    elif trump_mode == 'nn':
                        chooser = trump_chooser_factory('nn', trump_net, redeal_threshold, None)
                    else:
                        chooser = None
                    # fresh instances per match (make_agent new each call above is per-seat; fine)
                    out = play_match(nP, nD, DEFAULT_RULES, seed, hakim, policies, trumpChooser=chooser)
                    records.append({'key': f'{config}|{opponent}|{seed_idx}|{swap}', 'candidate': cand_name,
                                    'opponent': opponent, 'seedIdx': seed_idx, 'swap': swap,
                                    'win': bool(out['winnerTeam'] == cand_team),
                                    'rounds': out['roundsPlayed'], 'illegal': out['illegalMoves'],
                                    'roundWins': out['roundsWonByTeam'][cand_team],
                                    'roundsDecided': sum(out['roundsWonByTeam'])})
                # end candidates
            if (seed_idx + 1) % 10 == 0:
                print(f'[{protocol}] vs {opponent}: {seed_idx+1}/{seeds} seeds ({time.time()-t0:.0f}s)', flush=True)
    # summarize
    summary = {}
    for cand in candidates:
        mine = [r for r in records if r['candidate'] == cand]
        wins = sum(r['win'] for r in mine)
        per_opp = {}
        for opp in opponents:
            sub = [r for r in mine if r['opponent'] == opp]
            per_opp[opp] = {'wins': int(sum(r['win'] for r in sub)), 'played': len(sub),
                            'winRate': round(sum(r['win'] for r in sub) / max(1, len(sub)), 4),
                            'ci95': wilson(int(sum(r['win'] for r in sub)), len(sub)),
                            'roundWinRate': round(sum(r['roundWins'] for r in sub) / max(1, sum(r['roundsDecided'] for r in sub)), 4)}
        summary[cand] = {'wins': int(wins), 'played': len(mine), 'winRate': round(wins / max(1, len(mine)), 4),
                         'ci95': wilson(int(wins), len(mine)), 'illegal': int(sum(r['illegal'] for r in mine)),
                         'perOpponent': per_opp}
    paired = {}
    if len(candidates) > 1:
        base = candidates[0]
        base_map = {r['key']: r['win'] for r in records if r['candidate'] == base}
        for cand in candidates[1:]:
            b = c = 0
            for r in records:
                if r['candidate'] != cand: continue
                bw = base_map.get(r['key'])
                if bw is None: continue
                if r['win'] and not bw: b += 1
                if not r['win'] and bw: c += 1
            paired[f'{cand} vs {base}'] = {'candWinsDiscordant': b, 'baseWinsDiscordant': c, 'mcnemarP': round(mcnemar(b, c), 4)}
    return {'protocol': protocol, 'config': config, 'trumpMode': trump_mode, 'worlds': worlds,
            'seedBase': seed_base, 'elapsedS': round(time.time() - t0, 1),
            'summary': summary, 'paired': paired, 'matches': records}

def load_nets(ckpt, trump_ckpt=None):
    net = PolicyNet.load(os.path.join(os.path.dirname(__file__), '..', 'checkpoints', ckpt)) if ckpt else None
    tnet = TrumpNet.load(os.path.join(os.path.dirname(__file__), '..', 'checkpoints', trump_ckpt)) if trump_ckpt else None
    return net, tnet

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidates', default='pimc-py,nn-search')
    ap.add_argument('--opponents', default='pimc-py')
    ap.add_argument('--seeds', type=int, default=25)
    ap.add_argument('--seed-base', type=int, default=90000001)
    ap.add_argument('--worlds', type=int, default=32)
    ap.add_argument('--ckpt', default='nn_v1.npz')
    ap.add_argument('--trump-ckpt', default='')
    ap.add_argument('--trump-mode', default='heuristic')
    ap.add_argument('--protocol', default='2v2')
    ap.add_argument('--config', default='4x1')
    ap.add_argument('--out', default='eval_py.json')
    a = ap.parse_args()
    net, tnet = load_nets(a.ckpt if a.ckpt != 'none' else None, a.trump_ckpt or None)
    # TRICK: agents hold net reference; make_agent uses passed net each call via closure var in run_eval.
    # run_eval references global-ish net param: patch by passing through function arg (already param).
    report = run_eval(a.candidates.split(','), a.opponents.split(','), a.seeds, a.seed_base,
                      worlds=a.worlds, net=net, trump_net=tnet, trump_mode=a.trump_mode,
                      protocol=a.protocol, config=a.config)
    out_path = os.path.join(os.path.dirname(__file__), '..', 'data', a.out)
    with open(out_path, 'w') as f: json.dump(report, f, indent=1)
    print(json.dumps(report['summary'], indent=1))
    print('paired:', report['paired'])
    print('saved', out_path)
