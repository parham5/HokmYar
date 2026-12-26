"""Failure analysis (§13): held-out states labelled by a high-budget teacher;
compare agents' regret and categorize by phase/role. Diamonds vs bad luck are
separated by teacher option spread (regret>=0 if teacher itself is near-tied)."""
from __future__ import annotations
import os, sys, json, argparse, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'training'))
from nn_ai.hokm_env import DEFAULT_RULES, team_of, suit_of
from nn_ai.gen_data import gen_match_manual, DATA_DIR
from nn_ai.pimc import PimcAgent
from nn_ai.agents import make_agent
from nn_ai.model import PolicyNet
from nn_ai.features import encode
from nn_ai.policies import ZOO

def collect_states(start_seed, n_matches, config='4x1'):
    """Play heuristic matches; snapshot every decision obs (from NN seats = all seats)."""
    nP, nD = (int(x) for x in config.split('x'))
    states = []
    for i in range(n_matches):
        seed = start_seed + i * 1009
        records = []
        def mk(s):
            fn = ZOO[['tactical-v3', 'inference', 'aggressive', 'probabilistic'][s % 4]]
            cur = {'attempt': 0}
            def f(obs_build, ctx, rng):
                obs = obs_build()
                states.append({'obs': obs, 'seat': s, 'attempt': cur['attempt']})
                return fn(list(obs.userHand), ctx, rng)
            f.set_attempt = lambda a: cur.__setitem__('attempt', a)
            return f
        gen_match_manual(seed, i % nP, nP, nD, [mk(s) for s in range(nP)], records)
    return states

def categorize(obs, regret):
    tags = []
    if obs.tricksPlayed >= obs.handSize - 3: tags.append('endgame')
    elif obs.tricksPlayed <= 2: tags.append('opening')
    else: tags.append('midgame')
    if not obs.currentPlays: tags.append('lead')
    else: tags.append('follow')
    if obs.currentPlays and len(obs.currentPlays) == obs.nPlayers - 1: tags.append('last-to-play')
    return tags

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='nn_v1.npz')
    ap.add_argument('--matches', type=int, default=6)
    ap.add_argument('--start-seed', type=int, default=80_000_001)
    ap.add_argument('--teacher-worlds', type=int, default=96)
    ap.add_argument('--out', default='error-analysis-nn.json')
    a = ap.parse_args()
    net = PolicyNet.load(os.path.join(os.path.dirname(__file__), '..', 'checkpoints', a.ckpt))
    t0 = time.time()
    states = collect_states(a.start_seed, a.matches)
    # subsample evenly
    if len(states) > 600:
        idx = np.linspace(0, len(states) - 1, 600).astype(int)
        states = [states[i] for i in idx]
    teacher = PimcAgent(n_worlds=a.teacher_worlds, rollout='v3', exact_max=14, seed=99)
    agents = {
        'nn-raw': make_agent('nn', net=net, seed=1),
        'nn-search': make_agent('nn-search', net=net, seed=2, worlds=32),
        'pimc-py32': make_agent('pimc-py', seed=3, worlds=32),
        'tactical-v3': make_agent('tactical-v3', seed=4),
    }
    rows = []
    regrets = {k: [] for k in agents}
    for si, st in enumerate(states):
        obs = st['obs']
        dec = teacher.decide(obs, seed=1000 + si)
        if len(dec['legal']) <= 1: continue
        opts = dec['options']
        best_mv = max(o['matchValue'] for o in opts.values())
        teacher_best = dec['best']
        row = {'tricksPlayed': obs.tricksPlayed, 'tags': categorize(obs, 0),
               'teacherBest': teacher_best, 'teacherBestMV': round(best_mv, 4)}
        for name, ag in agents.items():
            if name == 'tactical-v3':
                from nn_ai.hokm_env import Ctx
                ctx = Ctx(trump=obs.trump, plays=list(obs.currentPlays), leader=obs.leader, mySeat=obs.userSeat,
                          partnerSeat=(obs.userSeat + obs.nPlayers // 2) % obs.nPlayers if obs.nPlayers % 2 == 0 else None,
                          nPlayers=obs.nPlayers, tricksByTeam=list(obs.tricksByTeam), scores=list(obs.scores),
                          hakimSeat=obs.hakimSeat, handSize=obs.handSize, winTricks=obs.winTricks,
                          voidSuits=[list(v) for v in obs.voidSuits],
                          trumpPlayedCount=sum(obs.playedCounts[i] for i in range(52) if suit_of(i) == obs.trump),
                          totalTrumpCopies=obs.nDecks * 13)
                from nn_ai.policies import tactical_v3
                card = tactical_v3(list(obs.userHand), ctx)
            elif hasattr(ag, 'decide'):
                card = ag.decide(obs, seed=2000 + si)['best'] if name == 'nn-search' or name == 'pimc-py32' else ag(obs, None, None)
                if name == 'pimc-py32':
                    card = ag.agent.decide(obs, seed=2000 + si)['best']
            else:
                card = ag(lambda: obs, None, None)
            mv = opts.get(card, {'matchValue': best_mv})['matchValue']
            regret = best_mv - mv
            regrets[name].append(regret)
            row[name] = {'card': int(card), 'regret': round(float(regret), 4)}
        rows.append(row)
        if (si + 1) % 100 == 0: print(f'{si+1}/{len(states)} ({time.time()-t0:.0f}s)', flush=True)
    summary = {}
    for name, vals in regrets.items():
        v = np.array(vals)
        summary[name] = {'n': int(len(v)), 'meanRegret': round(float(v.mean()), 4) if len(v) else 0,
                         'bigErrors>=0.08': int((v >= 0.08).sum()), 'agreeTeacher': round(float((v < 1e-9).mean()), 3) if len(v) else 0}
    # regret by tag for nn-search
    by_tag = {}
    for name in agents:
        bt = {}
        for r in rows:
            for t in r['tags']:
                bt.setdefault(t, []).append(r[name]['regret'])
        by_tag[name] = {t: {'n': len(v), 'meanRegret': round(float(np.mean(v)), 4)} for t, v in sorted(bt.items())}
    report = {'generatedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'teacherWorlds': a.teacher_worlds,
              'states': len(rows), 'summary': summary, 'byTag': by_tag, 'rows': rows}
    path = os.path.join(DATA_DIR, a.out)
    json.dump(report, open(path, 'w'), indent=1)
    print(json.dumps(summary, indent=1))
    print('saved', path)

if __name__ == '__main__':
    main()
