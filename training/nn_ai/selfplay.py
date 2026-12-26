"""Expert Iteration / league self-play:
NN-search seats play a rotating league (PIMC-baseline, PIMC-teacher, tactical v3,
zoo styles, previous NN checkpoint). Search-improved decisions become training
targets for the NN seats; disagreement with the raw NN is up-weighted (hard-example
mining). Trump for NN seats uses the trump net when provided."""
from __future__ import annotations
import os, sys, time, argparse, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'training'))
from nn_ai.hokm_env import DEFAULT_RULES, team_of, derive, is_dehlokam
from nn_ai.gen_data import gen_match_manual, save_records, softmax_targets, DATA_DIR
from nn_ai.features import encode, legal_mask, encode_trump
from nn_ai.agents import NNSearchAgent, NNPolicy, _PimcCallable
from nn_ai.pimc import PimcAgent
from nn_ai.model import PolicyNet, TrumpNet
from nn_ai.policies import ZOO

def nn_search_policy(net, records, worlds=40, topk=4, seed=0, hard_weight=2.0):
    agent = NNSearchAgent(net, n_worlds=worlds, topk=topk, rollout='v3', seed=seed)
    raw = NNPolicy(net, temperature=0.0, seed=seed)
    cur = {'attempt': 0}
    def f(obs_build, ctx, rng):
        obs = obs_build()
        dec = agent.decide(obs)
        p_raw, _m = raw.probs(obs)
        nn_top = int(np.argmax(p_raw))
        target = softmax_targets(dec['options'], dec['legal'], temp=0.06)
        w = hard_weight if nn_top != dec['best'] else 1.0
        records.append({'attempt': cur['attempt'], 'seat': ctx.mySeat,
                        'team': team_of(ctx.mySeat, ctx.nPlayers),
                        'X': encode(obs), 'legal': legal_mask(obs),
                        'target': target, 'chosen': dec['best'], 'weight': float(w)})
        return dec['best']
    f.cur = cur
    f.set_attempt = lambda a: cur.__setitem__('attempt', a)
    return f

def wrapped_policy(fn, records, weight=0.15):
    cur = {'attempt': 0}
    def f(obs_build, ctx, rng):
        obs = obs_build()
        card = fn(obs_build, ctx, rng) if not isinstance(fn, dict) else fn['fn'](list(obs.userHand), ctx, rng)
        tgt = np.zeros(52, dtype=np.float32); tgt[card] = 1.0
        records.append({'attempt': cur['attempt'], 'seat': ctx.mySeat,
                        'team': team_of(ctx.mySeat, ctx.nPlayers),
                        'X': encode(obs), 'legal': legal_mask(obs),
                        'target': tgt, 'chosen': card, 'weight': float(weight)})
        return card
    f.cur = cur
    f.set_attempt = lambda a: cur.__setitem__('attempt', a)
    return f

def make_league_opponent(kind, seed, prev_net=None):
    if kind == 'pimc-py':
        return _PimcCallable(PimcAgent(n_worlds=32, rollout='v2', exact_max=14, seed=seed))
    if kind == 'pimc-teacher':
        return _PimcCallable(PimcAgent(n_worlds=40, rollout='v3', exact_max=14, seed=seed))
    if kind == 'nn-prev' and prev_net is not None:
        return NNSearchAgent(prev_net, n_worlds=32, topk=4, rollout='v3', seed=seed)
    if kind == 'nn-raw' and prev_net is not None:
        return NNPolicy(prev_net, temperature=0.0, seed=seed)
    if kind == 'exploiter':
        # exploiter: aggressive trump-drawing + inference style mix (designed to punish passive play)
        return lambda o, c, r: ZOO['aggressive'](list((o() if callable(o) else o).userHand), c, r)
    # zoo style
    fn = ZOO[kind]
    return lambda o, c, r: fn(list((o() if callable(o) else o).userHand), c, r)

def nn_team_trump_chooser(trump_net, nn_team, redeal_threshold=0.0):
    rules = DEFAULT_RULES
    def choose(fCards, hakimSeat, seed):
        if team_of(hakimSeat, 4) != nn_team or trump_net is None:
            from nn_ai.hokm_env import default_trump_chooser
            return default_trump_chooser(fCards, hakimSeat, seed, rules)
        d = derive(4, 1, rules)
        x = encode_trump(fCards, 4, 1, d.handSize, d.winTricks, [0, 0], hakimSeat, rules.targetScore)
        margins = trump_net.predict(x)[0] * 13.0
        best = int(np.argmax(margins))
        if rules.allowDehlokam and is_dehlokam(fCards) and margins[best] < redeal_threshold:
            return 'redeal'
        return best
    return choose

LEAGUE = ['pimc-py', 'pimc-teacher', 'tactical-v3', 'inference', 'aggressive', 'conservative', 'exploiter', 'nn-prev']

def run_selfplay(start_seed, n_matches, out_prefix, ckpt, trump_ckpt=None, worlds=40, config='4x1', prev_ckpt=None):
    nP, nD = (int(x) for x in config.split('x'))
    net = PolicyNet.load(os.path.join(os.path.dirname(__file__), '..', 'checkpoints', ckpt))
    prev_net = PolicyNet.load(os.path.join(os.path.dirname(__file__), '..', 'checkpoints', prev_ckpt)) if prev_ckpt else None
    trump_net = TrumpNet.load(os.path.join(os.path.dirname(__file__), '..', 'checkpoints', trump_ckpt)) if trump_ckpt else None
    records_all = []
    wins = total = 0
    t0 = time.time()
    for i in range(n_matches):
        seed = start_seed + i * 1009
        hakim = i % nP
        nn_team = i % 2
        opp_kind = LEAGUE[i % len(LEAGUE)]
        records = []
        policies = []
        for s in range(nP):
            if team_of(s, nP) == nn_team:
                policies.append(nn_search_policy(net, records, worlds=worlds, seed=seed + s))
            elif opp_kind in ('nn-prev',):
                policies.append(wrapped_policy(make_league_opponent(opp_kind, seed + s, prev_net), records, weight=0.3))
            elif opp_kind.startswith('pimc'):
                policies.append(wrapped_policy(make_league_opponent(opp_kind, seed + s, prev_net), records, weight=0.3))
            else:
                policies.append(wrapped_policy(make_league_opponent(opp_kind, seed + s, prev_net), records, weight=0.15))
        chooser = nn_team_trump_chooser(trump_net, nn_team) if trump_net is not None else None
        out = gen_match_manual(seed, hakim, nP, nD, policies, records, trump_chooser=chooser)
        # winnerTeam not returned by gen_match_manual; infer from final scores
        scores = out['scores']
        if scores[nn_team] >= DEFAULT_RULES.targetScore: wins += 1
        total += 1
        records_all.extend(records)
        if (i + 1) % 10 == 0:
            print(f'[selfplay {out_prefix}] {i+1}/{n_matches} matches records={len(records_all)} nnTeamScoreWins={wins}/{total} {time.time()-t0:.0f}s', flush=True)
    n = save_records(os.path.join(DATA_DIR, f'{out_prefix}.npz'), records_all)
    print(f'done {out_prefix}: {n} records nnTeamMatchWins={wins}/{total} in {time.time()-t0:.0f}s')
    return n

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--start-seed', type=int, required=True)
    ap.add_argument('--matches', type=int, default=60)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--prev-ckpt', default='')
    ap.add_argument('--trump-ckpt', default='')
    ap.add_argument('--worlds', type=int, default=40)
    ap.add_argument('--config', default='4x1')
    a = ap.parse_args()
    run_selfplay(a.start_seed, a.matches, a.out, a.ckpt, a.trump_ckpt or None, worlds=a.worlds,
                 config=a.config, prev_ckpt=a.prev_ckpt or None)
