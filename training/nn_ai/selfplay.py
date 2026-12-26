"""Expert Iteration / league self-play:
NN-search seats play a rotating league (PIMC-baseline, PIMC-teacher, tactical v3,
zoo styles, previous NN checkpoint). Search-improved decisions become training
targets for the NN seats; disagreement with the raw NN is up-weighted (hard-example
mining). Trump for NN seats uses the trump net when provided."""
from __future__ import annotations
import os, sys, time, argparse, json, hashlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'training'))
from nn_ai.hokm_env import DEFAULT_RULES, team_of, derive, is_dehlokam
from nn_ai.gen_data import gen_match_manual, save_records, softmax_targets, DATA_DIR
from nn_ai.features import encode, legal_mask, encode_trump
from nn_ai.agents import NNSearchAgent, NNPolicy, _PimcCallable
from nn_ai.pimc import PimcAgent
from nn_ai.model import PolicyNet, TrumpNet
from nn_ai.policies import ZOO
from nn_ai.checkpoint import atomic_json, atomic_npz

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

def _checkpoint_sha(path):
    if not path or not os.path.exists(path):
        return ''
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _combine_record_shards(paths, output):
    """Atomically combine completed per-match NPZ shards for the training loader."""
    arrays = None
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            if arrays is None:
                arrays = {key: [] for key in shard.files}
            if set(shard.files) != set(arrays):
                raise ValueError(f'inconsistent self-play shard schema: {path}')
            for key in arrays:
                arrays[key].append(shard[key])
    if arrays is None:
        return 0
    combined = {key: np.concatenate(parts) for key, parts in arrays.items()}
    atomic_npz(output, combined)
    return int(len(combined['X']))


def run_selfplay(start_seed, n_matches, out_prefix, ckpt, trump_ckpt=None, worlds=40, config='4x1', prev_ckpt=None,
                 topk=4, record_seats='nn', resume=True, opponents=None):
    """Generate expert-iteration data with an interruptible per-match journal.

    Each completed match is saved as its own NPZ plus a public-information JSON
    log.  Re-running skips only matching complete journals; an interrupted match
    is replayed.  The combined NPZ is rebuilt atomically at the end.
    """
    if record_seats not in ('nn', 'all'):
        raise ValueError("record_seats must be 'nn' or 'all'")
    nP, nD = (int(x) for x in config.split('x'))
    checkpoint_dir = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')
    ckpt_path = os.path.join(checkpoint_dir, ckpt)
    prev_path = os.path.join(checkpoint_dir, prev_ckpt) if prev_ckpt else None
    trump_path = os.path.join(checkpoint_dir, trump_ckpt) if trump_ckpt else None
    net = PolicyNet.load(ckpt_path)
    prev_net = PolicyNet.load(prev_path) if prev_path else None
    trump_net = TrumpNet.load(trump_path) if trump_path else None
    league = list(opponents) if opponents else list(LEAGUE)
    unknown = [kind for kind in league if kind not in LEAGUE]
    if unknown:
        raise ValueError(f'unknown league opponents: {unknown}')
    league = [kind for kind in league if kind != 'nn-prev' or prev_net is not None]
    if not league:
        raise ValueError('league has no available opponents; provide --prev-ckpt for nn-prev')
    signature = {
        'journalVersion': 2,
        'ckptSha256': _checkpoint_sha(ckpt_path), 'prevCkptSha256': _checkpoint_sha(prev_path),
        'trumpCkptSha256': _checkpoint_sha(trump_path), 'worlds': worlds, 'topk': topk,
        'config': config, 'recordSeats': record_seats, 'startSeed': start_seed, 'opponents': league,
    }
    parts_dir = os.path.join(DATA_DIR, 'selfplay_parts', out_prefix.replace(os.sep, '_'))
    os.makedirs(parts_dir, exist_ok=True)
    progress_path = os.path.join(parts_dir, 'progress.json')
    if resume and os.path.exists(progress_path):
        with open(progress_path, encoding='utf-8') as handle:
            old_progress = json.load(handle)
        if old_progress.get('signature') != signature:
            raise ValueError('self-play progress belongs to a different model/seed/configuration')
    else:
        old_progress = {'signature': signature, 'completed': [], 'startedAt': time.time()}
    completed = [x for x in old_progress.get('completed', []) if 0 <= int(x.get('index', -1)) < n_matches]
    t0 = time.time()
    for i in range(n_matches):
        seed = start_seed + i * 1009
        part_base = os.path.join(parts_dir, f'match-{i:06d}')
        part_npz = part_base + '.npz'
        meta_path = part_base + '.json'
        expected = {'index': i, 'seed': seed, 'signature': signature}
        if resume and os.path.exists(meta_path):
            with open(meta_path, encoding='utf-8') as handle:
                old_meta = json.load(handle)
            if all(old_meta.get(k) == v for k, v in expected.items()) and old_meta.get('status') == 'complete':
                if old_meta.get('records', 0) == 0 or os.path.exists(part_npz):
                    if not any(x.get('index') == i for x in completed):
                        completed.append(old_meta)
                    print(f'[selfplay {out_prefix}] skip complete match {i} ({old_meta.get("records", 0)} records)', flush=True)
                    continue
        hakim = i % nP
        nn_team = i % 2
        opp_kind = league[i % len(league)]
        records = []
        policies = []
        for s in range(nP):
            if team_of(s, nP) == nn_team:
                policies.append(nn_search_policy(net, records, worlds=worlds, topk=topk, seed=seed + s))
            elif opp_kind in ('nn-prev',):
                policies.append(wrapped_policy(make_league_opponent(opp_kind, seed + s, prev_net), records, weight=0.3))
            elif opp_kind.startswith('pimc'):
                policies.append(wrapped_policy(make_league_opponent(opp_kind, seed + s, prev_net), records, weight=0.3))
            else:
                policies.append(wrapped_policy(make_league_opponent(opp_kind, seed + s, prev_net), records, weight=0.15))
        chooser = nn_team_trump_chooser(trump_net, nn_team) if trump_net is not None else None
        match_started = time.time()
        out = gen_match_manual(seed, hakim, nP, nD, policies, records, trump_chooser=chooser)
        if record_seats == 'nn':
            records = [r for r in records if r['team'] == nn_team]
        for rec in records:
            rec.update({'matchIndex': i, 'matchSeed': seed, 'nnTeam': nn_team,
                        'isNnSeat': rec['team'] == nn_team})
        scores = out['scores']
        winner_team = next((team for team, score in enumerate(scores) if score >= DEFAULT_RULES.targetScore), None)
        nn_win = winner_team == nn_team
        saved = save_records(part_npz, records) if records else 0
        if saved == 0 and os.path.exists(part_npz):
            os.unlink(part_npz)
        meta = {
            **expected, 'status': 'complete', 'hakim': hakim, 'nnTeam': nn_team,
            'opponent': opp_kind, 'scores': scores, 'winnerTeam': winner_team,
            'nnTeamWin': nn_win, 'records': saved, 'rounds': out['rounds'],
            'illegalMoves': out.get('illegalMoves', 0),
            'elapsedSeconds': time.time() - match_started,
            'note': 'Public outcomes and decisions only; hands are not logged.',
        }
        atomic_json(meta_path, meta)
        completed = [x for x in completed if x.get('index') != i] + [meta]
        completed.sort(key=lambda x: x['index'])
        progress = {'signature': signature, 'completed': completed,
                    'nextMatch': i + 1, 'records': sum(x.get('records', 0) for x in completed),
                    'nnTeamWins': sum(bool(x.get('nnTeamWin')) for x in completed),
                    'elapsedSeconds': time.time() - t0}
        atomic_json(progress_path, progress)
        print(f'[selfplay {out_prefix}] {i+1}/{n_matches} match records={saved} total={progress["records"]} '
              f'nnWins={progress["nnTeamWins"]}/{len(completed)} {time.time()-t0:.0f}s', flush=True)
    paths = []
    missing = []
    for i in range(n_matches):
        part = os.path.join(parts_dir, f'match-{i:06d}.npz')
        meta_path = os.path.join(parts_dir, f'match-{i:06d}.json')
        if os.path.exists(part):
            paths.append(part)
        elif os.path.exists(meta_path):
            with open(meta_path, encoding='utf-8') as handle:
                meta = json.load(handle)
            if meta.get('records', 0) > 0:
                missing.append(part)
        else:
            missing.append(part)
    if missing:
        raise RuntimeError(f'cannot combine self-play: missing completed shards: {missing}')
    output = os.path.join(DATA_DIR, f'{out_prefix}.npz')
    n = _combine_record_shards(paths, output) if paths else 0
    print(f'done {out_prefix}: {n} records nnTeamMatchWins={sum(bool(x.get("nnTeamWin")) for x in completed)}/{len(completed)} in {time.time()-t0:.0f}s')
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
    ap.add_argument('--topk', type=int, default=4)
    ap.add_argument('--record-seats', choices=['nn', 'all'], default='nn')
    ap.add_argument('--no-resume', action='store_true', help='replay matches instead of skipping complete journals')
    ap.add_argument('--opponents', default='', help='comma-separated league names; default rotates the full league')
    a = ap.parse_args()
    run_selfplay(a.start_seed, a.matches, a.out, a.ckpt, a.trump_ckpt or None, worlds=a.worlds,
                 config=a.config, prev_ckpt=a.prev_ckpt or None, topk=a.topk,
                 record_seats=a.record_seats, resume=not a.no_resume,
                 opponents=a.opponents.split(',') if a.opponents else None)
