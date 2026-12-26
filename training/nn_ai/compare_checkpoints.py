"""Paired head-to-head screening for two checkpoints or neural-vs-PIMC.

This is a fixed-world Python screen, not the final TypeScript equal-budget
protocol.  Deals and hakim seats are identical across the seat swap; only team
assignment changes.  Every agent receives the same leak-free Observable API as
the training environment.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from .agents import NNSearchAgent, _PimcCallable
from .hokm_env import DEFAULT_RULES, play_match, team_of
from .model import PolicyNet
from .pimc import PimcAgent

CHECKPOINTS = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')


def wilson(wins: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    z = 1.96
    p = wins / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def sign_test(a: int, b: int) -> float:
    """Two-sided exact sign test on decisive paired matches."""
    n = a + b
    if not n:
        return 1.0
    k = min(a, b)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        return min(1.0, 2 * tail)
    z = (abs(a - b) - 1) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2))


def load_net(name: str):
    if name in ('', 'none', 'pimc'):
        return None
    path = name if os.path.exists(name) else os.path.join(CHECKPOINTS, name)
    return PolicyNet.load(path)


def agent(kind: str, net, seed: int, worlds: int, topk: int):
    if kind == 'nn-search':
        if net is None:
            raise ValueError('nn-search requires a checkpoint')
        return NNSearchAgent(net, n_worlds=worlds, topk=topk, rollout='v3', seed=seed)
    if kind == 'pimc':
        return _PimcCallable(PimcAgent(n_worlds=worlds, rollout='v3', exact_max=14, seed=seed))
    raise ValueError(f'unknown agent kind: {kind}')


def run(a_kind: str, a_net, b_kind: str, b_net, seeds: int, seed_base: int,
        worlds: int, topk: int, config: str = '4x1') -> dict:
    if config != '4x1':
        raise ValueError('this paired screen currently supports 4x1 only')
    started = time.time()
    records = []
    cfg_hash = (4 * 131 + 17) & 0xFFFFFFFF
    for seed_idx in range(seeds):
        for swap in (0, 1):
            # Do not salt the deal with swap: the same physical deal is played
            # with A/B teams reversed, which controls seat and partnership bias.
            seed = (seed_base + seed_idx * 1009 + cfg_hash * 7919) & 0xFFFFFFFF
            hakim = seed_idx % 4
            a_team = swap
            b_team = 1 - swap
            policies = []
            for seat in range(4):
                is_a = team_of(seat, 4) == a_team
                kind, net = (a_kind, a_net) if is_a else (b_kind, b_net)
                policies.append(agent(kind, net, (seed + seat * 40503) & 0x7FFFFFFF, worlds, topk))
            out = play_match(4, 1, DEFAULT_RULES, seed, hakim, policies)
            winner = out['winnerTeam']
            records.append({
                'key': f'{seed_idx}|{swap}', 'seedIdx': seed_idx, 'swap': swap,
                'matchSeed': seed, 'hakimSeat': hakim, 'aTeam': a_team, 'bTeam': b_team,
                'winnerTeam': winner, 'aWin': winner == a_team, 'bWin': winner == b_team,
                'draw': winner is None, 'roundsPlayed': out['roundsPlayed'],
                'illegalMoves': out['illegalMoves'], 'scores': out['scores'],
                'roundsWonByTeam': out['roundsWonByTeam'],
            })
        if (seed_idx + 1) % 4 == 0:
            print(f'paired screen {seed_idx + 1}/{seeds} seeds ({time.time() - started:.1f}s)', flush=True)
    a_wins = sum(r['aWin'] for r in records)
    b_wins = sum(r['bWin'] for r in records)
    draws = sum(r['draw'] for r in records)
    return {
        'protocol': 'paired-head-to-head', 'config': config, 'seedBase': seed_base,
        'seeds': seeds, 'swaps': 2, 'worldsPerDecision': worlds, 'topK': topk,
        'a': {'kind': a_kind, 'wins': int(a_wins), 'played': len(records),
              'winRate': a_wins / len(records) if records else 0, 'ci95': wilson(int(a_wins), len(records))},
        'b': {'kind': b_kind, 'wins': int(b_wins), 'played': len(records),
              'winRate': b_wins / len(records) if records else 0, 'ci95': wilson(int(b_wins), len(records))},
        'draws': int(draws), 'illegalMoves': int(sum(r['illegalMoves'] for r in records)),
        'pairedSignTest': {'aWins': int(a_wins), 'bWins': int(b_wins), 'p': sign_test(int(a_wins), int(b_wins))},
        'note': 'Fixed-world Python screening only; not an equal-wall-clock TS final evaluation and not evidence for the 80% target.',
        'elapsedS': round(time.time() - started, 2), 'matches': records,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--a', required=True)
    parser.add_argument('--b', required=True)
    parser.add_argument('--a-kind', default='nn-search', choices=['nn-search', 'pimc'])
    parser.add_argument('--b-kind', default='nn-search', choices=['nn-search', 'pimc'])
    parser.add_argument('--seeds', type=int, default=16)
    parser.add_argument('--seed-base', type=int, default=90000001)
    parser.add_argument('--worlds', type=int, default=8)
    parser.add_argument('--topk', type=int, default=3)
    parser.add_argument('--out', default='compare_checkpoints.json')
    args = parser.parse_args()
    report = run(args.a_kind, load_net(args.a), args.b_kind, load_net(args.b), args.seeds,
                 args.seed_base, args.worlds, args.topk)
    output = args.out if os.path.isabs(args.out) else os.path.join(os.path.dirname(__file__), '..', 'data', args.out)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != 'matches'}, indent=2))
    print('saved', output)
