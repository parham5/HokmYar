"""Dependency-free checks for production recovery and resumable training.

Run from the repository root:
  .venv/bin/python training/tests/test_training_infrastructure.py
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from training.nn_ai.checkpoint import load_policy_state, load_trump_state
from training.nn_ai.gen_data import gen_match_manual
from training.nn_ai.hokm_env import legal_from_hand
from training.nn_ai.model import PolicyNet
from training.nn_ai.production import packed_from_typescript, policy_from_packed
from training.nn_ai.train import train_policy, train_trump


def test_production_recovery():
    packed = packed_from_typescript(os.path.join(ROOT, 'src/core/neural-weights.ts'))
    net = policy_from_packed(packed['policy'])
    assert (net.dim, net.hidden, net.n_cards) == (405, 384, 52)
    assert net.count_params() == 324534
    assert packed.get('trump') is None
    for name in ('W1', 'b1', 'W2', 'b2', 'Wp', 'bp', 'Wv', 'bv', 'mean', 'std'):
        assert np.all(np.isfinite(getattr(net, name))), name
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'recovered.npz')
        net.save(path)
        loaded = PolicyNet.load(path)
        assert loaded.count_params() == net.count_params()
        assert np.array_equal(loaded.W1, net.W1)
    print('OK production packed recovery and model round-trip')


def _synthetic_data():
    rng = np.random.default_rng(123)
    n, dim = 32, 405
    x = rng.normal(size=(n, dim)).astype(np.float32)
    legal = np.zeros((n, 52), np.float32)
    legal[:, :8] = 1
    target = legal / 8
    round_win = rng.random(n).astype(np.float32)
    trick_diff = rng.normal(size=n).astype(np.float32)
    weights = np.ones(n, np.float32)
    return x, legal, target, round_win, trick_diff, weights


def test_resume_exact():
    data = _synthetic_data()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = os.path.join(directory, 'policy.state.npz')
        full, full_history = train_policy(*data, epochs=3, hidden=8, batch=8, val_frac=.25, seed=9)
        train_policy(*data, epochs=3, hidden=8, batch=8, val_frac=.25, seed=9,
                     checkpoint_path=checkpoint, checkpoint_every=2, stop_after_steps=3)
        resumed, resumed_history = train_policy(*data, epochs=3, hidden=8, batch=8, val_frac=.25, seed=9,
                                                resume_path=checkpoint, checkpoint_path=checkpoint,
                                                checkpoint_every=2)
        for name in ('W1', 'b1', 'W2', 'b2', 'Wp', 'bp', 'Wv', 'bv', 'mean', 'std'):
            assert np.array_equal(getattr(full, name), getattr(resumed, name)), name
        assert full_history == resumed_history
        state = load_policy_state(checkpoint)
        assert state['optimizer'].t == 9
        assert state['state']['epoch'] == 3
    print('OK exact model/Adam/RNG/batch resume (including epoch statistics)')


def test_gen_data_illegal_move_accounting():
    def legal_policy(obs_build, _ctx, _rng):
        obs = obs_build()
        return sorted(legal_from_hand(list(obs.userHand), obs.leadSuit))[0]

    def illegal_policy(_obs_build, _ctx, _rng):
        return -1

    out = gen_match_manual(
        30001001, 0, 4, 1,
        [illegal_policy, legal_policy, legal_policy, legal_policy], [],
        collect_outcomes=False,
    )
    per_round = [r['illegalMoves'] for r in out['rounds']]
    assert per_round and all(count > 0 for count in per_round)
    assert out['illegalMoves'] == sum(per_round)
    print(f"OK gen_data illegal-move accounting ({len(per_round)} rounds, {out['illegalMoves']} moves)")


def test_trump_resume_exact():
    rng = np.random.default_rng(77)
    x = rng.normal(size=(24, 90)).astype(np.float32)
    margins = rng.normal(size=(24, 4)).astype(np.float32)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = os.path.join(directory, 'trump.state.npz')
        full, full_history = train_trump(x, margins, epochs=3, batch=8, val_frac=.25, seed=4)
        train_trump(x, margins, epochs=3, batch=8, val_frac=.25, seed=4,
                    checkpoint_path=checkpoint, checkpoint_every=2, stop_after_steps=3)
        resumed, resumed_history = train_trump(x, margins, epochs=3, batch=8, val_frac=.25, seed=4,
                                               resume_path=checkpoint, checkpoint_path=checkpoint,
                                               checkpoint_every=2)
        for name in ('W1', 'b1', 'W2', 'b2', 'Wo', 'bo', 'mean', 'std'):
            assert np.array_equal(getattr(full, name), getattr(resumed, name)), name
        assert full_history == resumed_history
        assert load_trump_state(checkpoint)['optimizer'].t == 9
    print('OK exact trump model/Adam/RNG/batch resume')


if __name__ == '__main__':
    test_production_recovery()
    test_resume_exact()
    test_gen_data_illegal_move_accounting()
    test_trump_resume_exact()
    print('ALL TRAINING INFRASTRUCTURE TESTS PASS')
