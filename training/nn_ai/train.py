"""Supervised training: distill teacher PIMC (+ league value data), then self-play rounds.

Policy fitting supports epoch/batch checkpoints.  Pass ``--resume`` to restore the
model, Adam moments, RNG, validation split and exact batch position; pass the
same shard patterns and caps so the data manifest can be verified.
"""
from __future__ import annotations
import os, sys, json, time, argparse, glob
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'training'))
from nn_ai.model import PolicyNet, TrumpNet, Adam
from nn_ai.features import DIM, TRUMP_DIM
from nn_ai.checkpoint import (file_manifest, load_policy_state, load_trump_state, save_model,
                              save_policy_state, save_trump_state)

DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
CKPT = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')
os.makedirs(CKPT, exist_ok=True)
STATUS = os.path.join(os.path.dirname(__file__), '..', '..', 'TRAINING_STATUS.md')


def load_shards(patterns, policy_weight_map=None):
    Xs, Ls, Ts, RW, TD, PW = [], [], [], [], [], []
    files = []
    for pat in patterns:
        for f in sorted(glob.glob(os.path.join(DATA, pat))):
            files.append(f)
    if not files:
        raise ValueError(f'no training shards matched: {patterns}')
    for f in files:
        z = np.load(f)
        n = len(z['X'])
        pw = 1.0
        if policy_weight_map:
            for k, v in policy_weight_map.items():
                if k in os.path.basename(f): pw = v
        if 'weight' in z.files:
            wvec = z['weight'].astype(np.float32)
            if pw is not None and pw != 1.0: wvec = wvec * float(pw)
            PW.append(wvec); pw = None
        Xs.append(z['X']); Ls.append(z['legal']); Ts.append(z['target'])
        RW.append(z['roundWin']); TD.append(z['trickDiff'])
        if pw is not None: PW.append(np.full(n, pw, np.float32))
        print(f'loaded {os.path.basename(f)}: {n} records (policy_weight={pw})')
    return (np.concatenate(Xs), np.concatenate(Ls), np.concatenate(Ts),
            np.concatenate(RW), np.concatenate(TD), np.concatenate(PW), files)


def _validation(net, X, legal, target, rw, td, vi):
    if not len(vi):
        return {'ce': 0.0, 'top1': 0.0, 'bce': 0.0, 'mse': 0.0}
    _loss, _grads, stats = net.loss_grads(X[vi], legal[vi], target[vi], rw[vi], td[vi], w_policy=1.0)
    return stats


def train_policy(X, legal, target, rw, td, pw, epochs=24, hidden=384, seed=0, lr=1.2e-3,
                 batch=512, val_frac=0.08, init=None, log_path=None, resume_path=None,
                 checkpoint_path=None, checkpoint_every=0, data_manifest=None, stop_after_steps=None,
                 preserve_normalization=False):
    """Fit a policy and optionally resume an exact interrupted run.

    ``checkpoint_every=0`` checkpoints at epoch boundaries; a positive value also
    checkpoints every N optimizer steps.  The returned history includes restored
    epochs when resuming.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    if n < 2:
        raise ValueError('at least two records are required for a train/validation split')
    if resume_path and not os.path.exists(resume_path):
        raise FileNotFoundError(f'resume checkpoint not found: {resume_path}')
    resumed = None
    if resume_path:
        resumed = load_policy_state(resume_path)
        if data_manifest is not None and resumed['state'].get('dataManifest') != data_manifest:
            raise ValueError('training shards differ from the resumed checkpoint; use the original shards/caps')
        net = resumed['net']; opt = resumed['optimizer']; rng = resumed['rng']
        train_idx = resumed['train_idx']; val_idx = resumed['val_idx']
        start_epoch = int(resumed['state']['epoch']); start_batch = int(resumed['state']['nextBatch'])
        order = resumed['order'] if len(resumed['order']) else None
        step = int(resumed['state']['step']); hist = list(resumed['state'].get('history', []))
        epoch_stats = list(resumed['state'].get('epochStats', []))
        lr = float(resumed['state'].get('config', {}).get('lr', lr))
        print(f'resumed {resume_path}: epoch={start_epoch}, batch={start_batch}, step={step}')
    else:
        perm = rng.permutation(n)
        nval = min(n - 1, max(1, int(n * val_frac)))
        val_idx, train_idx = perm[:nval], perm[nval:]
        net = init if init is not None else PolicyNet(DIM, hidden=hidden, seed=seed)
        # Preserve the original fresh-run normalization behavior.  A recovered
        # checkpoint restores its own mean/std instead of recomputing them.
        if not (init is not None and preserve_normalization):
            net.mean = X[train_idx].mean(axis=0).astype(np.float32)
            net.std = (X[train_idx].std(axis=0) + 1e-4).astype(np.float32)
        opt = Adam(net.params(), lr=lr)
        start_epoch = 0; start_batch = 0; order = None; step = 0; hist = []; epoch_stats = []
    if not len(train_idx):
        raise ValueError('training split is empty')
    total_steps = epochs * int(np.ceil(len(train_idx) / batch))
    config = {'batch': batch, 'valFrac': val_frac, 'hidden': hidden, 'lr': lr, 'seed': seed,
              'epochs': epochs, 'checkpointEvery': checkpoint_every}
    checkpoint_path = checkpoint_path or resume_path

    def checkpoint(epoch, next_batch, current_order, stats=None):
        if not checkpoint_path:
            return
        save_policy_state(checkpoint_path, net=net, optimizer=opt, rng=rng, epoch=epoch,
                          next_batch=next_batch, order=current_order if current_order is not None else np.array([], dtype=np.int64),
                          train_idx=train_idx, val_idx=val_idx, step=step, history=hist,
                          data_manifest=data_manifest or [], config=config,
                          epoch_stats=epoch_stats if stats is None else stats)

    for ep in range(start_epoch, epochs):
        if order is None or ep != start_epoch:
            order = train_idx[rng.permutation(len(train_idx))]
            start_batch = 0
            epoch_stats = []
        batches = int(np.ceil(len(order) / batch))
        ep_stats = epoch_stats
        for batch_index in range(start_batch, batches):
            idx = order[batch_index * batch:(batch_index + 1) * batch]
            loss, grads, stats = net.loss_grads(X[idx], legal[idx], target[idx], rw[idx], td[idx],
                                                sw_policy=pw[idx], sw_value=np.ones(len(idx), np.float32))
            step += 1
            cur_lr = lr * (0.5 * (1 + np.cos(np.pi * step / max(1, total_steps)))) + lr * 0.05
            opt.step(net.params(), grads, lr=cur_lr)
            ep_stats.append(stats)
            if checkpoint_every and step % checkpoint_every == 0:
                checkpoint(ep, batch_index + 1, order, ep_stats)
            if stop_after_steps is not None and step >= stop_after_steps:
                # A graceful stop is resumable at the next batch, including the
                # current epoch permutation and optimizer/RNG state.
                checkpoint(ep, batch_index + 1, order, ep_stats)
                return net, hist
        agg = {k: float(np.mean([s[k] for s in ep_stats])) for k in ep_stats[-1]} if ep_stats else {}
        vstats = _validation(net, X, legal, target, rw, td, val_idx)
        row_lr = lr * (0.5 * (1 + np.cos(np.pi * step / max(1, total_steps)))) + lr * 0.05 if step else lr
        row = {'epoch': ep, 'lr': round(float(row_lr), 6),
               **{f'tr_{k}': round(v, 4) for k, v in agg.items()},
               'val_ce': round(vstats['ce'], 4), 'val_top1': round(vstats['top1'], 4),
               'val_bce': round(vstats['bce'], 4), 'val_mse': round(vstats['mse'], 4)}
        hist.append(row)
        print(f"epoch {ep+1}/{epochs} ce={agg.get('ce', 0):.4f} top1={agg.get('top1', 0):.3f} bce={agg.get('bce', 0):.4f} | val ce={vstats['ce']:.4f} top1={vstats['top1']:.3f}", flush=True)
        if log_path:
            with open(log_path, 'a') as f: f.write(json.dumps(row) + '\n')
        # Epoch-boundary state has no partial order; the next epoch gets a fresh
        # permutation from the restored RNG.
        checkpoint(ep + 1, 0, None, [])
        order = None; start_batch = 0; epoch_stats = []
    return net, hist


def train_trump(X, margins, epochs=30, seed=0, lr=1.5e-3, batch=256, val_frac=0.1,
                resume_path=None, checkpoint_path=None, checkpoint_every=0,
                data_manifest=None, stop_after_steps=None):
    """Train the optional trump head with the same exact resume contract as policy."""
    n = len(X)
    if n < 2:
        raise ValueError('at least two trump records are required')
    if resume_path and not os.path.exists(resume_path):
        raise FileNotFoundError(f'resume checkpoint not found: {resume_path}')
    resumed = None
    if resume_path:
        resumed = load_trump_state(resume_path)
        if data_manifest is not None and resumed['state'].get('dataManifest') != data_manifest:
            raise ValueError('trump shards differ from the resumed checkpoint')
        net = resumed['net']; opt = resumed['optimizer']; rng = resumed['rng']
        val_idx = resumed['val_idx']; train_idx = resumed['train_idx']
        start_epoch = int(resumed['state']['epoch']); start_batch = int(resumed['state']['nextBatch'])
        order = resumed['order'] if len(resumed['order']) else None
        step = int(resumed['state']['step']); hist = list(resumed['state'].get('history', []))
        epoch_stats = list(resumed['state'].get('epochStats', []))
        lr = float(resumed['state'].get('config', {}).get('lr', lr))
        print(f'resumed trump {resume_path}: epoch={start_epoch}, batch={start_batch}, step={step}')
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        nval = min(n - 1, max(1, int(n * val_frac)))
        val_idx, train_idx = perm[:nval], perm[nval:]
        net = TrumpNet(TRUMP_DIM, hidden=128, seed=seed)
        net.mean = X[train_idx].mean(axis=0).astype(np.float32)
        net.std = (X[train_idx].std(axis=0) + 1e-4).astype(np.float32)
        opt = Adam(net.params(), lr=lr)
        start_epoch = 0; start_batch = 0; order = None; step = 0; hist = []; epoch_stats = []
    if not len(train_idx) or not len(val_idx):
        raise ValueError('trump train/validation split is empty')
    config = {'batch': batch, 'valFrac': val_frac, 'hidden': 128, 'lr': lr, 'seed': seed,
              'epochs': epochs, 'checkpointEvery': checkpoint_every}
    checkpoint_path = checkpoint_path or resume_path

    def checkpoint(epoch, next_batch, current_order, stats=None):
        if not checkpoint_path:
            return
        save_trump_state(checkpoint_path, net=net, optimizer=opt, rng=rng, epoch=epoch,
                         next_batch=next_batch, order=current_order if current_order is not None else np.array([], dtype=np.int64),
                         train_idx=train_idx, val_idx=val_idx, step=step, history=hist,
                         data_manifest=data_manifest or [], config=config,
                         epoch_stats=epoch_stats if stats is None else stats)

    for ep in range(start_epoch, epochs):
        if order is None or ep != start_epoch:
            order = train_idx[rng.permutation(len(train_idx))]
            start_batch = 0; epoch_stats = []
        batches = int(np.ceil(len(order) / batch))
        ep_stats = epoch_stats
        cur_lr = lr
        for batch_index in range(start_batch, batches):
            idx = order[batch_index * batch:(batch_index + 1) * batch]
            _loss, grads, stats = net.loss_grads(X[idx], margins[idx])
            ep_stats.append(stats)
            step += 1
            cur_lr = lr * (0.5 * (1 + np.cos(np.pi * ep / max(1, epochs)))) + lr * 0.05
            opt.step(net.params(), grads, lr=cur_lr)
            if checkpoint_every and step % checkpoint_every == 0:
                checkpoint(ep, batch_index + 1, order, ep_stats)
            if stop_after_steps is not None and step >= stop_after_steps:
                checkpoint(ep, batch_index + 1, order, ep_stats)
                return net, hist
        if not len(val_idx):
            raise ValueError('trump validation split is empty')
        _loss, _grads, vs = net.loss_grads(X[val_idx], margins[val_idx])
        row_lr = lr * (0.5 * (1 + np.cos(np.pi * ep / max(1, epochs)))) + lr * 0.05
        row = {'epoch': ep, 'lr': round(float(row_lr), 6),
               'val_regret': round(vs['regret'], 4), 'val_agree': round(vs['agree'], 4)}
        hist.append(row)
        print(f"trump epoch {ep+1}/{epochs} val regret={vs['regret']:.3f} agree={vs['agree']:.3f}", flush=True)
        checkpoint(ep + 1, 0, None, [])
        order = None; start_batch = 0; epoch_stats = []
    return net, hist


def append_status(text):
    with open(STATUS, 'a') as f: f.write(text + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['fit', 'fit-trump'])
    ap.add_argument('--teacher', nargs='*', default=None)
    ap.add_argument('--league', nargs='*', default=[])
    ap.add_argument('--extra', nargs='*', default=[])
    ap.add_argument('--epochs', type=int, default=24)
    ap.add_argument('--hidden', type=int, default=384)
    ap.add_argument('--out', default='nn_v1')
    ap.add_argument('--init', default='')
    ap.add_argument('--resume', default='', help='policy checkpoint to restore (model + Adam + RNG + position)')
    ap.add_argument('--checkpoint', default='', help='checkpoint output path; defaults beside --out')
    ap.add_argument('--checkpoint-every', type=int, default=100, help='batch interval; 0 means epoch boundaries only')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--league-cap', type=int, default=180000)
    ap.add_argument('--league-policy-weight', type=float, default=0.15)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--max-steps', type=int, default=0, help='gracefully stop after this many optimizer steps; resume with the same epoch target')
    ap.add_argument('--preserve-normalization', action='store_true', help='keep --init mean/std for fine-tuning instead of recomputing them')
    a = ap.parse_args()
    # Accept both a path and a basename in training/checkpoints, matching
    # selfplay.py's --ckpt convention.
    init_path = a.init if not a.init or os.path.exists(a.init) else os.path.join(CKPT, a.init)
    resume_path = a.resume if not a.resume or os.path.exists(a.resume) else os.path.join(CKPT, a.resume)
    if a.stage == 'fit':
        if a.resume and a.init:
            ap.error('--init and --resume are mutually exclusive')
        pats = (a.teacher or ['teacher_a.npz', 'teacher_b.npz']) + a.extra
        X, L, T, RW, TD, PW, files = load_shards(pats, policy_weight_map={'league': 0.15})
        if a.league:
            X2, L2, T2, RW2, TD2, PW2, f2 = load_shards(a.league, policy_weight_map={'league': a.league_policy_weight})
            if a.league_cap and len(X2) > a.league_cap:
                rng = np.random.default_rng(7)
                sub = rng.choice(len(X2), size=a.league_cap, replace=False)
                X2, L2, T2, RW2, TD2, PW2 = X2[sub], L2[sub], T2[sub], RW2[sub], TD2[sub], PW2[sub]
                print(f'league capped to {len(X2)} records')
            X = np.concatenate([X, X2]); L = np.concatenate([L, L2]); T = np.concatenate([T, T2])
            RW = np.concatenate([RW, RW2]); TD = np.concatenate([TD, TD2]); PW = np.concatenate([PW, PW2])
            files = files + f2
        manifest = file_manifest(files, DATA)
        init = PolicyNet.load(init_path) if init_path else None
        checkpoint_path = a.checkpoint or os.path.join(CKPT, f'{a.out}.state.npz')
        log_path = os.path.join(CKPT, f'{a.out}.log.jsonl')
        if not a.resume and os.path.exists(log_path): os.remove(log_path)
        net, hist = train_policy(X, L, T, RW, TD, PW, epochs=a.epochs, hidden=a.hidden, seed=a.seed,
                                 init=init, log_path=log_path, lr=a.lr, batch=a.batch,
                                 resume_path=resume_path or None, checkpoint_path=checkpoint_path,
                                 checkpoint_every=a.checkpoint_every, data_manifest=manifest,
                                 stop_after_steps=a.max_steps or None,
                                 preserve_normalization=a.preserve_normalization)
        path = os.path.join(CKPT, f'{a.out}.npz')
        save_model(net, path)
        meta = {'stage': 'fit', 'files': files, 'n_records': int(len(X)), 'params': net.count_params(),
                'final': hist[-1] if hist else {}, 'history': hist, 'dataManifest': manifest,
                'resumedFrom': resume_path or None, 'checkpoint': checkpoint_path}
        with open(os.path.join(CKPT, f'{a.out}.meta.json'), 'w') as f: json.dump(meta, f, indent=1)
        print(f'saved {path}: {net.count_params()} params, final={hist[-1] if hist else None}')
    else:
        if a.init:
            ap.error('--init is only valid for policy fitting; use --resume for trump checkpoints')
        pats = a.teacher or ['trump_*.npz']
        Xs, Ms, files = [], [], []
        for pat in pats:
            for f in sorted(glob.glob(os.path.join(DATA, pat))):
                z = np.load(f); Xs.append(z['X']); Ms.append(z['margins']); files.append(f)
                print(f, len(z['X']))
        if not Xs:
            ap.error(f'no trump shards matched: {pats}')
        X = np.concatenate(Xs); M = np.concatenate(Ms)
        manifest = file_manifest(files, DATA)
        checkpoint_path = a.checkpoint or os.path.join(CKPT, f'{a.out}.state.npz')
        net, hist = train_trump(X, M, epochs=a.epochs, seed=a.seed, lr=a.lr, batch=a.batch,
                                resume_path=resume_path or None, checkpoint_path=checkpoint_path,
                                checkpoint_every=a.checkpoint_every, data_manifest=manifest,
                                stop_after_steps=a.max_steps or None)
        path = os.path.join(CKPT, f'{a.out}.npz')
        save_model(net, path)
        with open(os.path.join(CKPT, f'{a.out}.meta.json'), 'w') as f:
            json.dump({'stage': 'fit-trump', 'n': int(len(X)), 'params': net.count_params(),
                       'history': hist, 'dataManifest': manifest, 'resumedFrom': resume_path or None,
                       'checkpoint': checkpoint_path}, f, indent=1)
        print(f'saved {path}: {net.count_params()} params final={hist[-1] if hist else None}')
