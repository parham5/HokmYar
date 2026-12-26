"""Supervised training: distill teacher PIMC (+ league value data), then self-play rounds."""
from __future__ import annotations
import os, sys, json, time, argparse, glob
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'training'))
from nn_ai.model import PolicyNet, TrumpNet, Adam
from nn_ai.features import DIM, TRUMP_DIM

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

def train_policy(X, legal, target, rw, td, pw, epochs=24, hidden=384, seed=0, lr=1.2e-3,
                 batch=512, val_frac=0.08, init=None, log_path=None):
    rng = np.random.default_rng(seed)
    n = len(X)
    perm = rng.permutation(n)
    nval = int(n * val_frac)
    vi, ti = perm[:nval], perm[nval:]
    net = init if init is not None else PolicyNet(DIM, hidden=hidden, seed=seed)
    net.mean = X[ti].mean(axis=0).astype(np.float32)
    net.std = (X[ti].std(axis=0) + 1e-4).astype(np.float32)
    opt = Adam(net.params(), lr=lr)
    hist = []
    total_steps = epochs * int(np.ceil(len(ti) / batch))
    step = 0
    for ep in range(epochs):
        order = ti[rng.permutation(len(ti))]
        ep_stats = []
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            loss, grads, stats = net.loss_grads(X[idx], legal[idx], target[idx], rw[idx], td[idx],
                                                sw_policy=pw[idx], sw_value=np.ones(len(idx), np.float32))
            step += 1
            cur_lr = lr * (0.5 * (1 + np.cos(np.pi * step / max(1, total_steps)))) + lr * 0.05
            opt.step(net.params(), grads, lr=cur_lr)
            ep_stats.append(stats)
        # val metrics
        agg = {}
        for k in ep_stats[-1]: agg[k] = float(np.mean([s[k] for s in ep_stats]))
        vloss, _g, vstats = net.loss_grads(X[vi], legal[vi], target[vi], rw[vi], td[vi], w_policy=1.0)
        row = {'epoch': ep, 'lr': round(float(cur_lr), 6), **{f'tr_{k}': round(v, 4) for k, v in agg.items()},
               'val_ce': round(vstats['ce'], 4), 'val_top1': round(vstats['top1'], 4),
               'val_bce': round(vstats['bce'], 4), 'val_mse': round(vstats['mse'], 4)}
        hist.append(row)
        print(f"epoch {ep+1}/{epochs} ce={agg['ce']:.4f} top1={agg['top1']:.3f} bce={agg['bce']:.4f} | val ce={vstats['ce']:.4f} top1={vstats['top1']:.3f}", flush=True)
        if log_path:
            with open(log_path, 'a') as f: f.write(json.dumps(row) + '\n')
    return net, hist

def train_trump(X, margins, epochs=30, seed=0, lr=1.5e-3, batch=256, val_frac=0.1):
    rng = np.random.default_rng(seed)
    n = len(X); perm = rng.permutation(n); nval = int(n * val_frac)
    vi, ti = perm[:nval], perm[nval:]
    net = TrumpNet(TRUMP_DIM, hidden=128, seed=seed)
    net.mean = X[ti].mean(axis=0).astype(np.float32)
    net.std = (X[ti].std(axis=0) + 1e-4).astype(np.float32)
    opt = Adam(net.params(), lr=lr)
    hist = []
    for ep in range(epochs):
        order = ti[rng.permutation(len(ti))]
        last = None
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            _l, grads, last = net.loss_grads(X[idx], margins[idx])
            opt.step(net.params(), grads, lr=lr * (0.5 * (1 + np.cos(np.pi * ep / epochs))) + lr * 0.05)
        _l, _g, vs = net.loss_grads(X[vi], margins[vi])
        row = {'epoch': ep, 'val_regret': round(vs['regret'], 4), 'val_agree': round(vs['agree'], 4)}
        hist.append(row)
        print(f"trump epoch {ep+1}/{epochs} val regret={vs['regret']:.3f} agree={vs['agree']:.3f}", flush=True)
    return net, hist

def append_status(text):
    with open(STATUS, 'a') as f: f.write(text + '\n')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['fit', 'fit-trump'])
    ap.add_argument('--teacher', nargs='*', default=['teacher_a.npz', 'teacher_b.npz'])
    ap.add_argument('--league', nargs='*', default=[])
    ap.add_argument('--extra', nargs='*', default=[])
    ap.add_argument('--epochs', type=int, default=24)
    ap.add_argument('--hidden', type=int, default=384)
    ap.add_argument('--out', default='nn_v1')
    ap.add_argument('--init', default='')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--league-cap', type=int, default=180000)
    ap.add_argument('--league-policy-weight', type=float, default=0.15)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    a = ap.parse_args()
    if a.stage == 'fit':
        pats = a.teacher + a.extra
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
        init = PolicyNet.load(a.init) if a.init else None
        log_path = os.path.join(CKPT, f'{a.out}.log.jsonl')
        if os.path.exists(log_path): os.remove(log_path)
        net, hist = train_policy(X, L, T, RW, TD, PW, epochs=a.epochs, hidden=a.hidden, seed=a.seed, init=init, log_path=log_path, lr=a.lr)
        path = os.path.join(CKPT, f'{a.out}.npz')
        net.save(path)
        meta = {'stage': 'fit', 'files': files, 'n_records': int(len(X)), 'params': net.count_params(),
                'final': hist[-1] if hist else {}, 'history': hist}
        with open(os.path.join(CKPT, f'{a.out}.meta.json'), 'w') as f: json.dump(meta, f, indent=1)
        print(f'saved {path}: {net.count_params()} params, final={hist[-1] if hist else None}')
    else:
        pats = a.teacher or ['trump_*.npz']
        Xs, Ms = [], []
        for pat in pats:
            for f in sorted(glob.glob(os.path.join(DATA, pat))):
                z = np.load(f); Xs.append(z['X']); Ms.append(z['margins']); print(f, len(z['X']))
        X = np.concatenate(Xs); M = np.concatenate(Ms)
        net, hist = train_trump(X, M, epochs=a.epochs, seed=a.seed)
        path = os.path.join(CKPT, f'{a.out}.npz')
        net.save(path)
        with open(os.path.join(CKPT, f'{a.out}.meta.json'), 'w') as f:
            json.dump({'stage': 'fit-trump', 'n': int(len(X)), 'params': net.count_params(), 'history': hist}, f, indent=1)
        print(f'saved {path}: {net.count_params()} params final={hist[-1]}')
