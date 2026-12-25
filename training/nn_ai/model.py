"""Numpy MLP policy/value network (manual backprop + Adam, BLAS-batched).
Architecture: [DIM -> H -> H] ReLU trunk; heads: policy(52), roundWin(1), trickDiff(1).
Trump net: [TRUMP_DIM -> 128 -> 128] -> behaviour(margins 4).
Weights export to .npz (fp32) and int8-quantized JSON/base64 for TS runtime.
TS forward must match: standardize (x-mean)/std, ReLU MLP, heads."""
from __future__ import annotations
import json, base64, os
import numpy as np

class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0; self.lr = lr; self.b1 = b1; self.b2 = b2; self.eps = eps
    def step(self, params, grads, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + self.eps)

def _init(rng, fan_in, fan_out):
    return (rng.normal(0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))).astype(np.float32)

class PolicyNet:
    def __init__(self, dim, hidden=384, seed=0, n_cards=52):
        rng = np.random.default_rng(seed)
        self.dim = dim; self.hidden = hidden
        self.W1 = _init(rng, dim, hidden); self.b1 = np.zeros(hidden, np.float32)
        self.W2 = _init(rng, hidden, hidden); self.b2 = np.zeros(hidden, np.float32)
        self.Wp = _init(rng, hidden, n_cards) * 0.5; self.bp = np.zeros(n_cards, np.float32)
        self.Wv = _init(rng, hidden, 2) * 0.5; self.bv = np.zeros(2, np.float32)
        self.mean = np.zeros(dim, np.float32); self.std = np.ones(dim, np.float32)
        self.n_cards = n_cards
    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.Wp, self.bp, self.Wv, self.bv]
    def forward(self, X, train=False):
        Xs = (X - self.mean) / self.std
        h1 = Xs @ self.W1 + self.b1
        a1 = np.maximum(h1, 0)
        h2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(h2, 0)
        logits = a2 @ self.Wp + self.bp
        vals = a2 @ self.Wv + self.bv  # [logitRoundWin, trickDiffScaled]
        cache = (Xs, h1, a1, h2, a2, logits, vals)
        return logits, vals, cache
    def predict(self, X):
        logits, vals, _ = self.forward(np.atleast_2d(X))
        return logits, vals
    def loss_grads(self, X, legal, target, round_win, trick_diff, w_policy=1.0, w_value=1.0, l2=1e-5, sw_policy=None, sw_value=None):
        B = X.shape[0]
        swp = np.ones(B, np.float32) if sw_policy is None else sw_policy.astype(np.float32)
        swv = np.ones(B, np.float32) if sw_value is None else sw_value.astype(np.float32)
        if np.isscalar(w_policy): swp = swp * float(w_policy)
        if np.isscalar(w_value): swv = swv * float(w_value)
        logits, vals, (Xs, h1, a1, h2, a2, _lg, _vl) = self.forward(X, train=True)
        # policy CE over legal-masked softmax vs soft target
        masked = np.where(legal > 0, logits, -1e9)
        mx = masked.max(axis=1, keepdims=True)
        exp = np.exp(masked - mx) * legal
        denom = exp.sum(axis=1, keepdims=True) + 1e-12
        probs = exp / denom
        ce = -(target * np.log(probs + 1e-12)).sum(axis=1).mean()
        dlogits = (probs - target) * (swp / max(1e-9, swp.sum()))[:, None]
        dlogits *= legal
        # value: BCE on round win (logit) + MSE on trick diff/13
        z = vals[:, 0]
        pwin = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        eps = 1e-7
        bce = -(round_win * np.log(pwin + eps) + (1 - round_win) * np.log(1 - pwin + eps)).mean()
        td_target = trick_diff / 13.0
        mse = (((vals[:, 1] - td_target) ** 2).mean())
        dvals = np.zeros_like(vals)
        dvals[:, 0] = (pwin - round_win) * (swv / max(1e-9, swv.sum()))
        dvals[:, 1] = 2 * (vals[:, 1] - td_target) * (swv / max(1e-9, swv.sum()))
        # backprop
        gWp = a2.T @ dlogits; gbp = dlogits.sum(axis=0)
        gWv = a2.T @ dvals; gbv = dvals.sum(axis=0)
        da2 = dlogits @ self.Wp.T + dvals @ self.Wv.T
        dh2 = da2 * (h2 > 0)
        gW2 = a1.T @ dh2; gb2 = dh2.sum(axis=0)
        da1 = dh2 @ self.W2.T
        dh1 = da1 * (h1 > 0)
        gW1 = Xs.T @ dh1; gb1 = dh1.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2, gWp, gbp, gWv, gbv]
        for g, p in zip(grads, self.params()):
            if p.ndim == 2: g += l2 * p
        loss = float(swp.mean()) * ce + float(swv.mean()) * (bce + mse)
        stats = {'ce': float(ce), 'bce': float(bce), 'mse': float(mse),
                 'top1': float((probs.argmax(axis=1) == target.argmax(axis=1)).mean())}
        return float(loss), grads, stats
    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 Wp=self.Wp, bp=self.bp, Wv=self.Wv, bv=self.bv,
                 mean=self.mean, std=self.std,
                 meta=json.dumps({'dim': self.dim, 'hidden': self.hidden, 'n_cards': self.n_cards}))
    @staticmethod
    def load(path):
        z = np.load(path)
        net = PolicyNet.__new__(PolicyNet)
        net.W1, net.b1, net.W2, net.b2 = z['W1'], z['b1'], z['W2'], z['b2']
        net.Wp, net.bp, net.Wv, net.bv = z['Wp'], z['bp'], z['Wv'], z['bv']
        net.mean, net.std = z['mean'], z['std']
        meta = json.loads(str(z['meta']))
        net.dim, net.hidden, net.n_cards = meta['dim'], meta['hidden'], meta['n_cards']
        return net
    def count_params(self):
        return int(sum(p.size for p in self.params()))

class TrumpNet:
    def __init__(self, dim, hidden=128, seed=0):
        rng = np.random.default_rng(seed)
        self.dim = dim; self.hidden = hidden
        self.W1 = _init(rng, dim, hidden); self.b1 = np.zeros(hidden, np.float32)
        self.W2 = _init(rng, hidden, hidden); self.b2 = np.zeros(hidden, np.float32)
        self.Wo = _init(rng, hidden, 4) * 0.5; self.bo = np.zeros(4, np.float32)
        self.mean = np.zeros(dim, np.float32); self.std = np.ones(dim, np.float32)
    def params(self): return [self.W1, self.b1, self.W2, self.b2, self.Wo, self.bo]
    def forward(self, X):
        Xs = (X - self.mean) / self.std
        a1 = np.maximum(Xs @ self.W1 + self.b1, 0)
        a2 = np.maximum(a1 @ self.W2 + self.b2, 0)
        return a2 @ self.Wo + self.bo, (Xs, a1, a2)
    def predict(self, X):
        out, _ = self.forward(np.atleast_2d(X)); return out
    def loss_grads(self, X, margins, l2=1e-5):
        B = X.shape[0]
        out, (Xs, a1, a2) = self.forward(X)
        # MSE on margins/13 + CE on best suit from margin-softmax targets
        target_m = margins / 13.0
        mse = (((out - target_m) ** 2).mean())
        dout = 2 * (out - target_m) * (0.5 / B)
        # best-suit CE with soft targets softmax(margins/1.5)
        mz = margins / 1.5
        mz = mz - mz.max(axis=1, keepdims=True)
        e = np.exp(mz); soft = e / e.sum(axis=1, keepdims=True)
        oz = out - out.max(axis=1, keepdims=True)
        oe = np.exp(oz); probs = oe / oe.sum(axis=1, keepdims=True)
        ce = -(soft * np.log(probs + 1e-12)).sum(axis=1).mean()
        dout += (probs - soft) * (1.0 / B)
        gWo = a2.T @ dout; gbo = dout.sum(axis=0)
        da2 = dout @ self.Wo.T
        # need pre-activations for masks: recompute cheaply
        h1 = Xs @ self.W1 + self.b1; h2 = a1 @ self.W2 + self.b2
        dh2 = da2 * (h2 > 0)
        gW2 = a1.T @ dh2; gb2 = dh2.sum(axis=0)
        dh1 = (dh2 @ self.W2.T) * (h1 > 0)
        gW1 = Xs.T @ dh1; gb1 = dh1.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2, gWo, gbo]
        for g, p in zip(grads, self.params()):
            if p.ndim == 2: g += l2 * p
        # regret: chosen-argmax margin vs oracle margin (per sample, in tricks)
        chosen = out.argmax(axis=1)
        regret = float((margins.max(axis=1) - margins[np.arange(B), chosen]).mean())
        return float(mse + ce), grads, {'mse': float(mse), 'ce': float(ce), 'regret': regret,
                                        'agree': float((chosen == margins.argmax(axis=1)).mean())}
    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, Wo=self.Wo, bo=self.bo,
                 mean=self.mean, std=self.std, meta=json.dumps({'dim': self.dim, 'hidden': self.hidden}))
    @staticmethod
    def load(path):
        z = np.load(path)
        net = TrumpNet.__new__(TrumpNet)
        net.W1, net.b1, net.W2, net.b2, net.Wo, net.bo = z['W1'], z['b1'], z['W2'], z['b2'], z['Wo'], z['bo']
        net.mean, net.std = z['mean'], z['std']
        meta = json.loads(str(z['meta'])); net.dim, net.hidden = meta['dim'], meta['hidden']
        return net
    def count_params(self): return int(sum(p.size for p in self.params()))

def quantize_int8(W: np.ndarray):
    """Per-output-channel symmetric int8. Returns (int8 array, scales per column)."""
    scale = np.max(np.abs(W), axis=0) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
    return q, scale

def dequantize_int8(q, scale):
    return q.astype(np.float32) * scale

def export_ts_json(net: PolicyNet, trump_net: TrumpNet | None, path):
    """Export weights for TS: base64 int8 matrices + fp32 vectors rounded."""
    def pack(W):
        q, s = quantize_int8(W)
        return {'shape': list(W.shape), 'data': base64.b64encode(q.tobytes()).decode(),
                'scales': [round(float(x), 8) for x in s]}
    out = {
        'dim': net.dim, 'hidden': net.hidden,
        'mean': [round(float(x), 6) for x in net.mean],
        'std': [round(float(x), 6) for x in net.std],
        'W1': pack(net.W1), 'b1': [round(float(x), 6) for x in net.b1],
        'W2': pack(net.W2), 'b2': [round(float(x), 6) for x in net.b2],
        'Wp': pack(net.Wp), 'bp': [round(float(x), 6) for x in net.bp],
        'Wv': pack(net.Wv), 'bv': [round(float(x), 6) for x in net.bv],
    }
    if trump_net is not None:
        out['trump'] = {
            'dim': trump_net.dim, 'hidden': trump_net.hidden,
            'mean': [round(float(x), 6) for x in trump_net.mean],
            'std': [round(float(x), 6) for x in trump_net.std],
            'W1': pack(trump_net.W1), 'b1': [round(float(x), 6) for x in trump_net.b1],
            'W2': pack(trump_net.W2), 'b2': [round(float(x), 6) for x in trump_net.b2],
            'Wo': pack(trump_net.Wo), 'bo': [round(float(x), 6) for x in trump_net.bo],
        }
    with open(path, 'w') as f: json.dump(out, f)
    return os.path.getsize(path)
