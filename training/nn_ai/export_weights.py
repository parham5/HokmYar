"""Export trained nets to src/core/neural-weights.ts (int8 packed) and verify
fp32-vs-int8 agreement (top-1 legal agreement + max logit diff) on real states."""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'training'))
from nn_ai.model import PolicyNet, TrumpNet, quantize_int8, dequantize_int8
import base64

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
CKPT = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')

def pack(W):
    q, s = quantize_int8(W)
    return {'shape': list(W.shape), 'data': base64.b64encode(q.tobytes()).decode(),
            'scales': [round(float(x), 8) for x in s]}

def pack_net(net: PolicyNet):
    return {'dim': net.dim, 'hidden': net.hidden,
            'mean': [round(float(x), 6) for x in net.mean], 'std': [round(float(x), 6) for x in net.std],
            'W1': pack(net.W1), 'b1': [round(float(x), 6) for x in net.b1],
            'W2': pack(net.W2), 'b2': [round(float(x), 6) for x in net.b2],
            'Wp': pack(net.Wp), 'bp': [round(float(x), 6) for x in net.bp],
            'Wv': pack(net.Wv), 'bv': [round(float(x), 6) for x in net.bv]}

def pack_trump(net: TrumpNet):
    return {'dim': net.dim, 'hidden': net.hidden,
            'mean': [round(float(x), 6) for x in net.mean], 'std': [round(float(x), 6) for x in net.std],
            'W1': pack(net.W1), 'b1': [round(float(x), 6) for x in net.b1],
            'W2': pack(net.W2), 'b2': [round(float(x), 6) for x in net.b2],
            'Wo': pack(net.Wo), 'bo': [round(float(x), 6) for x in net.bo]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--trump', default='')
    ap.add_argument('--out', default=os.path.join(ROOT, 'src/core/neural-weights.ts'))
    ap.add_argument('--verify-data', default='teacher_a.npz')
    a = ap.parse_args()
    net = PolicyNet.load(a.ckpt if os.path.exists(a.ckpt) else os.path.join(CKPT, os.path.basename(a.ckpt)))
    trump = TrumpNet.load(a.trump if os.path.exists(a.trump) else os.path.join(CKPT, os.path.basename(a.trump))) if a.trump else None
    packed = {'policy': pack_net(net), 'trump': pack_trump(trump) if trump else None}
    # verify int8 agreement on sample states
    stats = {}
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', a.verify_data)
    if os.path.exists(data_path):
        z = np.load(data_path)
        X, L = z['X'][:4000], z['legal'][:4000]
        lo1, _ = net.predict(X)
        netq = PolicyNet.__new__(PolicyNet)
        netq.W1 = dequantize_int8(*quantize_int8(net.W1)[::-1][::-1]) if False else dequantize_int8(np.frombuffer(base64.b64decode(packed['policy']['W1']['data']), dtype=np.int8).reshape(net.W1.shape), np.array(packed['policy']['W1']['scales'], np.float32))
        for attr in ['W2', 'Wp', 'Wv']:
            q = np.frombuffer(base64.b64decode(packed['policy'][attr]['data']), dtype=np.int8).reshape(getattr(net, attr).shape)
            setattr(netq, attr, dequantize_int8(q, np.array(packed['policy'][attr]['scales'], np.float32)))
        netq.b1, netq.b2, netq.bp, netq.bv = net.b1, net.b2, net.bp, net.bv
        netq.mean, netq.std, netq.dim, netq.hidden, netq.n_cards = net.mean, net.std, net.dim, net.hidden, net.n_cards
        # scales rounded to 8dp in export; use dequantized via packed scales for fidelity
        lo2, _ = netq.predict(X)
        m1 = np.where(L > 0, lo1, -1e9); m2 = np.where(L > 0, lo2, -1e9)
        agree = float((m1.argmax(1) == m2.argmax(1)).mean())
        stats = {'int8_top1_agreement': round(agree, 4), 'max_logit_diff': round(float(np.abs(lo1 - lo2).max()), 5),
                 'sampled': int(len(X))}
    header = """// وزن‌های شبکهٔ عصبی — خروجی خودکار از چک‌پوینت پایتون (training/nn_ai/export_weights.py).
// کدگذاری int8 با مقیاس per-output-channel؛ دیکود در src/core/neural.ts انجام می‌شود.
export interface PackedMatrix { shape: [number, number]; data: string; scales: number[] }
export interface PackedPolicyNet {
  dim: number; hidden: number;
  mean: number[]; std: number[];
  W1: PackedMatrix; b1: number[]; W2: PackedMatrix; b2: number[];
  Wp: PackedMatrix; bp: number[]; Wv: PackedMatrix; bv: number[];
}
export interface PackedTrumpNet {
  dim: number; hidden: number;
  mean: number[]; std: number[];
  W1: PackedMatrix; b1: number[]; W2: PackedMatrix; b2: number[];
  Wo: PackedMatrix; bo: number[];
}
export interface PackedNet { policy: PackedPolicyNet | null; trump: PackedTrumpNet | null }
"""
    body = 'export const NEURAL_PACKED: PackedNet = ' + json.dumps(packed) + ';\n'
    with open(a.out, 'w') as f: f.write(header + body)
    size = os.path.getsize(a.out)
    print(f'wrote {a.out}: {size} bytes, params={net.count_params()} trump={trump.count_params() if trump else 0}')
    print('verify:', stats)
    meta_path = os.path.join(CKPT, 'export_last.json')
    json.dump({'ckpt': a.ckpt, 'trump': a.trump, 'bytes': size, 'params': net.count_params(), 'verify': stats}, open(meta_path, 'w'), indent=1)

if __name__ == '__main__':
    main()
