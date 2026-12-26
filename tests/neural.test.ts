// تست‌های شبکهٔ عصبی: parity کدگذاری با پایتون، عدم نشت (تغییرناپذیری با چرخش صندلی‌ها
// در سطح Observable ساخته‌شده در تست)، اجرای رو به جلو با وزن‌های ساختگی، و قانونی‌بودن خروجی.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import {
  encodeNeuralFeatures, encodeTrumpFeatures, legalMask52, neuralForward, neuralRecommend,
  setNeuralWeightsForTest, type DecodedNet,
} from '../src/core/neural';
import type { Observable } from '../src/core/ai';

const obsCases = JSON.parse(readFileSync('training/bridge/obs_cases.json', 'utf-8')) as { cases: { obs: Observable; feat: number[] }[] };
const dummy = JSON.parse(readFileSync('training/bridge/dummy_weights.json', 'utf-8')) as any;

function dequant(packed: { shape: [number, number]; data: string; scales: number[] }): { data: Float32Array; cols: number } {
  const bin = Buffer.from(packed.data, 'base64');
  const [rows, cols] = packed.shape; // (in × out) در پایتون → (out × in) برای matVec
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[c * rows + r] = bin.readInt8(r * cols + c) * packed.scales[c];
  return { data: out, cols: rows };
}

function dummyNet(): DecodedNet {
  const p = dummy.packed;
  const W1 = dequant(p.W1), W2 = dequant(p.W2), Wp = dequant(p.Wp), Wv = dequant(p.Wv);
  return {
    dim: p.dim, hidden: p.hidden, mean: Float32Array.from(p.mean), std: Float32Array.from(p.std),
    W1: W1.data, W1cols: W1.cols, b1: Float32Array.from(p.b1),
    W2: W2.data, W2cols: W2.cols, b2: Float32Array.from(p.b2),
    Wp: Wp.data, Wpcols: Wp.cols, bp: Float32Array.from(p.bp),
    Wv: Wv.data, Wvcols: Wv.cols, bv: Float32Array.from(p.bv),
  };
}

describe('کدگذاری عصبی (parity با پایتون)', () => {
  it('همهٔ نمونه‌های bridge دقیقاً هم‌ارزند', () => {
    expect(obsCases.cases.length).toBeGreaterThan(100);
    for (const cs of obsCases.cases) {
      const f = encodeNeuralFeatures(cs.obs);
      expect(f.length).toBe(cs.feat.length);
      let maxDiff = 0;
      for (let i = 0; i < f.length; i++) maxDiff = Math.max(maxDiff, Math.abs(f[i] - cs.feat[i]));
      expect(maxDiff).toBeLessThan(1e-5);
    }
  });
  it('چرخش همهٔ صندلی‌ها بردار ویژگی را عوض نمی‌کند (نسبی‌بودن و عدم نشت موقعیت مطلق)', () => {
    const base = obsCases.cases[0].obs;
    const n = base.nPlayers; const k = 1;
    const rot = (s: number) => (s + k) % n;
    const teamRot = (t: number) => base.nPlayers % 2 === 0 ? rot(t) : t;
    const o2: Observable = {
      ...base,
      userSeat: rot(base.userSeat), hakimSeat: rot(base.hakimSeat), leader: rot(base.leader),
      scores: base.scores.map((_, ti) => base.scores[(ti - k + n) % n] ?? 0),
      tricksByTeam: base.tricksByTeam.map((_, ti) => base.tricksByTeam[(ti - k + n) % n] ?? 0),
      currentPlays: base.currentPlays.map((p) => ({ seat: rot(p.seat), cardId: p.cardId })),
      voidSuits: base.voidSuits.map((_, s) => base.voidSuits[(s - k + n) % n] ?? []),
      capacities: base.capacities.map((_, s) => base.capacities[(s - k + n) % n] ?? 0),
      history: (base.history ?? []).map((h) => ({
        ...h, seat: rot(h.seat), leader: rot(h.leader),
        playsBefore: h.playsBefore.map((p) => ({ seat: rot(p.seat), cardId: p.cardId })),
      })),
      trickWinners: (base.trickWinners ?? []).map((w) => w < 0 ? w : rot(w)),
    };
    void teamRot;
    const f1 = encodeNeuralFeatures(base);
    const f2 = encodeNeuralFeatures(o2);
    let maxDiff = 0;
    for (let i = 0; i < f1.length; i++) maxDiff = Math.max(maxDiff, Math.abs(f1[i] - f2[i]));
    expect(maxDiff).toBeLessThan(1e-6);
  });
});

describe('اجرای رو به جلو', () => {
  it('با وزن‌های ساختگی دقیقاً با پایتون (dequantized) منطبق است و فقط روی قانونی‌ها احتمال می‌دهد', () => {
    const net = dummyNet();
    dummy.expected.forEach((exp: any, i: number) => {
      const obs = obsCases.cases[i].obs;
      const f = encodeNeuralFeatures(obs);
      const out = neuralForward(net, f, legalMask52(obs));
      let maxDiff = 0;
      for (let c = 0; c < 52; c++) maxDiff = Math.max(maxDiff, Math.abs(out.probsLegal[c] - exp.probs[c]));
      expect(maxDiff).toBeLessThan(2e-4);
      expect(Math.abs(out.roundWinProb - exp.roundWinProb)).toBeLessThan(2e-4);
      const sum = Array.from(out.probsLegal).reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1, 5);
      for (let c = 0; c < 52; c++) if (!exp.legal.includes(c)) expect(out.probsLegal[c]).toBe(0);
    });
  });
  it('توصیهٔ عصبی همیشه قانونی است (با وزن ساختگی، حالت سریع و balanced)', () => {
    const net = dummyNet();
    setNeuralWeightsForTest({ policy: net, trump: null });
    for (const cs of obsCases.cases.slice(0, 12)) {
      const rec = neuralRecommend(cs.obs, { budgetMs: 60, seed: 7, powerMode: 'fast' });
      expect(rec.best).not.toBeNull();
      expect(cs.obs.userHand.includes(rec.best!)).toBe(true);
      const rec2 = neuralRecommend(cs.obs, { budgetMs: 120, seed: 7, powerMode: 'balanced' });
      expect(cs.obs.userHand.includes(rec2.best!)).toBe(true);
    }
    setNeuralWeightsForTest(null);
  });
  it('ویژگی انتخاب حکم طول درست دارد', () => {
    const f = encodeTrumpFeatures({ fCards: [0, 5, 13, 30, 51], nPlayers: 4, nDecks: 1, handSize: 13, winTricks: 7, scores: [1, 0], hakimSeat: 0, targetScore: 3 });
    expect(f.length).toBe(90);
  });
});
