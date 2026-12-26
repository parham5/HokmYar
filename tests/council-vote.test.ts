import { describe, expect, it } from 'vitest';
import {
  aggregateCouncil, familyAdjustedWeights, expertDistribution, DEFAULT_COUNCIL_OPTIONS,
  type ExpertReport,
} from '../src/core/council-vote';

const rep = (id: string, family: string, weight: number, acts: [number, number][], best?: number): ExpertReport => ({
  id, family, weight, costMs: 1,
  actions: acts.map(([cardId, roundWinProb]) => ({ cardId, roundWinProb })),
  best: best ?? acts.reduce((b, a) => (a[1] > b[1] ? a : b))[0],
});

describe('council vote: correlated-error control', () => {
  it('a family of duplicates shares one family weight, not one vote each', () => {
    const reports = [
      rep('pimc-a', 'pimc', 1, [[1, 0.6], [2, 0.4]]),
      rep('pimc-b', 'pimc', 1, [[1, 0.6], [2, 0.4]]),
      rep('pimc-c', 'pimc', 1, [[1, 0.6], [2, 0.4]]),
      rep('neural', 'neural', 1, [[1, 0.2], [2, 0.8]]),
    ];
    const fw = familyAdjustedWeights(reports);
    expect(fw.get('pimc-a')! + fw.get('pimc-b')! + fw.get('pimc-c')!).toBeCloseTo(1, 12);
    expect(fw.get('neural')).toBeCloseTo(1, 12);
    const d = aggregateCouncil(reports, { rule: 'majority' });
    // سه نسخهٔ PIMC نباید ۳ در برابر ۱ رأی بدهند: هر دو خانواده وزن برابر دارند
    const s1 = d.ranking.find((r) => r.cardId === 1)!.score;
    const s2 = d.ranking.find((r) => r.cardId === 2)!.score;
    expect(s1).toBeCloseTo(s2, 9);
  });

  it('family max weight is used (a duplicate with a larger prior does not multiply the family)', () => {
    const fw = familyAdjustedWeights([rep('x1', 'f', 2, [[1, 0.5]]), rep('x2', 'f', 0.5, [[1, 0.5]])]);
    expect(fw.get('x1')! + fw.get('x2')!).toBeCloseTo(2, 12);
  });

  it('non-finite or negative weights contribute nothing', () => {
    const fw = familyAdjustedWeights([rep('bad', 'f', Number.NaN, [[1, 0.5]]), rep('neg', 'g', -3, [[1, 0.5]])]);
    expect(fw.get('bad')).toBe(0);
    expect(fw.get('neg')).toBe(0);
  });
});

describe('council vote: distributions are proper and legal', () => {
  const reports = [
    rep('p', 'pimc', 1, [[3, 0.7], [5, 0.65], [9, 0.1]]),
    rep('n', 'neural', 1, [[5, 0.9], [9, 0.2]]),
    rep('t', 'ismcts', 0.5, [[3, 0.3]]),
  ];
  for (const rule of ['majority', 'calibrated', 'rank'] as const) {
    it(`${rule}: ranking sums to 1 and best is one of the legal cards`, () => {
      const d = aggregateCouncil(reports, { rule });
      const total = d.ranking.reduce((s, r) => s + r.score, 0);
      expect(total).toBeCloseTo(1, 9);
      const legal = new Set([3, 5, 9]);
      expect(legal.has(d.best!)).toBe(true);
      expect(d.ranking[0].cardId).toBe(d.best);
      expect(d.effectiveVoters).toBeGreaterThan(0);
      expect(d.effectiveVoters).toBeLessThanOrEqual(3 + 1e-9);
    });
  }

  it('expert distribution with unreported cards gives them the floor probability', () => {
    const r = rep('p', 'pimc', 1, [[3, 0.7]]);
    const dist = expertDistribution(r, [3, 5], DEFAULT_COUNCIL_OPTIONS);
    expect(dist.get(3)!).toBeGreaterThan(dist.get(5)!);
    expect(dist.get(5)!).toBeGreaterThan(0);
    expect([...dist.values()].reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });

  it('calibrated rule does not treat raw values as probabilities: monotone and scale-aware', () => {
    // با دمای ثابت، اختلاف ۰٫۰۲ در احتمال باید نسبت e بین دو کنش بسازد (نه برابر مقدار خام)
    const r = rep('p', 'pimc', 1, [[1, 0.5], [2, 0.48]]);
    const d = expertDistribution(r, [1, 2], { ...DEFAULT_COUNCIL_OPTIONS, temperature: 0.02 });
    expect(d.get(1)! / d.get(2)!).toBeCloseTo(Math.E, 6);
  });
});

describe('council vote: decisions and escalation', () => {
  it('a single strongly confident expert wins under the calibrated rule', () => {
    const d = aggregateCouncil([
      rep('p', 'pimc', 1, [[1, 0.9], [2, 0.1]]),
      rep('n', 'neural', 1, [[1, 0.2], [2, 0.8]]),
    ], { rule: 'calibrated' });
    expect(d.best).toBe(1);
  });

  it('escalation triggers on a near-tie with low agreement, not on a clear decision', () => {
    const tie = aggregateCouncil([
      rep('p', 'pimc', 1, [[1, 0.5], [2, 0.5]], 1),
      rep('n', 'neural', 1, [[1, 0.5], [2, 0.5]], 2),
    ], { rule: 'majority' });
    expect(tie.escalate).toBe(true);
    const clear = aggregateCouncil([
      rep('p', 'pimc', 1, [[1, 0.9], [2, 0.1]]),
      rep('n', 'neural', 1, [[1, 0.85], [2, 0.1]]),
    ], { rule: 'calibrated' });
    expect(clear.escalate).toBe(false);
  });

  it('empty or fully-unusable input returns no decision', () => {
    const d = aggregateCouncil([]);
    expect(d.best).toBeNull();
    expect(d.ranking).toEqual([]);
    const d2 = aggregateCouncil([rep('z', 'f', 0, [[1, 0.5]])]);
    expect(d2.best).toBeNull();
  });

  it('is deterministic for identical input', () => {
    const reps = [rep('p', 'pimc', 1, [[1, 0.4], [2, 0.41]]), rep('n', 'neural', 1, [[1, 0.6], [2, 0.2]])];
    expect(aggregateCouncil(reps)).toEqual(aggregateCouncil(reps));
  });
});
