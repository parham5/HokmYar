import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import {
  decodePackedPolicy, encodeNeuralFeatures, getNeuralWeights, legalMask52, neuralForward,
  neuralRecommend, POWER_PRESETS,
} from '../src/core/neural';
import { NEURAL_PACKED } from '../src/core/neural-weights';
import type { Observable } from '../src/core/ai';

const cases = JSON.parse(readFileSync('training/bridge/obs_cases.json', 'utf-8')) as {
  cases: { obs: Observable }[];
};

describe('production neural weights', () => {
  // Structural smoke test only: this does not establish model quality or provenance.
  it('decodes the packed policy and produces finite legal distributions on every bridge state', () => {
    const weights = getNeuralWeights();
    expect(weights?.policy).not.toBeNull();
    if (!weights?.policy) return;
    for (const [index, item] of cases.cases.entries()) {
      const legal = legalMask52(item.obs);
      const out = neuralForward(
        weights.policy,
        encodeNeuralFeatures(item.obs),
        legal,
      );
      expect(out.logits.every(Number.isFinite), `logits at case ${index}`).toBe(true);
      expect(Number.isFinite(out.roundWinProb), `value at case ${index}`).toBe(true);
      expect(Number.isFinite(out.trickDiff), `trick value at case ${index}`).toBe(true);
      const sum = Array.from(out.probsLegal).reduce((a, b) => a + b, 0);
      expect(sum, `probability sum at case ${index}`).toBeCloseTo(1, 4);
      for (let card = 0; card < 52; card++) {
        if (!legal[card]) expect(out.probsLegal[card]).toBe(0);
      }
    }
  });

  it('decodes an external packed checkpoint to the same forward pass', () => {
    const weights = getNeuralWeights();
    if (!weights?.policy || !NEURAL_PACKED.policy) return;
    const decoded = decodePackedPolicy(NEURAL_PACKED.policy);
    for (const item of cases.cases.slice(0, 12)) {
      const features = encodeNeuralFeatures(item.obs);
      const legal = legalMask52(item.obs);
      const expected = neuralForward(weights.policy, features, legal);
      const actual = neuralForward(decoded, features, legal);
      expect(Array.from(actual.logits)).toEqual(Array.from(expected.logits));
      expect(actual.roundWinProb).toBe(expected.roundWinProb);
      expect(actual.trickDiff).toBe(expected.trickDiff);
    }
  });

  it('keeps normal power presets bounded while allowing an evaluation-only world override', () => {
    const weights = getNeuralWeights();
    if (!weights?.policy) return;
    const item = cases.cases.find((candidate) => legalMask52(candidate.obs).filter(Boolean).length > 1);
    if (!item) return;
    const legal = legalMask52(item.obs);
    const rec = neuralRecommend(item.obs, {
      budgetMs: 1000, seed: 11, powerMode: 'balanced', maxWorlds: 1,
    }, weights);
    expect(POWER_PRESETS.balanced.maxWorlds).toBe(48);
    expect(rec.samples).toBeLessThanOrEqual(1);
    expect(rec.best === null || legal[rec.best]).toBe(true);
  });
});
