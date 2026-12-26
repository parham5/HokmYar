import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import {
  encodeNeuralFeatures, getNeuralWeights, legalMask52, neuralForward,
} from '../src/core/neural';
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
});
