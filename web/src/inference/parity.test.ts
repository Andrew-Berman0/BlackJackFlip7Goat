import { describe, expect, it } from 'vitest';
import weightsJson from '../../public/weights.json';
import fixturesJson from './parity_fixtures.json';
import { buildActionMask, buildObservation } from './features';
import { forwardMLP, maskedSoftmax } from './mlp';
import type { InferenceState, ModelWeights } from './types';

interface ParitySample {
  state: InferenceState;
  expectedObs: number[];
  expectedMask: boolean[];
  expectedLogits: number[];
  expectedProbs: number[];
}

describe('Python <-> TypeScript MLP inference parity', () => {
  const weights = weightsJson as ModelWeights;
  const { samples } = fixturesJson as { samples: ParitySample[] };

  it('has parity fixtures generated from Python', () => {
    expect(samples.length).toBeGreaterThanOrEqual(8);
  });

  it('produces identical observations, masks, logits, and softmax probabilities as Python', () => {
    for (let idx = 0; idx < samples.length; idx++) {
      const sample = samples[idx];
      const obs = buildObservation(sample.state);
      const mask = buildActionMask(sample.state);
      const logits = forwardMLP(obs, weights);
      const probs = maskedSoftmax(logits, mask);

      expect(obs.length).toBe(sample.expectedObs.length);
      for (let i = 0; i < obs.length; i++) {
        expect(obs[i], `sample ${idx} obs[${i}]`).toBeCloseTo(sample.expectedObs[i], 5);
      }

      expect(mask, `sample ${idx} mask`).toEqual(sample.expectedMask);

      expect(logits.length).toBe(sample.expectedLogits.length);
      for (let i = 0; i < logits.length; i++) {
        expect(logits[i], `sample ${idx} logit[${i}]`).toBeCloseTo(sample.expectedLogits[i], 4);
      }

      for (let i = 0; i < probs.length; i++) {
        expect(probs[i], `sample ${idx} prob[${i}]`).toBeCloseTo(sample.expectedProbs[i], 4);
      }
    }
  });
});
