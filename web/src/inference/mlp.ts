import {
  buildActionMask,
  buildObservation,
  computeHitEV,
  computeRoundPoints,
  getSortedOpponents,
} from './features';
import {
  ACTION_FREEZE_OPP_1,
  ACTION_HIT,
  ACTION_SKIP_FREEZE,
  ACTION_STAY,
  type ActionRecommendation,
  type InferenceResult,
  type InferenceState,
  type ModelWeights,
} from './types';

/**
 * Zero-dependency pure TypeScript MLP forward pass.
 */
export function forwardMLP(obs: ArrayLike<number>, weights: ModelWeights): number[] {
  let x: number[] = Array.from(obs);
  const numLayers = weights.layers.length;

  for (let l = 0; l < numLayers; l++) {
    const { weight, bias } = weights.layers[l];
    const out = new Array<number>(bias.length);
    const isHidden = l < numLayers - 1;

    for (let i = 0; i < bias.length; i++) {
      const row = weight[i];
      let sum = bias[i];
      for (let j = 0; j < row.length; j++) {
        sum += row[j] * x[j];
      }
      if (isHidden) {
        out[i] = weights.activation === 'relu' ? (sum > 0 ? sum : 0) : Math.tanh(sum);
      } else {
        out[i] = sum;
      }
    }
    x = out;
  }

  return x;
}

/**
 * Apply legal action mask and compute numerically stable Softmax probabilities.
 */
export function maskedSoftmax(logits: number[], mask: boolean[]): number[] {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (mask[i] && logits[i] > maxLogit) {
      maxLogit = logits[i];
    }
  }
  if (!Number.isFinite(maxLogit)) {
    return new Array<number>(logits.length).fill(0);
  }

  const exps = new Array<number>(logits.length).fill(0);
  let sumExp = 0;
  for (let i = 0; i < logits.length; i++) {
    if (mask[i]) {
      const e = Math.exp(logits[i] - maxLogit);
      exps[i] = e;
      sumExp += e;
    }
  }
  return exps.map((e) => (sumExp > 0 ? e / sumExp : 0));
}

/**
 * End-to-end inference: build features, run MLP, mask legal actions, and label recommendations.
 */
export function runInference(state: InferenceState, weights: ModelWeights): InferenceResult {
  const obs = buildObservation(state);
  const mask = buildActionMask(state);
  const logits = forwardMLP(obs, weights);
  const probs = maskedSoftmax(logits, mask);

  const me = state.players.find((p) => p.id === state.perspectivePid) ?? state.players[0];
  const opponents = getSortedOpponents(state.players, me.id);
  const { bustProb, effectiveBustProb, flipThreeProb, cardsLeft, expectedEv } = computeHitEV(
    me,
    state.drawCounts,
  );

  const recommendations: ActionRecommendation[] = [];
  for (let act = 0; act < probs.length; act++) {
    if (!mask[act]) continue;
    let label = '';
    let targetPlayerId: number | undefined;
    if (act === ACTION_HIT) {
      label = 'HIT';
    } else if (act === ACTION_STAY) {
      label = 'STAY';
    } else if (act === ACTION_SKIP_FREEZE) {
      label = 'Skip Freeze';
    } else {
      const opp = opponents[act - ACTION_FREEZE_OPP_1];
      label = opp ? `Freeze ${opp.name ?? `P${opp.id + 1}`}` : `Freeze Opp ${act - 2}`;
      targetPlayerId = opp?.id;
    }
    recommendations.push({
      action: act,
      label,
      probability: probs[act],
      targetPlayerId,
    });
  }

  recommendations.sort((a, b) => b.probability - a.probability);
  const bestAction = recommendations.length > 0 ? recommendations[0].action : ACTION_HIT;

  return {
    obs,
    mask,
    logits,
    probs,
    bestAction,
    recommendations,
    exactBustProb: bustProb,
    effectiveBustProb,
    flipThreeProb,
    expectedHitEv: expectedEv,
    cardsLeft,
    myRoundPoints: computeRoundPoints(me),
  };
}
