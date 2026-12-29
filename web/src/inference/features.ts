import {
  ACTION_FREEZE_OPP_1,
  ACTION_HIT,
  ACTION_SKIP_FREEZE,
  ACTION_STAY,
  CARD_FLIP_THREE,
  CARD_X2,
  DECK_SIZE,
  FLAT_MOD_VALUES,
  FLIP7_BONUS,
  FLIP7_TARGET_UNIQUE,
  MAX_COUNTS,
  MAX_FLAT_MOD_SUM,
  MAX_OPPONENTS,
  NUM_ACTIONS,
  NUM_CARD_TYPES,
  OBS_SIZE,
  type InferencePlayer,
  type InferenceState,
} from './types';

export function computeRoundPoints(player: InferencePlayer): number {
  if (player.status === 'busted') return 0;
  let numSum = 0;
  for (const n of player.numbers) {
    numSum += n;
  }
  if (player.hasX2) {
    numSum *= 2;
  }
  const bonus = player.numbers.length >= FLIP7_TARGET_UNIQUE ? FLIP7_BONUS : 0;
  return numSum + player.flatModSum + bonus;
}

export function isFinishedSafe(player: InferencePlayer): boolean {
  return player.status === 'stayed' || player.status === 'frozen' || player.status === 'flip7';
}

export function getSortedOpponents(
  players: InferencePlayer[],
  perspectivePid: number,
): InferencePlayer[] {
  return players
    .filter((p) => p.id !== perspectivePid)
    .sort((a, b) => {
      if (b.totalScore !== a.totalScore) return b.totalScore - a.totalScore;
      const rpDiff = computeRoundPoints(b) - computeRoundPoints(a);
      if (rpDiff !== 0) return rpDiff;
      return a.id - b.id;
    });
}

export function getEligibleFreezeTargets(state: InferenceState): Set<number> {
  const actorPos = state.turnOrder.indexOf(state.perspectivePid);
  if (actorPos < 0) return new Set<number>();
  const playerMap = new Map(state.players.map((p) => [p.id, p]));
  const eligible = new Set<number>();
  for (let i = actorPos + 1; i < state.turnOrder.length; i++) {
    const pid = state.turnOrder[i];
    if (playerMap.get(pid)?.status === 'waiting') {
      eligible.add(pid);
    }
  }
  return eligible;
}

export function computeHitEV(
  player: InferencePlayer,
  drawCounts: number[],
): {
  bustProb: number;
  effectiveBustProb: number;
  flipThreeProb: number;
  cardsLeft: number;
  expectedGain: number;
  expectedEv: number;
} {
  let cardsLeft = 0;
  for (let i = 0; i < NUM_CARD_TYPES; i++) {
    cardsLeft += drawCounts[i] ?? 0;
  }

  let rawDupProb = 0;
  if (cardsLeft > 0) {
    let bustCards = 0;
    for (const n of player.numbers) {
      bustCards += drawCounts[n] ?? 0;
    }
    rawDupProb = bustCards / cardsLeft;
  }
  const bustProb = player.secondChanceCount > 0 ? 0 : rawDupProb;

  const flipThreeProb = cardsLeft > 0 ? (drawCounts[CARD_FLIP_THREE] ?? 0) / cardsLeft : 0;
  const q = Math.min(1.0, rawDupProb + 0.035);
  let effectiveBustProb = 0;
  if (player.secondChanceCount === 0) {
    effectiveBustProb = rawDupProb + flipThreeProb * (1 - (1 - q) ** 3);
  } else if (player.secondChanceCount === 1) {
    effectiveBustProb = flipThreeProb * (3 * q ** 2 * (1 - q) + q ** 3);
  } else if (player.secondChanceCount === 2) {
    effectiveBustProb = flipThreeProb * q ** 3;
  }
  effectiveBustProb = Math.min(1.0, Math.max(0.0, effectiveBustProb));

  const roundPts = computeRoundPoints(player);
  let expectedGain = 0;

  if (cardsLeft > 0) {
    const held = new Set(player.numbers);
    const mult = player.hasX2 ? 2 : 1;
    const flip7TriggerBonus = player.numbers.length === FLIP7_TARGET_UNIQUE - 1 ? FLIP7_BONUS : 0;

    for (let n = 0; n <= 12; n++) {
      if (!held.has(n)) {
        const cnt = drawCounts[n] ?? 0;
        if (cnt > 0) {
          expectedGain += (cnt / cardsLeft) * (n * mult + flip7TriggerBonus);
        }
      }
    }
    for (const [modIdStr, val] of Object.entries(FLAT_MOD_VALUES)) {
      const cnt = drawCounts[Number(modIdStr)] ?? 0;
      if (cnt > 0) {
        expectedGain += (cnt / cardsLeft) * val;
      }
    }
    if (!player.hasX2) {
      const cntX2 = drawCounts[CARD_X2] ?? 0;
      if (cntX2 > 0) {
        let numSum = 0;
        for (const n of player.numbers) numSum += n;
        expectedGain += (cntX2 / cardsLeft) * numSum;
      }
    }
  }

  const expectedEv = expectedGain - bustProb * roundPts;
  return { bustProb, effectiveBustProb, flipThreeProb, cardsLeft, expectedGain, expectedEv };
}

/**
 * Exact 1:1 TypeScript mirror of Python's Flip7Engine.get_observation() (101 float32s).
 */
export function buildObservation(state: InferenceState): Float32Array {
  const obs = new Float32Array(OBS_SIZE);
  const me = state.players.find((p) => p.id === state.perspectivePid) ?? state.players[0];
  const { bustProb, effectiveBustProb, flipThreeProb, cardsLeft, expectedGain, expectedEv } =
    computeHitEV(me, state.drawCounts);

  // 1. Unseen deck counts (22 floats: 0..21)
  for (let i = 0; i < NUM_CARD_TYPES; i++) {
    obs[i] = (state.drawCounts[i] ?? 0) / MAX_COUNTS[i];
  }

  // 2. Current player's tableau (17 floats: 22..38)
  for (const n of me.numbers) {
    if (n >= 0 && n <= 12) {
      obs[22 + n] = 1.0;
    }
  }
  obs[35] = me.hasX2 ? 1.0 : 0.0;
  obs[36] = me.flatModSum / MAX_FLAT_MOD_SUM;
  obs[37] = me.secondChanceCount / 3.0;
  obs[38] = me.numbers.length / FLIP7_TARGET_UNIQUE;

  // 3. Derived math, Flip3 risk & Blackjack endgame features (11 floats: 39..49)
  const myPos = Math.max(0, state.turnOrder.indexOf(me.id));
  const myTurnPosNorm = myPos / Math.max(1, state.players.length - 1);
  const opponents = getSortedOpponents(state.players, me.id);
  const eligibleSet = getEligibleFreezeTargets(state);

  const myProj = me.totalScore + computeRoundPoints(me);
  let bestOppProj = 0;
  let someoneLockedWin = false;
  if (opponents.length > 0) {
    bestOppProj = -Infinity;
    for (const opp of opponents) {
      const oppProj = opp.totalScore + computeRoundPoints(opp);
      if (oppProj > bestOppProj) bestOppProj = oppProj;
      if (isFinishedSafe(opp) && oppProj >= state.targetScore) {
        someoneLockedWin = true;
      }
    }
  }
  const leadNorm = Math.max(-2.5, Math.min(2.5, (myProj - bestOppProj) / 200.0));
  const waitingFrac = eligibleSet.size / MAX_OPPONENTS;

  obs[39] = bustProb;
  obs[40] = cardsLeft / DECK_SIZE;
  obs[41] = computeRoundPoints(me) / 100.0;
  obs[42] = expectedGain / 25.0;
  obs[43] = expectedEv / 25.0;
  obs[44] = flipThreeProb;
  obs[45] = effectiveBustProb;
  obs[46] = myTurnPosNorm;
  obs[47] = leadNorm;
  obs[48] = someoneLockedWin ? 1.0 : 0.0;
  obs[49] = waitingFrac;

  // 4. Decision & score context (2 floats: 50..51)
  obs[50] = state.pendingFreeze ? 1.0 : 0.0;
  obs[51] = (state.targetScore - me.totalScore) / 500.0;

  // 5. 7 Opponent slots x 7 features (49 floats: 52..100)
  for (let slot = 0; slot < MAX_OPPONENTS; slot++) {
    const base = 52 + slot * 7;
    if (slot < opponents.length) {
      const opp = opponents[slot];
      obs[base + 0] = 1.0;
      obs[base + 1] = (state.targetScore - opp.totalScore) / 500.0;
      obs[base + 2] = computeRoundPoints(opp) / 100.0;
      obs[base + 3] = opp.numbers.length / FLIP7_TARGET_UNIQUE;
      obs[base + 4] = eligibleSet.has(opp.id) ? 1.0 : 0.0;
      obs[base + 5] = isFinishedSafe(opp) ? 1.0 : 0.0;
      obs[base + 6] = opp.secondChanceCount / 3.0;
    }
  }

  return obs;
}

/**
 * Exact 1:1 TypeScript mirror of Python's Flip7Engine.get_action_mask() (10 booleans).
 */
export function buildActionMask(state: InferenceState): boolean[] {
  const mask = new Array<boolean>(NUM_ACTIONS).fill(false);

  if (!state.pendingFreeze) {
    mask[ACTION_HIT] = true;
    mask[ACTION_STAY] = true;
    return mask;
  }

  mask[ACTION_SKIP_FREEZE] = true;
  const me = state.players.find((p) => p.id === state.perspectivePid) ?? state.players[0];
  const opponents = getSortedOpponents(state.players, me.id);
  const eligibleSet = getEligibleFreezeTargets(state);

  for (let slot = 0; slot < opponents.length && slot < MAX_OPPONENTS; slot++) {
    if (eligibleSet.has(opponents[slot].id)) {
      mask[ACTION_FREEZE_OPP_1 + slot] = true;
    }
  }

  return mask;
}
