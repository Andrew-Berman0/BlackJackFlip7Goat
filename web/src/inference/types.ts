export const NUM_CARD_TYPES = 22;
export const DECK_SIZE = 94;
export const NUM_ACTIONS = 10;
export const MAX_OPPONENTS = 7;
export const MAX_FLAT_MOD_SUM = 30;
export const FLIP7_TARGET_UNIQUE = 7;
export const FLIP7_BONUS = 15;
export const OBS_SIZE = 101;

export const CARD_PLUS_2 = 13;
export const CARD_PLUS_4 = 14;
export const CARD_PLUS_6 = 15;
export const CARD_PLUS_8 = 16;
export const CARD_PLUS_10 = 17;
export const CARD_X2 = 18;
export const CARD_FREEZE = 19;
export const CARD_FLIP_THREE = 20;
export const CARD_SECOND_CHANCE = 21;

export const ACTION_HIT = 0;
export const ACTION_STAY = 1;
export const ACTION_SKIP_FREEZE = 2;
export const ACTION_FREEZE_OPP_1 = 3;

export const CARD_NAMES: readonly string[] = [
  '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12',
  '+2', '+4', '+6', '+8', '+10', 'x2',
  'Freeze', 'Flip Three', 'Second Chance',
];

export const MAX_COUNTS: readonly number[] = [
  1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
  1, 1, 1, 1, 1, 1,
  3, 3, 3,
];

export const FLAT_MOD_VALUES: Record<number, number> = {
  [CARD_PLUS_2]: 2,
  [CARD_PLUS_4]: 4,
  [CARD_PLUS_6]: 6,
  [CARD_PLUS_8]: 8,
  [CARD_PLUS_10]: 10,
};

export type PlayerStatus = 'waiting' | 'playing' | 'stayed' | 'frozen' | 'flip7' | 'busted';

export interface InferencePlayer {
  id: number;
  name?: string;
  totalScore: number;
  status: PlayerStatus;
  numbers: number[];
  hasX2: boolean;
  flatModSum: number;
  secondChanceCount: number;
}

export interface InferenceState {
  targetScore: number;
  perspectivePid: number;
  turnOrder: number[];
  pendingFreeze: boolean;
  drawCounts: number[]; // length 22
  players: InferencePlayer[];
}

export interface MLPLayerWeights {
  weight: number[][];
  bias: number[];
}

export interface ModelWeights {
  version: number;
  obs_size: number;
  num_actions: number;
  activation: 'tanh' | 'relu';
  layers: MLPLayerWeights[];
  metadata?: {
    timesteps?: number;
    eval_win_rate?: number;
    net_arch?: number[];
    critic_arch?: number[];
  };
}

export interface ActionRecommendation {
  action: number;
  label: string;
  probability: number;
  targetPlayerId?: number;
}

export interface InferenceResult {
  obs: Float32Array;
  mask: boolean[];
  logits: number[];
  probs: number[];
  bestAction: number;
  recommendations: ActionRecommendation[];
  exactBustProb: number;
  effectiveBustProb: number;
  flipThreeProb: number;
  expectedHitEv: number;
  cardsLeft: number;
  myRoundPoints: number;
}
