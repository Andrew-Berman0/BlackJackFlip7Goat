import {
  CARD_FLIP_THREE,
  CARD_FREEZE,
  CARD_SECOND_CHANCE,
  CARD_X2,
  DECK_SIZE,
  FLAT_MOD_VALUES,
  FLIP7_TARGET_UNIQUE,
  MAX_COUNTS,
  NUM_CARD_TYPES,
  type InferencePlayer,
  type InferenceState,
} from '../inference/types';
import { computeRoundPoints } from '../inference/features';

export interface TrackedPlayer extends InferencePlayer {
  id: number;
  name: string;
  heldFreezes: number;
  tableCards: number[];
}

export type RoundStage = 'deal' | 'turns' | 'round_over';

export interface DeckNotice {
  id: number;
  kind: 'auto' | 'manual';
  message: string;
}

export interface GameCoreState {
  phase: 'setup' | 'playing';
  roundStage: RoundStage;
  targetScore: number;
  myPlayerId: number;
  dealerId: number;
  turnOrder: number[];
  turnIndex: number;
  awaitingHitCard: boolean;
  flipThreeRemaining: number;
  pendingFreezeActorId: number | null;
  roundNumber: number;
  cardsPlayedSinceShuffle: number;
  drawCounts: number[];
  discardCounts: number[];
  players: TrackedPlayer[];
  deckNotice: DeckNotice | null;
  lastEvent: string;
}

export interface GameStateWithHistory extends GameCoreState {
  history: GameCoreState[];
}

export interface SetupConfig {
  targetScore: number;
  myPlayerId: number;
  dealerId: number;
  players: Array<{ name: string; startingScore: number }>;
}

export type GameAction =
  | { type: 'START_GAME'; config: SetupConfig }
  | { type: 'BACK_TO_SETUP' }
  | { type: 'BEGIN_HIT' }
  | { type: 'CANCEL_HIT' }
  | { type: 'DEAL_CARD'; cardId: number }
  | { type: 'STAY_CURRENT_PLAYER' }
  | { type: 'RESOLVE_FREEZE'; targetPlayerId: number }
  | { type: 'SKIP_FREEZE' }
  | { type: 'REORDER_TURN_ORDER'; fromIndex: number; toIndex: number }
  | { type: 'END_ROUND' }
  | { type: 'MANUAL_RESHUFFLE' }
  | { type: 'DISMISS_NOTICE' }
  | { type: 'UNDO' };

let noticeSeq = 1;

function sumCounts(arr: number[]): number {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s;
}

function makeTurnOrder(numPlayers: number, dealerId: number): number[] {
  return Array.from({ length: numPlayers }, (_, i) => (dealerId + 1 + i) % numPlayers);
}

function autoReshuffleIfEmpty(next: GameCoreState): boolean {
  if (sumCounts(next.drawCounts) > 0 || sumCounts(next.discardCounts) === 0) {
    return false;
  }
  const recycled = sumCounts(next.discardCounts);
  const onTable = DECK_SIZE - recycled;
  const played = next.cardsPlayedSinceShuffle;
  next.drawCounts = [...next.discardCounts];
  next.discardCounts = new Array<number>(NUM_CARD_TYPES).fill(0);
  next.cardsPlayedSinceShuffle = 0;
  next.deckNotice = {
    id: noticeSeq++,
    kind: 'auto',
    message: `Deck ran out (${played} cards drawn)! Automatically recycled ${recycled} discarded cards into a fresh draw pile (${onTable} still on table).`,
  };
  return true;
}

function cloneCore(state: GameCoreState): GameCoreState {
  return {
    phase: state.phase,
    roundStage: state.roundStage,
    targetScore: state.targetScore,
    myPlayerId: state.myPlayerId,
    dealerId: state.dealerId,
    turnOrder: [...state.turnOrder],
    turnIndex: state.turnIndex,
    awaitingHitCard: state.awaitingHitCard,
    flipThreeRemaining: state.flipThreeRemaining,
    pendingFreezeActorId: state.pendingFreezeActorId,
    roundNumber: state.roundNumber,
    cardsPlayedSinceShuffle: state.cardsPlayedSinceShuffle,
    drawCounts: [...state.drawCounts],
    discardCounts: [...state.discardCounts],
    players: state.players.map((p) => ({
      ...p,
      numbers: [...p.numbers],
      tableCards: [...p.tableCards],
    })),
    deckNotice: state.deckNotice ? { ...state.deckNotice } : null,
    lastEvent: state.lastEvent,
  };
}

function withHistory(prev: GameStateWithHistory, nextCore: GameCoreState): GameStateWithHistory {
  return { ...nextCore, history: [...prev.history.slice(-49), cloneCore(prev)] };
}

function discardHeldFreezes(next: GameCoreState, player: TrackedPlayer): void {
  if (player.heldFreezes > 0) {
    next.discardCounts[CARD_FREEZE] += player.heldFreezes;
    player.heldFreezes = 0;
  }
}

export function getEligibleFreezeTargetsInState(state: GameCoreState, actorId: number): TrackedPlayer[] {
  const actorPos = state.turnOrder.indexOf(actorId);
  if (actorPos < 0) return [];
  const res: TrackedPlayer[] = [];
  for (let i = actorPos + 1; i < state.turnOrder.length; i++) {
    const pid = state.turnOrder[i];
    const p = state.players.find((pl) => pl.id === pid);
    if (p && p.status === 'waiting') {
      res.push(p);
    }
  }
  return res;
}

function advanceTurnPointer(next: GameCoreState): void {
  next.pendingFreezeActorId = null;

  if (next.roundStage === 'deal') {
    while (next.turnIndex < next.turnOrder.length) {
      const pid = next.turnOrder[next.turnIndex];
      const p = next.players.find((pl) => pl.id === pid)!;
      if (p.status === 'waiting' && (p.numbers.length === 0 || next.flipThreeRemaining > 0)) {
        return;
      }
      if (p.status === 'busted') {
        discardHeldFreezes(next, p);
      }
      next.flipThreeRemaining = 0;
      next.turnIndex += 1;
    }
    // Initial deal complete -> move to sequential Blackjack turns!
    next.roundStage = 'turns';
    next.turnIndex = 0;
    next.awaitingHitCard = false;
  }

  if (next.roundStage === 'turns') {
    while (next.turnIndex < next.turnOrder.length) {
      const pid = next.turnOrder[next.turnIndex];
      const p = next.players.find((pl) => pl.id === pid)!;

      if (p.status === 'busted' || p.status === 'frozen' || p.status === 'stayed') {
        discardHeldFreezes(next, p);
        next.flipThreeRemaining = 0;
        next.awaitingHitCard = false;
        next.turnIndex += 1;
        continue;
      }

      if (next.flipThreeRemaining > 0 && p.status === 'playing') {
        next.awaitingHitCard = true;
        return;
      }

      if (p.status === 'flip7') {
        next.awaitingHitCard = false;
        if (p.heldFreezes > 0) {
          const targets = getEligibleFreezeTargetsInState(next, p.id);
          if (targets.length > 0) {
            next.pendingFreezeActorId = p.id;
            return;
          }
          discardHeldFreezes(next, p);
        }
        next.turnIndex += 1;
        continue;
      }

      if (p.status === 'waiting') {
        p.status = 'playing';
        next.awaitingHitCard = false;
      }

      if (p.heldFreezes > 0) {
        next.awaitingHitCard = false;
        const targets = getEligibleFreezeTargetsInState(next, p.id);
        if (targets.length > 0) {
          next.pendingFreezeActorId = p.id;
          return;
        }
        discardHeldFreezes(next, p);
        next.lastEvent += ` (${p.name}'s Freeze had no waiting targets — discarded.)`;
      }

      return;
    }

    next.roundStage = 'round_over';
    next.awaitingHitCard = false;
  }
}

export function createInitialState(): GameStateWithHistory {
  const turnOrder = makeTurnOrder(4, 3);
  return {
    phase: 'setup',
    roundStage: 'deal',
    targetScore: 200,
    myPlayerId: 0,
    dealerId: 3,
    turnOrder,
    turnIndex: 0,
    awaitingHitCard: false,
    flipThreeRemaining: 0,
    pendingFreezeActorId: null,
    roundNumber: 1,
    cardsPlayedSinceShuffle: 0,
    drawCounts: [...MAX_COUNTS],
    discardCounts: new Array<number>(NUM_CARD_TYPES).fill(0),
    players: [
      { id: 0, name: 'Me', totalScore: 0, status: 'waiting', numbers: [], hasX2: false, flatModSum: 0, secondChanceCount: 0, heldFreezes: 0, tableCards: [] },
      { id: 1, name: 'Alex', totalScore: 0, status: 'waiting', numbers: [], hasX2: false, flatModSum: 0, secondChanceCount: 0, heldFreezes: 0, tableCards: [] },
      { id: 2, name: 'Sam', totalScore: 0, status: 'waiting', numbers: [], hasX2: false, flatModSum: 0, secondChanceCount: 0, heldFreezes: 0, tableCards: [] },
      { id: 3, name: 'Jordan', totalScore: 0, status: 'waiting', numbers: [], hasX2: false, flatModSum: 0, secondChanceCount: 0, heldFreezes: 0, tableCards: [] },
    ],
    deckNotice: null,
    lastEvent: 'Ready to deal.',
    history: [],
  };
}

export function getCurrentActorId(state: GameCoreState): number | null {
  if (state.roundStage === 'round_over') return null;
  if (state.pendingFreezeActorId !== null) return state.pendingFreezeActorId;
  return state.turnOrder[state.turnIndex] ?? null;
}

export function toInferenceState(state: GameCoreState): InferenceState {
  const pendingFreeze = state.pendingFreezeActorId === state.myPlayerId;
  return {
    targetScore: state.targetScore,
    perspectivePid: state.myPlayerId,
    turnOrder: state.turnOrder,
    pendingFreeze,
    drawCounts: state.drawCounts,
    players: state.players,
  };
}

export function gameReducer(
  state: GameStateWithHistory,
  action: GameAction,
): GameStateWithHistory {
  switch (action.type) {
    case 'START_GAME': {
      const { config } = action;
      const numPlayers = config.players.length;
      const dealerId = Math.min(config.dealerId, numPlayers - 1);
      const turnOrder = makeTurnOrder(numPlayers, dealerId);
      const players: TrackedPlayer[] = config.players.map((p, idx) => ({
        id: idx,
        name: p.name.trim() || (idx === config.myPlayerId ? 'Me' : `Player ${idx + 1}`),
        totalScore: p.startingScore,
        status: 'waiting',
        numbers: [],
        hasX2: false,
        flatModSum: 0,
        secondChanceCount: 0,
        heldFreezes: 0,
        tableCards: [],
      }));
      const firstPlayer = players[turnOrder[0]];
      const dealer = players[dealerId];
      return {
        phase: 'playing',
        roundStage: 'deal',
        targetScore: Math.max(20, config.targetScore),
        myPlayerId: Math.min(config.myPlayerId, numPlayers - 1),
        dealerId,
        turnOrder,
        turnIndex: 0,
        awaitingHitCard: false,
        flipThreeRemaining: 0,
        pendingFreezeActorId: null,
        roundNumber: 1,
        cardsPlayedSinceShuffle: 0,
        drawCounts: [...MAX_COUNTS],
        discardCounts: new Array<number>(NUM_CARD_TYPES).fill(0),
        players,
        deckNotice: null,
        lastEvent: `Round 1 Deal (${dealer.name} deals) — tap cards dealt to ${firstPlayer.name}.`,
        history: [],
      };
    }

    case 'BACK_TO_SETUP':
      return { ...state, phase: 'setup', pendingFreezeActorId: null, awaitingHitCard: false };

    case 'DISMISS_NOTICE':
      return { ...state, deckNotice: null };

    case 'UNDO': {
      if (state.history.length === 0) return state;
      const previous = state.history[state.history.length - 1];
      return { ...previous, history: state.history.slice(0, -1) };
    }

    case 'BEGIN_HIT': {
      if (state.roundStage !== 'turns' || state.pendingFreezeActorId !== null) return state;
      return { ...state, awaitingHitCard: true };
    }

    case 'CANCEL_HIT': {
      if (state.flipThreeRemaining > 0) return state;
      return { ...state, awaitingHitCard: false };
    }

    case 'MANUAL_RESHUFFLE': {
      const next = cloneCore(state);
      // Reconcile unseen draw pile cleanly: all 94 cards minus cards currently on the table / held
      const onTableCounts = new Array<number>(NUM_CARD_TYPES).fill(0);
      for (const p of next.players) {
        for (const c of p.tableCards) {
          onTableCounts[c] += 1;
        }
        if (p.heldFreezes > 0) {
          onTableCounts[CARD_FREEZE] += p.heldFreezes;
        }
      }
      let newDrawTotal = 0;
      for (let i = 0; i < NUM_CARD_TYPES; i++) {
        const avail = Math.max(0, MAX_COUNTS[i] - onTableCounts[i]);
        next.drawCounts[i] = avail;
        next.discardCounts[i] = 0;
        newDrawTotal += avail;
      }
      next.cardsPlayedSinceShuffle = 0;
      next.deckNotice = {
        id: noticeSeq++,
        kind: 'manual',
        message: `Deck manually reshuffled — ${newDrawTotal} cards back in the draw pile (${DECK_SIZE - newDrawTotal} on table).`,
      };
      next.lastEvent = `Manual deck reshuffle (${newDrawTotal} cards in draw pile).`;
      return withHistory(state, next);
    }

    case 'DEAL_CARD': {
      if (state.roundStage === 'round_over' || state.pendingFreezeActorId !== null) return state;
      if (state.roundStage === 'turns' && !state.awaitingHitCard && state.flipThreeRemaining === 0) {
        return state;
      }
      const actorId = getCurrentActorId(state);
      if (actorId === null) return state;
      const cardId = action.cardId;
      if ((state.drawCounts[cardId] ?? 0) <= 0) return state;

      const next = cloneCore(state);
      const player = next.players.find((p) => p.id === actorId)!;
      next.drawCounts[cardId] -= 1;
      next.cardsPlayedSinceShuffle += 1;

      let eventMsg = '';
      const wasInFlipThree = next.flipThreeRemaining > 0;

      if (cardId === CARD_FLIP_THREE) {
        player.tableCards.push(CARD_FLIP_THREE);
        next.flipThreeRemaining = 3;
        next.awaitingHitCard = true;
        eventMsg = `${player.name} drew FLIP THREE — pick 3 cards!`;
      } else {
        if (wasInFlipThree) {
          next.flipThreeRemaining = Math.max(0, next.flipThreeRemaining - 1);
        }

        if (cardId <= 12) {
          if (player.numbers.includes(cardId)) {
            if (player.secondChanceCount > 0) {
              player.secondChanceCount -= 1;
              const scIdx = player.tableCards.indexOf(CARD_SECOND_CHANCE);
              if (scIdx >= 0) player.tableCards.splice(scIdx, 1);
              next.discardCounts[CARD_SECOND_CHANCE] += 1;
              next.discardCounts[cardId] += 1;
              eventMsg = `${player.name} drew duplicate ${cardId} — saved by Second Chance (${player.secondChanceCount} left)!`;
            } else {
              player.tableCards.push(cardId);
              player.status = 'busted';
              next.flipThreeRemaining = 0; // Bust cuts Flip Three short immediately!
              discardHeldFreezes(next, player);
              eventMsg = `${player.name} drew duplicate ${cardId} and BUSTED!`;
            }
          } else {
            player.numbers.push(cardId);
            player.numbers.sort((a, b) => a - b);
            player.tableCards.push(cardId);
            if (player.numbers.length >= FLIP7_TARGET_UNIQUE) {
              player.status = 'flip7';
              next.flipThreeRemaining = 0; // Flip 7 cuts Flip Three short immediately!
              eventMsg = `FLIP 7! ${player.name} hit 7 unique numbers (+15 bonus, ${computeRoundPoints(player)} pts)!`;
            } else {
              eventMsg = `${player.name} got ${cardId} (${player.numbers.length}/7 unique).`;
            }
          }
        } else if (cardId in FLAT_MOD_VALUES) {
          const val = FLAT_MOD_VALUES[cardId];
          player.flatModSum += val;
          player.tableCards.push(cardId);
          eventMsg = `${player.name} got +${val} modifier.`;
        } else if (cardId === CARD_X2) {
          player.hasX2 = true;
          player.tableCards.push(cardId);
          eventMsg = `${player.name} got x2 multiplier!`;
        } else if (cardId === CARD_SECOND_CHANCE) {
          player.secondChanceCount += 1;
          player.tableCards.push(cardId);
          eventMsg = `${player.name} got Second Chance (${player.secondChanceCount}x shield).`;
        } else if (cardId === CARD_FREEZE) {
          player.heldFreezes += 1;
          eventMsg =
            next.roundStage === 'deal'
              ? `${player.name} dealt Freeze (held until their turn).`
              : `${player.name} drew FREEZE!`;
        }

        // After resolving a single Hit (when not in Flip Three), return to Hit/Stay choice
        if (next.roundStage === 'turns' && next.flipThreeRemaining === 0) {
          next.awaitingHitCard = false;
        }
      }

      autoReshuffleIfEmpty(next);
      next.lastEvent = eventMsg;
      advanceTurnPointer(next);
      return withHistory(state, next);
    }

    case 'STAY_CURRENT_PLAYER': {
      if (state.roundStage !== 'turns' || state.pendingFreezeActorId !== null || state.flipThreeRemaining > 0) {
        return state;
      }
      const actorId = getCurrentActorId(state);
      if (actorId === null) return state;

      const next = cloneCore(state);
      const player = next.players.find((p) => p.id === actorId)!;
      player.status = 'stayed';
      next.awaitingHitCard = false;
      next.lastEvent = `${player.name} STAYED with +${computeRoundPoints(player)} pts.`;
      next.turnIndex += 1;
      advanceTurnPointer(next);
      return withHistory(state, next);
    }

    case 'RESOLVE_FREEZE': {
      if (state.pendingFreezeActorId === null) return state;
      const next = cloneCore(state);
      const actor = next.players.find((p) => p.id === state.pendingFreezeActorId)!;
      const target = next.players.find((p) => p.id === action.targetPlayerId);
      if (!target || target.status !== 'waiting') return state;

      actor.heldFreezes = Math.max(0, actor.heldFreezes - 1);
      target.status = 'frozen';
      target.tableCards.push(CARD_FREEZE);
      discardHeldFreezes(next, target);
      autoReshuffleIfEmpty(next);

      next.pendingFreezeActorId = null;
      next.awaitingHitCard = false;
      next.lastEvent = `${actor.name} FROZE ${target.name} (banks +${computeRoundPoints(target)} pts, skips turn).`;
      advanceTurnPointer(next);
      return withHistory(state, next);
    }

    case 'SKIP_FREEZE': {
      if (state.pendingFreezeActorId === null) return state;
      const next = cloneCore(state);
      const actor = next.players.find((p) => p.id === state.pendingFreezeActorId)!;
      actor.heldFreezes = Math.max(0, actor.heldFreezes - 1);
      next.discardCounts[CARD_FREEZE] += 1;
      autoReshuffleIfEmpty(next);

      next.pendingFreezeActorId = null;
      next.awaitingHitCard = false;
      next.lastEvent = `${actor.name} skipped Freeze (discarded).`;
      advanceTurnPointer(next);
      return withHistory(state, next);
    }

    case 'REORDER_TURN_ORDER': {
      const { fromIndex, toIndex } = action;
      const len = state.turnOrder.length;
      if (
        fromIndex === toIndex ||
        fromIndex < 0 ||
        toIndex < 0 ||
        fromIndex >= len ||
        toIndex >= len
      ) {
        return state;
      }
      const next = cloneCore(state);
      const currentActorBefore = getCurrentActorId(state);
      const [movedPid] = next.turnOrder.splice(fromIndex, 1);
      next.turnOrder.splice(toIndex, 0, movedPid);

      // Last seat in turnOrder is always the round's Dealer
      next.dealerId = next.turnOrder[next.turnOrder.length - 1];

      // Preserve the active turn pointer cleanly
      if (state.roundStage === 'turns' && currentActorBefore !== null) {
        const activePlayer = next.players.find((p) => p.id === currentActorBefore);
        if (activePlayer && activePlayer.status === 'playing') {
          next.turnIndex = next.turnOrder.indexOf(currentActorBefore);
        }
      } else if (state.roundStage === 'deal' && currentActorBefore !== null) {
        const dealingPlayer = next.players.find((p) => p.id === currentActorBefore);
        if (
          dealingPlayer &&
          (dealingPlayer.tableCards.length > 0 || state.flipThreeRemaining > 0)
        ) {
          next.turnIndex = next.turnOrder.indexOf(currentActorBefore);
        }
      }

      const movedName = next.players.find((p) => p.id === movedPid)?.name ?? 'Player';
      next.lastEvent = `Moved ${movedName} to position #${toIndex + 1} in turn order.`;
      return withHistory(state, next);
    }

    case 'END_ROUND': {
      const next = cloneCore(state);
      const summaryParts: string[] = [];

      for (const p of next.players) {
        const pts = computeRoundPoints(p);
        p.totalScore += pts;
        summaryParts.push(`${p.name} +${pts}`);
        discardHeldFreezes(next, p);
        for (const c of p.tableCards) {
          next.discardCounts[c] += 1;
        }
        p.tableCards = [];
        p.numbers = [];
        p.hasX2 = false;
        p.flatModSum = 0;
        p.secondChanceCount = 0;
        p.status = 'waiting';
      }

      autoReshuffleIfEmpty(next);

      next.dealerId = (next.dealerId + 1) % next.players.length;
      next.turnOrder = makeTurnOrder(next.players.length, next.dealerId);
      next.turnIndex = 0;
      next.awaitingHitCard = false;
      next.flipThreeRemaining = 0;
      next.pendingFreezeActorId = null;
      next.roundStage = 'deal';
      next.roundNumber += 1;

      const newDealer = next.players[next.dealerId];
      next.lastEvent = `Round ${state.roundNumber} tallied (${summaryParts.join(', ')}). ${newDealer.name} deals Round ${next.roundNumber}.`;
      return withHistory(state, next);
    }

    default:
      return state;
  }
}
