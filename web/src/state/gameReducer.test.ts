import { describe, expect, it } from 'vitest';
import {
  CARD_FLIP_THREE,
  CARD_FREEZE,
  CARD_PLUS_4,
  DECK_SIZE,
} from '../inference/types';
import {
  createInitialState,
  gameReducer,
  getCurrentActorId,
} from './gameReducer';

function startTwoPlayerGame() {
  return gameReducer(createInitialState(), {
    type: 'START_GAME',
    config: {
      targetScore: 200,
      myPlayerId: 0,
      dealerId: 1, // turnOrder = [0 (Me), 1 (Dealer)]
      players: [
        { name: 'Me', startingScore: 0 },
        { name: 'Dealer', startingScore: 0 },
      ],
    },
  });
}

describe('Blackjack Flip 7 UI gameReducer', () => {
  it('runs dealing sequence until number card, holds dealt Freeze for turn, and lights up Hit board', () => {
    let s = startTwoPlayerGame();
    expect(s.roundStage).toBe('deal');
    expect(getCurrentActorId(s)).toBe(0);

    // Deal Freeze + +4 + 7 to P0 -> advances deal to P1
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: CARD_FREEZE });
    expect(getCurrentActorId(s)).toBe(0);
    expect(s.players[0].heldFreezes).toBe(1);

    s = gameReducer(s, { type: 'DEAL_CARD', cardId: CARD_PLUS_4 });
    expect(getCurrentActorId(s)).toBe(0);

    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 7 });
    expect(getCurrentActorId(s)).toBe(1);

    // Deal 9 to P1 (Dealer) -> transitions into turns, and P0's held Freeze triggers!
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 9 });
    expect(s.roundStage).toBe('turns');
    expect(s.pendingFreezeActorId).toBe(0);

    // P0 skips Freeze -> now normal turn with board dimmed until Hit!
    s = gameReducer(s, { type: 'SKIP_FREEZE' });
    expect(s.pendingFreezeActorId).toBeNull();
    expect(s.awaitingHitCard).toBe(false);
    expect(getCurrentActorId(s)).toBe(0);

    // Card taps are ignored while board is dimmed
    const beforeDimTap = s;
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 5 });
    expect(s).toBe(beforeDimTap);

    // Tapping HIT lights up the board, then picking 5 adds it and returns to Hit/Stay
    s = gameReducer(s, { type: 'BEGIN_HIT' });
    expect(s.awaitingHitCard).toBe(true);
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 5 });
    expect(s.players[0].numbers).toEqual([5, 7]);
    expect(s.awaitingHitCard).toBe(false);

    // STAY advances scroller to Dealer (P1)
    s = gameReducer(s, { type: 'STAY_CURRENT_PLAYER' });
    expect(s.players[0].status).toBe('stayed');
    expect(getCurrentActorId(s)).toBe(1);
  });

  it('cuts Flip Three short immediately on Bust', () => {
    let s = startTwoPlayerGame();
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 10 });
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 8 });
    expect(s.roundStage).toBe('turns');

    // P0 hits Flip Three -> flipThreeRemaining = 3, board stays lit
    s = gameReducer(s, { type: 'BEGIN_HIT' });
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: CARD_FLIP_THREE });
    expect(s.flipThreeRemaining).toBe(3);
    expect(s.awaitingHitCard).toBe(true);

    // Card 1 of Flip Three is duplicate 10 -> BUST! Cuts Flip Three short & advances to P1!
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 10 });
    expect(s.players[0].status).toBe('busted');
    expect(s.flipThreeRemaining).toBe(0);
    expect(getCurrentActorId(s)).toBe(1);
  });

  it('emits manual reshuffle and automatic deck-recycled notices', () => {
    let s = startTwoPlayerGame();
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 6 });
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 8 });
    s = gameReducer(s, { type: 'STAY_CURRENT_PLAYER' });
    s = gameReducer(s, { type: 'STAY_CURRENT_PLAYER' });
    expect(s.roundStage).toBe('round_over');

    // Bank Round 1 -> 2 cards in discard, 92 in draw
    s = gameReducer(s, { type: 'END_ROUND' });
    expect(s.discardCounts.reduce((a, b) => a + b, 0)).toBe(2);

    // Manual reshuffle puts all 94 cards back into draw pile and notifies
    s = gameReducer(s, { type: 'MANUAL_RESHUFFLE' });
    expect(s.drawCounts.reduce((a, b) => a + b, 0)).toBe(DECK_SIZE);
    expect(s.discardCounts.reduce((a, b) => a + b, 0)).toBe(0);
    expect(s.deckNotice?.kind).toBe('manual');

    // Simulate draw pile at 1 card left and 90 cards in discard -> drawing last card triggers auto-recycle notice!
    s = {
      ...s,
      drawCounts: s.drawCounts.map((_, idx) => (idx === 4 ? 1 : 0)),
      discardCounts: s.drawCounts.map((_, idx) => (idx === 12 ? 12 : idx === 11 ? 11 : 0)),
      cardsPlayedSinceShuffle: 93,
      deckNotice: null,
    };
    s = gameReducer(s, { type: 'DEAL_CARD', cardId: 4 });
    expect(s.deckNotice?.kind).toBe('auto');
    expect(s.drawCounts[12]).toBe(12);
    expect(s.drawCounts[11]).toBe(11);
  });

  it('reorders players in turnOrder and updates dealer to last seat', () => {
    let s = gameReducer(createInitialState(), {
      type: 'START_GAME',
      config: {
        targetScore: 200,
        myPlayerId: 0,
        dealerId: 2, // turnOrder = [0, 1, 2]
        players: [
          { name: 'Me', startingScore: 0 },
          { name: 'Alex', startingScore: 0 },
          { name: 'Sam', startingScore: 0 },
        ],
      },
    });
    expect(s.turnOrder).toEqual([0, 1, 2]);
    expect(s.dealerId).toBe(2);

    // Drag player at index 0 (Me) to index 2 (last -> becomes Dealer!)
    s = gameReducer(s, { type: 'REORDER_TURN_ORDER', fromIndex: 0, toIndex: 2 });
    expect(s.turnOrder).toEqual([1, 2, 0]);
    expect(s.dealerId).toBe(0);
    // Since deal hadn't started for Me, Alex (now index 0) is up to be dealt
    expect(getCurrentActorId(s)).toBe(1);
  });
});
