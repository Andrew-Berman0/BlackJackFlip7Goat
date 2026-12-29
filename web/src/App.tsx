import { useEffect, useMemo, useReducer, useRef, useState } from 'react';
import { computeRoundPoints } from './inference/features';
import { runInference } from './inference/mlp';
import {
  ACTION_HIT,
  ACTION_SKIP_FREEZE,
  ACTION_STAY,
  CARD_FLIP_THREE,
  CARD_FREEZE,
  CARD_NAMES,
  CARD_SECOND_CHANCE,
  CARD_X2,
  DECK_SIZE,
  type ModelWeights,
} from './inference/types';
import {
  createInitialState,
  gameReducer,
  getCurrentActorId,
  getEligibleFreezeTargetsInState,
  toInferenceState,
  type SetupConfig,
} from './state/gameReducer';
import { triggerHaptic } from './utils/haptics';

const DEFAULT_NAMES = ['Me', 'Alex', 'Sam', 'Jordan', 'Taylor', 'Casey', 'Morgan', 'Riley'];

function pct(v: number): string {
  return `${Math.round(v * 100)}%`;
}

export default function App() {
  const [state, dispatch] = useReducer(gameReducer, undefined, createInitialState);
  const [weights, setWeights] = useState<ModelWeights | null>(null);
  const [weightsError, setWeightsError] = useState<string | null>(null);

  // Setup form state
  const [numPlayers, setNumPlayers] = useState(4);
  const [targetScore, setTargetScore] = useState(200);
  const [mySeat, setMySeat] = useState(0);
  const [dealerSeat, setDealerSeat] = useState(3);
  const [setupNames, setSetupNames] = useState<string[]>(DEFAULT_NAMES);
  const [setupHandicaps, setSetupHandicaps] = useState<string[]>([
    '0', '0', '0', '0', '0', '0', '0', '0',
  ]);

  // Auto-scroll active player pill into view in the top horizontal turn scroller
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const pillRefs = useRef<Record<number, HTMLDivElement | null>>({});
  const [canScrollLeft, setCanScrollLeft] = useState(false);
  const [canScrollRight, setCanScrollRight] = useState(false);

  const updateScrollArrows = () => {
    const el = scrollerRef.current;
    if (!el) return;
    setCanScrollLeft(el.scrollLeft > 4);
    setCanScrollRight(el.scrollLeft + el.clientWidth < el.scrollWidth - 4);
  };

  const scrollPlayerRow = (dir: -1 | 1) => {
    const el = scrollerRef.current;
    if (!el) return;
    triggerHaptic('tap');
    el.scrollBy({ left: dir * 160, behavior: 'smooth' });
  };

  // Pointer drag-to-reorder state for the top player row (works on both desktop mouse & mobile touch)
  const [draggingPid, setDraggingPid] = useState<number | null>(null);
  const draggingPidRef = useRef<number | null>(null);
  const dragPointerIdRef = useRef<number | null>(null);

  const handlePillPointerDown = (
    e: React.PointerEvent<HTMLElement>,
    pid: number,
    isHandle: boolean,
  ) => {
    // On touch devices, only start drag from the grip handle so swiping pills still scrolls smoothly.
    // On mouse/pen, allow dragging from anywhere on the pill!
    if (e.pointerType === 'touch' && !isHandle) return;
    if (e.button !== 0 && e.pointerType === 'mouse') return;

    e.stopPropagation();
    draggingPidRef.current = pid;
    dragPointerIdRef.current = e.pointerId;
    setDraggingPid(pid);
    triggerHaptic('tap');
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer capture isn't supported
    }
  };

  const handlePillPointerMove = (e: React.PointerEvent<HTMLElement>) => {
    const activePid = draggingPidRef.current;
    if (activePid === null || dragPointerIdRef.current !== e.pointerId) return;

    const fromIndex = state.turnOrder.indexOf(activePid);
    if (fromIndex < 0) return;

    // Check pointer X against all pills in turnOrder to live-swap as you drag left/right
    const clientX = e.clientX;
    let targetIndex = fromIndex;
    for (let idx = 0; idx < state.turnOrder.length; idx++) {
      const pid = state.turnOrder[idx];
      const el = pillRefs.current[pid];
      if (!el) continue;
      const rect = el.getBoundingClientRect();
      const midX = rect.left + rect.width / 2;
      if (idx < fromIndex && clientX < midX) {
        targetIndex = idx;
        break;
      }
      if (idx > fromIndex && clientX > midX) {
        targetIndex = idx;
      }
    }

    if (targetIndex !== fromIndex) {
      triggerHaptic('tap');
      dispatch({ type: 'REORDER_TURN_ORDER', fromIndex, toIndex: targetIndex });
    }
  };

  const handlePillPointerUp = (e: React.PointerEvent<HTMLElement>) => {
    if (dragPointerIdRef.current !== e.pointerId) return;
    draggingPidRef.current = null;
    dragPointerIdRef.current = null;
    setDraggingPid(null);
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }
  };

  useEffect(() => {
    let cancelled = false;
    fetch('./weights.json')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<ModelWeights>;
      })
      .then((data) => {
        if (!cancelled) setWeights(data);
      })
      .catch((err: unknown) => {
        if (!cancelled) setWeightsError(String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const actorId = getCurrentActorId(state);

  useEffect(() => {
    if (state.phase === 'playing' && actorId !== null && draggingPid === null) {
      const el = pillRefs.current[actorId];
      if (el && typeof el.scrollIntoView === 'function') {
        el.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
      }
    }
  }, [state.phase, actorId, state.roundStage, draggingPid]);

  useEffect(() => {
    if (state.phase !== 'playing') return;
    const timer = window.setTimeout(updateScrollArrows, 80);
    const onResize = () => updateScrollArrows();
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        scrollPlayerRow(-1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        scrollPlayerRow(1);
      }
    };
    window.addEventListener('resize', onResize);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [state.phase, state.turnOrder.length, actorId]);

  // Haptic alert when deck automatically recycles
  const lastNoticeIdRef = useRef<number>(0);
  useEffect(() => {
    if (state.deckNotice && state.deckNotice.id !== lastNoticeIdRef.current) {
      lastNoticeIdRef.current = state.deckNotice.id;
      if (state.deckNotice.kind === 'auto') {
        triggerHaptic('warning');
      }
    }
  }, [state.deckNotice]);

  const inference = useMemo(() => {
    if (!weights || state.phase !== 'playing') return null;
    return runInference(toInferenceState(state), weights);
  }, [weights, state]);

  const drawCount = useMemo(
    () => state.drawCounts.reduce((a, b) => a + b, 0),
    [state.drawCounts],
  );

  const currentActor =
    actorId !== null ? state.players.find((p) => p.id === actorId) ?? null : null;

  const handleStartGame = () => {
    triggerHaptic('success');
    const config: SetupConfig = {
      targetScore,
      myPlayerId: Math.min(mySeat, numPlayers - 1),
      dealerId: Math.min(dealerSeat, numPlayers - 1),
      players: Array.from({ length: numPlayers }, (_, idx) => ({
        name: setupNames[idx] || DEFAULT_NAMES[idx],
        startingScore: Number.parseInt(setupHandicaps[idx] || '0', 10) || 0,
      })),
    };
    dispatch({ type: 'START_GAME', config });
  };

  const gameWinner = useMemo(() => {
    if (state.phase !== 'playing') return null;
    const maxScore = Math.max(...state.players.map((p) => p.totalScore));
    if (maxScore < state.targetScore) return null;
    const leaders = state.players.filter((p) => p.totalScore === maxScore);
    return leaders.length === 1 ? leaders[0] : null;
  }, [state.phase, state.players, state.targetScore]);

  // ------------------------------------------------------------------
  // Main Menu / Setup Screen
  // ------------------------------------------------------------------
  if (state.phase === 'setup') {
    return (
      <div className="app-shell">
        <header className="hero-header">
          <div className="brand-badge">OFFLINE RL · BLACKJACK FLIP 7</div>
          <h1>Flip 7 GOAT</h1>
          <p className="subtitle">
            On-device MaskablePPO strategy assistant &amp; 94-card counter built for your exact
            table rules.
          </p>
          <div className="model-pill">
            {weights ? (
              <span>
                Neural Policy Ready ·{' '}
                {weights.metadata?.eval_win_rate
                  ? `${Math.round(weights.metadata.eval_win_rate * 100)}% Eval WR (2P–8P)`
                  : `${weights.layers.length}-layer MLP`}
              </span>
            ) : weightsError ? (
              <span className="text-danger">Failed to load weights.json: {weightsError}</span>
            ) : (
              <span>Loading weights.json…</span>
            )}
          </div>
        </header>

        <section className="card-panel">
          <label className="field-label">Players at Table (Clockwise Order)</label>
          <div className="segmented-row">
            {[2, 3, 4, 5, 6, 7, 8].map((n) => (
              <button
                key={n}
                type="button"
                className={`seg-btn ${numPlayers === n ? 'active' : ''}`}
                onClick={() => {
                  setNumPlayers(n);
                  if (mySeat >= n) setMySeat(0);
                  if (dealerSeat >= n) setDealerSeat(n - 1);
                }}
              >
                {n}P
              </button>
            ))}
          </div>

          <label className="field-label" style={{ marginTop: 16 }}>
            Winning Score
          </label>
          <div className="segmented-row">
            {[200, 300, 500].map((t) => (
              <button
                key={t}
                type="button"
                className={`seg-btn ${targetScore === t ? 'active' : ''}`}
                onClick={() => setTargetScore(t)}
              >
                {t}
              </button>
            ))}
            <input
              type="number"
              className="custom-target-input"
              value={targetScore}
              min={50}
              max={2000}
              step={50}
              onChange={(e) => setTargetScore(Number(e.target.value) || 200)}
              aria-label="Custom winning score"
            />
          </div>
        </section>

        <section className="card-panel">
          <div className="panel-title-row">
            <label className="field-label">Seats, Dealer &amp; Starting Scores</label>
            <span className="hint-text">★ = Me · D = Dealer</span>
          </div>
          <div className="setup-player-list">
            {Array.from({ length: numPlayers }, (_, idx) => (
              <div key={idx} className="setup-player-row-4">
                <button
                  type="button"
                  className={`star-btn ${mySeat === idx ? 'is-me' : ''}`}
                  onClick={() => setMySeat(idx)}
                  title="Mark as my seat"
                >
                  {mySeat === idx ? '★' : '☆'}
                </button>
                <button
                  type="button"
                  className={`dealer-btn ${dealerSeat === idx ? 'is-dealer' : ''}`}
                  onClick={() => setDealerSeat(idx)}
                  title="Round 1 Dealer (goes last)"
                >
                  D
                </button>
                <input
                  type="text"
                  className="name-input"
                  value={setupNames[idx]}
                  onChange={(e) => {
                    const copy = [...setupNames];
                    copy[idx] = e.target.value;
                    setSetupNames(copy);
                  }}
                  placeholder={`Player ${idx + 1}`}
                />
                <input
                  type="number"
                  className="handicap-input"
                  value={setupHandicaps[idx]}
                  onChange={(e) => {
                    const copy = [...setupHandicaps];
                    copy[idx] = e.target.value;
                    setSetupHandicaps(copy);
                  }}
                  placeholder="0"
                  title="Starting score / handicap (e.g. -200)"
                />
              </div>
            ))}
          </div>
        </section>

        <button type="button" className="primary-cta" onClick={handleStartGame} disabled={!weights}>
          Start Game
        </button>
      </div>
    );
  }

  // ------------------------------------------------------------------
  // In-Game Screen: Top Scroller -> 22-Card Board -> Bottom Hit / Stay
  // ------------------------------------------------------------------
  const isMyFreezeDecision = state.pendingFreezeActorId === state.myPlayerId;
  const pendingFreezeActor =
    state.pendingFreezeActorId !== null
      ? state.players.find((p) => p.id === state.pendingFreezeActorId) ?? null
      : null;
  const eligibleFreezeTargets =
    state.pendingFreezeActorId !== null
      ? getEligibleFreezeTargetsInState(state, state.pendingFreezeActorId)
      : [];

  const isBoardLit =
    state.pendingFreezeActorId === null &&
    currentActor !== null &&
    (state.roundStage === 'deal' ||
      state.flipThreeRemaining > 0 ||
      (state.roundStage === 'turns' && state.awaitingHitCard));

  const isMyHitStayTurn =
    state.roundStage === 'turns' &&
    actorId === state.myPlayerId &&
    state.pendingFreezeActorId === null &&
    state.flipThreeRemaining === 0;

  const hitProb = inference ? inference.probs[ACTION_HIT] : 0;
  const stayProb = inference ? inference.probs[ACTION_STAY] : 0;
  const recommendedAction = inference?.bestAction ?? ACTION_HIT;

  return (
    <div className="game-viewport">
      {/* Compact Header Bar */}
      <header className="game-header">
        <button
          type="button"
          className="hdr-btn"
          onClick={() => dispatch({ type: 'BACK_TO_SETUP' })}
        >
          ⚙ Menu
        </button>
        <div className="hdr-center">
          <span className={`stage-chip stage-${state.roundStage}`}>
            R{state.roundNumber} ·{' '}
            {state.roundStage === 'deal'
              ? 'DEALING'
              : state.roundStage === 'turns'
                ? 'TURNS'
                : 'TALLY'}
          </span>
          <span className={`deck-chip ${drawCount <= 10 ? 'low-deck' : ''}`}>
            {drawCount}/{DECK_SIZE} left
          </span>
        </div>
        <div className="hdr-right">
          <button
            type="button"
            className="hdr-btn"
            onClick={() => {
              triggerHaptic('medium');
              dispatch({ type: 'MANUAL_RESHUFFLE' });
            }}
            title="Reset deck counts if your family reshuffled randomly"
          >
            ↻ Reshuffle
          </button>
          <button
            type="button"
            className="hdr-btn"
            disabled={state.history.length === 0}
            onClick={() => {
              triggerHaptic('tap');
              dispatch({ type: 'UNDO' });
            }}
          >
            ↶
          </button>
        </div>
      </header>

      {/* Auto-Recycle / Manual Reshuffle Notification Banner */}
      {state.deckNotice && (
        <div className={`deck-notice notice-${state.deckNotice.kind}`}>
          <span>🔄 {state.deckNotice.message}</span>
          <button
            type="button"
            className="notice-close"
            onClick={() => dispatch({ type: 'DISMISS_NOTICE' })}
            aria-label="Dismiss notification"
          >
            ✕
          </button>
        </div>
      )}

      {gameWinner && (
        <div className="winner-banner">
          🏆 <strong>{gameWinner.name}</strong> reached {gameWinner.totalScore} pts and wins!
        </div>
      )}

      {/* Horizontal Left-to-Right Turn Order Scroller with Left/Right Arrows & Drag-to-Reorder */}
      <div className="turn-scroller-wrap">
        <button
          type="button"
          className="scroll-arrow-btn"
          disabled={!canScrollLeft}
          onClick={() => scrollPlayerRow(-1)}
          aria-label="Scroll players left"
          title="Scroll players left (Left Arrow)"
        >
          ‹
        </button>
        <section
          ref={scrollerRef}
          onScroll={updateScrollArrows}
          className="turn-scroller"
          aria-label="Player turn order"
        >
          {state.turnOrder.map((pid, orderIdx) => {
            const p = state.players.find((pl) => pl.id === pid)!;
            const isCurrent = pid === actorId;
            const isMe = pid === state.myPlayerId;
            const isDealer = pid === state.dealerId;
            const isDragging = pid === draggingPid;
            const rPts = computeRoundPoints(p);
            return (
              <div
                key={p.id}
                ref={(el) => {
                  pillRefs.current[p.id] = el;
                }}
                onPointerDown={(e) => handlePillPointerDown(e, p.id, false)}
                onPointerMove={handlePillPointerMove}
                onPointerUp={handlePillPointerUp}
                onPointerCancel={handlePillPointerUp}
                className={`turn-pill ${isCurrent ? 'is-current' : ''} ${
                  isDragging ? 'is-dragging' : ''
                } status-${p.status}`}
              >
                <div className="turn-pill-head">
                  <span className="turn-pill-name">
                    <span
                      className="drag-grip"
                      onPointerDown={(e) => handlePillPointerDown(e, p.id, true)}
                      onPointerMove={handlePillPointerMove}
                      onPointerUp={handlePillPointerUp}
                      onPointerCancel={handlePillPointerUp}
                      title="Drag to reorder player"
                      aria-label={`Drag to reorder ${p.name}`}
                    >
                      ⋮⋮
                    </span>
                    <span className="order-idx">{orderIdx + 1}.</span> {isMe ? '★' : ''}
                    {p.name}
                    {isDealer ? ' (D)' : ''}
                  </span>
                  <span className="turn-pill-total">{p.totalScore}</span>
                </div>
                <div className="turn-pill-mid">
                  <span className="round-pts">+{rPts}</span>
                  <span className="unique-count">{p.numbers.length}/7</span>
                  {p.hasX2 && <span className="mini-tag x2">x2</span>}
                  {p.flatModSum > 0 && <span className="mini-tag mod">+{p.flatModSum}</span>}
                  {p.secondChanceCount > 0 && (
                    <span className="mini-tag sc">
                      🛡{p.secondChanceCount > 1 ? `×${p.secondChanceCount}` : ''}
                    </span>
                  )}
                  {p.heldFreezes > 0 && (
                    <span className="mini-tag frz">
                      ❄️{p.heldFreezes > 1 ? `×${p.heldFreezes}` : ''}
                    </span>
                  )}
                </div>
                <div className="turn-pill-hand">
                  {p.numbers.length > 0 ? p.numbers.join(' · ') : p.status.toUpperCase()}
                </div>
              </div>
            );
          })}
        </section>
        <button
          type="button"
          className="scroll-arrow-btn"
          disabled={!canScrollRight}
          onClick={() => scrollPlayerRow(1)}
          aria-label="Scroll players right"
          title="Scroll players right (Right Arrow)"
        >
          ›
        </button>
      </div>

      {/* Main Middle Area: Contextual Action UI + 22-Card Board */}
      <main className="board-stage">
        {/* Contextual Prompt / Flip 3 / Deal / Freeze Banner */}
        {state.flipThreeRemaining > 0 && currentActor ? (
          <div className="action-callout callout-flip3">
            <div className="callout-title">
              ⚡ FLIP THREE — {currentActor.name} ({state.flipThreeRemaining} card
              {state.flipThreeRemaining === 1 ? '' : 's'} left)
            </div>
            <div className="callout-sub">
              Tap each dealt card below. Another Flip Three resets to 3; Bust or Flip 7 ends it
              immediately.
            </div>
          </div>
        ) : state.roundStage === 'deal' && currentActor ? (
          <div className="action-callout callout-deal">
            <div className="callout-title">🃏 Dealing to {currentActor.name}</div>
            <div className="callout-sub">
              Tap cards dealt until they get a Number card (Freezes are held for their turn).
            </div>
          </div>
        ) : state.roundStage === 'turns' && state.awaitingHitCard && currentActor ? (
          <div className="action-callout callout-hit">
            <div className="callout-row">
              <div>
                <div className="callout-title">Pick the card dealt to {currentActor.name}</div>
                <div className="callout-sub">Board is lit — tap the flipped card below.</div>
              </div>
              <button
                type="button"
                className="cancel-hit-btn"
                onClick={() => {
                  triggerHaptic('tap');
                  dispatch({ type: 'CANCEL_HIT' });
                }}
              >
                Cancel
              </button>
            </div>
          </div>
        ) : state.roundStage === 'round_over' ? (
          <div className="action-callout callout-tally">
            <div className="callout-title">Round {state.roundNumber} Complete</div>
            <div className="callout-sub">
              All players have stayed, frozen, or busted. Tap Bank Round below to tally &amp; rotate
              dealer.
            </div>
          </div>
        ) : (
          <div className="status-line">
            <span>{state.lastEvent}</span>
          </div>
        )}

        {/* Freeze Action Overlay Panel (for You with AI % OR Opponents, always with Skip Freeze) */}
        {pendingFreezeActor && (
          <section className="freeze-overlay">
            <div className="freeze-head">
              ❄️ <strong>{pendingFreezeActor.name}</strong> has a FREEZE
              {isMyFreezeDecision && <span className="ai-chip">AI TARGETING</span>}
            </div>
            <p className="freeze-sub">
              Choose a waiting player to lock at their current deal points, or skip freezing:
            </p>
            {isMyFreezeDecision && inference ? (
              <div className="freeze-grid">
                {inference.recommendations.map((rec, idx) => (
                  <button
                    key={rec.action}
                    type="button"
                    className={`freeze-choice ${idx === 0 ? 'ai-best' : ''} ${
                      rec.action === ACTION_SKIP_FREEZE ? 'is-skip' : ''
                    }`}
                    onClick={() => {
                      triggerHaptic(rec.action === ACTION_SKIP_FREEZE ? 'tap' : 'medium');
                      if (rec.action === ACTION_SKIP_FREEZE) {
                        dispatch({ type: 'SKIP_FREEZE' });
                      } else if (rec.targetPlayerId !== undefined) {
                        dispatch({ type: 'RESOLVE_FREEZE', targetPlayerId: rec.targetPlayerId });
                      }
                    }}
                  >
                    <span>
                      {idx === 0 ? '★ ' : ''}
                      {rec.label}
                    </span>
                    <strong>{pct(rec.probability)}</strong>
                  </button>
                ))}
              </div>
            ) : (
              <div className="freeze-grid">
                {eligibleFreezeTargets.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className="freeze-choice"
                    onClick={() => {
                      triggerHaptic('medium');
                      dispatch({ type: 'RESOLVE_FREEZE', targetPlayerId: p.id });
                    }}
                  >
                    <span>Freeze {p.name}</span>
                    <strong>+{computeRoundPoints(p)}</strong>
                  </button>
                ))}
                <button
                  type="button"
                  className="freeze-choice is-skip"
                  onClick={() => {
                    triggerHaptic('tap');
                    dispatch({ type: 'SKIP_FREEZE' });
                  }}
                >
                  <span>Skip / Don&apos;t Freeze</span>
                  <strong>Discard</strong>
                </button>
              </div>
            )}
          </section>
        )}

        {/* The Full 22-Card Board (Lights Up on Deal, Hit, or Flip Three) */}
        <section
          className={`card-board ${isBoardLit ? 'board-lit' : 'board-dimmed'}`}
          aria-label="All 22 Flip 7 card types"
        >
          <div className="keypad-numbers">
            {Array.from({ length: 13 }, (_, n) => {
              const left = state.drawCounts[n];
              const held = currentActor?.numbers.includes(n) ?? false;
              const wouldBust = held && (currentActor?.secondChanceCount ?? 0) === 0;
              return (
                <button
                  key={n}
                  type="button"
                  className={`card-key ${wouldBust ? 'bust-warn' : held ? 'sc-save' : ''}`}
                  disabled={!isBoardLit || left <= 0}
                  onClick={() => {
                    const isFlip7 = !held && (currentActor?.numbers.length ?? 0) === 6;
                    triggerHaptic(wouldBust ? 'error' : isFlip7 ? 'success' : 'tap');
                    dispatch({ type: 'DEAL_CARD', cardId: n });
                  }}
                >
                  <span className="key-face">{n}</span>
                  <span className="key-rem">{left}</span>
                </button>
              );
            })}
          </div>

          <div className="keypad-specials">
            {[13, 14, 15, 16, 17, CARD_X2].map((cid) => {
              const left = state.drawCounts[cid];
              return (
                <button
                  key={cid}
                  type="button"
                  className="card-key mod-key"
                  disabled={!isBoardLit || left <= 0}
                  onClick={() => {
                    triggerHaptic('medium');
                    dispatch({ type: 'DEAL_CARD', cardId: cid });
                  }}
                >
                  <span className="key-face">{CARD_NAMES[cid]}</span>
                  <span className="key-rem">{left}</span>
                </button>
              );
            })}
          </div>

          <div className="keypad-actions">
            {[CARD_FREEZE, CARD_FLIP_THREE, CARD_SECOND_CHANCE].map((cid) => {
              const left = state.drawCounts[cid];
              return (
                <button
                  key={cid}
                  type="button"
                  className="card-key action-key"
                  disabled={!isBoardLit || left <= 0}
                  onClick={() => {
                    triggerHaptic(cid === CARD_FLIP_THREE ? 'warning' : 'medium');
                    dispatch({ type: 'DEAL_CARD', cardId: cid });
                  }}
                >
                  <span className="key-face">{CARD_NAMES[cid]}</span>
                  <span className="key-rem">{left} left</span>
                </button>
              );
            })}
          </div>
        </section>
      </main>

      {/* Bottom Dock: Live Stats (on My Turn) + HIT / STAY or Bank Round */}
      <footer className="bottom-dock">
        {isMyHitStayTurn && inference && (
          <div className="my-turn-stats">
            <span>
              Bust:{' '}
              <strong
                className={
                  inference.effectiveBustProb >= 0.3
                    ? 'text-danger'
                    : inference.effectiveBustProb >= 0.18
                      ? 'text-warn'
                      : 'text-safe'
                }
              >
                {pct(inference.exactBustProb)}
              </strong>
            </span>
            <span>
              Hit EV:{' '}
              <strong className={inference.expectedHitEv >= 0 ? 'text-safe' : 'text-danger'}>
                {inference.expectedHitEv >= 0 ? '+' : ''}
                {inference.expectedHitEv.toFixed(1)}
              </strong>
            </span>
            <span>
              Flip3: <strong>{pct(inference.flipThreeProb)}</strong>
            </span>
          </div>
        )}

        {state.roundStage === 'round_over' ? (
          <button
            type="button"
            className="primary-cta"
            onClick={() => {
              triggerHaptic('success');
              dispatch({ type: 'END_ROUND' });
            }}
          >
            Bank Round {state.roundNumber} &amp; Rotate Dealer →
          </button>
        ) : state.roundStage === 'deal' ? (
          <div className="deal-footer-hint">
            Dealing sequence · tap cards above until each player has a Number card
          </div>
        ) : (
          <div className="hit-stay-row">
            <button
              type="button"
              className={`action-big-btn btn-hit ${state.awaitingHitCard ? 'is-armed' : ''} ${
                isMyHitStayTurn && recommendedAction === ACTION_HIT ? 'ai-recommended' : ''
              }`}
              disabled={state.pendingFreezeActorId !== null || state.flipThreeRemaining > 0}
              onClick={() => {
                triggerHaptic('tap');
                dispatch({ type: 'BEGIN_HIT' });
              }}
            >
              {isMyHitStayTurn && recommendedAction === ACTION_HIT && (
                <span className="rec-badge">★ AI PICK · {pct(hitProb)}</span>
              )}
              {isMyHitStayTurn && recommendedAction !== ACTION_HIT && (
                <span className="alt-prob">{pct(hitProb)}</span>
              )}
              <span className="big-label">HIT</span>
            </button>

            <button
              type="button"
              className={`action-big-btn btn-stay ${
                isMyHitStayTurn && recommendedAction === ACTION_STAY ? 'ai-recommended' : ''
              }`}
              disabled={
                state.pendingFreezeActorId !== null ||
                state.flipThreeRemaining > 0 ||
                state.awaitingHitCard
              }
              onClick={() => {
                triggerHaptic('medium');
                dispatch({ type: 'STAY_CURRENT_PLAYER' });
              }}
            >
              {isMyHitStayTurn && recommendedAction === ACTION_STAY && (
                <span className="rec-badge">★ AI PICK · {pct(stayProb)}</span>
              )}
              {isMyHitStayTurn && recommendedAction !== ACTION_STAY && (
                <span className="alt-prob">{pct(stayProb)}</span>
              )}
              <span className="big-label">STAY</span>
            </button>
          </div>
        )}
      </footer>
    </div>
  );
}
