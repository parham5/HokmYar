import { describe, expect, it } from 'vitest';
import { beginDeal, createMatch, playCard } from '../src/core/engine';
import { DEFAULT_RULES, validateTableConfig } from '../src/core/rules';
import { sanitizeMatchState, validateImport } from '../src/core/storage';
import { analyzeDecisions } from '../src/core/inference';

function match(players = 4) {
  const rules = players > 4 ? { ...DEFAULT_RULES, initialCount: 1 } : { ...DEFAULT_RULES };
  return createMatch({
    config: { nPlayers: players, nDecks: 1, rules },
    players: Array.from({ length: players }, (_, i) => ({ name: `پ${i}` })),
    userSeat: 0,
    hakimSeat: 0,
  });
}

describe('save/restore validation regression', () => {
  it('rejects an impossible edge configuration instead of accepting it', () => {
    const state = match(52);
    const broken = structuredClone(state);
    broken.config.rules.initialCount = 5;
    expect(sanitizeMatchState(broken)).toBeNull();
    const badWinnerThreshold = structuredClone(state);
    badWinnerThreshold.config.rules.winTricksOverride = 50;
    expect(sanitizeMatchState(badWinnerThreshold)).toBeNull();
  });

  it('keeps a valid edge configuration valid after restoration', () => {
    const state = match(52);
    const clean = sanitizeMatchState(structuredClone(state));
    expect(clean).not.toBeNull();
    expect(validateTableConfig(clean!.config)).toBeNull();
    expect(clean!.config.rules.initialCount).toBe(1);
  });

  it('rejects malformed tricks in imports', () => {
    const state = match();
    beginDeal(state);
    const file = {
      app: 'hokmyar', version: 1, kind: 'match',
      data: { ...structuredClone(state), tricks: [{ plays: null }] },
    };
    expect(validateImport(file)).toMatchObject({ ok: false });
    expect(sanitizeMatchState(file.data)).toBeNull();
  });

  it('rejects malformed event records in imports and never crashes decision review', () => {
    const state = match();
    beginDeal(state);
    const file = {
      app: 'hokmyar', version: 1, kind: 'match',
      data: { ...structuredClone(state), events: [null] },
    };
    expect(validateImport(file)).toMatchObject({ ok: false });
    const clean = sanitizeMatchState({
      ...structuredClone(state),
      events: [null, { type: 'recommendation-shown', payload: { options: [null, { cardId: 'bad' }] } }],
    });
    expect(clean).not.toBeNull();
    expect(() => analyzeDecisions(clean!.events, 0)).not.toThrow();
  });

  it('rejects an invalid phase in an imported match', () => {
    const state = match();
    expect(validateImport({
      app: 'hokmyar', version: 1, kind: 'match', data: { ...structuredClone(state), phase: 'not-a-phase' },
    })).toMatchObject({ ok: false });
  });

  it('bounds imported table size instead of allowing resource exhaustion', () => {
    const state = match(3);
    const huge = structuredClone(state);
    huge.config.nDecks = 1_000_000_000;
    expect(sanitizeMatchState(huge)).toBeNull();
    expect(validateImport({ app: 'hokmyar', version: 1, kind: 'match', data: huge })).toMatchObject({ ok: false });
  });

  it('rejects an invalid saved-table ruleset', () => {
    const state = match(52);
    const file = {
      app: 'hokmyar', version: 1, kind: 'table',
      data: {
        tableName: 'bad', config: { ...state.config, rules: { ...state.config.rules, initialCount: 5 } },
        players: [], userSeat: 0, hakimSeat: 0,
      },
    };
    expect(validateImport(file)).toMatchObject({ ok: false });
  });

  it('preserves a legacy tally when old saves have no trick history', () => {
    const legacy = JSON.parse(JSON.stringify(match())) as Record<string, unknown>;
    delete legacy.tricks;
    legacy.tricksByTeam = [1, 0];
    expect(sanitizeMatchState(legacy)?.tricksByTeam).toEqual([1, 0]);
  });

  it('does not invent a trick winner when trump is null', () => {
    const broken = structuredClone(match());
    broken.trump = null;
    broken.tricks = [{
      leader: 0,
      plays: [
        { seat: 0, cardId: 0 }, { seat: 1, cardId: 13 },
        { seat: 2, cardId: 26 }, { seat: 3, cardId: 39 },
      ],
      winnerSeat: 0,
    }];
    expect(sanitizeMatchState(broken)).toBeNull();
  });

  it('derives a terminal match winner from scores and normalizes draw results', () => {
    const state = structuredClone(match());
    state.scores = [3, 0];
    state.phase = 'playing';
    state.matchWinnerTeam = null;
    const ended = sanitizeMatchState(state);
    expect(ended?.phase).toBe('match-ended');
    expect(ended?.matchWinnerTeam).toBe(0);

    const draw = structuredClone(match());
    draw.phase = 'round-ended';
    draw.roundResult = {
      kind: 'draw', winningTeam: 1, points: 9, pointsKind: 'normal',
      reasonFa: 'draw', tricksByTeam: [0, 0],
    };
    const clean = sanitizeMatchState(draw);
    expect(clean?.roundResult).toMatchObject({ kind: 'draw', winningTeam: null, points: 0, pointsKind: null });
  });
});

describe('accepted violations still account for physical card inventory', () => {
  it('does not create an extra copy of an over-capacity card', () => {
    const state = match();
    beginDeal(state);
    // One led card is already in play. Seat 1 certainly holds a card of the
    // led suit, while the only copy of card 26 is known at seat 2.
    state.trump = 0;
    state.phase = 'playing';
    state.userHand = Array.from({ length: 52 }, (_, i) => i)
      .filter((i) => ![0, 1, 26].includes(i)).slice(0, 12);
    state.knownOthers = state.knownOthers.map(() => new Array(52).fill(0));
    state.knownOthers[1][1] = 1;
    state.knownOthers[2][26] = 1;
    state.currentTrick = { leader: 0, plays: [{ seat: 0, cardId: 0 }], winnerSeat: 0 };
    expect(() => playCard(state, 1, 26, { violationAccepted: true })).toThrow(/ناممکن/);
  });

  it('rejects an over-capacity card even when it is known at the current seat', () => {
    const state = match();
    beginDeal(state);
    state.trump = 0;
    state.phase = 'playing';
    state.userHand = [0];
    state.knownOthers = state.knownOthers.map(() => new Array(52).fill(0));
    state.knownOthers[1][26] = 1;
    state.currentTrick = { leader: 0, plays: [{ seat: 0, cardId: 26 }], winnerSeat: 0 };
    expect(() => playCard(state, 1, 26)).toThrow(/ناممکن/);
  });
});
