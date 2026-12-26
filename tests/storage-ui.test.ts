import { afterEach, describe, expect, it, vi } from 'vitest';
import { beginDeal, createMatch } from '../src/core/engine';
import { DEFAULT_RULES, validateTableConfig } from '../src/core/rules';

function localStorageMock(values: Map<string, string>) {
  return {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => { values.set(key, value); },
    removeItem: (key: string) => { values.delete(key); },
    clear: () => { values.clear(); },
  };
}

function validState() {
  const state = createMatch({
    config: { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } },
    players: [0, 1, 2, 3].map((i) => ({ name: `پ${i}` })),
    userSeat: 0, hakimSeat: 0,
  });
  beginDeal(state);
  return state;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe('local storage recovery boundaries', () => {
  it('does not trust corrupt draft, settings, archive, or table records', async () => {
    const state = validState();
    const values = new Map<string, string>([
      ['hokmyar-draft', JSON.stringify({ nPlayers: 4, nDecks: 1, names: 'bad', rules: { ...DEFAULT_RULES, initialCount: 999 } })],
      ['hokmyar-settings', JSON.stringify({ budget: 'bad', theme: 'blue', vibration: 'yes' })],
      ['hokmyar-archive', JSON.stringify([null, { state: { ...state, config: { ...state.config, rules: { ...state.config.rules, initialCount: 99 } } } }])],
      ['hokmyar:tables', JSON.stringify([null, { tableName: 'bad', config: { ...state.config, rules: { ...state.config.rules, initialCount: 99 } } }])],
    ]);
    vi.stubGlobal('localStorage', localStorageMock(values));
    vi.stubGlobal('indexedDB', undefined);
    const ui = await import('../src/ui-common');
    expect(ui.App.draft.names).toHaveLength(4);
    expect(validateTableConfig({
      nPlayers: ui.App.draft.nPlayers, nDecks: ui.App.draft.nDecks, rules: ui.App.draft.rules,
    })).toBeNull();
    expect(ui.App.settings.budget).toBe('smart');
    expect(ui.App.settings.theme).toBe('dark');
    ui.loadArchive();
    expect(ui.App.archive).toEqual([]);
    const storage = await import('../src/core/storage');
    expect(await storage.listTables()).toEqual([]);
  });

  it('keeps a valid archived match recoverable', async () => {
    const state = validState();
    const values = new Map<string, string>([
      ['hokmyar-archive', JSON.stringify([{ at: 123, tableName: state.tableName, summaryFa: 'ok', state }])],
    ]);
    vi.stubGlobal('localStorage', localStorageMock(values));
    vi.stubGlobal('indexedDB', undefined);
    const ui = await import('../src/ui-common');
    ui.loadArchive();
    expect(ui.App.archive).toHaveLength(1);
    expect(ui.App.archive[0].state.config.nPlayers).toBe(4);
  });
});
