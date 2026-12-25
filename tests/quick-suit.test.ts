// رگرسیون: بازیکنِ اثبات‌شدهٔ خالی در خالِ زمینه نباید کیبورد سریعش برای همیشه قفل شود.
// باگ واقعی (کشف‌شده با E2E مسابقهٔ کامل): ensureQuickSuit برای چنین بازیکنی null برمی‌گرداند
// و همهٔ دکمه‌های رتبه غیرفعال می‌مانند؛ کارتِ او هرگز قابل ثبت نیست.
import { describe, expect, it } from 'vitest';
import { DEFAULT_RULES } from '../src/core/rules';
import type { Suit } from '../src/core/cards';
import { beginDeal, createMatch, playCard, type MatchState } from '../src/core/engine';
import { App } from '../src/ui-common';
import { ensureQuickSuit } from '../src/ui-live';

const SP: Suit = 0, HE: Suit = 1;
const K = 11, A = 12;

function playingState(): MatchState {
  const s = createMatch({
    config: { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } },
    players: [0, 1, 2, 3].map((i) => ({ name: `نفر ${i + 1}` })),
    userSeat: 0,
    hakimSeat: 1,
  });
  beginDeal(s);
  s.trump = SP;
  s.userHand = [];
  s.phase = 'playing';
  return s;
}

describe('کیبورد سریع برای بازیکن خالی از زمینه', () => {
  it('خال مؤثر پس از اثبات خالی‌بودن از زمینه، null نیست', () => {
    const s = playingState();
    playCard(s, 1, SP * 13 + K); // حاکم با K♠ شروع می‌کند (زمینه: پیک)
    playCard(s, 2, HE * 13 + A); // نفر سوم بیرون از زمینه می‌خورد ← خالی از پیک اثبات می‌شود
    App.quickSuit = null;
    const qs = ensureQuickSuit(s, 2);
    expect(qs).not.toBeNull();
    // حکم هم پیک است و او خالی است ← نخستین خال غیرخالی (دل)
    expect(qs).toBe(HE);
  });

  it('انتخاب صریح کاربر بر پیش‌فرض مقدم است', () => {
    const s = playingState();
    playCard(s, 1, SP * 13 + K);
    playCard(s, 2, HE * 13 + A);
    App.quickSuit = 3 as Suit; // گشنیز را صریح انتخاب کرده است
    expect(ensureQuickSuit(s, 2)).toBe(3);
    App.quickSuit = null;
  });
});
