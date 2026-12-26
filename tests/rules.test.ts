import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RULES, deriveTable, evaluateRound, isDehlokam, nextHakim,
  teamOfSeat, trickWinner, validateTableConfig, type TableConfig,
} from '../src/core/rules';
import { makeCard, type Suit } from '../src/core/cards';

const A = 12, K = 11, Q = 10, J = 9, T = 8;
const SP: Suit = 0, HE: Suit = 1, DI: Suit = 2, CL: Suit = 3;
const cfg = (n: number, d: number, rules = DEFAULT_RULES): TableConfig => ({ nPlayers: n, nDecks: d, rules });

describe('ابعاد میز از جدول مرجع سند', () => {
  const cases: [number, number, number, number, number, number][] = [
    // N, D, H, R, W, teams
    [3, 1, 17, 1, 9, 3],
    [4, 1, 13, 0, 7, 2],
    [5, 1, 10, 2, 6, 5],
    [6, 1, 8, 4, 5, 3],
    [4, 2, 26, 0, 14, 2],
    [7, 3, 22, 2, 12, 7],
    [12, 1, 4, 4, 3, 6],
  ];
  for (const [n, d, h, r, w, teams] of cases) {
    it(`${n} نفر/${d} دسته: H=${h} R=${r} W=${w} تیم=${teams}`, () => {
      const x = deriveTable(cfg(n, d));
      expect([x.handSize, x.discards, x.winTricks, x.teamCount]).toEqual([h, r, w, teams]);
    });
  }

  it('ورودی ناممکن رد می‌شود و ورودی سالم خطا ندارد', () => {
    expect(validateTableConfig(cfg(53, 1))).toBeTruthy();
    expect(validateTableConfig(cfg(4, 0))).toBeTruthy();
    expect(validateTableConfig(cfg(4, 1))).toBeNull();
    expect(validateTableConfig(cfg(3, 1))).toBeNull();
    expect(validateTableConfig(null as unknown as TableConfig)).toBeTruthy();
    expect(validateTableConfig({ nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES, allowDehlokam: 'yes' } } as unknown as TableConfig)).toBeTruthy();
    expect(validateTableConfig({ nPlayers: 4, nDecks: 1_000_000_000, rules: { ...DEFAULT_RULES } })).toBeTruthy();
  });

  it('تیم‌ها: در ۶ نفره ۱و۴، ۲و۵، ۳و۶ یارند؛ در ۵ نفره مستقل', () => {
    expect(teamOfSeat(0, 6)).toBe(teamOfSeat(3, 6));
    expect(teamOfSeat(1, 6)).toBe(teamOfSeat(4, 6));
    expect(teamOfSeat(2, 6)).toBe(teamOfSeat(5, 6));
    expect(new Set([0, 1, 2, 3, 4].map((s) => teamOfSeat(s, 5))).size).toBe(5);
  });
});

describe('برندهٔ دست', () => {
  it('دو دسته: A♠, 2♠, A♠, K♠ با حکم پیک — نفر اول (نسخهٔ سوم رد می‌شود)', () => {
    const plays = [
      { seat: 0, cardId: makeCard(SP, A) },
      { seat: 1, cardId: makeCard(SP, 0) },
      { seat: 2, cardId: makeCard(SP, A) },
      { seat: 3, cardId: makeCard(SP, K) },
    ];
    expect(trickWinner(plays, SP)).toBe(0);
  });

  it('A♥, 2♠, K♥, 3♠ با حکم پیک — نفر چهارم می‌برد', () => {
    const plays = [
      { seat: 0, cardId: makeCard(HE, A) },
      { seat: 1, cardId: makeCard(SP, 0) },
      { seat: 2, cardId: makeCard(HE, K) },
      { seat: 3, cardId: makeCard(SP, 1) },
    ];
    expect(trickWinner(plays, SP)).toBe(3);
  });

  it('3♦, A♣, K♦, A♥ با حکم پیک — نفر سوم (K♦) می‌برد؛ رد کردن حکم را ثابت نمی‌کند', () => {
    const plays = [
      { seat: 0, cardId: makeCard(DI, 1) },
      { seat: 1, cardId: makeCard(CL, A) },
      { seat: 2, cardId: makeCard(DI, K) },
      { seat: 3, cardId: makeCard(HE, A) },
    ];
    expect(trickWinner(plays, SP)).toBe(2);
  });

  it('حکمِ پایین‌تر هم از آسِ غیرحکم می‌برد و حق نَبُریدن وجود دارد (مقایسه اکید)', () => {
    const plays = [
      { seat: 0, cardId: makeCard(HE, A) },
      { seat: 1, cardId: makeCard(HE, 0) },
    ];
    expect(trickWinner(plays, SP)).toBe(0);
  });
});

describe('ده‌لو کم', () => {
  it('با 10♥, 10♥, 9♣, 2♦, 8♠ در دو دسته مجاز است؛ با J جایگزین هیچ‌کدام مجاز نیست', () => {
    const ok = [makeCard(HE, T), makeCard(HE, T), makeCard(CL, 7), makeCard(DI, 0), makeCard(SP, 6)];
    expect(isDehlokam(ok)).toBe(true);
    const withJ = [makeCard(HE, J), makeCard(HE, T), makeCard(CL, 7), makeCard(DI, 0), makeCard(SP, 6)];
    expect(isDehlokam(withJ)).toBe(false);
    const withQ = [makeCard(HE, Q), makeCard(HE, T), makeCard(CL, 7), makeCard(DI, 0), makeCard(SP, 6)];
    expect(isDehlokam(withQ)).toBe(false);
  });
});

describe('امتیاز دور و حاکم بعدی (ردیف‌های جدول سند)', () => {
  it('تیم حاکم در ستون اول: ۵–۰–۰ دو امتیاز (کت)', () => {
    const r = evaluateRound([5, 0, 0], 0, DEFAULT_RULES, 8);
    expect([r.winningTeam, r.points, r.pointsKind]).toEqual([0, 2, 'kat']);
  });
  it('۰–۵–۰ سه امتیاز (حاکم‌کتی)', () => {
    const r = evaluateRound([0, 5, 0], 0, DEFAULT_RULES, 8);
    expect([r.winningTeam, r.points, r.pointsKind]).toEqual([1, 3, 'hakimKat']);
  });
  it('۰–۵–۲ فقط یک امتیاز (برد عادی)', () => {
    const r = evaluateRound([0, 5, 2], 0, DEFAULT_RULES, 8);
    expect([r.winningTeam, r.points, r.pointsKind]).toEqual([1, 1, 'normal']);
  });
  it('۷–۷–۳ تساوی بی‌امتیاز؛ ۸–۵–۴ برد عادی', () => {
    expect(evaluateRound([7, 7, 3], 0, DEFAULT_RULES, 17).kind).toBe('draw');
    const r = evaluateRound([8, 5, 4], 2, DEFAULT_RULES, 17);
    expect([r.winningTeam, r.points]).toEqual([0, 1]);
  });
  it('۳–۳–۲ (۶ نفره) تساوی؛ ۴–۳–۱ برد عادی', () => {
    expect(evaluateRound([3, 3, 2], 0, DEFAULT_RULES, 8).kind).toBe('draw');
    expect(evaluateRound([4, 3, 1], 0, DEFAULT_RULES, 8).points).toBe(1);
  });
  it('۱۳–۱۳ در ۴ نفر/دو دسته تکرار دور است', () => {
    expect(evaluateRound([13, 13], 0, DEFAULT_RULES, 26).kind).toBe('draw');
  });
  it('حاکم می‌بازد و برنده سمت راست او نیست: حاکم بعدی همچنان سمت راست قبلی است', () => {
    // حاکم صندلی ۲ از تیم ۰؛ تیم برنده تیم ۱؛ نفر سمت راست حاکم = ۳
    expect(nextHakim(2, 1, teamOfSeat(2, 4), 4)).toBe(3);
    // با برد تیم حاکم حاکم ثابت است حتی اگر یار دست آخر را گرفته باشد
    expect(nextHakim(2, teamOfSeat(2, 4), teamOfSeat(2, 4), 4)).toBe(2);
  });
});
