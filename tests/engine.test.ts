import { describe, expect, it } from 'vitest';
import { makeCard, type Suit } from '../src/core/cards';
import { DEFAULT_RULES, deriveTable, trickWinner, type TableConfig } from '../src/core/rules';
import {
  beginDeal, createMatch, currentSeat, editPlay, legalCards, playCard, registerInitialCards,
  registerDiscards, requestRedeal, startNextRound, userDehlokamEligible, voidSuits,
  type MatchState,
} from '../src/core/engine';
import { sanitizeMatchState, validateImport } from '../src/core/storage';
import { mulberry32, shuffleInPlace } from '../src/core/ai-helpers';
import { tacticalMove } from '../src/core/ai';

const SP: Suit = 0, HE: Suit = 1, DI: Suit = 2, CL: Suit = 3;
const A = 12, K = 11, Q = 10, J = 9, T = 8;

function cfg(n: number, d: number): TableConfig {
  return { nPlayers: n, nDecks: d, rules: { ...DEFAULT_RULES } };
}
function newMatch(n: number, d: number, userSeat: number, hakimSeat: number): MatchState {
  return createMatch({ config: cfg(n, d), players: Array.from({ length: n }, (_, i) => ({ name: `نفر ${i + 1}` })), userSeat, hakimSeat });
}
/** ساخت وضعیتِ «در حال بازی» با دست‌های مشخص (برای تست ترتیب‌محور) */
function playingState(n: number, d: number, userSeat: number, hakimSeat: number, trump: Suit, hands: number[][]): MatchState {
  const s = newMatch(n, d, userSeat, hakimSeat);
  beginDeal(s);
  s.trump = trump;
  s.userHand = [...hands[userSeat]];
  s.phase = 'playing';
  return s;
}
function partitionedHands(nPlayers: number, nDecks: number, handSize: number, seed = 42): number[][] {
  const pool: number[] = [];
  for (let i = 0; i < 52; i++) for (let k = 0; k < nDecks; k++) pool.push(i);
  const rng = mulberry32(seed);
  shuffleInPlace(pool, rng);
  return Array.from({ length: nPlayers }, (_, sIdx) => pool.slice(sIdx * handSize, (sIdx + 1) * handSize));
}

function explicitHands(specials: Record<number, number[]>, nPlayers: number, nDecks: number, handSize: number, seed = 42): number[][] {
  const pool: number[] = [];
  for (let i = 0; i < 52; i++) for (let k = 0; k < nDecks; k++) pool.push(i);
  const rng = mulberry32(seed);
  shuffleInPlace(pool, rng);
  const hands: number[][] = Array.from({ length: nPlayers }, () => []);
  for (const [seatStr, cards] of Object.entries(specials)) {
    const seat = Number(seatStr);
    for (const c of cards) {
      const idx = pool.indexOf(c);
      if (idx >= 0) pool.splice(idx, 1);
      hands[seat].push(c);
    }
  }
  let ptr = 0;
  for (let seat = 0; seat < nPlayers; seat++) {
    while (hands[seat].length < handSize && ptr < pool.length) hands[seat].push(pool[ptr++]);
  }
  return hands;
}

describe('جریان کامل یک دور از رخدادهای واقعی', () => {
  it('۴ نفره/یک دسته: همهٔ حرکت‌ها قانونی ثبت می‌شوند و دور با قوانین تمام می‌شود', () => {
    const d = deriveTable(cfg(4, 1));
    const hands = partitionedHands(4, 1, d.handSize, 7);
    const s = playingState(4, 1, 0, 1, HE, hands);
    const remaining = hands.map((h) => [...h]);
    let guard = 0;
    while (s.phase === 'playing' && guard++ < 200) {
      const seat = currentSeat(s)!;
      const lead = s.currentTrick?.plays[0] ? Math.floor(s.currentTrick.plays[0].cardId / 13) as Suit : null;
      const legal = legalCards(remaining[seat], lead);
      const card = legal[0];
      remaining[seat] = remaining[seat].filter((c) => c !== card);
      playCard(s, seat, card);
    }
    expect(['round-ended', 'match-ended']).toContain(s.phase);
    const totalTricks = s.tricksByTeam.reduce((a, b) => a + b, 0);
    expect(totalTricks).toBe(s.tricks.length);
    expect(totalTricks).toBeLessThanOrEqual(d.handSize);
    if (s.tricks.some((t) => s.tricksByTeam[0] >= d.winTricks || s.tricksByTeam[1] >= d.winTricks)) {
      expect(Math.max(...s.tricksByTeam)).toBeGreaterThanOrEqual(d.winTricks);
    }
    expect(s.events.some((e) => e.type === 'round-ended')).toBe(true);
    // مجموع دست‌های تیم‌ها یا به W رسیدن یا تمام H دست بازی شده است
    expect(totalTricks === d.handSize || Math.max(...s.tricksByTeam) >= d.winTricks).toBe(true);
    // شروع دور بعد: حاکم/حذفی ثابت طبق قانون
    if (s.phase === 'round-ended') {
      const prevHakim = s.hakimSeat;
      const discardsBefore = [...s.discardsKnown];
      startNextRound(s);
      expect(s.discardsKnown).toEqual(discardsBefore);
      expect(s.phase).toBe(s.hakimSeat === s.userSeat ? 'deal-initial' : 'trump-choice');
      expect(s.hakimSeat).toBe(s.nextHakimSeat ?? prevHakim);
    }
  });

  it('نسخهٔ دوم آس در دو دسته‌ای «تکرار غیرمجاز» رد نمی‌شود', () => {
    const d = deriveTable(cfg(4, 2));
    const hands = partitionedHands(4, 2, d.handSize, 11);
    // آس پیک را به نفرات ۱ و ۲ بده (دو نسخهٔ هم‌زمان)
    hands[1] = hands[1].filter((c) => c !== makeCard(SP, A));
    hands[2] = hands[2].filter((c) => c !== makeCard(SP, A));
    hands[1].push(makeCard(SP, A));
    hands[2].push(makeCard(SP, A));
    const s = playingState(4, 2, 0, 1, CL, hands);
    s.userHand = hands[0];
    // نفر ۱ آغاز می‌کند: آس پیک
    playCard(s, 1, makeCard(SP, A));
    expect(currentSeat(s)).toBe(2);
    // نفر ۲ هم آس پیک (نسخهٔ دوم) بازی می‌کند
    expect(() => playCard(s, 2, makeCard(SP, A))).not.toThrow();
  });

  it('استنتاج خالی: رد کردن دل (غیرحکم) ثابت می‌کند از دل خالی است، ولی حکم‌نداشتن ثابت نمی‌شود', () => {
    const hands = explicitHands({ 0: [makeCard(HE, A)], 1: [makeCard(SP, 1)], 2: [makeCard(HE, K)], 3: [makeCard(HE, 3)] }, 4, 1, 13, 3);
    const s = playingState(4, 1, 3, 0, SP, hands);
    playCard(s, 0, makeCard(HE, A));
    playCard(s, 1, makeCard(SP, 1));
    playCard(s, 2, makeCard(HE, K));
    playCard(s, 3, makeCard(HE, 3));
    const v = voidSuits(s);
    expect(v[1]).toContain(HE);
    expect(v[1]).not.toContain(SP);
    expect(v[2]).not.toContain(HE);
  });
});

describe('تخلف و شاهد قطعی', () => {
  it('اگر کارت زمینه نزد بازیکن معلوم باشد و او غیرزمینه بدهد: یا رد، یا تخلف ثبت‌شده', () => {
    const hands = explicitHands({ 0: [makeCard(HE, A)], 1: [makeCard(HE, K)] }, 4, 1, 13, 5);
    const s = playingState(4, 1, 3, 0, SP, hands);
    // Keep the tested club card out of the user's hand and identify its
    // actual holder; otherwise the fixture itself makes the play impossible.
    const testedClub = makeCard(CL, 0);
    s.userHand = s.userHand!.filter((c) => c !== testedClub);
    // شاه دل و کارت آزمایشی نزد صندلی ۱ معلوم ثبت می‌شوند
    s.knownOthers[1][makeCard(HE, K)] = 1;
    s.knownOthers[1][testedClub] = 1;
    playCard(s, 0, makeCard(HE, A));
    expect(() => playCard(s, 1, makeCard(CL, 0))).toThrow(/معلوم/);
    expect(() => playCard(s, 1, makeCard(CL, 0), { violationAccepted: true })).not.toThrow();
    // تخلف پذیرفته شده: از روی آن خالی‌بودن استنتاج نمی‌شود
    expect(voidSuits(s)[1]).not.toContain(HE);
  });
});

describe('ده‌لو کم در موتور', () => {
  it('اختیاری و نامحدود؛ با J مجاز نیست؛ حاکم و حذفی ثابت می‌مانند', () => {
    const s = newMatch(4, 2, 0, 0);
    s.phase = 'deal-initial';
    const initial = [makeCard(HE, T), makeCard(HE, T), makeCard(CL, 7), makeCard(DI, 0), makeCard(SP, 6)];
    registerInitialCards(s, initial);
    expect(userDehlokamEligible(s)).toBe(true);
    requestRedeal(s);
    expect(s.phase).toBe('deal-initial');
    expect(s.hakimSeat).toBe(0);
    const withJ = [makeCard(HE, J), makeCard(HE, T), makeCard(CL, 7), makeCard(DI, 0), makeCard(SP, 6)];
    registerInitialCards(s, withJ);
    expect(userDehlokamEligible(s)).toBe(false);
    expect(() => requestRedeal(s)).toThrow(/ده‌لو کم/);
  });
});

describe('پایان دور باکت و پایان مسابقه از رخداد واقعی', () => {
  it('تیمی با ۲ امتیاز کت می‌کند: مجموع ۴ و مسابقه تمام، بدون پخش بعدی', () => {
    // ۴ نفره، امتیاز تیم ۰ = ۲؛ تیم حاکم (صندلی ۰) ۶ دست دارد و دست هفتم را هم می‌برد
    const s = playingState(4, 1, 0, 0, HE, partitionedHands(4, 1, 13, 9));
    s.scores = [2, 0];
    for (let i = 0; i < 6; i++) {
      s.tricks.push({ leader: 0, plays: [{ seat: 0, cardId: makeCard(HE, A) }], winnerSeat: 0 });
    }
    s.tricksByTeam = [6, 0];
    s.currentTrick = { leader: 0, plays: [], winnerSeat: null };
    s.userHand = [makeCard(HE, A), makeCard(HE, K)];
    playCard(s, 0, makeCard(HE, A));
    playCard(s, 1, makeCard(HE, Q));
    playCard(s, 2, makeCard(HE, J));
    playCard(s, 3, makeCard(HE, T));
    expect(s.phase).toBe('match-ended');
    expect(s.scores[0]).toBe(4); // ۲ + کتِ ۲
    expect(s.roundResult?.pointsKind).toBe('kat');
    expect(() => startNextRound(s)).toThrow(/تمام نشده/);
  });
});

describe('اصلاح حرکت', () => {
  it('اصلاحی که برنده را عوض نمی‌کند اعمال می‌شود؛ با حرکت بعدیِ وابسته رد می‌شود', () => {
    const hands = explicitHands({ 0: [makeCard(DI, A), makeCard(DI, 0), makeCard(HE, 5)], 1: [makeCard(DI, K)], 2: [makeCard(DI, Q)], 3: [makeCard(DI, J)] }, 4, 1, 13, 21);
    const s = playingState(4, 1, 0, 0, SP, hands);
    playCard(s, 0, makeCard(DI, A));
    playCard(s, 1, makeCard(DI, K));
    playCard(s, 2, makeCard(DI, Q));
    playCard(s, 3, makeCard(DI, J));
    expect(s.tricks[0].winnerSeat).toBe(0);
    editPlay(s, 0, 3, makeCard(DI, 1));
    expect(s.tricks[0].plays[3].cardId).toBe(makeCard(DI, 1));
    playCard(s, 0, makeCard(HE, 5));
    expect(() => editPlay(s, 0, 0, makeCard(DI, 0))).toThrow(/برندهٔ دست/);
  });
});

describe('حذفی ثابت در چند دور و خروجی/ورودی', () => {
  it('حذفی‌های معلوم در کل مسابقه می‌مانند و در دور بعد پاک نمی‌شوند', () => {
    const s = newMatch(3, 1, 0, 1);
    const counts = new Array(52).fill(0);
    counts[makeCard(SP, A)] = 1;
    s.discardsKnown = counts;
    beginDeal(s);
    expect(s.discardsKnown[makeCard(SP, A)]).toBe(1);
    registerDiscards(s, counts); // در مرحلهٔ بعد از شروع پخش هم قابل اصلاح است
    expect(s.discardsKnown[makeCard(SP, A)]).toBe(1);
  });

  it('اعتبارسنجی فایل ورودی: نامعتبر رد می‌شود، معتبر پذیرفته می‌شود', () => {
    expect(validateImport(null).ok).toBe(false);
    expect(validateImport({ app: 'hokmyar', version: 99 }).ok).toBe(false);
    const s = newMatch(4, 1, 0, 1);
    const ok = validateImport({ app: 'hokmyar', version: 1, kind: 'match', data: s });
    expect(ok.ok).toBe(true);
    const roundTripped = JSON.parse(JSON.stringify(s)) as MatchState;
    expect(roundTripped.players).toHaveLength(4);
    expect(roundTripped.config.nPlayers).toBe(4);
  });
});

describe('فاز تاکتیکی روی دست‌های تصادفی همیشه قانونی است', () => {
  it('شبیه‌سازی داخلی: tacticalMove فقط کارت قانونی می‌دهد (چند بذر)', () => {
    const rng = mulberry32(123);
    for (let deal = 0; deal < 12; deal++) {
      const hands = partitionedHands(4, 1, 13, 100 + deal);
      const remaining = hands.map((h) => [...h]);
      let leader = 0;
      for (let trick = 0; trick < 13; trick++) {
        const plays: { seat: number; cardId: number }[] = [];
        for (let off = 0; off < 4; off++) {
          const seat = (leader + off) % 4;
          const lead = plays.length ? (Math.floor(plays[0].cardId / 13) as Suit) : null;
          const legal = legalCards(remaining[seat], lead);
          const card = tacticalMove(remaining[seat], {
            trump: CL, plays, leader, mySeat: seat, partnerSeat: (seat + 2) % 4,
            nPlayers: 4, tricksByTeam: [0, 0], scores: [0, 0], hakimSeat: 0, handSize: 13, winTricks: 7,
          });
          expect(legal).toContain(card);
          expect(rng()).toBeGreaterThanOrEqual(0);
          remaining[seat] = remaining[seat].filter((c) => c !== card);
          plays.push({ seat, cardId: card });
        }
        leader = trickWinner(plays, CL) ?? leader;
      }
    }
  });
});

describe('پاک‌سازی حالتِ هر پخش در دور تازه (رگرسیون ممیزی انتشار)', () => {
  it('beginDeal کارت‌های معلوم پخش قبل را صفر می‌کند', () => {
    const s = playingState(4, 1, 0, 1, HE, partitionedHands(4, 1, deriveTable(cfg(4, 1)).handSize, 5));
    s.knownOthers[2][7] = 1;
    s.knownOthers[3][20] = 2;
    beginDeal(s);
    expect(s.knownOthers.every((k) => k.every((x) => x === 0))).toBe(true);
    expect(s.knownOthers).toHaveLength(4);
  });

  it('startNextRound هم همین پاک‌سازی را انجام می‌دهد و حذفی‌های معلوم ثابت می‌مانند', () => {
    const config: TableConfig = { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES, targetScore: 20 } };
    const d = deriveTable(config);
    const hands = partitionedHands(4, 1, d.handSize, 11);
    const s = createMatch({
      config,
      players: Array.from({ length: 4 }, (_, i) => ({ name: `نفر ${i + 1}` })),
      userSeat: 0, hakimSeat: 1,
    });
    registerDiscards(s, new Array(52).fill(0));
    s.trump = HE;
    s.userHand = [...hands[0]];
    s.phase = 'playing';
    const remaining = hands.map((h) => [...h]);
    let guard = 0;
    while (s.phase === 'playing' && guard++ < 200) {
      const seat = currentSeat(s)!;
      const lead = s.currentTrick?.plays[0] ? Math.floor(s.currentTrick.plays[0].cardId / 13) as Suit : null;
      const card = legalCards(remaining[seat], lead)[0];
      remaining[seat] = remaining[seat].filter((c) => c !== card);
      playCard(s, seat, card);
    }
    expect(s.phase).toBe('round-ended');
    s.knownOthers[2][7] = 1; // بقایای معلومِ دور تمام‌شده (نوشتن مستقیم برای تست ماشین وضعیت)
    s.discardsKnown[3] = 1;
    startNextRound(s);
    expect(s.knownOthers.every((k) => k.every((x) => x === 0))).toBe(true);
    expect(s.discardsKnown[3]).toBe(1);
  });
});

describe('بازسازی دادهٔ خراب/واردشده (ممیزی انتشار)', () => {
  it('وضعیت ناقص با مقادیر امن ترمیم می‌شود و کرش نمی‌کند', () => {
    const s = newMatch(4, 1, 0, 1);
    const raw = JSON.parse(JSON.stringify(s)) as Record<string, unknown>;
    delete raw['knownOthers'];
    delete raw['events'];
    (raw as { scores: unknown }).scores = [1, 'x'];
    (raw as { userSeat: unknown }).userSeat = 99;
    (raw as { trump: unknown }).trump = 7;
    const clean = sanitizeMatchState(raw);
    expect(clean).not.toBeNull();
    expect(clean!.knownOthers).toHaveLength(4);
    expect(clean!.scores).toEqual([1, 0]);
    expect(clean!.userSeat).toBeLessThan(4);
    expect(clean!.trump).toBeNull();
    expect(clean!.events).toEqual([]);
  });

  it('پیکربندی نامعتبر رد می‌شود، نه ترمیم', () => {
    expect(sanitizeMatchState({ version: 1, config: { nPlayers: 2, nDecks: 1, rules: {} } })).toBeNull();
    expect(sanitizeMatchState(null)).toBeNull();
    expect(sanitizeMatchState({ version: 2 })).toBeNull();
  });

  it('ورود فایل میز با بازیکنان خراب، نام‌های امن می‌گیرد', () => {
    const res = validateImport({
      app: 'hokmyar', version: 1, exportedAt: new Date().toISOString(), kind: 'table',
      data: {
        tableId: 't1', tableName: 'میز آزمایشی',
        config: { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } },
        players: [{ name: 'علی' }], userSeat: 9, hakimSeat: -3, savedAt: 1,
      },
    });
    expect(res.ok).toBe(true);
    if (res.ok && res.kind === 'table') {
      expect(res.data.players).toHaveLength(4);
      expect(res.data.players[0].name).toBe('علی');
      expect(res.data.userSeat).toBeLessThan(4);
      expect(res.data.hakimSeat).toBeGreaterThanOrEqual(0);
    }
  });
});
