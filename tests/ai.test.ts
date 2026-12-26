import { describe, expect, it } from 'vitest';
import { makeCard, type Suit } from '../src/core/cards';
import { DEFAULT_RULES, deriveTable, type TableConfig } from '../src/core/rules';
import { beginDeal, createMatch, currentSeat, playCard, type MatchState } from '../src/core/engine';
import {
  adviseTrump, buildObservable, exactSolve, legalFromHand, matchOutcomeKey, matchValueDP,
  recommendMove, sampleWorld, tacticalMove, type Observable, type SimMeta,
} from '../src/core/ai';
import { mulberry32, shuffleInPlace } from '../src/core/ai-helpers';
import { partnerSeat } from '../src/core/rules';
import * as aiMod from '../src/core/ai';
import * as inferenceMod from '../src/core/inference';
import * as storageMod from '../src/core/storage';

const SP: Suit = 0, HE: Suit = 1, DI: Suit = 2, CL: Suit = 3;
const A = 12, K = 11, Q = 10, J = 9, T = 8;

function baseState(seed = 5): { s: MatchState; hands: number[][] } {
  const cfg: TableConfig = { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } };
  const d = deriveTable(cfg);
  const pool: number[] = [];
  for (let i = 0; i < 52; i++) pool.push(i);
  const rng = mulberry32(seed);
  shuffleInPlace(pool, rng);
  const hands = Array.from({ length: 4 }, (_, i) => pool.slice(i * d.handSize, (i + 1) * d.handSize));
  const s = createMatch({ config: cfg, players: [0, 1, 2, 3].map((i) => ({ name: `نفر ${i + 1}` })), userSeat: 0, hakimSeat: 0 });
  beginDeal(s);
  s.trump = SP;
  s.userHand = [...hands[0]];
  s.phase = 'playing';
  return { s, hands };
}

describe('قانونی‌بودن ۱۰۰٪ پیشنهادها در پخش‌های تصادفی', () => {
  it('در هر نوبت من، best داخل مجموعهٔ قانونی است و پس از بازی موجودی سازگار می‌ماند', () => {
    for (const seed of [11, 23, 37]) {
      const { s, hands } = baseState(seed);
      const remaining = hands.map((h) => [...h]);
      let guard = 0;
      while (s.phase === 'playing' && guard++ < 80) {
        const seat = currentSeat(s)!;
        let card: number;
        if (seat === s.userSeat) {
          const obs = buildObservable(s)!;
          const rec = recommendMove(obs, { budgetMs: 40, seed: 900 + guard, useExactEndgame: false, fixedSamples: 24 });
          const lead = s.currentTrick?.plays[0] ? (Math.floor(s.currentTrick.plays[0].cardId / 13) as Suit) : null;
          const legal = legalFromHand(s.userHand!, lead);
          expect(rec.best).not.toBeNull();
          expect(legal).toContain(rec.best!);
          card = rec.best!;
          // احتمالات معتبرند
          for (const o of rec.options) {
            expect(o.matchValue).toBeGreaterThanOrEqual(0);
            expect(o.matchValue).toBeLessThanOrEqual(1);
            expect(o.roundWinProb).toBeGreaterThanOrEqual(0);
            expect(o.roundWinProb).toBeLessThanOrEqual(1);
          }
        } else {
          const lead = s.currentTrick?.plays[0] ? (Math.floor(s.currentTrick.plays[0].cardId / 13) as Suit) : null;
          const legal = legalFromHand(remaining[seat], lead);
          card = tacticalMove(remaining[seat], {
            trump: SP, plays: s.currentTrick?.plays ?? [], leader: s.currentTrick?.leader ?? seat,
            mySeat: seat, partnerSeat: partnerSeat(seat, 4), nPlayers: 4,
            tricksByTeam: [...s.tricksByTeam], scores: [...s.scores], hakimSeat: 0, handSize: 13, winTricks: 7,
          });
          expect(legal).toContain(card);
        }
        remaining[seat] = remaining[seat].filter((c) => c !== card);
        playCard(s, seat, card);
        // بقای ظرفیت‌ها
        const caps: number[] = [0, 1, 2, 3].map((x) => 13 - s.tricks.flatMap((t) => t.plays).concat(s.currentTrick?.plays ?? []).filter((p) => p.seat === x).length);
        expect(caps.every((c) => c >= 0)).toBe(true);
      }
      expect(['round-ended', 'match-ended']).toContain(s.phase);
    }
  }, 60000);
});

describe('تکرارپذیری با بذر ثابت و عدم نشت اطلاعات', () => {
  it('دو دنیای پنهان متفاوت با نمای قابل مشاهدهٔ یکسان، خروجی یکسان می‌دهند', () => {
    const a = baseState(101);
    const b = baseState(202);
    // نمای قابل مشاهده را کاملاً یکسان کن (دست من، ظرفیت‌ها، تاریخچه خالی)
    b.s.userHand = [...a.s.userHand!];
    const oa = buildObservable(a.s)!;
    const ob = buildObservable(b.s)!;
    expect(ob).toEqual(oa);
    const ra = recommendMove(oa, { budgetMs: 50, seed: 777, useExactEndgame: false, fixedSamples: 24 });
    const rb = recommendMove(ob, { budgetMs: 50, seed: 777, useExactEndgame: false, fixedSamples: 24 });
    expect(rb.best).toBe(ra.best);
    expect(rb.options.map((o) => o.matchValue)).toEqual(ra.options.map((o) => o.matchValue));
  });

  it('با بذر و بودجهٔ ثابت، اجرا تکرارپذیر است', () => {
    const { s } = baseState(55);
    const obs = buildObservable(s)!;
    const r1 = recommendMove(obs, { budgetMs: 50, seed: 42, useExactEndgame: false, fixedSamples: 24 });
    const r2 = recommendMove(structuredClone(obs), { budgetMs: 50, seed: 42, useExactEndgame: false, fixedSamples: 24 });
    expect(r2.best).toBe(r1.best);
    expect(r2.samples).toBe(r1.samples);
  });
});

describe('نمونه‌گیر مقید در برابر شمارش فضای کوچک', () => {
  it('با دو کارت و دو صندلی، احتمال مالکیت آس ≈ ۵۰٪ است (توزیع یکنواخت مشروط)', () => {
    const played = new Array(52).fill(1);
    played[makeCard(HE, 0)] = 0; // دست من
    played[makeCard(SP, A)] = 0;
    played[makeCard(SP, K)] = 0;
    const obs: Observable = {
      nPlayers: 3, nDecks: 1, handSize: 1, winTricks: 1, teamCount: 3,
      userSeat: 0, hakimSeat: 0, trump: SP, scores: [0, 0, 0], tricksByTeam: [0, 0, 0],
      rules: { ...DEFAULT_RULES }, leader: 0, leadSuit: null, currentPlays: [],
      tricksPlayed: 0, userHand: [makeCard(HE, 0)],
      knownOthers: [new Array(52).fill(0), new Array(52).fill(0), new Array(52).fill(0)],
      discardsKnown: new Array(52).fill(0), inferredDiscards: new Array(52).fill(0),
      voidSuits: [[], [], []], capacities: [1, 1, 1], playedCounts: played,
    };
    const rng = mulberry32(2024);
    let aceTo1 = 0; let n = 0;
    for (let i = 0; i < 400; i++) {
      const w = sampleWorld(obs, rng);
      if (!w) continue;
      n++;
      // هر جهان: ظرفیت‌ها دقیق و هر کارت حداکثر یک‌بار
      const all = w.hands.flat();
      expect(new Set(all).size).toBe(all.length);
      expect(w.hands[1]).toHaveLength(1);
      expect(w.hands[2]).toHaveLength(1);
      if (w.hands[1].includes(makeCard(SP, A))) aceTo1++;
    }
    expect(n).toBeGreaterThan(350);
    const p = aceTo1 / n;
    expect(p).toBeGreaterThan(0.40);
    expect(p).toBeLessThan(0.60);
  });

  it('خالی قطعی در نمونه‌ها رعایت می‌شود', () => {
    const { s } = baseState(8);
    // صندلی ۱ از دل خالی است (مثلاً بعد از رد کردن)
    s.tricks.push({ leader: 2, plays: [{ seat: 2, cardId: makeCard(HE, A) }, { seat: 3, cardId: makeCard(HE, K) }, { seat: 0, cardId: makeCard(HE, Q) }], winnerSeat: 2 });
    // توجه: capacityها با این تاریخچه ناسازگار می‌شوند چون دست کامل فرض شده؛ فقط نمونه‌گیری با void را می‌سنجیم
    const obs = buildObservable(s)!;
    obs.voidSuits[1] = [HE];
    obs.capacities = [13, 13, 13, 13];
    obs.playedCounts = new Array(52).fill(0);
    obs.userHand = [...s.userHand!];
    obs.knownOthers = [new Array(52).fill(0), new Array(52).fill(0), new Array(52).fill(0), new Array(52).fill(0)];
    obs.discardsKnown = new Array(52).fill(0);
    obs.inferredDiscards = new Array(52).fill(0);
    // pool باید ۵۲−۱۳=۳۹ کارت و جایگاه دیگران ۳۹ باشد: playedCounts صفر یعنی pool=۵۲−۱۳(من)=۳۹ ✓
    const rng = mulberry32(31);
    let checked = 0;
    for (let i = 0; i < 60; i++) {
      const w = sampleWorld(obs, rng);
      expect(w).not.toBeNull();
      checked++;
      expect(w!.hands[1].some((c) => Math.floor(c / 13) === HE)).toBe(false);
      expect(w!.hands[1]).toHaveLength(13);
    }
    expect(checked).toBe(60);
  });
});

describe('حل‌کنندهٔ دقیق پایان و ارزش مسابقه', () => {
  it('تک‌دستِ پایانی: آس حکم برنده است و نتیجهٔ دقیق برمی‌گردد', () => {
    const meta: SimMeta = {
      teamCount: 2, nPlayers: 4, trump: SP, handSize: 1, winTricks: 1, hakimSeat: 0, userSeat: 0,
      partnerOf: (seat) => partnerSeat(seat, 4), scores: [0, 0], rules: { ...DEFAULT_RULES },
    };
    const out = exactSolve({
      hands: [[makeCard(SP, A)], [makeCard(SP, K)], [makeCard(SP, 0)], [makeCard(HE, A)]],
      plays: [], leader: 0, tricksByTeam: [0, 0], tricksPlayed: 0,
    }, meta, 0);
    expect(out).toEqual([1, 0]);
  });

  it('ارزش مسابقه: برد قطعی=۱، باخت قطعی=۰، حلقهٔ تساوی با جبر حل می‌شود', () => {
    expect(matchValueDP([2, 0], 0, 1, 3, new Map([['1|0', 1]]))).toBe(1);
    expect(matchValueDP([2, 0], 0, 1, 3, new Map([['0|1', 1]]))).toBe(0);
    expect(matchValueDP([2, 0], 0, 1, 3, new Map([['0|0', 0.5], ['1|0', 0.5]]))).toBe(1);
    const mid = matchValueDP([0, 0], 0, 1, 3, new Map([['1|0', 0.5], ['0|1', 0.5]]));
    expect(mid).toBeCloseTo(0.5, 6);
  });

  it('ارزش مسابقه در میز چندتیم برد تیم سوم را نادیده نمی‌گیرد', () => {
    const myWin = matchOutcomeKey([1, 0, 0], 0, 1);
    const thirdWin = matchOutcomeKey([0, 0, 1], 0, 1);
    const dist = new Map([[myWin, 0.5], [thirdWin, 0.5]]);
    // Team 0 needs two points; team 2 needs one. Team 1 is not the only opponent.
    expect(matchValueDP([1, 0, 2], 0, 1, 3, dist)).toBeCloseTo(0.25, 6);
    expect(matchValueDP([0, 0, 2], 0, 1, 3, new Map([[thirdWin, 1]]))).toBe(0);
  });

  it('برای فضای چندتیم بسیار بزرگ نتیجهٔ بی‌طرف می‌دهد و قفل نمی‌شود', () => {
    const teamCount = 30;
    const scores = new Array(teamCount).fill(0);
    const dist = new Map<string, number>();
    for (let team = 0; team < teamCount; team++) {
      const gains = new Array(teamCount).fill(0);
      gains[team] = 1;
      dist.set(matchOutcomeKey(gains, 0, 1), 1 / teamCount);
    }
    // The Cartesian score space would otherwise grow exponentially. The
    // bounded fallback must return promptly instead of hanging the UI.
    expect(matchValueDP(scores, 0, 1, 5, dist)).toBe(0.5);
  });
});

describe('پیشنهاد حکم', () => {
  it('با دست اولیهٔ پر از دل، دل بهترین پیشنهاد است', () => {
    const fCards = [makeCard(HE, A), makeCard(HE, K), makeCard(HE, 7), makeCard(DI, 0), makeCard(CL, 2)];
    const advice = adviseTrump({
      fCards, nPlayers: 4, nDecks: 1, handSize: 13, winTricks: 7, hakimSeat: 0, userSeat: 0,
      scores: [0, 0], discardsKnown: new Array(52).fill(0), rules: { ...DEFAULT_RULES },
      budgetMs: 250, seed: 99, dehlokamEligible: false,
    });
    expect(advice.best).toBe(HE);
    expect(advice.options).toHaveLength(4);
  });
});

describe('سیاست تاکتیکی v2 (اطلاعات عمومی)', () => {
  it('شروع دست از خالِ خالیِ یار پرهیز می‌کند', () => {
    // دست: فقط دل (بلند) و خشت؛ یار از دل خالی است ⟹ شروع با خشت
    const hand = [makeCard(HE, A), makeCard(HE, K), makeCard(HE, 5), makeCard(HE, 4), makeCard(DI, Q), makeCard(DI, J), makeCard(DI, T)];
    const move = tacticalMove(hand, {
      trump: CL, plays: [], leader: 0, mySeat: 0, partnerSeat: 2, nPlayers: 4,
      tricksByTeam: [0, 0], scores: [0, 0], hakimSeat: 0, handSize: 13, winTricks: 7,
      voidSuits: [[], [], [HE], []], trumpPlayedCount: 0, totalTrumpCopies: 13,
    });
    expect(Math.floor(move / 13)).toBe(DI);
  });

  it('تک‌حکمِ تنها را برابر برندهٔ غیرحکم (وقتی نفر آخر نیست و زمینه حیاتی نیست) خرج نمی‌کند', () => {
    // زمینه دل؛ حریف با آس دل برنده است؛ من دل ندارم و فقط یک حکم دارم؛ دو نفر بعد از من هم هستند
    const hand = [makeCard(SP, 0), makeCard(CL, 1), makeCard(CL, 2)];
    const move = tacticalMove(hand, {
      trump: SP, plays: [{ seat: 1, cardId: makeCard(HE, A) }], leader: 1, mySeat: 2, partnerSeat: 0, nPlayers: 4,
      tricksByTeam: [0, 0], scores: [0, 0], hakimSeat: 0, handSize: 13, winTricks: 7,
      trumpPlayedCount: 0, totalTrumpCopies: 13,
    });
    expect(Math.floor(move / 13)).not.toBe(SP);
  });
});

describe('وزن رفتاری جهان‌ها', () => {
  function obsWithHistory(observed: number): Observable {
    const played = new Array(52).fill(0);
    played[makeCard(HE, A)] = 1;
    played[observed] = 1;
    return {
      nPlayers: 4, nDecks: 1, handSize: 13, winTricks: 7, teamCount: 2,
      userSeat: 0, hakimSeat: 0, trump: SP, scores: [0, 0], tricksByTeam: [0, 0],
      rules: { ...DEFAULT_RULES }, leader: 2, leadSuit: HE,
      currentPlays: [{ seat: 2, cardId: makeCard(HE, A) }],
      tricksPlayed: 0, userHand: [makeCard(DI, 0)],
      knownOthers: [0, 1, 2, 3].map(() => new Array(52).fill(0)),
      discardsKnown: new Array(52).fill(0), inferredDiscards: new Array(52).fill(0),
      voidSuits: [[], [], [], []], capacities: [1, 2, 2, 2], playedCounts: played,
      history: [
        { seat: 2, cardId: makeCard(HE, A), leader: 2, trickIndex: 0, playsBefore: [] },
        { seat: 1, cardId: observed, leader: 2, trickIndex: 0, playsBefore: [{ seat: 2, cardId: makeCard(HE, A) }] },
      ],
      trickWinners: [],
    } as Observable;
  }

  it('جهانی که حرکت مشاهده‌شده با سیاستش می‌خواند وزن بیشتری از جهان ناهمخوان دارد؛ جهان ناممکن وزن صفر است', () => {
    const { worldBehaviorWeight } = aiMod;
    const aceSpade = makeCard(SP, A);
    const threeSpade = makeCard(SP, 1);
    const obs = obsWithHistory(aceSpade);
    const matching = { hands: [[makeCard(DI, 0)], [aceSpade], [makeCard(HE, K)], [makeCard(CL, 0)]] };
    const mismatching = { hands: [[makeCard(DI, 0)], [aceSpade, threeSpade], [], []] };
    const alsoLowTrump = { hands: [[makeCard(DI, 0)], [threeSpade], [], []], };
    expect(worldBehaviorWeight(obs, matching)).toBe(1);
    expect(worldBehaviorWeight(obs, mismatching)).toBeLessThan(1);
    expect(worldBehaviorWeight(obs, alsoLowTrump)).toBeLessThan(1);
  });
});

describe('بازبینی تصمیم‌ها (بدون نشت آینده)', () => {
  it('پشیمانی از اختلاف همان لحظه محاسبه می‌شود، نه از نتیجهٔ نهایی دست', () => {
    const { analyzeDecisions } = inferenceMod;
    const events = [
      { type: 'recommendation-shown', payload: { best: 12, trickIndex: 0, roundNumber: 1, samples: 50, confidence: 'متوسط', options: [{ cardId: 12, matchValue: 0.6 }, { cardId: 3, matchValue: 0.4 }] } },
      { type: 'play', payload: { seat: 0, cardId: 3 } },
    ];
    const [r] = analyzeDecisions(events as never, 0);
    expect(r.chosenCardId).toBe(3);
    expect(r.bestCardId).toBe(12);
    expect(r.regret).toBeCloseTo(0.2, 10);
  });
});

describe('اعتبارسنجی سخت فایل ورودی', () => {
  it('تعداد بازیکن ناسازگار با تنظیمات میز رد می‌شود', () => {
    const { validateImport } = storageMod;
    const bad = {
      app: 'hokmyar', version: 1, kind: 'match',
      data: {
        version: 1, players: [{ seat: 0, id: 'a', name: 'الف' }],
        config: { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } },
        userSeat: 0, scores: [0, 0], trump: 0, discardsKnown: new Array(52).fill(0), events: [],
      },
    };
    const res = validateImport(bad);
    expect(res.ok).toBe(false);
  });
});

describe('ISMCTS', () => {
  it('قانونی، تکرارپذیر با تکرار ثابت، و بدون نشت اطلاعات است', () => {
    const { ismctsRecommend } = aiMod;
    const a = baseState(301);
    const obs = buildObservable(a.s)!;
    const r1 = ismctsRecommend(obs, { budgetMs: 10, seed: 4242, fixedIterations: 60 });
    const r2 = ismctsRecommend(structuredClone(obs), { budgetMs: 10, seed: 4242, fixedIterations: 60 });
    expect(r1.kind).toBe('ismcts');
    expect(r1.best).not.toBeNull();
    expect(legalFromHand(obs.userHand, obs.leadSuit)).toContain(r1.best!);
    expect(r2.best).toBe(r1.best);
    expect(r1.samples).toBe(60);
    // هر شبیه‌سازی دقیقاً یک حرکت ریشه را تغذیه می‌کند
    const total = r1.options.reduce((acc2, o) => acc2 + o.samples, 0);
    expect(total).toBeLessThanOrEqual(60);
    expect(total).toBeGreaterThan(40);
    // دنیای پنهان متفاوت، نمای یکسان ⟹ خروجی یکسان
    const b = baseState(909);
    b.s.userHand = [...a.s.userHand!];
    const ob = buildObservable(b.s)!;
    const rb = ismctsRecommend(ob, { budgetMs: 10, seed: 4242, fixedIterations: 60 });
    expect(rb.best).toBe(r1.best);
  }, 30000);

  it('کلید سریع و کلید رشته‌ای درختاً معادل‌اند (خروجی یکسان با تکرار ثابت)', () => {
    const { ismctsRecommend, ismctsRecommendLegacy } = aiMod;
    const a = baseState(777);
    const obs = buildObservable(a.s)!;
    const fast = ismctsRecommend(obs, { budgetMs: 10, seed: 99, fixedIterations: 240 });
    const legacy = ismctsRecommendLegacy(structuredClone(obs), { budgetMs: 10, seed: 99, fixedIterations: 240 });
    expect(fast.best).toBe(legacy.best);
    expect(fast.samples).toBe(legacy.samples);
    for (const fo of fast.options) {
      const lo = legacy.options.find((o) => o.cardId === fo.cardId);
      expect(lo).toBeTruthy();
      expect(Math.abs(lo!.matchValue - fo.matchValue)).toBeLessThan(1e-9);
    }
  }, 30000);
});
