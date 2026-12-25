import { describe, expect, it } from 'vitest';
import {
  classifyMistake, coachTipForMoment, gradeDrill, skillGrade, summarizeReviews,
  weaknessProfile, type DrillPosition,
} from '../src/core/coach';
import type { DecisionReview } from '../src/core/inference';

// کد کارت: خال*۱۳+رتبه (۱۲ آس … ۰ دو) — خال‌ها: ۰ پیک، ۱ دل، ۲ خشت، ۳ گشنیز
const C = (suit: number, rank: number): number => suit * 13 + rank;

describe('classifyMistake', () => {
  it('حکم خرج‌شده روی دست برندهٔ غیرحکم = هدر دادن حکم', () => {
    const r = classifyMistake({
      chosenCardId: C(0, 6), bestCardId: C(1, 3), regret: 0.12, trump: 0, leadSuit: 1,
      userSeat: 0, nPlayers: 4, playsBefore: [{ seat: 3, cardId: C(1, 10) }],
    });
    expect(r.kind).toBe('trump-waste');
  });

  it('حکم روی دست یارِ برنده = بریدن روی دست یار', () => {
    // یار صندلی ۲ است (۴ نفره، روبه‌رو) و آس دل زده؛ کاربر حکم پیکِ کوچک داده
    const r = classifyMistake({
      chosenCardId: C(0, 4), bestCardId: C(1, 2), regret: 0.15, trump: 0, leadSuit: 1,
      userSeat: 0, nPlayers: 4, playsBefore: [{ seat: 2, cardId: C(1, 12) }, { seat: 3, cardId: C(1, 9) }],
    });
    expect(r.kind).toBe('overtrump-partner');
  });

  it('ندادن کارت برنده = از دست دادن دست برنده', () => {
    // زمینه دل است، حریف با K برده؛ بهترین A دل بود ولی ۶ دل داده شده
    const r = classifyMistake({
      chosenCardId: C(1, 4), bestCardId: C(1, 12), regret: 0.1, trump: 0, leadSuit: 1,
      userSeat: 1, nPlayers: 4, playsBefore: [{ seat: 0, cardId: C(1, 11) }],
    });
    expect(r.kind).toBe('missed-win');
  });

  it('اختلاف کوچک هم‌سطح است نه اشتباه', () => {
    const r = classifyMistake({
      chosenCardId: C(0, 6), bestCardId: C(1, 3), regret: 0.01, trump: 0, leadSuit: 1,
      userSeat: 0, nPlayers: 4, playsBefore: [],
    });
    expect(r.kind).toBe('minor');
  });
});

describe('coachTipForMoment', () => {
  it('یار برنده و نوبت کاربر: هشدار بریدن روی دست یار', () => {
    const tip = coachTipForMoment({
      plays: [{ seat: 2, cardId: C(1, 12) }],
      trump: 0, userSeat: 0, nPlayers: 4,
      legalCardIds: [C(1, 8), C(0, 5)],
      voidSuits: [[], [], [], []], leader: 2,
    });
    expect(tip).toContain('یار');
  });

  it('شروع دست با حریفِ خالیِ قطعی از یک خال: پیشنهاد شروع از همان خال', () => {
    const tip = coachTipForMoment({
      plays: [], trump: 0, userSeat: 0, nPlayers: 4,
      legalCardIds: [C(2, 10), C(1, 10)],
      voidSuits: [[], [2], [], []], leader: 0,
    });
    expect(tip).toContain('خشت');
  });
});

describe('summarizeReviews / skillGrade', () => {
  const rev = (regret: number | null, chosen = 5, best = 6): DecisionReview => ({
    roundNumber: 1, trickIndex: 0, chosenCardId: chosen, bestCardId: best,
    regret, bestMatchValue: 0.6, samples: 100, confidence: 'متوسط',
  });

  it('خلاصه و درجه با نمونهٔ کافی', () => {
    const reviews = [...Array(9).fill(rev(0)), rev(0.2)];
    const s = summarizeReviews(reviews);
    expect(s.known).toBe(10);
    expect(s.blunders).toBe(1);
    const g = skillGrade(s);
    expect(g.score).not.toBeNull();
    expect(['خبره', 'باتجربه']).toContain(g.levelFa);
  });

  it('با نمونهٔ کم درجه شکل‌نگرفته است', () => {
    const g = skillGrade(summarizeReviews([rev(0), rev(0.1)]));
    expect(g.score).toBeNull();
    expect(g.levelFa).toBe('در حال شکل‌گیری');
  });
});

describe('gradeDrill / weaknessProfile', () => {
  const drill = {
    id: 'd1', at: 1, bestCardId: C(1, 12), chosenCardId: C(1, 3), regret: 0.1,
    options: [
      { cardId: C(1, 12), matchValue: 0.7, roundWinProb: 0.8 },
      { cardId: C(1, 11), matchValue: 0.69, roundWinProb: 0.75 },
      { cardId: C(1, 3), matchValue: 0.55, roundWinProb: 0.4 },
    ],
    explanationFa: 'توضیح آزمایشی', reasonShortFa: '', riskFa: '',
    confidenceTier: 'متوسط', samples: 50, roundNumber: 1, trickIndex: 0,
    attempts: 0, correct: 0,
    obs: { userHand: [C(1, 12), C(1, 11), C(1, 3)] },
  } as unknown as DrillPosition;

  it('بهترین / هم‌سطح / اشتباه', () => {
    expect(gradeDrill(drill, C(1, 12)).verdict).toBe('best');
    expect(gradeDrill(drill, C(1, 11)).verdict).toBe('near');
    expect(gradeDrill(drill, C(1, 3)).verdict).toBe('wrong');
  });

  it('پروفایل ضعف قوی‌ترین دسته را اول می‌آورد', () => {
    const p = weaknessProfile([
      { c: classifyMistake({ chosenCardId: C(0, 6), bestCardId: C(1, 3), regret: 0.12, trump: 0, leadSuit: 1, userSeat: 0, nPlayers: 4, playsBefore: [{ seat: 3, cardId: C(1, 10) }] }) },
      { c: classifyMistake({ chosenCardId: C(0, 5), bestCardId: C(1, 2), regret: 0.01, trump: 0, leadSuit: 1, userSeat: 0, nPlayers: 4, playsBefore: [] }) },
    ]);
    expect(p[0].kind).toBe('trump-waste');
    expect(p[0].count).toBe(1);
  });
});

describe('ممیزی مربی: تخمین ضعیف حکم قطعی نمی‌شود', () => {
  it('با اطمینان پایین، دستهٔ مشخص (هدر حکم) داده نمی‌شود', () => {
    const r = classifyMistake({
      chosenCardId: C(0, 6), bestCardId: C(1, 3), regret: 0.12, trump: 0, leadSuit: 1,
      userSeat: 0, nPlayers: 4, playsBefore: [{ seat: 3, cardId: C(1, 10) }],
      confidenceTier: 'پایین', samples: 12,
    });
    expect(r.kind).toBe('other');
  });

  it('با نمونهٔ کم هم دستهٔ قطعی داده نمی‌شود', () => {
    const r = classifyMistake({
      chosenCardId: C(0, 6), bestCardId: C(1, 3), regret: 0.12, trump: 0, leadSuit: 1,
      userSeat: 0, nPlayers: 4, playsBefore: [{ seat: 3, cardId: C(1, 10) }],
      confidenceTier: 'متوسط', samples: 20,
    });
    expect(r.kind).toBe('other');
  });

  it('وقتی همهٔ کارت‌های زمینه از یار بزرگ‌ترند، نکتهٔ «کوچک بدهید» داده نمی‌شود', () => {
    // یار با ۸ دل برنده است و کاربر فقط ۱۰/9 دل دارد (هر دو از ۸ بزرگ‌تر)
    const tip = coachTipForMoment({
      plays: [{ seat: 2, cardId: C(1, 6) }, { seat: 3, cardId: C(1, 2) }],
      trump: 0, userSeat: 0, nPlayers: 4,
      legalCardIds: [C(1, 8), C(1, 7)],
      voidSuits: [[], [], [], []], leader: 2,
    });
    expect(tip).toBeNull();
  });

  it('شروع با حکم وقتی نفر بعدی از حکم خالی است، متن درست می‌گیرد', () => {
    const tip = coachTipForMoment({
      plays: [], trump: 0, userSeat: 0, nPlayers: 4,
      legalCardIds: [C(0, 10), C(1, 10)],
      voidSuits: [[], [0], [], []], leader: 0,
    });
    expect(tip).toContain('حکم خالیِ قطعی');
    expect(tip).not.toContain('خرج حکم');
  });
});
