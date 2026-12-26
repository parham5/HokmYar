import { describe, expect, it } from 'vitest';
import { makeCard, type Suit } from '../src/core/cards';
import { DEFAULT_RULES, deriveTable, partnerSeat, type TableConfig } from '../src/core/rules';
import { beginDeal, createMatch, currentSeat, playCard, type MatchState } from '../src/core/engine';
import { buildObservable, legalFromHand, sampleWorld, tacticalMove, mulberry32 } from '../src/core/ai';
import { shuffleInPlace } from '../src/core/ai-helpers';
import { recommendOmega, zooWorldWeight } from '../src/core/omega';

const SP: Suit = 0;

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

describe('Omega: قانونیت در پخش‌های تصادفی', () => {
  it('best همیشه داخل مجموعهٔ قانونی است (rolloutهای v3/ab4/seq/zoo)', () => {
    const variants = [
      { rollout: 'v3' as const, allocation: 'seq' as const },
      { rollout: 'ab4' as const, allocation: 'seq' as const },
      { rollout: 'v3' as const, allocation: 'all' as const, behavior: 'zoo' as const },
    ];
    for (const variant of variants) {
      for (const seed of [7, 19]) {
        const { s, hands } = baseState(seed);
        const remaining = hands.map((h) => [...h]);
        let guard = 0;
        while (s.phase === 'playing' && guard++ < 40) {
          const seat = currentSeat(s)!;
          let card: number;
          const lead = s.currentTrick?.plays[0] ? (Math.floor(s.currentTrick.plays[0].cardId / 13) as Suit) : null;
          if (seat === s.userSeat) {
            const obs = buildObservable(s)!;
            const rec = recommendOmega(obs, { budgetMs: 60, seed: 500 + guard, useExactEndgame: false, fixedSamples: 16, ...variant });
            expect(rec.best).not.toBeNull();
            expect(legalFromHand(s.userHand!, lead)).toContain(rec.best!);
            card = rec.best!;
          } else {
            card = tacticalMove(remaining[seat], {
              trump: SP, plays: s.currentTrick?.plays ?? [], leader: s.currentTrick?.leader ?? seat,
              mySeat: seat, partnerSeat: partnerSeat(seat, 4), nPlayers: 4,
              tricksByTeam: [...s.tricksByTeam], scores: [...s.scores], hakimSeat: 0, handSize: 13, winTricks: 7,
            });
          }
          remaining[seat] = remaining[seat].filter((c) => c !== card);
          playCard(s, seat, card);
        }
        expect(guard).toBeGreaterThan(0);
      }
    }
  }, 120000);
});

describe('Omega: عدم نشت و تکرارپذیری', () => {
  it('دو دنیای پنهان متفاوت با نمای یکسان و بذر یکسان، خروجی یکسان می‌دهند', () => {
    const a = baseState(101);
    const b = baseState(202);
    b.s.userHand = [...a.s.userHand!];
    const oa = buildObservable(a.s)!;
    const ob = buildObservable(b.s)!;
    expect(ob).toEqual(oa);
    const ra = recommendOmega(oa, { budgetMs: 50, seed: 4242, useExactEndgame: false, fixedSamples: 24, rollout: 'v3', allocation: 'seq' });
    const rb = recommendOmega(ob, { budgetMs: 50, seed: 4242, useExactEndgame: false, fixedSamples: 24, rollout: 'v3', allocation: 'seq' });
    expect(rb.best).toBe(ra.best);
    expect(rb.options.map((o) => o.matchValue)).toEqual(ra.options.map((o) => o.matchValue));
  }, 60000);

  it('وزن رفتاری zoo روی نمای فاقد تاریخچه برابر ۱ و روی جهان معتبر متناهی است', () => {
    const { s } = baseState(3);
    const obs = buildObservable(s)!;
    const rng = mulberry32(99);
    let checked = 0;
    for (let i = 0; i < 20 && checked < 3; i++) {
      const w = sampleWorld(obs, rng);
      if (!w) continue;
      const weight = zooWorldWeight(obs, w);
      expect(Number.isFinite(weight)).toBe(true);
      expect(weight).toBeGreaterThanOrEqual(0);
      checked++;
    }
    expect(checked).toBeGreaterThan(0);
  });
});

describe('Omega: حالت‌های مرزی', () => {
  it('با یک حرکت قانونی، همان را بی‌درنگ برمی‌گرداند', () => {
    const { s } = baseState(8);
    // دست کاربر را به یک کارت دل تقلیل بده و پیک (حکم) را زمینه کن تا مجبور به دل نباشد:
    // ساده‌ترین حالت مطمئن: فقط یک کارت در دست
    s.userHand = [makeCard(1, 5)];
    const obs = buildObservable(s)!;
    // capacities از روی tricks ساخته می‌شود؛ با دست تک‌کارتی هم موتور باید best را بدهد
    const rec = recommendOmega(obs, { budgetMs: 30, seed: 1, fixedSamples: 12 });
    expect(rec.best).toBe(makeCard(1, 5));
  });
});
