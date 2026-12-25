// ─── تست‌های جمعیت حریفان، محیط شبیه‌سازی و موتور v3/PIMC2 ─────────
import { describe, expect, it } from 'vitest';
import { makeCard, type Suit } from '../src/core/cards';
import { DEFAULT_RULES, deriveTable, partnerSeat, type TableConfig } from '../src/core/rules';
import { beginDeal, createMatch, type MatchState } from '../src/core/engine';
import {
  adviseTrumpV2, buildObservable, recommendMoveV2, tacticalMoveV3,
  type PolicyCtx,
} from '../src/core/ai';
import { mulberry32, shuffleInPlace } from '../src/core/ai-helpers';
import { ZOO, type ZooPolicyName } from '../src/core/zoo';
import { playMatch, pimcPolicy, tacticalV3Policy, zooPolicy } from '../src/core/simulate';

const SP: Suit = 0, HE: Suit = 1, DI: Suit = 2, CL: Suit = 3;
const A = 12, K = 11, Q = 10, J = 9, T = 8, N2 = 0, N3 = 1, N4 = 2, N5 = 3;

function baseState(seed = 5): { s: MatchState } {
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
  return { s };
}

function ctx(partial: Partial<PolicyCtx>): PolicyCtx {
  return {
    trump: SP, plays: [], leader: 0, mySeat: 0, partnerSeat: 2, nPlayers: 4,
    tricksByTeam: [0, 0], scores: [0, 0], hakimSeat: 0, handSize: 13, winTricks: 7,
    voidSuits: [[], [], [], []], trumpPlayedCount: 0, totalTrumpCopies: 13,
    ...partial,
  };
}

describe('جمعیت حریفان (zoo): قانونی‌بودن و عدم نشت', () => {
  const names: ZooPolicyName[] = ['tactical-v2', 'tactical-v3', 'conservative', 'aggressive', 'inference', 'probabilistic', 'greedy', 'random'];

  it('در مسابقه‌های کاملِ شبیه‌سازی هیچ حرکت غیرقانونی تولید نمی‌شود', () => {
    for (const cfg of [[4, 1], [6, 1], [3, 1], [4, 2], [8, 1], [5, 1], [3, 2]] as const) {
      const seedCount = cfg[0] >= 8 || cfg[1] >= 2 ? 2 : 3;
      for (let seed = 0; seed < seedCount; seed++) {
        const [nPlayers, nDecks] = cfg;
        const policies = Array.from({ length: nPlayers }, (_, s) => zooPolicy(names[(s + seed) % names.length]));
        const out = playMatch({ nPlayers, nDecks, seed: 31000 + seed * 17 + nPlayers, hakimSeat: seed % nPlayers, policies });
        expect(out.illegalMoves).toBe(0);
        expect(out.winnerTeam).toBeGreaterThanOrEqual(0);
        expect(out.winnerTeam).toBeLessThan(out.scores.length);
        // مسابقه به هدف امتیاز رسیده است (نه سقف تلاش)
        expect(out.scores[out.winnerTeam]).toBeGreaterThanOrEqual(DEFAULT_RULES.targetScore);
      }
    }
  }, 60000);

  it('سیاست‌های قطعی با همان دست و زمینهٔ عمومی، خروجی یکسان می‌دهند (بدون وابستگی به کارت پنهان)', () => {
    const hand = [makeCard(SP, A), makeCard(HE, K), makeCard(HE, 2), makeCard(DI, 5), makeCard(CL, 9)];
    const c = ctx({ plays: [{ seat: 1, cardId: makeCard(HE, Q) }], leader: 1, voidSuits: [[], [], [], [HE]] });
    for (const name of names) {
      const fn = ZOO[name];
      const m1 = fn(hand, c, mulberry32(42));
      const m2 = fn(hand, c, mulberry32(42));
      expect(m2).toBe(m1);
      expect(hand).toContain(m1);
    }
  });

  it('Observable محیط شبیه‌سازی هیچ کارت پنهانی ندارد: معلوم دیگران و حذفی‌ها صفر، دست من = دست خودم', () => {
    const seen: { knownSum: number; discardSum: number; inferredSum: number; mineOk: boolean }[] = [];
    const policy = (info: Parameters<SeatPolicy>[0]) => {
      const obs = info.buildObservable();
      seen.push({
        knownSum: obs.knownOthers.flat().reduce((a, b) => a + b, 0),
        discardSum: obs.discardsKnown.reduce((a, b) => a + b, 0),
        inferredSum: obs.inferredDiscards.reduce((a, b) => a + b, 0),
        mineOk: [...obs.userHand].sort((a, b) => a - b).join(',') === [...info.hand].sort((a, b) => a - b).join(','),
      });
      return tacticalMoveV3(info.hand, info.ctx);
    };
    const out = playMatch({
      nPlayers: 4, nDecks: 1, seed: 777, hakimSeat: 0,
      policies: [policy, zooPolicy('tactical-v2'), policy, zooPolicy('tactical-v2')],
    });
    expect(out.illegalMoves).toBe(0);
    expect(seen.length).toBeGreaterThan(10);
    for (const s of seen) {
      expect(s.knownSum).toBe(0);
      expect(s.discardSum).toBe(0);
      expect(s.inferredSum).toBe(0);
      expect(s.mineOk).toBe(true);
    }
  });
});

describe('سیاست تاکتیکی v3 (پارامترهای تنظیم‌شده)', () => {
  it('روی دستِ در حال بردنِ یار حکم نمی‌زند', () => {
    // یار (صندلی ۲) با شاه دل برنده است؛ من خالی از دل‌ام و حکم دارم، اما یار برنده است
    const hand = [makeCard(SP, A), makeCard(SP, 2), makeCard(CL, N3)];
    const move = tacticalMoveV3(hand, ctx({
      plays: [{ seat: 2, cardId: makeCard(HE, K) }, { seat: 3, cardId: makeCard(HE, Q) }],
      leader: 2, mySeat: 0,
    }));
    expect(Math.floor(move / 13)).not.toBe(SP);
  });

  it('از خالِ بلندِ یارِ خالی از آن خال شروع نمی‌کند', () => {
    const hand = [makeCard(HE, K), makeCard(CL, A), makeCard(CL, N2), makeCard(CL, N3), makeCard(CL, N4)];
    const move = tacticalMoveV3(hand, ctx({ voidSuits: [[], [], [HE], []] }));
    expect(Math.floor(move / 13)).toBe(CL);
  });

  it('با پارامتر تنظیم‌شده روی حکمِ حریف اوورترامپ می‌کند (overtrumpMinBeaters=۱)', () => {
    // زمینه دل؛ حریف حکم ۳ پیک زده و برنده است؛ من دل ندارم، K و A پیک دارم ⟹ ارزان‌ترین برنده K
    const hand = [makeCard(SP, K), makeCard(SP, A), makeCard(CL, N2)];
    const move = tacticalMoveV3(hand, ctx({
      plays: [{ seat: 1, cardId: makeCard(HE, N2) }, { seat: 3, cardId: makeCard(SP, N3) }],
      leader: 1, mySeat: 0,
    }));
    expect(move).toBe(makeCard(SP, K));
  });

  it('در وضعیت must-win-all شروع با آس می‌کند', () => {
    const hand = [makeCard(DI, A), makeCard(CL, N2), makeCard(CL, N3)];
    const move = tacticalMoveV3(hand, ctx({
      tricksByTeam: [0, 2], handSize: 4, winTricks: 3,
    }));
    expect(move).toBe(makeCard(DI, A));
  });

  it('پارامتر سفارشی اثر می‌گذارد: با trumpInMinCount بزرگ، تک‌حکمِ بی‌موقع خرج نمی‌شود', () => {
    const hand = [makeCard(SP, K), makeCard(CL, N2), makeCard(CL, N3)];
    const plays = [{ seat: 1, cardId: makeCard(HE, A) }];
    const move = tacticalMoveV3(hand, ctx({ plays, leader: 1 }), { ...defaultParamsForTest(), trumpInMinCount: 3 });
    expect(Math.floor(move / 13)).not.toBe(SP);
  });
});

import { DEFAULT_V3_PARAMS, type TacticalParams } from '../src/core/ai';
function defaultParamsForTest(): TacticalParams { return DEFAULT_V3_PARAMS; }

describe('PIMC2 و پیشنهاد حکم v2', () => {
  it('PIMC2 با fixedSamples قانونی و با همان بذر تکرارپذیر است', () => {
    const { s } = baseState(21);
    const obs = buildObservable(s)!;
    const r1 = recommendMoveV2(obs, { budgetMs: 40, seed: 4242, fixedSamples: 36, rollout: 'v3' });
    const r2 = recommendMoveV2(obs, { budgetMs: 40, seed: 4242, fixedSamples: 36, rollout: 'v3' });
    expect(r1.best).not.toBeNull();
    expect(obs.userHand).toContain(r1.best!);
    expect(r2.best).toBe(r1.best);
    expect(r1.options.length).toBeGreaterThan(1);
    for (const o of r1.options) {
      expect(o.matchValue).toBeGreaterThanOrEqual(0);
      expect(o.matchValue).toBeLessThanOrEqual(1);
    }
  }, 60000);

  it('adviseTrumpV2 خال معتبر برمی‌گرداند و چهار گزینه دارد', () => {
    const fCards = [makeCard(HE, A), makeCard(HE, K), makeCard(HE, 7), makeCard(DI, 0), makeCard(CL, 2)];
    const advice = adviseTrumpV2({
      fCards, nPlayers: 4, nDecks: 1, handSize: 13, winTricks: 7, hakimSeat: 0, userSeat: 0,
      scores: [0, 0], discardsKnown: new Array(52).fill(0), rules: { ...DEFAULT_RULES },
      budgetMs: 200, seed: 99, dehlokamEligible: false,
    });
    expect(advice.options).toHaveLength(4);
    expect([0, 1, 2, 3]).toContain(advice.best);
    expect(advice.samples).toBeGreaterThan(0);
  }, 60000);
});

describe('محیط شبیه‌سازی: تصمیم‌ها و Brier سیاست PIMC', () => {
  it('تصمیم‌های کاندید ثبت می‌شوند و پیش‌بینی برد دور دارند', () => {
    const times: number[] = [];
    const cand = pimcPolicy({
      budgetMs: 40, variant: 'v2', fixedSamples: 24,
      record: (d) => { times.push(d.elapsedMs); },
    });
    const out = playMatch({
      nPlayers: 4, nDecks: 1, seed: 9090, hakimSeat: 0,
      policies: [cand, zooPolicy('tactical-v3'), cand, zooPolicy('tactical-v3')],
      collectDecisionsFor: new Set([0, 2]),
    });
    expect(out.illegalMoves).toBe(0);
    expect(out.decisions.length).toBeGreaterThan(20);
    expect(times.length).toBeGreaterThan(20);
    const withPred = out.decisions.filter((d) => d.predictedRoundWin !== null);
    expect(withPred.length).toBeGreaterThan(10);
    for (const d of withPred) {
      expect(d.predictedRoundWin!).toBeGreaterThanOrEqual(0);
      expect(d.predictedRoundWin!).toBeLessThanOrEqual(1);
    }
    expect(out.roundResults.length).toBe(out.roundsPlayed);
  }, 120000);

  it('tacticalV3Policy در کارخانهٔ محیط همان حرکت v3 را می‌دهد', () => {
    const p = tacticalV3Policy();
    const hand = [makeCard(HE, A), makeCard(CL, N2)];
    const info = {
      seat: 0, hand, ctx: ctx({}), rng: mulberry32(1), roundAttempt: 0, trickIndex: 0,
      buildObservable: () => { throw new Error('not needed'); },
    };
    expect(p(info)).toBe(tacticalMoveV3(hand, info.ctx));
  });
});

type SeatPolicy = import('../src/core/simulate').SeatPolicy;
