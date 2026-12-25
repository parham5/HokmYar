// ─── تست‌های خاصیت‌محور (Fuzz) موتور قوانین و استنتاج ───────────────
// با بذر ثابت و قابل تکرار، مسابقه‌های کامل تصادفی در پیکربندی‌های گوناگون
// بازی می‌شوند و در هر گام، ناورداهای بنیادین (حفاظت نسخه‌ها، ترتیب نوبت،
// برندهٔ دست، صداقت خالی‌های قطعی و حذفی‌های استنتاجی) بررسی می‌شوند.
import { describe, expect, it } from 'vitest';
import { countCards, type Suit } from '../src/core/cards';
import {
  DEFAULT_RULES, deriveTable, teamOfSeat, trickWinner, validateTableConfig,
  type TableConfig,
} from '../src/core/rules';
import {
  beginDeal, capacities, createMatch, currentSeat, inferredDiscardCounts,
  legalCards, playCard, playsMadeBySeat, startNextRound, voidSuits,
  type MatchState,
} from '../src/core/engine';
import { mulberry32, shuffleInPlace } from '../src/core/ai-helpers';
import { buildObservable, ismctsRecommend, recommendMove } from '../src/core/ai';

function playRandomMatch(cfg: TableConfig, seed: number, onStep?: (s: MatchState, remaining: number[][]) => void): MatchState {
  const rng = mulberry32(seed);
  const d = deriveTable(cfg);
  const s = createMatch({
    config: cfg,
    players: Array.from({ length: cfg.nPlayers }, (_, i) => ({ name: `نفر ${i + 1}` })),
    userSeat: 0,
    hakimSeat: Math.floor(rng() * cfg.nPlayers),
  });
  let rounds = 0;
  while (s.phase !== 'match-ended' && rounds++ < 300) {
    // پخش این دور با بذر مستقل (همان الگوی بنچمارک)
    const roundRng = mulberry32((seed * 1000003 + rounds * 7919) | 0);
    const pool: number[] = [];
    for (let i = 0; i < 52; i++) for (let k = 0; k < cfg.nDecks; k++) pool.push(i);
    shuffleInPlace(pool, roundRng);
    const trump = (Math.floor(roundRng() * 4)) as Suit;
    const dealt = pool.slice(0, cfg.nPlayers * d.handSize);
    const remaining: number[][] = Array.from({ length: cfg.nPlayers }, (_, seat) =>
      dealt.slice(seat * d.handSize, (seat + 1) * d.handSize));
    const actualDiscards = countCards(pool.slice(cfg.nPlayers * d.handSize));

    beginDeal(s);
    // معلوم‌های دور قبل نباید به این دور نشت کنند (خاصیت سراسری)
    expect(s.knownOthers.every((k) => k.every((x) => x === 0))).toBe(true);
    s.trump = trump;
    s.userHand = [...remaining[0]];
    s.phase = 'playing';

    let guard = 0;
    while (s.phase === 'playing' && guard++ < 5000) {
      const seat = currentSeat(s)!;
      const lead = s.currentTrick?.plays[0] ? (Math.floor(s.currentTrick.plays[0].cardId / 13) as Suit) : null;
      const legal = legalCards(remaining[seat], lead);
      expect(legal.length).toBeGreaterThan(0);
      const card = legal[Math.floor(rng() * legal.length)];
      playCard(s, seat, card);
      {
        const idxRm = remaining[seat].indexOf(card);
        if (idxRm >= 0) remaining[seat].splice(idxRm, 1);
      }

      // ناورداها پس از هر حرکت
      const caps = capacities(s);
      const made = playsMadeBySeat(s);
      for (let st = 0; st < cfg.nPlayers; st++) {
        expect(caps[st]).toBe(d.handSize - made[st]);
        expect(remaining[st].length).toBe(caps[st]);
      }
      expect(s.tricksByTeam.reduce((a, b) => a + b, 0)).toBe(s.tricks.length);
      for (const t of s.tricks) {
        expect(t.winnerSeat).toBe(trickWinner(t.plays, trump));
      }
      // صداقت خالی‌های قطعی: هیچ کارت باقی‌مانده‌ای از خال «خالی قطعی» نزد او نیست
      const voids = voidSuits(s);
      for (let st = 0; st < cfg.nPlayers; st++) {
        for (const su of voids[st]) {
          expect(remaining[st].some((c) => Math.floor(c / 13) === su)).toBe(false);
        }
      }
      // حذفی استنتاجی هرگز از حذفی واقعی بیشتر ادعا نمی‌کند
      const inferred = inferredDiscardCounts(s);
      for (let i = 0; i < 52; i++) {
        expect(inferred[i]).toBeLessThanOrEqual(actualDiscards[i]);
        expect(inferred[i]).toBeGreaterThanOrEqual(0);
      }
      onStep?.(s, remaining);
    }
    const phaseAfterRound: string = s.phase;
    if (phaseAfterRound === 'round-ended') startNextRound(s);
  }
  return s;
}

const CONFIGS: [number, number][] = [[3, 1], [4, 1], [5, 1], [6, 1], [8, 1], [4, 2], [3, 2], [7, 3]];

describe('Fuzz مسابقه‌های کامل تصادفی', () => {
  for (const [n, decks] of CONFIGS) {
    it(`${n} نفره × ${decks} دسته: ناورداها در کل مسابقه حفظ می‌شوند`, () => {
      const cfg: TableConfig = { nPlayers: n, nDecks: decks, rules: { ...DEFAULT_RULES } };
      for (const seed of [11, 222, 3333]) {
        const s = playRandomMatch(cfg, seed * 100 + n * 10 + decks);
        expect(s.phase).toBe('match-ended');
        expect(s.matchWinnerTeam).not.toBeNull();
        expect(s.scores[s.matchWinnerTeam!]).toBeGreaterThanOrEqual(cfg.rules.targetScore);
        // فقط یک تیم می‌تواند در لحظهٔ پایان از هدف عبور کرده باشد (امتیاز هر دور یک تیم)
        const over = s.scores.filter((sc) => sc >= cfg.rules.targetScore);
        expect(over).toHaveLength(1);
        expect(s.roundNumber).toBeGreaterThanOrEqual(1);
        expect(teamOfSeat(0, n)).toBeGreaterThanOrEqual(0);
      }
    }, 60000);
  }

  it('پیشنهاد در وضعیت‌های تصادفی میانی همیشه قانونی و تکرارپذیر است (PIMC و ISMCTS)', () => {
    const cfg: TableConfig = { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } };
    let checked = 0;
    playRandomMatch(cfg, 777, (s, remaining) => {
      if (checked >= 3) return;
      if (currentSeat(s) !== s.userSeat || !s.userHand?.length) return;
      const obs = buildObservable(s);
      if (!obs) return;
      const lead = obs.leadSuit;
      const legal = legalCards(s.userHand, lead);
      if (legal.length < 2) return;
      const r1 = recommendMove(obs, { budgetMs: 10, seed: 4242, fixedSamples: 24 });
      const r2 = recommendMove(structuredClone(obs), { budgetMs: 10, seed: 4242, fixedSamples: 24 });
      expect(r1.best).not.toBeNull();
      expect(legal).toContain(r1.best!);
      expect(r2.best).toBe(r1.best);
      const i1 = ismctsRecommend(obs, { budgetMs: 10, seed: 99, fixedIterations: 24 });
      expect(i1.best === null || legal.includes(i1.best)).toBe(true);
      checked++;
      void remaining;
    });
    expect(checked).toBeGreaterThanOrEqual(2);
  }, 60000);
});

describe('Fuzz اعتبارسنجی پیکربندی میز', () => {
  it('خروجی معتبر همیشه ناوردا دارد و نامعتبر همیشه پیام فارسی دارد', () => {
    const rng = mulberry32(2026);
    for (let i = 0; i < 400; i++) {
      const cfg: TableConfig = {
        nPlayers: Math.floor(rng() * 14) - 2,
        nDecks: Math.floor(rng() * 5) - 1,
        rules: {
          ...DEFAULT_RULES,
          targetScore: Math.floor(rng() * 24) - 2,
          initialCount: Math.floor(rng() * 12) - 1,
          winTricksOverride: rng() < 0.5 ? null : Math.floor(rng() * 16) - 1,
        },
      };
      const err = validateTableConfig(cfg);
      if (err === null) {
        const d = deriveTable(cfg);
        expect(d.handSize * cfg.nPlayers + d.discards).toBe(52 * cfg.nDecks);
        expect(d.handSize).toBeGreaterThanOrEqual(1);
        expect(d.winTricks).toBeGreaterThanOrEqual(1);
        expect(d.winTricks).toBeLessThanOrEqual(d.handSize);
        expect(d.initialCount).toBeLessThanOrEqual(d.handSize);
        expect(d.teamCount).toBe(cfg.nPlayers % 2 === 0 ? cfg.nPlayers / 2 : cfg.nPlayers);
      } else {
        expect(typeof err).toBe('string');
        expect(err.length).toBeGreaterThan(5);
      }
    }
  });
});
