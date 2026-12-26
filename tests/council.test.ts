import { describe, expect, it } from 'vitest';
import { makeCard, type Suit } from '../src/core/cards';
import { DEFAULT_RULES, deriveTable, type TableConfig } from '../src/core/rules';
import { beginDeal, createMatch, playCard, type MatchState } from '../src/core/engine';
import { buildObservable, legalFromHand, mulberry32 } from '../src/core/ai';
import { shuffleInPlace } from '../src/core/ai-helpers';
import { adjudicatedRecommend, councilRecommend, DEFAULT_COUNCIL_EXPERTS } from '../src/core/council';
import { recommendMove } from '../src/core/ai';

const SP: Suit = 0;

function freshState(seed: number): MatchState {
  const cfg: TableConfig = { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } };
  const d = deriveTable(cfg);
  const pool: number[] = Array.from({ length: 52 }, (_, i) => i);
  shuffleInPlace(pool, mulberry32(seed));
  const hand = pool.slice(0, d.handSize);
  const s = createMatch({ config: cfg, players: [0, 1, 2, 3].map((i) => ({ name: `p${i}` })), userSeat: 0, hakimSeat: 0 });
  beginDeal(s);
  s.trump = SP;
  s.userHand = [...hand];
  s.phase = 'playing';
  return s;
}

describe('council adapters on real observables', () => {
  it('returns a legal best card, one report per usable expert, and PIMC/Omega share a family', () => {
    const s = freshState(11);
    const obs = buildObservable(s)!;
    const legal = legalFromHand(obs.userHand, obs.leadSuit);
    const res = councilRecommend(obs, { budgetMs: 200, seed: 3, fixedSamples: 16, experts: ['pimc', 'omega', 'ismcts'] });
    expect(res.decision.best).not.toBeNull();
    expect(legal).toContain(res.decision.best!);
    expect(res.reports.map((r) => r.id).sort()).toEqual(['ismcts', 'omega', 'pimc']);
    const fam = Object.fromEntries(res.reports.map((r) => [r.id, r.family]));
    expect(fam.pimc).toBe('pimc');
    expect(fam.omega).toBe('pimc');
    expect(fam.ismcts).toBe('ismcts');
    for (const r of res.reports) {
      for (const a of r.actions) expect(legal).toContain(a.cardId);
    }
    const total = res.decision.ranking.reduce((x, y) => x + y.score, 0);
    expect(total).toBeCloseTo(1, 9);
  });

  it('is deterministic under a fixed seed and fixed sample count', () => {
    const s = freshState(23);
    const obs = buildObservable(s)!;
    const opts = { budgetMs: 200, seed: 9, fixedSamples: 16, experts: ['pimc', 'ismcts'] as const };
    const a = councilRecommend(obs, { ...opts, experts: [...opts.experts] });
    const b = councilRecommend(obs, { ...opts, experts: [...opts.experts] });
    expect(a.decision.best).toBe(b.decision.best);
    expect(a.bestByExpert).toEqual(b.bestByExpert);
  });

  it('default expert list covers PIMC, Omega, ISMCTS and neural', () => {
    expect([...DEFAULT_COUNCIL_EXPERTS].sort()).toEqual(['ismcts', 'neural', 'omega', 'pimc']);
  });

  it('neural expert (in-repo int8 policy) produces a legal report', () => {
    const s = freshState(41);
    const obs = buildObservable(s)!;
    const legal = legalFromHand(obs.userHand, obs.leadSuit);
    const res = councilRecommend(obs, { budgetMs: 150, seed: 4, experts: ['neural'] });
    expect(res.reports.length).toBe(1);
    expect(res.reports[0].family).toBe('neural');
    expect(res.decision.best).not.toBeNull();
    expect(legal).toContain(res.decision.best!);
  });

  it('a single legal card short-circuits to that card', () => {
    const s = freshState(5);
    s.userHand = [makeCard(SP, 0)];
    const obs = buildObservable(s)!;
    const res = councilRecommend(obs, { budgetMs: 60, seed: 1, fixedSamples: 12, experts: ['pimc'] });
    expect(res.decision.best).toBe(makeCard(SP, 0));
  });

  it('adjudicator: legal, never escalates with trigger 0, always escalates with trigger 1 when 2+ cards', () => {
    const s0 = freshState(61);
    const obs = buildObservable(s0)!;
    const legal = legalFromHand(obs.userHand, obs.leadSuit);
    const never = adjudicatedRecommend(obs, { budgetMs: 80, seed: 2, fixedSamples: 16, marginTrigger: 0 });
    expect(never.escalated).toBe(false);
    expect(legal).toContain(never.best!);
    const always = adjudicatedRecommend(obs, { budgetMs: 80, seed: 2, fixedSamples: 16, marginTrigger: 1 });
    if (legal.length >= 2) expect(always.escalated).toBe(true);
    expect(legal).toContain(always.best!);
    const pimc = recommendMove(obs, { budgetMs: 80, seed: 2, useExactEndgame: true, fixedSamples: 16 });
    expect(never.pimcBest).toBe(pimc.best);
  });
});
