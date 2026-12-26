import { describe, expect, it } from 'vitest';
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import type { Observable } from '../src/core/ai';
import { decodeDHWeights, encodeDHFeatures, dhForward } from '../src/core/deephokm';

interface GoldenCase {
  actorSeat: number;
  trumpHY: number;
  userHandHY: number[];
  playedCountsHY: number[];
  historyHY: { seat: number; cardId: number }[];
  currentPlaysHY: { seat: number; cardId: number }[];
  voidSuitsHY: number[][];
  tricksByTeamHY: number[];
  scoresHY: number[];
  capacitiesHY: number[];
  leaderHY: number;
  planes: number[];
  scalars: number[];
  values: number[];
}

const goldenPath = join(process.cwd(), 'training/bridge/deephokm-golden.json');

function observableFromGolden(c: GoldenCase): Observable {
  const hist = c.historyHY.map((h) => ({
    seat: h.seat, cardId: h.cardId,
    leader: c.historyHY.length ? c.historyHY[Math.floor(c.historyHY.indexOf(h) / 4) * 4].seat : c.actorSeat,
    trickIndex: Math.floor(c.historyHY.indexOf(h) / 4),
    playsBefore: [] as { seat: number; cardId: number }[],
  }));
  // playsBefore/leader در کدگذار DH استفاده نمی‌شوند؛ trickWinners از طول تاریخچهٔ کامل می‌آید.
  const completedTricks = Math.floor(c.historyHY.length / 4);
  return {
    nPlayers: 4, nDecks: 1, handSize: 13, winTricks: 7, teamCount: 2,
    userSeat: c.actorSeat, hakimSeat: 0, trump: c.trumpHY as Observable['trump'],
    scores: [...c.scoresHY], tricksByTeam: [...c.tricksByTeamHY],
    rules: undefined as unknown as Observable['rules'],
    leader: c.leaderHY,
    leadSuit: c.currentPlaysHY.length ? (Math.floor(c.currentPlaysHY[0].cardId / 13) as Observable['trump']) : null,
    currentPlays: c.currentPlaysHY.map((p) => ({ ...p })),
    tricksPlayed: completedTricks,
    userHand: [...c.userHandHY],
    knownOthers: Array.from({ length: 4 }, () => new Array(52).fill(0)),
    discardsKnown: new Array(52).fill(0),
    inferredDiscards: new Array(52).fill(0),
    voidSuits: c.voidSuitsHY.map((v) => [...v]) as unknown as Observable['voidSuits'],
    capacities: [...c.capacitiesHY],
    playedCounts: [...c.playedCountsHY],
    history: hist,
    trickWinners: new Array(completedTricks).fill(0),
  } as Observable;
}

describe('DeepHokm: parity کدگذاری ویژگی با بردار طلایی پایتون', () => {
  it('planes و scalars دقیقاً بازتولید می‌شوند (۸ موقعیت تصادفی قانونی)', () => {
    expect(existsSync(goldenPath)).toBe(true);
    const doc = JSON.parse(readFileSync(goldenPath, 'utf8')) as { cases: GoldenCase[] };
    expect(doc.cases.length).toBeGreaterThanOrEqual(4);
    for (const c of doc.cases) {
      const obs = observableFromGolden(c);
      const { planes, scalars } = encodeDHFeatures(obs);
      expect(planes.length).toBe(c.planes.length);
      let maxDiff = 0;
      for (let i = 0; i < planes.length; i++) maxDiff = Math.max(maxDiff, Math.abs(planes[i] - c.planes[i]));
      expect(maxDiff).toBeLessThanOrEqual(1e-6);
      for (let i = 0; i < scalars.length; i++) expect(Math.abs(scalars[i] - c.scalars[i])).toBeLessThanOrEqual(1e-6);
    }
  });
});

describe('DeepHokm: parity forward (فقط وقتی وزن خارجی موجود است)', () => {
  it('Qهای TS با NumpyQNet روی موقعیت طلایی یکسان‌اند؛ وگرنه skip معنادار ثبت می‌شود', () => {
    const wPath = process.env.DH_WEIGHTS_JSON || '/tmp/qhybrid_k6144.json';
    if (!existsSync(wPath)) {
      // وزن‌ها عمداً در گیت نیستند؛ این تست در CI بدون فایل خارجی skip می‌شود.
      expect(true).toBe(true);
      return;
    }
    const doc = JSON.parse(readFileSync(goldenPath, 'utf8')) as { cases: GoldenCase[] };
    const raw = JSON.parse(readFileSync(wPath, 'utf8')) as Record<string, number[]>;
    const weights = decodeDHWeights(raw);
    const c = doc.cases[0];
    const obs = observableFromGolden(c);
    const { planes, scalars } = encodeDHFeatures(obs);
    const values = dhForward(weights, planes, scalars);
    let maxDiff = 0;
    for (let i = 0; i < 56; i++) maxDiff = Math.max(maxDiff, Math.abs(values[i] - c.values[i]));
    expect(maxDiff).toBeLessThan(2e-3);
  });
});

