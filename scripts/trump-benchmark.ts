// ─── سنجش انتخاب حکم: هیوریستیک در برابر adviseTrump (v1) و v2 ───────
// اجرا: npm run trump-bench -- --deals=24 --budget=250
// برای هر پخش، هر سه انتخاب‌گر فقط F کارتِ حاکم (و حذفی‌های نامعلوم=صفر)
// را می‌بینند؛ سپس دور با همان دست‌های واقعی و سیاست یکسان (v3) بازی
// می‌شود و دست‌ها/امتیاز تیم حاکم مقایسه می‌شود (جفت‌شده روی همان پخش).
import { adviseTrump, adviseTrumpV2, suitStrengthScore } from '../src/core/ai';
import { dealRound, playRoundWithHands, tacticalV3Policy } from '../src/core/simulate';
import { DEFAULT_RULES, deriveTable, teamOfSeat } from '../src/core/rules';
import type { Suit } from '../src/core/cards';
import { writeFileSync } from 'node:fs';

interface Args { deals: number; budget: number; seedBase: number; out: string }
function parseArgs(): Args {
  const a: Args = { deals: 24, budget: 250, seedBase: 860001, out: 'docs/trump-benchmark.json' };
  for (const raw of process.argv.slice(2)) {
    const m = raw.match(/^--([^=]+)=(.*)$/);
    if (!m) continue;
    const [, k, v] = m;
    if (k === 'deals') a.deals = Math.max(4, parseInt(v, 10) || 24);
    else if (k === 'budget') a.budget = Math.max(50, parseInt(v, 10) || 250);
    else if (k === 'seed-base') a.seedBase = parseInt(v, 10) || a.seedBase;
    else if (k === 'out') a.out = v;
  }
  return a;
}

function main(): void {
  const args = parseArgs();
  const t0 = performance.now();
  const zeros = new Array(52).fill(0);
  const rows: Record<string, unknown>[] = [];
  const agg = new Map<string, { tricks: number; roundWins: number; points: number; n: number; matchBest: number; regretScore: number }>();
  for (const name of ['heuristic', 'advise-v1', 'advise-v2']) agg.set(name, { tricks: 0, roundWins: 0, points: 0, n: 0, matchBest: 0, regretScore: 0 });

  for (let i = 0; i < args.deals; i++) {
    const nPlayers = i % 2 === 0 ? 4 : 6;
    const hakimSeat = i % nPlayers;
    const rules = { ...DEFAULT_RULES };
    const deal = dealRound(nPlayers, 1, rules, (args.seedBase + i * 31337) | 0, hakimSeat);
    const hakimTeam = teamOfSeat(hakimSeat, nPlayers);
    const baseInput = {
      fCards: deal.fCards, nPlayers, nDecks: 1,
      handSize: deal.hands[0].length, winTricks: 7,
      hakimSeat, userSeat: hakimSeat,
      scores: new Array(nPlayers % 2 === 0 ? nPlayers / 2 : nPlayers).fill(0),
      discardsKnown: zeros, rules, seed: 77000 + i, dehlokamEligible: false,
    };
    // حد نصاب واقعی از جدول
    const d = deriveTable({ nPlayers, nDecks: 1, rules });
    baseInput.handSize = d.handSize;
    baseInput.winTricks = d.winTricks;

    let heuristic: Suit = 0; let bs = -Infinity;
    for (const su of [0, 1, 2, 3] as Suit[]) {
      const sc = suitStrengthScore(deal.fCards, su);
      if (sc > bs) { bs = sc; heuristic = su; }
    }
    const choices: Record<string, Suit> = { heuristic };
    const v1 = adviseTrump({ ...baseInput, budgetMs: args.budget });
    choices['advise-v1'] = v1.best;
    const v2 = adviseTrumpV2({ ...baseInput, budgetMs: args.budget });
    choices['advise-v2'] = v2.best;

    const row: Record<string, unknown> = { deal: i, nPlayers, hakimSeat, fCards: deal.fCards.length };
    for (const [name, trump] of Object.entries(choices)) {
      const out = playRoundWithHands({
        nPlayers, nDecks: 1, rules, trump, hakimSeat,
        scores: baseInput.scores, hands: deal.hands,
        policies: Array.from({ length: nPlayers }, () => tacticalV3Policy()),
        matchSeed: args.seedBase + i, roundAttempt: 0,
      });
      const a = agg.get(name)!;
      a.tricks += out.tricksByTeam[hakimTeam];
      a.n++;
      if (out.winningTeam === hakimTeam) { a.roundWins++; a.points += out.points; }
      row[name] = { trump, hakimTricks: out.tricksByTeam[hakimTeam], roundWin: out.winningTeam === hakimTeam, points: out.winningTeam === hakimTeam ? out.points : 0 };
    }
    // اوراکل داور: هر چهار خال با دست‌های واقعی بازی می‌شود تا regret هر انتخاب‌گر سنجیده شود
    let oracleBest = -Infinity; let oracleSuit: Suit = choices.heuristic;
    const suitScores = new Map<Suit, number>();
    for (const su of [0, 1, 2, 3] as Suit[]) {
      const out = playRoundWithHands({
        nPlayers, nDecks: 1, rules, trump: su, hakimSeat,
        scores: baseInput.scores, hands: deal.hands,
        policies: Array.from({ length: nPlayers }, () => tacticalV3Policy()),
        matchSeed: args.seedBase + i, roundAttempt: 0,
      });
      const pts = out.winningTeam === hakimTeam ? out.points : 0;
      const sc = pts * 100 + out.tricksByTeam[hakimTeam];
      suitScores.set(su, sc);
      if (sc > oracleBest) { oracleBest = sc; oracleSuit = su; }
    }
    row.oracle = { trump: oracleSuit, score: oracleBest };
    for (const name of Object.keys(choices)) {
      const sc = suitScores.get(choices[name]) ?? 0;
      agg.get(name)!.regretScore += Math.max(0, oracleBest - sc);
    }
    // برندهٔ جفت‌شده بر اساس امتیاز دور (دست‌ها و سپس امتیاز)
    const scoreOf = (name: string) => {
      const r = row[name] as { hakimTricks: number; points: number };
      return r.points * 100 + r.hakimTricks;
    };
    const bestName = ['heuristic', 'advise-v1', 'advise-v2'].sort((x, y) => scoreOf(y) - scoreOf(x))[0];
    agg.get(bestName)!.matchBest++;
    row.best = bestName;
    rows.push(row);
    console.log(`پخش ${i + 1}/${args.deals} (${nPlayers} نفره): هیوریستیک خال ${choices.heuristic} • v1 خال ${choices['advise-v1']} • v2 خال ${choices['advise-v2']} • بهترین: ${bestName}`);
  }

  const summary: Record<string, unknown> = {};
  for (const [name, a] of agg) {
    summary[name] = {
      played: a.n,
      avgHakimTricks: Math.round((a.tricks / a.n) * 100) / 100,
      roundWinRate: Math.round((a.roundWins / a.n) * 1000) / 1000,
      avgPoints: Math.round((a.points / a.n) * 100) / 100,
      pairedBestCount: a.matchBest,
      avgRegretVsOracleScore: Math.round((a.regretScore / a.n) * 100) / 100,
    };
  }
  const report = {
    generatedAt: new Date().toISOString(), args,
    elapsedMs: Math.round(performance.now() - t0), summary, rows,
    noteFa: 'هر سه انتخاب‌گر فقط F کارت حاکم را دیدند؛ بازی دور با دست‌های واقعی یکسان و سیاست یکسان انجام شد. regret نسبت به اوراکلِ داور است که هر چهار خال را با همان دست‌های واقعی بازی کرده است (اطلاعات کامل فقط برای سنجش نهایی).',
  };
  writeFileSync(args.out, JSON.stringify(report, null, 2), 'utf-8');
  console.log('خلاصه:', summary);
  console.log(`گزارش در ${args.out} ذخیره شد.`);
}

main();
