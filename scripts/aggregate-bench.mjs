// ─── تجمیع تکه‌های کمپین سنجش (docs/bench-chunks/*.json) ─────────────
// گروه‌بندی بر اساس (بودجه، پیکربندی، سیاست) و محاسبهٔ نرخ برد با فاصلهٔ اطمینان ویلسون ۹۵٪.
// اجرا: node scripts/aggregate-bench.mjs  →  جدول چاپ + docs/bench-campaign-summary.json
import { readdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const DIR = 'docs/bench-chunks';
const files = existsSync(DIR) ? readdirSync(DIR).filter((f) => f.endsWith('.json')).sort() : [];
const groups = new Map(); // key → {budget, config, candidate, wins, games, rounds, roundsWon, illegals, chunks}

for (const f of files) {
  let d;
  try { d = JSON.parse(readFileSync(join(DIR, f), 'utf8')); } catch { continue; }
  const budget = d.args?.budgetMs;
  for (const [config, cands] of Object.entries(d.configs ?? {})) {
    for (const [candidate, s] of Object.entries(cands)) {
      const key = `${budget}|${config}|${candidate}`;
      const g = groups.get(key) ?? { budget, config, candidate, wins: 0, games: 0, roundWins: 0, rounds: 0, illegals: 0, chunks: 0 };
      g.wins += s.candidateMatchWins ?? 0;
      g.games += s.matchesPlayed ?? 0;
      g.roundWins += Math.round((s.candidateRoundWinRate ?? 0) * (s.roundsPlayed ?? 0));
      g.rounds += s.roundsPlayed ?? 0;
      g.illegals += s.illegalMoves ?? 0;
      g.chunks += 1;
      groups.set(key, g);
    }
  }
}

function wilson(wins, n, z = 1.959964) {
  if (!n) return [0, 0];
  const p = wins / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z / denom) * Math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n);
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

const rows = [...groups.values()].sort((a, b) =>
  a.budget - b.budget || a.config.localeCompare(b.config) || a.candidate.localeCompare(b.candidate));
for (const g of rows) {
  const [lo, hi] = wilson(g.wins, g.games);
  g.winRate = g.games ? +(g.wins / g.games).toFixed(4) : 0;
  g.ci95 = [+lo.toFixed(3), +hi.toFixed(3)];
  g.roundWinRate = g.rounds ? +(g.roundWins / g.rounds).toFixed(4) : 0;
}
console.log(`تکه‌های خوانده‌شده: ${files.length}`);
console.log('بودجه | پیکربندی | سیاست | برد/کل | نرخ برد | CI95 | برد دور | خطای قانونی | تکه‌ها');
for (const g of rows) {
  console.log(`${g.budget}ms | ${g.config} | ${g.candidate} | ${g.wins}/${g.games} | ${(g.winRate * 100).toFixed(1)}% | [${g.ci95.join(', ')}] | ${(g.roundWinRate * 100).toFixed(1)}% | ${g.illegals} | ${g.chunks}`);
}
writeFileSync('docs/bench-campaign-summary.json', JSON.stringify({ generatedAt: new Date().toISOString(), chunks: files.length, rows }, null, 2));
console.log('خلاصه در docs/bench-campaign-summary.json ذخیره شد.');
