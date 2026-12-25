// ─── تحلیل خطاهای تصمیم (یادگیری از اشتباه) ─────────────────────────
// اجرا: npm run analyze-errors -- --matches=6 --budget=50 --snapshots=80
// در هر تصمیم کاندید (PIMC با بودجهٔ معمول) یک snapshot فقط از نمای
// قابل‌مشاهده ذخیره می‌شود؛ بعداً «معلم» با بودجهٔ بالاتر از همان نما
// بهترین گزینه را برآورد می‌کند و فاصلهٔ تصمیم واقعی (regret) و علت
// تقریبی آن (دسته‌بندی مربی / نمونهٔ کم / سوگیری تاکتیکی) ثبت می‌شود.
// هیچ کارت پنهانی وارد تحلیل نمی‌شود.
import { recommendMove, tacticalMove } from '../src/core/ai';
import { playMatch, zooPolicy, type SeatInfo } from '../src/core/simulate';
import { classifyMistake } from '../src/core/coach';
import { cardNameFa } from '../src/core/cards';
import { DEFAULT_RULES, partnerSeat, teamOfSeat } from '../src/core/rules';
import { writeFileSync as wf } from 'node:fs';

interface Snap {
  obs: ReturnType<SeatInfo['buildObservable']>;
  chosen: number;
  candBest: number | null;
  candSamples: number;
  candConfidence: string;
  tacticalCard: number;
}

function main(): void {
  const args = { matches: 6, budget: 50, snapshots: 80, seedBase: 880001 };
  for (const raw of process.argv.slice(2)) {
    const m = raw.match(/^--([^=]+)=(.*)$/);
    if (!m) continue;
    const [, k, v] = m;
    if (k === 'matches') args.matches = Math.max(1, parseInt(v, 10) || 6);
    else if (k === 'budget') args.budget = Math.max(20, parseInt(v, 10) || 50);
    else if (k === 'snapshots') args.snapshots = Math.max(10, parseInt(v, 10) || 80);
    else if (k === 'seed-base') args.seedBase = parseInt(v, 10) || args.seedBase;
  }

  const snaps: Snap[] = [];
  let decisionsTotal = 0;
  for (let mIdx = 0; mIdx < args.matches; mIdx++) {
    for (const candidateTeam of [0, 1]) {
      const seed = (args.seedBase + mIdx * 1009 + candidateTeam * 77) | 0;
      const candidateSeats = new Set([0, 1, 2, 3].filter((s) => teamOfSeat(s, 4) === candidateTeam));
      const policy = (info: SeatInfo): number => {
        const obs = info.buildObservable();
        const rec = recommendMove(obs, { budgetMs: args.budget, seed: (Math.floor(info.rng() * 1e9) | 0), useExactEndgame: true });
        const chosen = rec.best !== null && info.hand.includes(rec.best) ? rec.best : tacticalMove(info.hand, info.ctx);
        decisionsTotal++;
        if (snaps.length < args.snapshots && decisionsTotal % 7 === 0 && rec.options.length >= 2 && rec.best !== null) {
          snaps.push({
            obs, chosen, candBest: rec.best, candSamples: rec.samples,
            candConfidence: rec.confidenceTier, tacticalCard: tacticalMove(info.hand, info.ctx),
          });
        }
        return chosen;
      };
      const opp = zooPolicy('tactical-v3');
      playMatch({
        nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES }, seed, hakimSeat: mIdx % 4,
        policies: [0, 1, 2, 3].map((s) => (candidateSeats.has(s) ? policy : opp)),
        collectDecisionsFor: candidateSeats,
      });
    }
  }

  // داوری معلم روی همان نماها (بودجهٔ بالاتر + بذر جدا)
  const analyzed: Record<string, unknown>[] = [];
  const byCause = new Map<string, number>();
  let regretSum = 0; let regretN = 0; let blunders = 0;
  for (const snap of snaps) {
    const teacher = recommendMove(snap.obs, { budgetMs: 300, seed: 999331, useExactEndgame: true });
    const tBest = teacher.options.find((o) => o.cardId === teacher.best);
    const tChosen = teacher.options.find((o) => o.cardId === snap.chosen);
    const regret = tBest && tChosen ? Math.max(0, tBest.matchValue - tChosen.matchValue) : null;
    let cause = 'minor';
    let kindFa = 'هم‌سطح / اختلاف ناچیز';
    if (regret !== null && regret >= 0.03) {
      regretSum += regret; regretN++;
      if (regret >= 0.08) blunders++;
      if (snap.candConfidence === 'پایین' || snap.candSamples < 40) {
        cause = 'low-samples';
        kindFa = 'نمونه‌گیری کم یا اطمینان پایین در بودجهٔ معمول';
      } else if (snap.chosen === snap.tacticalCard && teacher.best !== snap.chosen) {
        cause = 'tactical-bias';
        kindFa = 'انتخاب تاکتیکی با برآورد عمیق‌تر ناهمخوان شد (سوگیری سیاست پایه/رول‌اوت)';
      } else {
        const cls = classifyMistake({
          chosenCardId: snap.chosen, bestCardId: teacher.best ?? snap.chosen, regret,
          trump: snap.obs.trump, leadSuit: snap.obs.leadSuit, userSeat: snap.obs.userSeat,
          nPlayers: snap.obs.nPlayers, playsBefore: snap.obs.currentPlays,
          confidenceTier: snap.candConfidence, samples: snap.candSamples,
        });
        cause = cls.kind;
        kindFa = cls.labelFa;
      }
    }
    byCause.set(cause, (byCause.get(cause) ?? 0) + 1);
    analyzed.push({
      chosenFa: cardNameFa(snap.chosen),
      teacherBestFa: teacher.best !== null ? cardNameFa(teacher.best) : null,
      candidateBestFa: snap.candBest !== null ? cardNameFa(snap.candBest) : null,
      regret: regret === null ? null : Math.round(regret * 1000) / 1000,
      cause, kindFa,
      candSamples: snap.candSamples, candConfidence: snap.candConfidence,
      partnerSeat: partnerSeat(snap.obs.userSeat, snap.obs.nPlayers),
    });
  }

  const report = {
    generatedAt: new Date().toISOString(),
    args, decisionsTotal, snapshotsAnalyzed: snaps.length,
    meanRegret: regretN ? Math.round((regretSum / regretN) * 1000) / 1000 : null,
    regretKnown: regretN, blunders,
    byCause: Object.fromEntries([...byCause.entries()].sort((a, b) => b[1] - a[1])),
    worst: analyzed.filter((a) => (a.regret as number) >= 0.08).slice(0, 10),
    noteFa: 'Regret نسبت به تخمین معلم با بودجهٔ بالاتر از همان نمای قابل‌مشاهده سنجیده شده است؛ علت‌ها دسته‌بندی تقریبی‌اند نه حکم قطعی، و کارت پنهانی در هیچ مرحله‌ای وارد نشده است.',
  };
  wf('docs/error-analysis.json', JSON.stringify(report, null, 2), 'utf-8');
  console.log(`تصمیم‌ها: ${decisionsTotal} • snapshot تحلیل‌شده: ${snaps.length}`);
  console.log(`میانگین regret (≥۰٫۰۳): ${report.meanRegret} روی ${regretN} تصمیم • اشتباه بزرگ (≥۰٫۰۸): ${blunders}`);
  console.log('علل:', report.byCause);
  console.log('گزارش در docs/error-analysis.json ذخیره شد.');
}

main();
