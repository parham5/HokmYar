// ─── Council: آداپتور متخصصان واقعی روی Observable ────────────────────────
// هر متخصص یک موتور موجود در مخزن است و فقط اطلاعات عمومی (Observable) را
// می‌بیند؛ آداپتورها Recommendation آن را به ExpertReport استاندارد تبدیل
// می‌کنند و تجمیع در council-vote.ts انجام می‌شود.
//
// بودجه: متخصصان روی یک نخ اجرا می‌شوند؛ در حالت latency بودجه بین
// متخصصان فعال تقسیم می‌شود (هزینهٔ کل ≈ بودجه). در حالت fixed هر متخصص
// همان تعداد نمونه را می‌گیرد و هزینهٔ کل گزارش می‌شود (برابری محاسباتی).
import {
  ismctsRecommend, legalFromHand, recommendMove, type Observable, type Recommendation,
} from './ai';
import { neuralAvailable, neuralRecommend } from './neural';
import { recommendOmega } from './omega';
import {
  aggregateCouncil, DEFAULT_COUNCIL_OPTIONS, type CouncilDecision, type CouncilOptions,
  type ExpertAction, type ExpertReport,
} from './council-vote';

export type ExpertId = 'pimc' | 'omega' | 'ismcts' | 'neural';

export interface CouncilRunOptions {
  budgetMs: number;
  seed: number;
  /** اگر تعریف شود، همهٔ متخصصان همین تعداد نمونه/تکرار می‌گیرند (حالت برابر-محاسبه) */
  fixedSamples?: number;
  experts?: ExpertId[];
  /** وزن پیشین هر متخصص (پیش‌فرض ۱). وزن خانواده همچنان ضدِ-همبستگی است. */
  expertWeights?: Partial<Record<ExpertId, number>>;
  vote?: Partial<CouncilOptions>;
}

export interface CouncilResult {
  decision: CouncilDecision;
  reports: ExpertReport[];
  /** کارت برترِ هر متخصص (برای ممیزی توافق) */
  bestByExpert: Record<string, number | null>;
}

/** پیش‌فرض: متخصصان ترکیبی. خانوادهٔ PIMC شامل PIMC و Omega است و وزن مشترک دارد. */
export const DEFAULT_COUNCIL_EXPERTS: ExpertId[] = ['pimc', 'omega', 'ismcts', 'neural'];

const FAMILY: Record<ExpertId, string> = { pimc: 'pimc', omega: 'pimc', ismcts: 'ismcts', neural: 'neural' };

function toReport(id: ExpertId, rec: Recommendation, legal: number[], weight = 1): ExpertReport {
  const legalSet = new Set(legal);
  const actions: ExpertAction[] = rec.options
    .filter((o) => legalSet.has(o.cardId) && Number.isFinite(o.roundWinProb))
    .map((o) => ({
      cardId: o.cardId,
      roundWinProb: Math.min(1, Math.max(0, o.roundWinProb)),
      se: o.samples > 0 ? Math.sqrt(Math.max(1e-9, o.roundWinProb * (1 - o.roundWinProb)) / o.samples) : undefined,
    }));
  const best = rec.best !== null && legalSet.has(rec.best) ? rec.best : null;
  return { id, family: FAMILY[id], weight, costMs: rec.elapsedMs, samples: rec.samples, actions, best };
}

function runExpert(id: ExpertId, o: Observable, budgetMs: number, seed: number, fixedSamples?: number): Recommendation {
  switch (id) {
    case 'pimc':
      return recommendMove(o, { budgetMs, seed, useExactEndgame: true, ...(fixedSamples ? { fixedSamples } : {}) });
    case 'omega':
      return recommendOmega(o, {
        budgetMs, seed, rollout: 'v3', allocation: 'seq', behavior: 'zoo',
        ...(fixedSamples ? { fixedSamples } : {}),
      });
    case 'ismcts':
      return ismctsRecommend(o, { budgetMs, seed, ...(fixedSamples ? { fixedIterations: fixedSamples } : {}) });
    case 'neural':
      if (!neuralAvailable()) throw new Error('neural weights unavailable for council expert');
      return neuralRecommend(o, { budgetMs, seed, powerMode: 'balanced' });
  }
}

/**
 * اجرای شورا: هر متخصص به‌ترتیب اجرا می‌شود، سپس تجمیع. متخصص خطادهنده از
 * شورا حذف می‌شود (گزارش ناقص خطای مخفی تولید نمی‌کند).
 */
export function councilRecommend(o: Observable, opts: CouncilRunOptions): CouncilResult {
  const experts = opts.experts ?? DEFAULT_COUNCIL_EXPERTS;
  const legal = [...new Set(legalFromHand(o.userHand, o.leadSuit))];
  const usable = experts.filter((id) => id !== 'neural' || neuralAvailable());
  const perBudget = Math.max(1, opts.budgetMs / Math.max(1, usable.length));
  const reports: ExpertReport[] = [];
  const bestByExpert: Record<string, number | null> = {};
  for (const id of usable) {
    try {
      const rec = runExpert(id, o, perBudget, opts.seed + reports.length * 7919, opts.fixedSamples);
      const r = toReport(id, rec, legal, opts.expertWeights?.[id] ?? 1);
      reports.push(r);
      bestByExpert[id] = r.best;
    } catch {
      bestByExpert[id] = null;
    }
  }
  const decision = aggregateCouncil(reports, { ...DEFAULT_COUNCIL_OPTIONS, ...opts.vote });
  return { decision, reports, bestByExpert };
}

// ─── Adjudicator: PIMC-anchored، با تشدید جست‌وجو فقط برای تصمیم‌های مناقشه‌برانگیز ───
// دلیل طراحی: شورای رأی‌گیری (بالا) نسبت به PIMC زیان داشت. این آداپتور PIMC را
// مرجع نگه می‌دارد. فقط وقتی حاشیهٔ دو کارت برتر PIMC کمتر از marginTrigger باشد،
// Omega همان کارت‌های مشترک را دوباره برآورد می‌کند و میانگین احتمال‌های برد دور
// (هر دو در یک مقیاس، یعنی کاهش واریانس همان کمیت) تصمیم نهایی است.
// Agreement یا رأی‌گیری در این مسیر استفاده نمی‌شود.
export interface AdjudicatorOptions {
  budgetMs: number;
  seed: number;
  fixedSamples?: number;
  /** اگر حاشیهٔ بالا-دوم PIMC کمتر از این مقدار باشد، تشدید انجام می‌شود */
  marginTrigger: number;
}

export interface AdjudicatorResult {
  best: number | null;
  escalated: boolean;
  pimcBest: number | null;
  costMs: number;
}

export function adjudicatedRecommend(o: Observable, opts: AdjudicatorOptions): AdjudicatorResult {
  const legal = new Set(legalFromHand(o.userHand, o.leadSuit));
  const pimc = recommendMove(o, {
    budgetMs: opts.budgetMs, seed: opts.seed, useExactEndgame: true,
    ...(opts.fixedSamples ? { fixedSamples: opts.fixedSamples } : {}),
  });
  const pimcBest = pimc.best !== null && legal.has(pimc.best) ? pimc.best : null;
  const opts1 = pimc.options.filter((x) => legal.has(x.cardId)).sort((a, b) => b.roundWinProb - a.roundWinProb);
  if (pimcBest === null || opts1.length < 2) {
    return { best: pimcBest, escalated: false, pimcBest, costMs: pimc.elapsedMs };
  }
  const margin = opts1[0].roundWinProb - opts1[1].roundWinProb;
  if (margin >= opts.marginTrigger) {
    return { best: pimcBest, escalated: false, pimcBest, costMs: pimc.elapsedMs };
  }
  const second = recommendOmega(o, {
    budgetMs: opts.budgetMs, seed: opts.seed + 104729, rollout: 'v3', allocation: 'seq', behavior: 'zoo',
    ...(opts.fixedSamples ? { fixedSamples: opts.fixedSamples } : {}),
  });
  const pRW = new Map(pimc.options.map((x) => [x.cardId, x.roundWinProb]));
  const oRW = new Map(second.options.map((x) => [x.cardId, x.roundWinProb]));
  let best = pimcBest;
  let bestVal = -Infinity;
  for (const c of opts1.map((x) => x.cardId)) {
    const b = oRW.get(c);
    if (b === undefined) continue;
    const avg = (pRW.get(c)! + b) / 2;
    if (avg > bestVal) { bestVal = avg; best = c; }
  }
  return { best, escalated: true, pimcBest, costMs: pimc.elapsedMs + second.elapsedMs };
}
