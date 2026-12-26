// ─── Council: لایهٔ تجمیع بدون وابستگی به موتورها (pure) ───────────────────
// هر متخصص گزارشی می‌دهد: فهرست کنش‌های قانونی با احتمال برد دور
// (roundWinProb ∈ [0,1]) و هزینهٔ محاسباتی. این لایه هیچ Q-خامی را به‌عنوان
// احتمال میانگین نمی‌گیرد؛ هر متخصص ابتدا در مقیاس خودش به توزیع روی کنش‌ها
// تبدیل می‌شود (softmax روی «پشیمانی» بر حسب احتمال، نه روی مقدار خام).
//
// ضد وابستگی همبسته: متخصصانی که از یک خانوادهٔ الگوریتمی‌اند (مثلاً PIMC و
// Omega که هر دو روی جهان‌های نمونه‌گیری‌شدهٔ مشابه کار می‌کنند) مجموعاً وزن
// «بهترین عضو» خانواده را می‌گیرند و بین خودشان تقسیم می‌شوند. بنابراین تکرار
// یک مدل نمی‌تواند رأی را به‌تنهایی غالب کند.
//
// هیچ importی از موتور ندارد تا قابل تست واحد و قابل استفاده در Worker باشد.

export interface ExpertAction {
  cardId: number;
  /** احتمال برد دور اگر این کارت بازی شود (در مقیاس همان متخصص) */
  roundWinProb: number;
  /** خطای استاندارد تخمینی (اختیاری) */
  se?: number;
}

export interface ExpertReport {
  id: string;
  /** خانوادهٔ الگوریتمی؛ اعضای یک خانواده وزن مشترک دارند */
  family: string;
  /** وزن پیشین (کالیبره‌شده خارج از این تابع) */
  weight: number;
  costMs: number;
  samples?: number;
  /** کنش‌های قانونی این متخصص (فقط کارت‌های موجود در دست) */
  actions: ExpertAction[];
  /** بهترین کنش خود متخصص */
  best: number | null;
}

export type CouncilRule = 'majority' | 'calibrated' | 'rank';

export interface CouncilOptions {
  rule: CouncilRule;
  /** دمای softmax بر حسب احتمال برد (پیش‌فرض ۰٫۰۲ = ۲٪ پشیمانی ≈ ضریب e) */
  temperature: number;
  /** کف احتمال برای کنشی که یک متخصص اصلاً گزارش نکرده */
  minProb: number;
  /** اگر حاشیهٔ بالا-دوم کمتر و توافق کمتر از این باشد، escalate فعال می‌شود */
  escalateMargin: number;
  escalateAgreement: number;
}

export const DEFAULT_COUNCIL_OPTIONS: CouncilOptions = {
  rule: 'calibrated',
  temperature: 0.02,
  minProb: 1e-3,
  escalateMargin: 0.03,
  escalateAgreement: 0.6,
};

export interface CouncilDecision {
  rule: CouncilRule;
  best: number | null;
  /** توزیع نرمال‌شدهٔ امتیاز نهایی، مرتب‌شده نزولی */
  ranking: { cardId: number; score: number }[];
  /** امتیاز نرمال‌شدهٔ کارت برتر (تقریب اطمینان، نه کالیبره‌شدهٔ نهایی) */
  confidence: number;
  margin: number;
  /** سهم وزنی متخصصانی که بهترینشان با انتخاب نهایی یکی است */
  agreement: number;
  /** تعداد مؤثر رأی‌دهندگان پس از وزن خانواده‌ها: (Σw)² / Σw² */
  effectiveVoters: number;
  familyWeights: Record<string, number>;
  escalate: boolean;
  costMs: number;
}

/**
 * وزن هر متخصص پس از ضدِ-همبستگی: هر خانواده مجموعاً وزن بیشینهٔ اعضایش را
 * دارد و بین اعضا به‌طور مساوی تقسیم می‌شود. وزن‌های منفی/ناهنجار صفر می‌شوند.
 */
export function familyAdjustedWeights(reports: ExpertReport[]): Map<string, number> {
  const famMax = new Map<string, number>();
  const famCount = new Map<string, number>();
  for (const r of reports) {
    const w = Number.isFinite(r.weight) && r.weight > 0 ? r.weight : 0;
    famMax.set(r.family, Math.max(famMax.get(r.family) ?? 0, w));
    famCount.set(r.family, (famCount.get(r.family) ?? 0) + 1);
  }
  const out = new Map<string, number>();
  for (const r of reports) {
    const n = famCount.get(r.family) ?? 1;
    out.set(r.id, (famMax.get(r.family) ?? 0) / n);
  }
  return out;
}

function legalCardSet(reports: ExpertReport[]): number[] {
  const set = new Set<number>();
  for (const r of reports) for (const a of r.actions) set.add(a.cardId);
  return [...set].sort((a, b) => a - b);
}

/** توزیع هر متخصص روی کنش‌ها (مجموع ۱). کنش‌های گزارش‌نشده کف `minProb` می‌گیرند. */
export function expertDistribution(r: ExpertReport, cards: number[], opts: CouncilOptions): Map<number, number> {
  const out = new Map<number, number>();
  if (r.actions.length === 0) return out;
  if (opts.rule === 'rank') {
    // رتبه‌بندی: امتیاز Borda خطی روی ترتیب نزولی احتمال
    const ordered = [...r.actions].sort((a, b) => b.roundWinProb - a.roundWinProb || a.cardId - b.cardId);
    const n = ordered.length;
    ordered.forEach((a, i) => out.set(a.cardId, n - i));
    for (const c of cards) if (!out.has(c)) out.set(c, opts.minProb);
    let sum = 0;
    for (const v of out.values()) sum += v;
    for (const [c, v] of out) out.set(c, v / sum);
    return out;
  }
  // softmax روی پشیمانی (بیشینه − احتمال)، در مقیاس احتمال
  let top = -Infinity;
  for (const a of r.actions) if (a.roundWinProb > top) top = a.roundWinProb;
  const T = Math.max(1e-6, opts.temperature);
  const raw = new Map<number, number>();
  let sum = 0;
  for (const a of r.actions) {
    const e = Math.exp(-(top - a.roundWinProb) / T);
    raw.set(a.cardId, e); sum += e;
  }
  for (const c of cards) if (!raw.has(c)) { raw.set(c, opts.minProb); sum += opts.minProb; }
  for (const [c, v] of raw) out.set(c, v / sum);
  return out;
}

/** تابع اصلی تجمیع. همهٔ قانون‌ها از همان ورودی و همان وزن خانواده‌ها استفاده می‌کنند. */
export function aggregateCouncil(reports: ExpertReport[], partial: Partial<CouncilOptions> = {}): CouncilDecision {
  const opts: CouncilOptions = { ...DEFAULT_COUNCIL_OPTIONS, ...partial };
  const costMs = reports.reduce((s, r) => s + (Number.isFinite(r.costMs) ? r.costMs : 0), 0);
  const cards = legalCardSet(reports);
  const fam = familyAdjustedWeights(reports);
  const familyWeights: Record<string, number> = {};
  for (const r of reports) familyWeights[r.family] = fam.get(r.id) ?? 0;
  const active = reports.filter((r) => r.actions.length > 0 && (fam.get(r.id) ?? 0) > 0);
  if (cards.length === 0 || active.length === 0) {
    return {
      rule: opts.rule, best: null, ranking: [], confidence: 0, margin: 0, agreement: 0,
      effectiveVoters: 0, familyWeights, escalate: false, costMs,
    };
  }

  const score = new Map<number, number>(cards.map((c) => [c, 0]));
  const wSum = active.reduce((s, r) => s + (fam.get(r.id) ?? 0), 0);
  for (const r of active) {
    const w = (fam.get(r.id) ?? 0) / wSum;
    if (opts.rule === 'majority') {
      // رأی اکثریت: هر متخصص یک رأی (وزن‌دار با وزن خانواده) به بهترین کنش خودش
      const vote = r.best ?? r.actions.reduce((b, a) => (a.roundWinProb > b.roundWinProb ? a : b)).cardId;
      score.set(vote, (score.get(vote) ?? 0) + w);
    } else {
      const dist = expertDistribution(r, cards, opts);
      for (const [c, p] of dist) score.set(c, (score.get(c) ?? 0) + w * p);
    }
  }

  const total = [...score.values()].reduce((a, b) => a + b, 0) || 1;
  const ranking = [...score.entries()]
    .map(([cardId, s]) => ({ cardId, score: s / total }))
    .sort((a, b) => b.score - a.score || a.cardId - b.cardId);
  const best = ranking[0].cardId;
  const second = ranking[1]?.score ?? 0;
  const confidence = ranking[0].score;
  const margin = confidence - second;

  let agreeW = 0;
  for (const r of active) {
    const vote = r.best ?? r.actions.reduce((b, a) => (a.roundWinProb > b.roundWinProb ? a : b)).cardId;
    if (vote === best) agreeW += (fam.get(r.id) ?? 0) / wSum;
  }
  const sumW2 = active.reduce((s, r) => { const w = (fam.get(r.id) ?? 0) / wSum; return s + w * w; }, 0);
  const effectiveVoters = sumW2 > 0 ? 1 / sumW2 : 0;
  const agreement = agreeW;
  const escalate = active.length > 1 && margin < opts.escalateMargin && agreement < opts.escalateAgreement;

  return {
    rule: opts.rule, best, ranking, confidence, margin, agreement,
    effectiveVoters, familyWeights, escalate, costMs,
  };
}
