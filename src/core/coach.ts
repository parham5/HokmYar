// ─── مربی حکم‌یار: توضیح، دسته‌بندی اشتباه و تمرین ----------
// همهٔ تحلیل‌های این ماژول فقط از اطلاعاتی استفاده می‌کنند که بازیکن
// در همان لحظه مجاز به دانستن آن‌ها بوده است (نمای observable و رخدادهای
// ثبت‌شدهٔ همان لحظه). هیچ‌وقت از کارت‌های پنهانِ واقعی یا آینده استفاده
// نمی‌شود؛ «بهترین حرکت» یعنی بهترین گزینه در تخمینِ لحظهٔ تصمیم ثبت‌شده.
import type { Observable } from './ai';
import { partnerSeat, trickWinner } from './rules';
import type { DecisionReview } from './inference';

const suitOf = (cardId: number): number => Math.floor(cardId / 13);
const rankOf = (cardId: number): number => cardId % 13; // 12 آس … 0 دو

export type MistakeKind =
  | 'overtrump-partner' // بریدن روی دستِ یارِ برنده
  | 'trump-waste' // خرج حکم بی‌جهت
  | 'missed-win' // از دست دادن دستِ برندهٔ ممکن
  | 'waste-strength' // سوزاندن کارت بزرگ بدون سود
  | 'other' // اختلاف تخمینیِ نامشخص
  | 'minor'; // هم‌سطح / اختلاف ناچیز

export interface MistakeContext {
  chosenCardId: number;
  bestCardId: number;
  regret: number;
  trump: number;
  leadSuit: number | null;
  userSeat: number;
  nPlayers: number;
  /** کارت‌های روی زمین پیش از حرکت بازیکن (به ترتیب بازی) */
  playsBefore: { seat: number; cardId: number }[];
  /** اطمینان و حجم نمونهٔ توصیهٔ ثبت‌شده در همان لحظه (برای پرهیز از حکم قطعی روی تخمین ضعیف) */
  confidenceTier?: string;
  samples?: number;
}

export interface MistakeClassification {
  kind: MistakeKind;
  labelFa: string;
  tipFa: string;
}

const KIND_INFO: Record<MistakeKind, { labelFa: string; tipFa: string }> = {
  'overtrump-partner': {
    labelFa: 'بریدن روی دست یار',
    tipFa: 'وقتی یار شما برندهٔ فعلی دست است، حکم زدن معمولاً دستِ خودتان را می‌سوزاند؛ کارت کوچک همان خال بدهید.',
  },
  'trump-waste': {
    labelFa: 'خرج حکم بی‌جهت',
    tipFa: 'حکم را وقتی نگه دارید که دست را واقعاً می‌گیرد؛ روی دستِ برندهٔ غیرحکم، خرج کردنش اغلب هدر است.',
  },
  'missed-win': {
    labelFa: 'از دست دادن دست برنده',
    tipFa: 'وقتی کارتی دارید که همین دست را می‌برد، نگه‌داشتنش برای بعد فقط وقتی ارزش دارد که بردِ دور به آن وابسته نباشد.',
  },
  'waste-strength': {
    labelFa: 'سوزاندن کارت بزرگ',
    tipFa: 'اگر کارت کوچک‌تر هم همان نتیجه را می‌دهد، کارت بزرگ را برای دست‌های بعدی نگه دارید.',
  },
  other: {
    labelFa: 'اختلاف تخمینی',
    tipFa: 'در این موقعیت اختلاف دو گزینه از تخمین نمونه‌ای آمده؛ به برچسب اطمینان و اختلاف عددها نگاه کنید، نه فقط رتبهٔ اول.',
  },
  minor: {
    labelFa: 'گزینهٔ هم‌سطح',
    tipFa: 'اختلاف تخمینی کوچک است؛ هر دو انتخاب دفاع‌پذیرند و این «اشتباه» حساب نمی‌شود.',
  },
};

/** آستانهٔ «اشتباه معنادار» روی مقیاس ارزش مسابقه (واحد درصد ارزش) */
export const BLUNDER_REGRET = 0.08;
export const MISTAKE_REGRET = 0.03;

export function classifyMistake(ctx: MistakeContext): MistakeClassification {
  const kind = (k: MistakeKind): MistakeClassification => ({ kind: k, ...KIND_INFO[k] });
  if (ctx.regret < MISTAKE_REGRET || ctx.chosenCardId === ctx.bestCardId) return kind('minor');
  // تخمین ضعیف (اطمینان پایین یا نمونهٔ کم) نباید «خطای قطعی» با علت مشخص شود؛
  // فقط به‌عنوان اختلاف تخمینی گزارش می‌شود تا بازیکن با برچسب اشتباه گمراه نشود.
  const weakEvidence = ctx.confidenceTier === 'پایین' || (ctx.samples !== undefined && ctx.samples < 40);
  if (weakEvidence) return kind('other');

  const partner = partnerSeat(ctx.userSeat, ctx.nPlayers);
  const winnerBefore = ctx.playsBefore.length
    ? trickWinner(ctx.playsBefore, ctx.trump as never)
    : null;
  const partnerWinning = winnerBefore === partner;

  const chosenSuit = suitOf(ctx.chosenCardId);
  const bestSuit = suitOf(ctx.bestCardId);

  // حکم خرج شد درحالی‌که بهترین گزینه حکم نبود
  if (chosenSuit === ctx.trump && bestSuit !== ctx.trump) {
    return kind(partnerWinning ? 'overtrump-partner' : 'trump-waste');
  }
  // روی دستِ یارِ برنده حکم زده شد (حتی اگر بهترین هم حکم ارزان‌تری بود)
  if (chosenSuit === ctx.trump && partnerWinning && ctx.playsBefore.length) {
    return kind('overtrump-partner');
  }
  // بهترین کارت همین دست را می‌برد ولی انتخاب‌شده نه
  if (ctx.playsBefore.length) {
    const withBest = trickWinner([...ctx.playsBefore, { seat: ctx.userSeat, cardId: ctx.bestCardId }], ctx.trump as never);
    const withChosen = trickWinner([...ctx.playsBefore, { seat: ctx.userSeat, cardId: ctx.chosenCardId }], ctx.trump as never);
    if (withBest === ctx.userSeat && withChosen !== ctx.userSeat) return kind('missed-win');
  }
  // همان خال، کارت بزرگ‌تر از لازم سوزانده شد
  if (chosenSuit === bestSuit && rankOf(ctx.chosenCardId) > rankOf(ctx.bestCardId)) {
    return kind('waste-strength');
  }
  return kind('other');
}

// ─── نکتهٔ استراتژیِ پیش از حرکت (فقط از نمای لحظه‌ای) ──────────────
export interface MomentContext {
  plays: { seat: number; cardId: number }[];
  trump: number;
  userSeat: number;
  nPlayers: number;
  legalCardIds: number[];
  /** خال‌های خالیِ قطعیِ دیگران از نمای بازیکن (voidSuits) — فقط شواهد عمومی */
  voidSuits: number[][];
  leader: number;
}

export function coachTipForMoment(c: MomentContext): string | null {
  if (!c.plays.length) {
    // شروع دست: اگر نفر بعدی از یک خال قطعی خالی است و آن خال نزد ما هست،
    // شروع از همان خال فشار می‌آورد — فقط با خالیِ قطعیِ ثبت‌شده در نمای عمومی.
    const next = (c.userSeat + 1) % c.nPlayers;
    const nextVoids = c.voidSuits[next] ?? [];
    const playableVoid = nextVoids.find((su) => c.legalCardIds.some((id) => suitOf(id) === su));
    if (playableVoid !== undefined) {
      const names = ['پیک', 'دل', 'خشت', 'گشنیز'];
      if (playableVoid === c.trump) {
        return 'نفر بعدی از حکم خالیِ قطعی است؛ شروع با حکم فشار می‌آورد و او فقط می‌تواند کارت فرعی دور بریزد.';
      }
      return `نفر بعدی از ${names[playableVoid]} خالیِ قطعی است؛ شروع از همین خال می‌تواند او را مجبور به خرج حکم کند.`;
    }
    return null;
  }
  const partner = partnerSeat(c.userSeat, c.nPlayers);
  const winnerNow = trickWinner(c.plays, c.trump as never);
  const isLast = c.plays.length === c.nPlayers - 1;
  const hasTrumpLegal = c.legalCardIds.some((id) => suitOf(id) === c.trump);
  const lead = suitOf(c.plays[0].cardId);

  if (winnerNow === partner && !isLast) {
    if (hasTrumpLegal && !c.legalCardIds.some((id) => suitOf(id) === lead)) {
      return 'یار شما فعلاً برندهٔ دست است؛ حکم زدن ممکن است دستِ او را بسوزاند. اگر مجبورید حکم بدهید، ارزان‌ترین را بدهید.';
    }
    // اگر همهٔ کارت‌های زمینه‌اش از کارت یار بزرگ‌ترند، جلو زدن اجباری است و نکتهٔ «کوچک بدهید» گمراه‌کننده می‌شود
    const winCard = c.plays.find((p) => p.seat === winnerNow)?.cardId;
    const followCards = c.legalCardIds.filter((id) => suitOf(id) === lead);
    if (winCard !== undefined && followCards.length > 0
      && suitOf(winCard) === lead
      && followCards.every((id) => rankOf(id) > rankOf(winCard))) {
      return null;
    }
    return 'دست فعلاً دستِ یار است؛ کارت بزرگ ندهید و بگذارید دست را نگه دارد.';
  }
  if (isLast && winnerNow !== null && winnerNow !== c.userSeat) {
    const partnerTeamWinning = false; // نفر آخر: برنده حریف است مگر یار (بالا پوشش داده شد)
    if (!partnerTeamWinning && hasTrumpLegal) {
      return 'آخرین نفرید و برندهٔ فعلی حریف است؛ اگر حکمِ ارزان دست را می‌گیرد، نگه‌داشتنش فقط وقتی می‌ارزد که دستِ بعد قطعی‌تر باشد.';
    }
  }
  return null;
}

// ─── خلاصهٔ تصمیم‌ها و درجهٔ مهارت ──────────────────────────────────
export interface ReviewSummary {
  decisions: number;
  known: number; // پشیمانی معلوم
  meanRegret: number | null;
  blunders: number; // regret >= BLUNDER
  mistakes: number; // regret >= MISTAKE و < BLUNDER
  matchedBest: number; // دقیقاً بهترینِ لحظه
  matchRate: number | null; // سهم matchedBest از known
  blunderRate: number | null;
}

export function summarizeReviews(reviews: DecisionReview[]): ReviewSummary {
  const known = reviews.filter((r) => r.regret !== null);
  const matchedBest = known.filter((r) => r.chosenCardId !== null && r.chosenCardId === r.bestCardId).length;
  const blunders = known.filter((r) => (r.regret ?? 0) >= BLUNDER_REGRET).length;
  const mistakes = known.filter((r) => (r.regret ?? 0) >= MISTAKE_REGRET && (r.regret ?? 0) < BLUNDER_REGRET).length;
  const meanRegret = known.length
    ? known.reduce((a, r) => a + (r.regret ?? 0), 0) / known.length
    : null;
  return {
    decisions: reviews.length,
    known: known.length,
    meanRegret,
    blunders,
    mistakes,
    matchedBest,
    matchRate: known.length ? matchedBest / known.length : null,
    blunderRate: known.length ? blunders / known.length : null,
  };
}

export interface SkillGrade {
  /** امتیاز ۰ تا ۱۰۰ از هم‌سویی با پیشنهادهای لحظه‌ای (نه رتبهٔ مطلق مهارت) */
  score: number | null;
  levelFa: string;
  noteFa: string;
}

/**
 * درجه‌بندی صادقانه: امتیاز از «اختلاف ارزش تخمینی با بهترین گزینهٔ همان لحظه»
 * می‌آید (میانگین پشیمانی و نرخ اشتباه بزرگ). با نمونهٔ کم، درجه «در حال شکل‌گیری»
 * است؛ این عدد مهارت مطلق نیست، فقط هم‌سویی تصمیم‌های ثبت‌شده با مشاور است.
 */
export function skillGrade(s: ReviewSummary): SkillGrade {
  if (s.known < 8 || s.meanRegret === null || s.blunderRate === null) {
    return {
      score: null,
      levelFa: 'در حال شکل‌گیری',
      noteFa: 'هنوز تصمیم ثبت‌شدهٔ کافی (دست‌کم ۸ تصمیم با تحلیل) نداریم؛ درجه پس از چند بازی واقعی‌تر می‌شود.',
    };
  }
  const raw = 100 - s.meanRegret * 320 - s.blunderRate * 55;
  const score = Math.max(0, Math.min(100, Math.round(raw)));
  const levelFa = score >= 85 ? 'خبره' : score >= 70 ? 'باتجربه' : score >= 50 ? 'در حال یادگیری' : 'تازه‌کار';
  return {
    score,
    levelFa,
    noteFa: 'امتیاز از اختلاف ارزشِ تخمینیِ تصمیم‌های شما با بهترین گزینهٔ همان لحظه ساخته می‌شود (میانگین پشیمانی و نرخ اشتباه بزرگ)، نه از برد و باخت نهایی؛ باختن یک دست به‌تنهایی خطا حساب نمی‌شود.',
  };
}

// ─── پروفایل نقاط ضعف ───────────────────────────────────────────────
export interface WeaknessEntry {
  kind: MistakeKind;
  labelFa: string;
  tipFa: string;
  count: number;
}

export function weaknessProfile(classified: { c: MistakeClassification }[]): WeaknessEntry[] {
  const map = new Map<MistakeKind, WeaknessEntry>();
  for (const { c } of classified) {
    if (c.kind === 'minor') continue;
    const e = map.get(c.kind) ?? { kind: c.kind, labelFa: c.labelFa, tipFa: c.tipFa, count: 0 };
    e.count++;
    map.set(c.kind, e);
  }
  return [...map.values()].sort((a, b) => b.count - a.count);
}

// ─── تمرین از موقعیت‌های واقعیِ خود بازیکن ─────────────────────────
export interface DrillPosition {
  id: string;
  at: number;
  /** نمای لحظه‌ایِ تصمیم (بدون هیچ کارت پنهانی) */
  obs: Observable;
  bestCardId: number;
  chosenCardId: number;
  regret: number | null;
  options: { cardId: number; matchValue: number; roundWinProb: number }[];
  explanationFa: string;
  reasonShortFa: string;
  riskFa: string;
  confidenceTier: string;
  samples: number;
  roundNumber: number;
  trickIndex: number;
  attempts: number;
  correct: number;
}

export interface DrillVerdict {
  verdict: 'best' | 'near' | 'wrong';
  labelFa: string;
  regret: number | null;
  explanationFa: string;
}

export function gradeDrill(d: DrillPosition, pickedCardId: number): DrillVerdict {
  const bestOpt = d.options.find((o) => o.cardId === d.bestCardId);
  const pickOpt = d.options.find((o) => o.cardId === pickedCardId);
  const regret = bestOpt && pickOpt ? Math.max(0, bestOpt.matchValue - pickOpt.matchValue) : null;
  if (pickedCardId === d.bestCardId) {
    return { verdict: 'best', labelFa: 'دقیقاً بهترین گزینهٔ همان لحظه', regret: 0, explanationFa: d.explanationFa };
  }
  if (regret !== null && regret <= MISTAKE_REGRET) {
    return { verdict: 'near', labelFa: 'هم‌سطح بهترین (اختلاف تخمینی ناچیز)', regret, explanationFa: d.explanationFa };
  }
  const weak = d.confidenceTier === 'پایین' || d.samples < 40;
  return {
    verdict: 'wrong',
    labelFa: regret !== null
      ? `${weak ? 'با نمونهٔ کم/اطمینان پایین، ' : ''}اختلاف تخمینی با بهترین گزینه: حدود ${Math.round(regret * 100)} واحد درصد`
      : 'این کارت در گزینه‌های برترِ لحظهٔ تصمیم نبوده است.',
    regret,
    explanationFa: d.explanationFa,
  };
}

/** کم‌شناخته‌ترین دسته‌بندی برای نمایش در گزارش پیشرفت */
export function topWeaknessLabel(profile: WeaknessEntry[]): string | null {
  return profile.length ? profile[0].labelFa : null;
}

/** آیا این موقعیت تمرین‌پذیر است؟ (بهترین مشخص و دست‌کم دو گزینهٔ قانونی) */
export function isTrainable(d: DrillPosition): boolean {
  return d.bestCardId !== null && d.options.length >= 2 && d.obs.userHand.length > 0;
}
