// ─── مربی حکم‌یار: درجهٔ مهارت، نقاط ضعف، پیشرفت، تمرین موقعیت‌ها ──
// همهٔ عددها از تصمیم‌های ثبت‌شده در همان لحظه می‌آیند (رخدادهای
// recommendation-shown)؛ هیچ اطلاعات آینده یا کارت پنهانی وارد تحلیل نمی‌شود.
import { cardNameFa, type Suit } from './core/cards';
import { legalCards, type MatchState } from './core/engine';
import { analyzeDecisions, type DecisionReview } from './core/inference';
import {
  classifyMistake, gradeDrill, isTrainable, skillGrade, summarizeReviews,
  weaknessProfile, BLUNDER_REGRET, type DrillPosition, type MistakeClassification,
} from './core/coach';
import {
  App, AppDrills, cardHTML, esc, fa, openModal, pct, recordDrillAttempt, suitName, suitSymbol,
} from './ui-common';

interface ClassifiedReview { review: DecisionReview; cls: MistakeClassification }

function classifyReview(r: DecisionReview, m: MatchState): ClassifiedReview | null {
  if (r.chosenCardId === null || r.bestCardId === null || r.regret === null || m.trump === null) return null;
  let playsBefore: { seat: number; cardId: number }[] = [];
  if (r.roundNumber === m.roundNumber) {
    const trick = m.tricks[r.trickIndex];
    if (trick) {
      const idx = trick.plays.findIndex((p) => p.seat === m.userSeat);
      if (idx > 0) playsBefore = trick.plays.slice(0, idx).map((p) => ({ seat: p.seat, cardId: p.cardId }));
    }
  }
  return {
    review: r,
    cls: classifyMistake({
      chosenCardId: r.chosenCardId, bestCardId: r.bestCardId, regret: r.regret,
      trump: m.trump, leadSuit: playsBefore.length ? Math.floor(playsBefore[0].cardId / 13) : null,
      userSeat: m.userSeat, nPlayers: m.config.nPlayers, playsBefore,
      confidenceTier: r.confidence, samples: r.samples,
    }),
  };
}

interface MatchProgress { at: number; label: string; known: number; meanRegret: number | null; blunders: number }

function progressOf(state: MatchState, at: number, label: string): MatchProgress {
  const s = summarizeReviews(analyzeDecisions(state.events, state.userSeat));
  return { at, label, known: s.known, meanRegret: s.meanRegret, blunders: s.blunders };
}

export function renderCoach(el: HTMLElement): void {
  const currentReviews = App.match ? analyzeDecisions(App.match.events, App.match.userSeat) : [];
  const archivedReviews = App.archive.flatMap((a) => analyzeDecisions(a.state.events, a.state.userSeat));
  const allReviews = [...currentReviews, ...archivedReviews];
  const summary = summarizeReviews(allReviews);
  const grade = skillGrade(summary);

  const classified: ClassifiedReview[] = [];
  if (App.match) {
    for (const r of currentReviews) {
      const c = classifyReview(r, App.match);
      if (c) classified.push(c);
    }
  }
  const profile = weaknessProfile(classified.map((x) => ({ c: x.cls })));

  const series: MatchProgress[] = [
    ...App.archive.map((a) => progressOf(a.state, a.at, a.tableName)),
    ...(App.match ? [progressOf(App.match, Date.now(), `${App.match.tableName} (جاری)`)] : []),
  ].filter((p) => p.known > 0).sort((a, b) => a.at - b.at);

  const drills = AppDrills.list;

  el.innerHTML = `
    <h2 style="margin-top:2px">مربی حکم‌یار</h2>
    <p class="muted" style="font-size:13px">مربی فقط از همان اطلاعاتی استفاده می‌کند که شما در لحظهٔ تصمیم داشته‌اید؛ «بهترین حرکت» یعنی بهترین گزینه در تخمینِ ثبت‌شدهٔ همان لحظه، نه دانستنِ آینده. باختن یک دست به‌تنهایی اشتباه نیست.</p>

    <div class="card-panel coach-hero">
      <div class="coach-grade">
        <div class="coach-grade-score">${grade.score !== null ? fa(grade.score) : '—'}</div>
        <div>
          <div style="font-weight:900;font-size:20px">${esc(grade.levelFa)}</div>
          <p class="muted" style="margin:4px 0;font-size:13px">${esc(grade.noteFa)}</p>
        </div>
      </div>
      ${grade.score !== null ? `<div class="prob-bar" role="img" aria-label="امتیاز هم‌سویی ${fa(grade.score)} از ۱۰۰"><i style="width:${grade.score}%"></i></div>` : ''}
      <div class="legend" style="margin-top:8px">
        <span class="chip">تصمیم تحلیل‌شده: <b>${fa(summary.known)}</b></span>
        <span class="chip">هم‌سو با بهترین لحظه: <b>${summary.matchRate !== null ? pct(summary.matchRate) : '—'}</b></span>
        <span class="chip">اشتباه بزرگ: <b>${fa(summary.blunders)}</b></span>
        <span class="chip">میانگین اختلاف تخمینی: <b>${summary.meanRegret !== null ? `${fa(Math.round(summary.meanRegret * 100))} واحد درصد` : '—'}</b></span>
      </div>
    </div>

    <div class="card-panel">
      <h3 style="margin-top:0">نقاط ضعفِ پرتکرار</h3>
      ${profile.length ? profile.map((w) => `
        <div class="switch-row">
          <div><b>${esc(w.labelFa)}</b> <span class="chip estimate">${fa(w.count)} بار</span>
            <div class="desc">${esc(w.tipFa)}</div></div>
        </div>`).join('')
        : `<p class="muted" style="font-size:14px">${summary.known ? 'در بازی فعلی الگوی ضعفِ معناداری (اختلاف بزرگ از پیشنهاد لحظه) دیده نشد؛ اگر اختلاف کوچک باشد «اشتباه» حساب نمی‌شود.' : 'هنوز تصمیمی با تحلیل ثبت نشده است. در میز زنده با تحلیل روشن بازی کنید تا نقاط ضعف از تصمیم‌های واقعی شما ساخته شود.'}</p>`}
      ${classified.length && profile.length ? `<p class="muted" style="font-size:12px">فقط تصمیم‌های همین بازی جاری دسته‌بندی موقعیتی می‌شوند؛ بازی‌های بایگانی‌شده در درجه و روند پیشرفت حساب می‌شوند.</p>` : ''}
    </div>

    <div class="card-panel">
      <h3 style="margin-top:0">روند پیشرفت در بازی‌های گذشته</h3>
      ${series.length ? series.map((p) => `
        <div class="switch-row">
          <div><b>${esc(p.label)}</b><div class="desc">${fa(new Date(p.at).toLocaleDateString('fa-IR'))} • ${fa(p.known)} تصمیم</div></div>
          <span class="chip">میانگین اختلاف ${p.meanRegret !== null ? `${fa(Math.round(p.meanRegret * 100))}٪` : '—'} • اشتباه بزرگ ${fa(p.blunders)}</span>
        </div>`).join('')
        : '<p class="muted" style="font-size:14px">با تمام‌شدن هر بازی و بایگانی آن، روند پیشرفت اینجا ساخته می‌شود.</p>'}
    </div>

    <div class="card-panel">
      <h3 style="margin-top:0">تمرین از موقعیت‌های واقعی شما</h3>
      <p class="muted" style="font-size:13px">هر حرکتِ شما با تحلیل روشن، موقعیتش (فقط نمای همان لحظه) برای تمرین ذخیره می‌شود. در تمرین کارت انتخاب می‌کنید و مربی می‌گوید نسبت به گزینهٔ برترِ همان لحظه چقدر فاصله داشتید.</p>
      ${drills.length ? drills.map((d) => `
        <div class="switch-row">
          <div>دور ${fa(d.roundNumber)}، دست ${fa(d.trickIndex + 1)}: شما <b>${esc(cardNameFa(d.chosenCardId))}</b> زدید
            <div class="desc">پیشنهاد همان لحظه: ${esc(cardNameFa(d.bestCardId))} • تلاش تمرینی: ${fa(d.correct)} درست از ${fa(d.attempts)}</div></div>
          <span class="btn-row" style="flex:none">
            ${d.regret !== null && d.regret >= BLUNDER_REGRET ? '<span class="chip estimate">اشتباه بزرگ</span>' : ''}
            <button class="btn" data-action="drill-open" data-id="${esc(d.id)}">تمرین</button>
          </span>
        </div>`).join('')
        : '<p class="muted" style="font-size:14px">هنوز موقعیتی ذخیره نشده است؛ در بازی بعدی با تحلیل روشن، موقعیت‌های تصمیم‌دار خودکار اینجا جمع می‌شوند.</p>'}
    </div>

    <button class="btn primary" data-action="nav" data-target="live" style="width:100%">بازگشت به میز</button>`;
}

// ─── اجرای تمرین ─────────────────────────────────────────────────────
let currentDrillId: string | null = null;
let drillAnswered: { picked: number; verdict: ReturnType<typeof gradeDrill> } | null = null;

function drillHTML(d: DrillPosition): string {
  const obs = d.obs;
  const legal = new Set(legalCards(obs.userHand, obs.leadSuit));
  const handHtml = obs.userHand.map((c) => {
    const isLegal = legal.has(c);
    const answered = drillAnswered && drillAnswered.picked === c;
    const isBest = drillAnswered && c === d.bestCardId;
    return `<button type="button" class="playing-card suit-${Math.floor(c / 13)}${isBest ? ' legal-rec' : ''}${answered && c !== d.bestCardId ? ' illegal' : ''}"
      data-action="drill-pick" data-card="${c}" ${isLegal && !drillAnswered ? '' : 'disabled'}
      aria-label="${esc(cardNameFa(c))}${isLegal ? '' : '، نامجاز در این زمینه'}${isBest ? '، بهترین گزینهٔ لحظه' : ''}">
      <span class="rk">${c % 13 === 12 ? 'A' : c % 13 === 11 ? 'K' : c % 13 === 10 ? 'Q' : c % 13 === 9 ? 'J' : String(c % 13 + 2)}</span>
      <span class="sym">${suitSymbol(Math.floor(c / 13) as Suit)}</span></button>`;
  }).join('');
  const playsHtml = obs.currentPlays.length ? `<div class="cards-row" style="margin:8px 0">
    <span class="muted" style="font-size:13px">روی زمین:</span>
    ${obs.currentPlays.map((p) => `<span class="chip">${p.seat === obs.userSeat ? 'شما' : `صندلی ${fa(p.seat + 1)}`}: ${cardHTML(p.cardId, { size: 'mini' })} ${esc(cardNameFa(p.cardId))}</span>`).join('')}
  </div>` : '<p class="muted" style="font-size:13px">شروع دست با شماست.</p>';

  const verdictHtml = drillAnswered ? `
    <div class="coach-verdict verdict-${drillAnswered.verdict}" role="status">
      <b>${esc(drillAnswered.verdict.labelFa)}</b>
      <p style="margin:6px 0">${esc(drillAnswered.verdict.explanationFa)}</p>
      ${d.riskFa ? `<p class="gold" style="margin:6px 0">خطر: ${esc(d.riskFa)}</p>` : ''}
      <p class="muted" style="font-size:13px">کارت بازی‌شدهٔ واقعی شما در آن لحظه: ${esc(cardNameFa(d.chosenCardId))}؛ بهترین گزینه: ${esc(cardNameFa(d.bestCardId))} (اطمینان ${esc(d.confidenceTier)}، ${fa(d.samples)} نمونه).</p>
    </div>` : `<p class="muted" style="font-size:13px">کارتتان را انتخاب کنید؛ فقط کارت‌های مجاز همان لحظه روشن‌اند.</p>`;

  return `
    <h3 style="margin-top:0">تمرین موقعیت — دور ${fa(d.roundNumber)}، دست ${fa(d.trickIndex + 1)}</h3>
    <p style="margin:0">حکم: <span class="suit-${obs.trump}" style="font-weight:900">${suitSymbol(obs.trump)} ${suitName(obs.trump)}</span>
      ${obs.leadSuit !== null ? `• زمینه: <span class="suit-${obs.leadSuit}" style="font-weight:900">${suitSymbol(obs.leadSuit)} ${suitName(obs.leadSuit)}</span>` : '• شروع دست'}
      • دست‌های تیم‌ها: ${obs.tricksByTeam.map((t) => fa(t)).join(' به ')}</p>
    ${playsHtml}
    <p style="margin:8px 0 4px"><b>دست شما در آن لحظه:</b></p>
    <div class="hand-cards">${handHtml}</div>
    ${verdictHtml}
    <div class="btn-row" style="margin-top:10px">
      <button class="btn" data-action="drill-next">موقعیت تمرینی بعدی</button>
      <button class="btn ghost" data-action="modal-close">بستن</button>
    </div>`;
}

function openDrill(id: string): void {
  const d = AppDrills.list.find((x) => x.id === id);
  if (!d || !isTrainable(d)) return;
  currentDrillId = id;
  drillAnswered = null;
  openModal(drillHTML(d));
}

function nextDrill(): void {
  const trainable = AppDrills.list.filter(isTrainable);
  if (!trainable.length) return;
  const idx = trainable.findIndex((x) => x.id === currentDrillId);
  const next = trainable[(idx + 1) % trainable.length];
  openDrill(next.id);
}

export const coachActions: Record<string, (el: HTMLElement) => void | Promise<void>> = {
  'drill-open': (el) => openDrill(el.dataset.id ?? ''),
  'drill-next': () => nextDrill(),
  'drill-pick': (el) => {
    const d = AppDrills.list.find((x) => x.id === currentDrillId);
    if (!d || drillAnswered) return;
    const picked = Number(el.dataset.card);
    const verdict = gradeDrill(d, picked);
    drillAnswered = { picked, verdict };
    recordDrillAttempt(d.id, verdict.verdict !== 'wrong');
    openModal(drillHTML(d));
  },
};

export type { DrillPosition };
