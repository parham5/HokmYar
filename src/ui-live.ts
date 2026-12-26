// ─── میز زنده، کیبورد سریع ۶ لمسی، تحلیل و تاریخچه/بازپخش ───────────
import { cardNameFa, countCards, type Suit } from './core/cards';
import { deriveTable, partnerSeat, teamOfSeat, trickWinner } from './core/rules';
import {
  beginDeal, capacities, cardPossibleForSeat, currentSeat, editPlay, inferredDiscardCounts,
  knownOthersHas, leaderSeat, leadSuit as leadSuitOf, legalCards, playCard, playedCounts,
  recordEvent, setKnownCards, voidSuits, type MatchState,
} from './core/engine';
import {
  buildObservable, tacticalMove, tacticalMoveV3, type PolicyCtx, type Recommendation,
} from './core/ai';
import {
  App, BUDGET_MS, addArchive, addDrill, cardHTML, closeModal, commit, confirmModal, esc, fa,
  isModalOpen, openModal, pct, playerName, redoLast, runAnalysis, suitName, suitSymbol,
  toast, undoLast, vibrate, rankLabel,
  type Settings,
} from './ui-common';
import { behaviorStats, playerBounds, trumpRemainingBounds } from './core/inference';
import { coachTipForMoment, type DrillPosition } from './core/coach';
import { initPracticeDeal, teamLabel } from './ui-setup';

const RANK_GROUPS: number[][] = [[12, 11, 10, 9], [8, 7, 6, 5], [4, 3, 2, 1], [0]];
const RANK_LABEL: Record<number, string> = { 12: 'A', 11: 'K', 10: 'Q', 9: 'J', 8: '۱۰', 7: '۹', 6: '۸', 5: '۷', 4: '۶', 3: '۵', 2: '۴', 1: '۳', 0: '۲' };

function hashKey(s: string): string {
  let h = 5381;
  for (let i = 0; i < s.length; i++) h = ((h << 5) + h + s.charCodeAt(i)) | 0;
  return String(h);
}

// ─── تلاش برای ثبت حرکت (با مسیر تخلفِ آگاهانه) ─────────────────────
function knownHasSuit(m: MatchState, seat: number, suit: Suit): boolean {
  for (let r = 0; r < 13; r++) if ((m.knownOthers[seat]?.[suit * 13 + r] ?? 0) > 0) return true;
  return false;
}

export async function attemptPlay(seat: number, cardId: number, opts: { violationAccepted?: boolean } = {}): Promise<boolean> {
  const m = App.match;
  if (!m) return false;
  const lead = leadSuitOf(m);
  let violationAccepted = !!opts.violationAccepted;
  if (!m.practice && seat !== m.userSeat && lead !== null && Math.floor(cardId / 13) !== lead && knownHasSuit(m, seat, lead) && !violationAccepted) {
    const ok = await confirmModal(
      'ناسازگاری با شاهد قطعی',
      `کارت <b>${esc(cardNameFa(cardId))}</b> با زمینه نمی‌خواند، ولی کارت زمینه نزد ${esc(playerName(seat))} معلوم است. ممکن است ثبت قبلی اشتباه باشد. یا اصلاح کنید، یا حرکت را با «تخلف ثبت‌شده» ادامه دهید.`,
      'ثبت با تخلف', 'اصلاح می‌کنم',
    );
    if (!ok) return false;
    violationAccepted = true;
  }
  const recSnap = seat === m.userSeat ? App.rec.rec : null;
  // ذخیرهٔ موقعیتِ تمرینِ مربی: نمای لحظه‌ای پیش از بازی (بدون هیچ کارت پنهانی)
  let pendingDrill: DrillPosition | null = null;
  if (recSnap && recSnap.best !== null && recSnap.options.length >= 2) {
    const obs = buildObservable(m);
    if (obs) {
      const opts = recSnap.options.slice(0, 6).map((o) => ({ cardId: o.cardId, matchValue: o.matchValue, roundWinProb: o.roundWinProb }));
      const bestOpt = opts.find((o) => o.cardId === recSnap.best);
      const chosenOpt = opts.find((o) => o.cardId === cardId);
      pendingDrill = {
        id: `${m.tableId}-${m.createdAt}-r${m.roundNumber}-t${m.tricks.length}-e${m.events.length}`,
        at: Date.now(),
        obs,
        bestCardId: recSnap.best,
        chosenCardId: cardId,
        regret: bestOpt && chosenOpt ? Math.max(0, bestOpt.matchValue - chosenOpt.matchValue) : cardId === recSnap.best ? 0 : null,
        options: opts,
        explanationFa: recSnap.explanationFa,
        reasonShortFa: recSnap.reasonShortFa,
        riskFa: recSnap.riskFa,
        confidenceTier: recSnap.confidenceTier,
        samples: recSnap.samples,
        roundNumber: m.roundNumber,
        trickIndex: m.tricks.length,
        attempts: 0,
        correct: 0,
      };
    }
  }
  const ok = commit((s) => {
    if (seat === s.userSeat && recSnap) {
      recordEvent(s, 'recommendation-shown', {
        best: recSnap.best, samples: recSnap.samples, confidence: recSnap.confidenceTier,
        trickIndex: s.tricks.length, roundNumber: s.roundNumber,
        options: recSnap.options.slice(0, 4).map((o) => ({ cardId: o.cardId, matchValue: o.matchValue, roundWinProb: o.roundWinProb })),
      });
    }
    playCard(s, seat, cardId, { violationAccepted, source: s.practice && seat !== s.userSeat ? 'practice-bot' : 'user-entry' });
  });
  if (!ok) return false;
  if (pendingDrill) addDrill(pendingDrill);
  vibrate();
  App.quickSuit = null;
  const after = App.match!;
  if (after.phase === 'match-ended' && after.matchWinnerTeam !== null) {
    setTimeout(() => { if (App.match === after) App.show('report'); }, 1400);
  } else if (after.phase === 'round-ended') {
    setTimeout(() => { if (App.match === after && App.match.phase === 'round-ended') App.show('report'); }, 1200);
  }
  return true;
}

// ─── ربات‌های تمرین ─────────────────────────────────────────────────
let botTimer: ReturnType<typeof setTimeout> | null = null;

function policyCtxFor(s: MatchState, seat: number): PolicyCtx {
  const plays = s.currentTrick ? s.currentTrick.plays.map((p) => ({ seat: p.seat, cardId: p.cardId })) : [];
  return {
    trump: s.trump ?? 0, plays, leader: leaderSeat(s), mySeat: seat,
    partnerSeat: partnerSeat(seat, s.config.nPlayers), nPlayers: s.config.nPlayers,
    tricksByTeam: [...s.tricksByTeam], scores: [...s.scores], hakimSeat: s.hakimSeat,
    handSize: deriveTable(s.config).handSize, winTricks: deriveTable(s.config).winTricks,
    voidSuits: voidSuits(s),
    trumpPlayedCount: s.trump !== null ? playedCounts(s).reduce((a, c, i) => a + (Math.floor(i / 13) === s.trump ? c : 0), 0) : 0,
    totalTrumpCopies: s.config.nDecks * 13,
  };
}

async function computeBotMove(s: MatchState, seat: number): Promise<number> {
  const hand = [...(s.practice?.hands[seat] ?? [])];
  const ctx = policyCtxFor(s, seat);
  if (!s.practice?.botSmart) return tacticalMoveV3(hand, ctx);
  try {
    const fake = structuredClone(s) as MatchState;
    fake.userSeat = seat;
    fake.userHand = [...hand];
    const obs = buildObservable(fake);
    if (!obs) return tacticalMoveV3(hand, ctx);
    const algorithm = App.settings.algorithm ?? 'pimc';
    const powerMode = App.settings.powerMode ?? 'balanced';
    // Practice bots must honor the same selected difficulty as the live
    // advisor; a fixed 350 ms budget silently made “max” no different.
    const baseBudgetMs = BUDGET_MS[App.settings.budget] ?? 350;
    // The worker applies the same neural budget adjustment.  Give deep search
    // enough time to finish instead of silently falling back to tactical play.
    const effectiveNeuralBudget = powerMode === 'pro' ? Math.max(baseBudgetMs, 1500)
      : powerMode === 'ultimate' ? Math.max(baseBudgetMs * 2, 3000)
      : powerMode === 'fast' ? Math.min(baseBudgetMs, 120) : baseBudgetMs;
    const timeoutMs = algorithm === 'neural' ? Math.max(3000, effectiveNeuralBudget + 5000)
      : Math.max(8000, baseBudgetMs + 5000);
    const rec = await runAnalysis<Recommendation>('recommend', {
      observable: obs, budgetMs: baseBudgetMs, seed: hashNum(JSON.stringify(hand) + s.events.length), useExactEndgame: false,
      algorithm, powerMode,
    }, timeoutMs);
    if (rec.best !== null && hand.includes(rec.best)) return rec.best;
  } catch { /* سقوط به تاکتیکی */ }
  return tacticalMoveV3(hand, ctx);
}

function hashNum(s: string): number { return Math.abs(parseInt(hashKey(s), 10)) || 1; }

export function scheduleBots(): void {
  const m = App.match;
  if (!m?.practice || m.phase !== 'playing') return;
  const cur = currentSeat(m);
  if (cur === null || cur === m.userSeat) return;
  if (botTimer) clearTimeout(botTimer);
  const token = ++App.botToken;
  botTimer = setTimeout(() => {
    void (async () => {
      const st = App.match;
      if (!st || token !== App.botToken || !st.practice || st.phase !== 'playing') return;
      if (App.view !== 'live') return; // در بازگشت به میز دوباره برنامه‌ریزی می‌شود
      const seatNow = currentSeat(st);
      if (seatNow === null || seatNow === st.userSeat) return;
      const card = await computeBotMove(st, seatNow);
      if (!App.match || token !== App.botToken) return;
      const ok = commit((s) => playCard(s, seatNow, card, { source: 'practice-bot' }));
      if (ok) {
        const after = App.match!;
        if (after.phase === 'round-ended' || after.phase === 'match-ended') {
          setTimeout(() => { if (App.view === 'live') App.show('report'); }, 1100);
        }
      }
    })();
  }, 550);
}

// ─── توصیه به کاربر (در Worker) ─────────────────────────────────────
function recKeyFor(m: MatchState): string {
  const obs = buildObservable(m);
  if (!obs) return '';
  return hashKey(JSON.stringify([
    obs.userHand, obs.currentPlays, obs.tricksByTeam, obs.trump, obs.capacities,
    obs.knownOthers, obs.discardsKnown, obs.scores, m.events.length,
  ]));
}

export function maybeRequestRecommendation(): void {
  const m = App.match;
  if (!m || m.phase !== 'playing') return;
  const cur = currentSeat(m);
  if (cur !== m.userSeat || !m.userHand || m.userHand.length === 0) return;
  const key = recKeyFor(m);
  if (!key || App.rec.key === key) return;
  const token = ++App.recToken;
  App.rec = { key, rec: null, loading: true, error: null, forSeat: m.userSeat };
  const obs = buildObservable(m);
  if (!obs) return;
  const budget = BUDGET_MS[App.settings.budget];
  void runAnalysis<Recommendation>('recommend', {
    observable: obs, budgetMs: budget, seed: hashNum(key) || 7, useExactEndgame: true,
    algorithm: App.settings.algorithm ?? 'pimc', powerMode: App.settings.powerMode ?? 'balanced',
    // وزن‌دهی رفتاری فعلاً پیش‌فرض نیست: در سنجش A/B (۵۰ و ۲۵۰ms) سود قدرتی نداشت (docs/COMPLIANCE)
  }, budget + 5000)
    .then((rec) => {
      if (token !== App.recToken || !App.match) return;
      App.rec = { key, rec, loading: false, error: null, forSeat: m.userSeat };
      if (App.view === 'live') App.render();
    })
    .catch(() => {
      if (token !== App.recToken) return;
      App.rec = { key, rec: null, loading: false, error: 'تحلیل آماده نشد؛ ثبت کارت همچنان آزاد است.', forSeat: m.userSeat };
      if (App.view === 'live') App.render();
    });
  // بازنقاشی برای حالت «در حال تحلیل» (بدون حلقه چون کلید عوض نشده است)
  requestAnimationFrame(() => { if (App.match === m && App.view === 'live') App.render(); });
}

// ─── میز زنده ───────────────────────────────────────────────────────
function seatPos(seat: number, m: MatchState): { x: number; y: number } {
  const n = m.config.nPlayers;
  const k = (seat - m.userSeat + n) % n;
  const ang = (k / n) * Math.PI * 2;
  const rx = n > 6 ? 35 : 29;
  const ry = 35;
  return { x: 50 + rx * Math.sin(ang), y: 50 + ry * Math.cos(ang) };
}

export function renderLive(el: HTMLElement): void {
  const m = App.match;
  if (!m) { el.innerHTML = '<p>بازی فعالی نیست.</p><button class="btn" data-action="nav" data-target="home">خانه</button>'; return; }
  if (m.phase !== 'playing') {
    el.innerHTML = `<p class="muted">بازی در مرحلهٔ «${m.phase}» است.</p>
      <div class="btn-row"><button class="btn primary" data-action="goto-phase">ادامه</button>
      <button class="btn" data-action="nav" data-target="home">خانه</button></div>`;
    return;
  }
  void maybeRequestRecommendation();
  const d = deriveTable(m.config);
  const cur = currentSeat(m);
  const lead = leadSuitOf(m);
  const plays = m.currentTrick?.plays ?? [];
  const winnerNow = plays.length && m.trump !== null ? trickWinner(plays, m.trump) : null;
  const voids = voidSuits(m);
  const caps = capacities(m);
  const trickNo = Math.min(d.handSize, m.tricks.length + 1);
  const partner = partnerSeat(m.userSeat, m.config.nPlayers);

  const seatChips = m.players.map((p) => {
    const pos = seatPos(p.seat, m);
    const isTurn = cur === p.seat;
    const isWinNow = winnerNow === p.seat;
    const isPartner = partner === p.seat;
    const isHakim = m.hakimSeat === p.seat;
    const count = p.seat === m.userSeat ? (m.userHand?.length ?? 0) : caps[p.seat];
    const teamTricks = m.tricksByTeam[teamOfSeat(p.seat, m.config.nPlayers)];
    const displayName = p.seat === m.userSeat ? 'من' : playerName(p.seat);
    return `<div class="seat-chip team-${teamOfSeat(p.seat, m.config.nPlayers)}${isTurn ? ' active-turn' : ''}${isWinNow ? ' winning' : ''}" style="left:${pos.x}%;top:${pos.y}%" role="status">
      <span class="nm"><span class="avatar" aria-hidden="true">${esc(displayName.trim().charAt(0) || '؟')}</span>${esc(displayName)}</span>
      <span class="meta">${fa(count)} کارت • ${fa(teamTricks)} برد تیم</span>
      <span class="badges">
        ${isHakim ? '<span class="badge hakim">♛ حاکم</span>' : ''}
        ${isPartner ? '<span class="badge partner">یار</span>' : ''}
        ${isTurn ? '<span class="badge teamscore">نوبت</span>' : ''}
        ${isWinNow && !isTurn ? '<span class="badge teamscore">برندهٔ فعلی</span>' : ''}
        ${voids[p.seat].length ? `<span class="badge">خالی: ${voids[p.seat].map((su) => suitSymbol(su)).join('،')}</span>` : ''}
      </span>
    </div>`;
  }).join('');

  const playedCards = plays.map((p) => {
    const pos = seatPos(p.seat, m);
    const x = pos.x + (50 - pos.x) * 0.6;
    const y = pos.y + (50 - pos.y) * 0.6;
    const isWin = winnerNow === p.seat;
    return `<button type="button" class="table-play" style="left:${x}%;top:${y}%" data-action="table-card" data-seat="${p.seat}"
      aria-label="${esc(playerName(p.seat))}: ${esc(cardNameFa(p.cardId))}${isWin ? '، برندهٔ فعلی' : ''} (لمس برای اصلاح)">
      ${cardHTML(p.cardId, { size: 'lg', extraClass: isWin ? 'winner-card' : '' })}${isWin ? '<span class="badge hakim" style="display:block;text-align:center">♛ برندهٔ دست</span>' : ''}</button>`;
  }).join('');

  const strip = m.players.map((p) => {
    const isTurn = cur === p.seat;
    const isWinNow = winnerNow === p.seat;
    return `<button type="button" class="strip-chip${isTurn ? ' active-turn' : ''}${isWinNow ? ' winning' : ''}" data-action="open-player" data-seat="${p.seat}">
      ${p.seat === m.userSeat ? 'من' : esc(playerName(p.seat))} • ${fa(p.seat === m.userSeat ? (m.userHand?.length ?? 0) : caps[p.seat])} کارت
      ${m.hakimSeat === p.seat ? '♛' : ''}${isTurn ? ' • نوبت' : ''}</button>`;
  }).join('');

  const teamPills = m.scores.map((sc, t) => `<span class="score-pill" title="${esc(teamLabel(t, m.players, m.config.nPlayers))}">${esc(teamLabel(t, m.players, m.config.nPlayers).split('+')[0].trim())}: ${fa(sc)} • دست ${fa(m.tricksByTeam[t])}</span>`).join('');

  el.innerHTML = `
    <div class="live-statusbar" role="status" aria-label="وضعیت دست و دور">
      <span class="trump-chip suit-${m.trump}">${suitSymbol(m.trump!)} ${suitName(m.trump!)}</span>
      <span class="score-pill">دست ${fa(trickNo)} از ${fa(d.handSize)}</span>
      <span class="score-pill">دور ${fa(m.roundNumber)}</span>
      ${teamPills}
      ${lead !== null ? `<span class="chip">زمینه: <span class="suit-${lead}" style="font-weight:900">${suitSymbol(lead)} ${suitName(lead)}</span></span>` : '<span class="chip">شروع دست</span>'}
      <span class="score-pill">نوبت: <b>${cur !== null ? (cur === m.userSeat ? 'شما' : esc(playerName(cur))) : '—'}</b></span>
    </div>
    <div class="btn-row" style="margin:10px 0">
      <button class="btn" data-action="undo" ${App.undoStack.length ? '' : 'disabled'}>↩ یک حرکت برگرد</button>
      <button class="btn" data-action="redo" ${App.redoStack.length ? '' : 'disabled'}>بازگردانی ↪</button>
      <button class="btn" data-action="nav" data-target="analysis">تحلیل و معلوم‌ها</button>
      <button class="btn" data-action="nav" data-target="history">تاریخچه</button>
      <button class="btn" data-action="live-menu" style="flex:none;padding-inline:16px" aria-label="منوی میز">⋯</button>
    </div>
    <div class="live-grid">
      <div>
        <div class="felt" aria-label="میز بازی">
          <div class="table-center${plays.length ? ' center-mini' : ''}">
            ${m.trump !== null ? `<span class="trump-big suit-${m.trump}">${suitSymbol(m.trump)} ${suitName(m.trump)}</span>` : ''}
            <span class="badge">${plays.length ? 'دست در جریان' : 'آغاز دست بعد'}</span>
          </div>
          ${playedCards}
          ${seatChips}
        </div>
        <div class="players-strip" aria-label="همهٔ بازیکنان">${strip}</div>
        <p class="muted" style="font-size:13px;margin:4px 2px">لمس کارتِ روی میز، اصلاح همان حرکت است. لمس نام هر نفر، کارت‌های معلومِ او را نشان می‌دهد.</p>
      </div>
      <div class="live-side" id="live-bottom" style="direction:${App.settings.leftHanded ? 'ltr' : 'rtl'};text-align:${App.settings.leftHanded ? 'left' : 'right'}">
        ${renderBottomPanel(m, cur)}
      </div>
    </div>
    <div class="hidden" aria-live="polite" id="live-announce">${cur !== null ? `نوبت ${cur === m.userSeat ? 'شما' : esc(playerName(cur))}` : ''}</div>`;
}

function renderBottomPanel(m: MatchState, cur: number | null): string {
  if (cur === null) return '<div class="my-panel">در انتظار ادامه…</div>';
  if (cur === m.userSeat) return renderMyPanel(m);
  return renderOtherPanel(m, cur);
}

function renderMyPanel(m: MatchState): string {
  const lead = leadSuitOf(m);
  const legal = new Set(legalCards(m.userHand ?? [], lead));
  const rec = App.rec.rec;
  const loading = App.rec.loading;
  const bestCard = rec?.best ?? null;

  const bySuit = [0, 1, 2, 3].map((su) => {
    const cards = (m.userHand ?? []).filter((c) => Math.floor(c / 13) === su).sort((a, b) => (b % 13) - (a % 13));
    if (!cards.length) return '';
    const chips = cards.map((c) => {
      const isLegal = legal.has(c);
      const isBest = bestCard === c;
      return `<button type="button" class="playing-card suit-${su}${isLegal ? '' : ' illegal'}${isBest ? ' legal-rec' : ''}" data-action="my-card" data-card="${c}" ${isLegal ? '' : 'disabled'}
        aria-label="${esc(cardNameFa(c))}${isBest ? '، پیشنهاد حکم‌یار' : ''}${isLegal ? '' : '، نامجاز در این زمینه'}" style="--card-w:${App.settings.bigText ? 52 : 44}px">
        <span class="corner corner-t" aria-hidden="true">${rankLabel(c % 13)}<i>${suitSymbol(su as Suit)}</i></span>
        <span class="rk">${rankLabel(c % 13)}</span>
        <span class="sym">${suitSymbol(su as Suit)}</span>
        <span class="corner corner-b" aria-hidden="true">${rankLabel(c % 13)}<i>${suitSymbol(su as Suit)}</i></span></button>`;
    }).join('');
    return `<div class="hand-group"><h4><span class="suit-${su}">${suitSymbol(su as Suit)} ${suitName(su as Suit)}</span>${lead === su ? '<span class="badge teamscore">زمینه</span>' : ''}${su === m.trump ? '<span class="badge hakim">حکم</span>' : ''}</h4><div class="hand-cards">${chips}</div></div>`;
  }).join('');

  let recHtml = '';
  if (loading) {
    recHtml = `<div class="rec-card"><span class="spinner" aria-hidden="true"></span><div class="rec-info"><b>در حال تحلیل…</b><div class="muted" style="font-size:13px">ثبت کارت آزاد است؛ نتیجه روی همین کارت بهتر می‌شود.</div></div></div>`;
  } else if (App.rec.error && !rec) {
    recHtml = `<div class="rec-card" style="border-color:var(--warn)"><div class="rec-info"><b>${esc(App.rec.error)}</b></div><button class="btn" data-action="rec-retry">تلاش دوباره</button></div>`;
  } else if (rec && rec.best !== null) {
    const bestOpt = rec.options.find((o) => o.cardId === rec.best);
    const secondOpt = rec.options.find((o) => o.cardId !== rec.best);
    recHtml = `<div class="rec-card" aria-label="پیشنهاد">
      ${cardHTML(rec.best, { size: 'xl', extraClass: 'legal-rec' })}
      <div class="rec-info">
        <div class="rec-name">${esc(cardNameFa(rec.best))}</div>
        <div class="muted" style="font-size:13px">${esc(rec.reasonShortFa)}</div>
        ${rec.kind === 'single' ? '<span class="badge partner">تنها حرکت قانونی</span>' : `
          <div style="font-size:13px">احتمال برد مسابقه (تخمین): <b>${bestOpt ? pct(bestOpt.matchValue) : '—'}</b></div>
          <div class="prob-bar"><i style="width:${bestOpt ? Math.round(bestOpt.matchValue * 100) : 0}%"></i></div>
          <div style="font-size:13px">برد این دور (تخمین): <b>${bestOpt ? pct(bestOpt.roundWinProb) : '—'}</b> • اطمینان: <b>${rec.confidenceTier}</b> • ${fa(rec.samples)} نمونه${rec.kind === 'exact-endgame' ? ' • پایان دقیق نمونه‌ای' : ''}</div>`}
        ${secondOpt ? `<div style="font-size:13px" class="muted">گزینهٔ دوم: ${esc(cardNameFa(secondOpt.cardId))} (${pct(secondOpt.matchValue)})</div>` : ''}
        ${rec.kind !== 'single' ? `<div class="opt-bars" role="group" aria-label="قدرت نسبی حرکت‌های قانونی">${[...rec.options].filter((op) => op.samples > 0).sort((x, y) => y.matchValue - x.matchValue).slice(0, 6).map((op) => `<button type="button" class="opt-row${op.cardId === rec.best ? ' best' : ''}" data-action="my-card" data-card="${op.cardId}" aria-label="${esc(cardNameFa(op.cardId))} — احتمال برد مسابقه ${pct(op.matchValue)}${op.cardId === rec.best ? '، پیشنهاد حکم‌یار' : ''}"><span class="opt-card suit-${Math.floor(op.cardId / 13)}">${RANK_LABEL[op.cardId % 13]}${suitSymbol(Math.floor(op.cardId / 13) as Suit)}</span><span class="opt-bar"><i style="width:${Math.max(2, Math.round(op.matchValue * 100))}%"></i></span><span class="opt-val">${pct(op.matchValue)}</span></button>`).join('')}</div>` : ''}
        <details style="margin-top:6px">
          <summary style="cursor:pointer;font-weight:700;min-height:36px">چرا این کارت؟</summary>
          <p style="margin:6px 0;font-size:14px">${esc(rec.explanationFa)}</p>
          ${rec.riskFa ? `<p style="margin:6px 0;font-size:14px" class="gold">خطر: ${esc(rec.riskFa)}</p>` : ''}
          <p class="muted" style="font-size:12px">${esc(rec.confidenceNoteFa)} هیچ کارتی خودکار ثبت نمی‌شود؛ تصمیم با شماست.${rec.elapsedMs > 0 ? ` زمان تحلیل: ${fa(Math.round(rec.elapsedMs))} میلی‌ثانیه.` : ''}</p>
        </details>
        <div class="btn-row" style="margin-top:8px">
          <button class="btn primary" data-action="play-best">همین کارت را زدم</button>
          <button class="btn" data-action="rec-retry" aria-label="تحلیل دوباره با بودجهٔ بیشتر">تحلیل عمیق‌تر</button>
        </div>
      </div>
    </div>`;
  } else {
    recHtml = `<div class="rec-card"><div class="rec-info"><b>کارتتان را انتخاب کنید</b><div class="muted" style="font-size:13px">کارت‌های مجاز روشن‌اند.</div></div></div>`;
  }

  const playsNow = m.currentTrick?.plays ?? [];
  const tip = m.trump !== null ? coachTipForMoment({
    plays: playsNow,
    trump: m.trump,
    userSeat: m.userSeat,
    nPlayers: m.config.nPlayers,
    legalCardIds: [...legal],
    voidSuits: voidSuits(m).map((v) => [...v]),
    leader: leaderSeat(m),
  }) : null;

  return `<div class="my-panel">
    <h3 style="margin-top:0">نوبت شما</h3>
    ${tip ? `<div class="coach-tip" role="note"><span class="coach-tip-ic" aria-hidden="true">✦</span><span><b>نکتهٔ مربی:</b> ${esc(tip)}</span></div>` : ''}
    ${recHtml}
    ${bySuit || '<p class="muted">دستی در دست نیست.</p>'}
    <p class="muted" style="font-size:12px">${lead !== null ? `باید از زمینهٔ ${suitName(lead)} بدهید (بالاتر زدن اجباری نیست).` : 'شروع دست با شماست؛ هر کارتی مجاز است.'}</p>
  </div>`;
}

export function ensureQuickSuit(m: MatchState, seat: number): Suit | null {
  const lead = leadSuitOf(m);
  const voids = voidSuits(m)[seat];
  if (lead !== null && voids.includes(lead)) {
    // بازیکن از زمینه خالیِ قطعی است: خال مؤثر باید انتخابِ کاربر باشد (یا حکم، یا نخستین خالِ غیرخالی)،
    // وگرنه همهٔ دکمه‌های رتبه برای همیشه غیرفعال می‌مانند و کارتِ این بازیکن ثبت‌ناپذیر می‌شود.
    if (App.quickSuit !== null && !voids.includes(App.quickSuit)) return App.quickSuit;
    if (m.trump !== null && !voids.includes(m.trump)) return m.trump;
    const alt = ([0, 1, 2, 3] as Suit[]).find((su) => !voids.includes(su));
    return alt ?? null;
  }
  if (lead === null) return App.quickSuit;
  if (App.quickSuit === null) App.quickSuit = lead;
  return App.quickSuit;
}

function renderOtherPanel(m: MatchState, seat: number): string {
  const lead = leadSuitOf(m);
  const voids = voidSuits(m)[seat];
  const isPracticeBot = !!m.practice && seat !== m.userSeat;
  const header = `<p style="margin:0 0 8px">نوبت <b>${isPracticeBot ? esc(playerName(seat)) : esc(playerName(seat))}</b>
    ${lead !== null ? `— زمینه <span class="suit-${lead}" style="font-weight:900">${suitSymbol(lead)} ${suitName(lead)}</span>` : '— شروع دست'}
    ${voids.length ? `<span class="chip zero">قطعی: از ${voids.map((su) => suitName(su)).join(' و ')} خالی است</span>` : ''}</p>`;

  if (isPracticeBot) {
    return `<div class="quick-kb"><p style="margin:0"><span class="thinking"><span class="spinner"></span> ربات در حال فکر…</span></p>
      <p class="muted" style="font-size:13px">${m.practice?.botSmart ? 'ربات قوی با نمونه‌گیری از دید خودش تصمیم می‌گیرد.' : 'ربات تاکتیکی بازی می‌کند.'}</p>
      <button class="btn" data-action="nav" data-target="analysis">تحلیل هم‌زمان</button></div>`;
  }

  if (App.settings.keyboardMode === 'grid') {
    const buttons: string[] = [];
    for (let su = 0; su < 4; su++) {
      for (const rankIdx of [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]) {
        const id = su * 13 + rankIdx;
        if (!cardPossibleForSeat(m, seat, id)) continue;
        const known = knownOthersHas(m, seat, id);
        buttons.push(`<button type="button" class="playing-card mini suit-${su}" data-action="other-card" data-card="${id}"
          aria-label="${esc(cardNameFa(id))}${known ? '، نزد او معلوم است' : ''}"><span class="corner corner-t" aria-hidden="true">${rankLabel(rankIdx)}<i>${suitSymbol(su as Suit)}</i></span><span class="rk">${rankLabel(rankIdx)}</span><span class="sym">${suitSymbol(su as Suit)}</span><span class="corner corner-b" aria-hidden="true">${rankLabel(rankIdx)}<i>${suitSymbol(su as Suit)}</i></span></button>`);
      }
    }
    return `<div class="quick-kb">${header}
      <div class="cards-row" style="max-height:300px;overflow-y:auto">${buttons.join('')}</div>
      <p class="kb-hint">فقط کارت‌های ممکن نشان داده می‌شوند؛ لمس = ثبت فوری.</p></div>`;
  }

  const qs = ensureQuickSuit(m, seat);
  const suitButtons = ([0, 1, 2, 3] as const).map((su) => {
    const isVoid = voids.includes(su);
    return `<button type="button" class="kb-suit-btn suit-${su}${qs === su ? ' active' : ''}${isVoid ? ' void-mark' : ''}" data-action="quick-suit" data-suit="${su}"
      aria-label="خال ${suitName(su)}${isVoid ? '، قطعی خالی است' : ''}${qs === su ? '، انتخاب‌شده' : ''}${su === m.trump ? '، حکم' : ''}">${su === m.trump ? '<span class="kb-trump" aria-hidden="true">♛</span>' : ''}${suitSymbol(su)}<small>${suitName(su)}</small></button>`;
  }).join('');

  const rankButtons = RANK_GROUPS.map((group) => group.map((rankIdx) => {
    const disabledSuit = qs === null;
    const id = qs !== null ? qs * 13 + rankIdx : -1;
    const possible = qs !== null && cardPossibleForSeat(m, seat, id);
    return `<button type="button" class="kb-rank-btn${qs !== null && !possible ? ' impossible' : ''}" data-action="quick-rank" data-suit="${qs}" data-rank="${rankIdx}" ${disabledSuit || !possible ? 'disabled' : ''}
      aria-label="رتبه ${RANK_LABEL[rankIdx]}">${RANK_LABEL[rankIdx]}</button>`;
  }).join('')).join('');

  return `<div class="quick-kb">${header}
    <div class="kb-suits" role="group" aria-label="انتخاب خال">${suitButtons}</div>
    <div class="kb-ranks" role="group" aria-label="انتخاب رتبه">${rankButtons}</div>
    <p class="kb-hint">${lead !== null && qs === lead && !voids.includes(lead) ? 'از زمینه فقط رتبه بزنید؛ خال از پیش انتخاب شده است. با کشیدن روی ردیف خال‌ها هم خال عوض می‌شود.' : qs === null ? 'اول خال، بعد رتبه؛ لمس خال به‌تنهایی چیزی ثبت نمی‌کند. با کشیدن روی ردیف خال‌ها سریع خال را عوض کنید.' : 'با لمس رتبه، حرکت همان لحظه ثبت می‌شود. با کشیدن روی ردیف خال‌ها هم خال عوض می‌شود.'}</p>
  </div>`;
}

// ─── بازپخش قدم‌به‌قدم ───────────────────────────────────────────────
let replayIdx = 0;

function replayTotal(m: MatchState): number {
  return m.tricks.length + (m.currentTrick && m.currentTrick.plays.length ? 1 : 0);
}

function renderReplay(): void {
  const m = App.match;
  if (!m) return;
  const total = replayTotal(m);
  if (!total) { toast('هنوز حرکتی برای بازپخش ثبت نشده است.'); return; }
  replayIdx = Math.max(0, Math.min(total - 1, replayIdx));
  const isCurrent = replayIdx >= m.tricks.length;
  const trick = isCurrent ? m.currentTrick : m.tricks[replayIdx];
  if (!trick) return;
  const cum = new Array(m.scores.length).fill(0);
  for (let i = 0; i < Math.min(replayIdx, m.tricks.length); i++) {
    const w = m.tricks[i].winnerSeat;
    if (w !== null) cum[teamOfSeat(w, m.config.nPlayers)]++;
  }
  const playsHtml = trick.plays.map((p) => `
    <div class="replay-play${trick.winnerSeat === p.seat ? ' is-winner' : ''}">
      ${cardHTML(p.cardId, { size: 'lg' })}
      <span class="rp-who">${p.seat === m.userSeat ? 'من' : esc(playerName(p.seat))}${p.violation ? ' • تخلف' : ''}</span>
      ${trick.winnerSeat === p.seat ? '<span class="badge hakim">♛ برندهٔ دست</span>' : ''}
    </div>`).join('');
  openModal(`
    <div class="replay-head">
      <button class="btn" data-action="replay-prev" ${replayIdx <= 0 ? 'disabled' : ''}>‹ دست قبل</button>
      <div><b>دست ${fa(replayIdx + 1)} از ${fa(total)}</b>${isCurrent ? ' <span class="badge teamscore">در جریان</span>' : ''}</div>
      <button class="btn" data-action="replay-next" ${replayIdx >= total - 1 ? 'disabled' : ''}>دست بعد ›</button>
    </div>
    <div class="replay-plays">${playsHtml || '<p class="muted">کارتی در این دست نیست.</p>'}</div>
    <p class="muted" style="text-align:center;font-size:13px">جمع دست‌های تیم‌ها تا این لحظه: ${m.scores.map((_, t) => `${esc(teamLabel(t, m.players, m.config.nPlayers))} ${fa(cum[t])}`).join(' • ')}</p>
    <div class="btn-row"><button class="btn" data-action="modal-close">بستن بازپخش</button></div>`);
}

// ─── تحلیل ──────────────────────────────────────────────────────────
export function renderAnalysis(el: HTMLElement): void {
  const m = App.match;
  if (!m) { el.innerHTML = '<p>بازی فعالی نیست.</p>'; return; }
  const d = deriveTable(m.config);
  const played = playedCounts(m);
  const mine = m.userHand ? countCards(m.userHand) : new Array(52).fill(0);
  const inferred = inferredDiscardCounts(m);
  const knownSum = new Array(52).fill(0);
  for (const k of m.knownOthers) for (let i = 0; i < 52; i++) knownSum[i] += k[i] ?? 0;
  const bounds = playerBounds(m);
  const trumpB = trumpRemainingBounds(m);
  const rec = App.rec.rec;

  const suitRows = [0, 1, 2, 3].map((su) => {
    let pl = 0, mn = 0, kn = 0, dk = 0, inf = 0, total = 0;
    for (let r = 0; r < 13; r++) {
      const id = su * 13 + r;
      pl += played[id]; mn += mine[id]; kn += knownSum[id]; dk += m.discardsKnown[id]; inf += inferred[id];
      total += m.config.nDecks + pl * 0; // جمع کل در پایین محاسبه می‌شود
    }
    const unknown = m.config.nDecks * 13 - pl - mn - kn - dk - inf;
    void total;
    const unk = Math.max(0, unknown);
    const unkPct = Math.round((unk / Math.max(1, m.config.nDecks * 13)) * 100);
    return `<tr><td><span class="suit-${su}">${suitSymbol(su as Suit)} ${suitName(su as Suit)}</span></td><td>${fa(pl)}</td><td>${fa(mn)}</td><td>${fa(kn)}</td><td>${fa(dk)}</td><td>${fa(inf)}</td><td><b>${fa(unk)}</b><span class="ana-bar" role="img" aria-label="${fa(unkPct)} درصد ناشناخته"><i style="width:${unkPct}%"></i></span></td></tr>`;
  }).join('');

  // سرِ باقی‌ماندهٔ هر خال
  const heads = [0, 1, 2, 3].map((su) => {
    for (const r of [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]) {
      const id = su * 13 + r;
      const left = m.config.nDecks - played[id] - mine[id] - knownSum[id] - m.discardsKnown[id] - inferred[id];
      if (left > 0) return { su, id, left };
    }
    return null;
  }).filter((x) => x !== null) as { su: number; id: number; left: number }[];

  const stats = behaviorStats(m);
  const playerCards = m.players.map((p) => {
    const b = bounds[p.seat];
    const isMe = p.seat === m.userSeat;
    const knownList: number[] = [];
    if (isMe) knownList.push(...(m.userHand ?? []));
    else for (let i = 0; i < 52; i++) for (let k = 0; k < (m.knownOthers[p.seat][i] ?? 0); k++) knownList.push(i);
    const suitChips = [0, 1, 2, 3].map((su) => {
      if (b.voidSuits.includes(su as Suit)) return `<span class="chip zero">خالی قطعی: ${suitSymbol(su as Suit)} ${suitName(su as Suit)}</span>`;
      if (isMe) {
        const c = (m.userHand ?? []).filter((x) => Math.floor(x / 13) === su).length;
        return `<span class="chip">${suitSymbol(su as Suit)}: ${fa(c)}</span>`;
      }
      const mn = b.suitMin[su]; const mx = b.suitMax[su];
      const certain = mn === mx;
      return `<span class="chip ${certain ? 'certain' : 'estimate'}" title="${certain ? 'قطعی' : 'کران ممکن'}">${suitSymbol(su as Suit)}: ${fa(mn)}${mn !== mx ? ` تا ${fa(mx)}` : ''}${certain ? '' : '؟'}</span>`;
    }).join('');
    const st = stats[p.seat];
    const trumpProb = rec && !isMe && rec.trumpProbBySeat[p.seat] !== undefined ? rec.trumpProbBySeat[p.seat] : null;
    return `<button type="button" class="player-card-row" data-action="open-player" data-seat="${p.seat}" aria-label="جزئیات ${esc(playerName(p.seat))}">
      <b>${isMe ? 'من' : esc(playerName(p.seat))}</b> <span class="muted">(صندلی ${fa(p.seat + 1)} • ${esc(teamLabel(teamOfSeat(p.seat, m.config.nPlayers), m.players, m.config.nPlayers))})</span>
      ${m.hakimSeat === p.seat ? '<span class="badge hakim">♛ حاکم</span>' : ''}
      ${partnerSeat(p.seat, m.config.nPlayers) === m.userSeat && !isMe ? '<span class="badge partner">یار من</span>' : ''}
      <span class="muted">• ${fa(isMe ? (m.userHand?.length ?? 0) : b.capacity)} کارت باقی‌مانده</span>
      <div style="margin-top:6px">${suitChips}</div>
      ${knownList.length ? `<div class="cards-row" style="margin-top:6px">${knownList.slice(0, 30).map((c) => cardHTML(c, { size: 'mini' })).join('')}${knownList.length > 30 ? `<span class="muted">… و ${fa(knownList.length - 30)} کارت دیگر</span>` : ''}</div>` : `<div class="muted" style="font-size:13px;margin-top:4px">کارت معلومِ ثبت‌شده‌ای نیست.</div>`}
      ${trumpProb !== null ? `<div style="font-size:13px;margin-top:4px">احتمال داشتن حکم باقی‌مانده (تخمین نمونه‌ای): <b>${pct(trumpProb)}</b></div>` : ''}
      <div class="muted" style="font-size:12px;margin-top:4px">شواهد رفتاری: شروع با حکم ${fa(st.ledTrump)} بار • بریدن ${fa(st.trumpedIn)} • خالی‌شدن قطعی ${fa(st.voidEvents)} • از یار گرفتن دست ${fa(st.partnerOvertakes)} — سطح شواهد: ${st.evidenceLevel}</div>
    </button>`;
  }).join('');

  const discardKnownTotal = m.discardsKnown.reduce((a, b) => a + b, 0);
  const inferredTotal = inferred.reduce((a, b) => a + b, 0);

  el.innerHTML = `
    <h2 style="margin-top:2px">تحلیل زنده</h2>
    <div class="legend">
      <span class="chip certain">سبز = قطعی</span>
      <span class="chip">؟ = کران ممکن</span>
      <span class="chip estimate">طلایی = تخمین احتمالی</span>
      <span class="chip">هر عدد راست‌نما نیست؛ منبع هر اطلاع مشخص است.</span>
    </div>
    <div class="card-panel">
      <h3 style="margin-top:0">حساب نسخه‌ها به تفکیک خال</h3>
      <div style="overflow-x:auto"><table class="data">
        <thead><tr><th>خال</th><th>بازی‌شده</th><th>دست من</th><th>معلوم دیگران</th><th>حذفی معلوم</th><th>حذفی استنتاجی</th><th>ناشناخته</th></tr></thead>
        <tbody>${suitRows}</tbody></table></div>
      <p class="muted" style="font-size:13px">جمع هر نوع کارت همیشه برابر ${fa(m.config.nDecks)} نسخه است. حذفی‌های معلوم در کل مسابقه ثابت‌اند.</p>
      <div class="btn-row">
        <button class="btn" data-action="open-discards-edit">ویرایش حذفی‌های معلوم (${fa(discardKnownTotal)} معلوم • ${fa(inferredTotal)} استنتاجی از ${fa(d.discards)})</button>
      </div>
      ${m.trump !== null ? `<p style="margin-bottom:4px">حکم‌های باقی‌مانده نزد دیگران: دست‌کم <b>${fa(trumpB?.min ?? 0)}</b> و حداکثر <b>${fa(trumpB?.max ?? 0)}</b> نسخه (قطعی)
        ${rec && rec.trumpRemainingExpected >= 0 ? `• میانگین نمونه‌ها: <b>${fa(Math.round(rec.trumpRemainingExpected * 10) / 10)}</b> (تخمین)` : ''}</p>` : ''}
      <p style="margin-top:4px">سرِ باقی‌ماندهٔ هر خال (بالاترین کارتِ هنوز ممکن):</p>
      <div>${heads.map((h) => `<span class="chip">${cardHTML(h.id, { size: 'mini' })} ${esc(cardNameFa(h.id))} × ${fa(h.left)}</span>`).join('') || '<span class="muted">کارتی نمانده است.</span>'}</div>
    </div>
    <h3>بازیکنان — لمس برای ثبت کارت‌های معلوم</h3>
    ${playerCards}
    <button class="btn primary" data-action="nav" data-target="live" style="width:100%">بازگشت به میز</button>`;
}

// ─── ویرایش کارت‌های معلوم یک بازیکن ────────────────────────────────
function knownMaxFor(m: MatchState, seat: number, cardId: number): number {
  const played = playedCounts(m);
  const mine = m.userHand ? countCards(m.userHand)[cardId] : 0;
  const inferred = inferredDiscardCounts(m)[cardId];
  let others = 0;
  m.knownOthers.forEach((k, st) => { if (st !== seat) others += k[cardId] ?? 0; });
  return Math.max(0, m.config.nDecks - played[cardId] - mine - m.discardsKnown[cardId] - inferred - others);
}

function knownEditHTML(): string {
  const m = App.match!;
  const ed = App.knownEdit!;
  const seat = ed.seat;
  const groups = [0, 1, 2, 3].map((su) => {
    const cards = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0].map((rankIdx) => {
      const id = su * 13 + rankIdx;
      const c = ed.counts[id] ?? 0;
      const max = knownMaxFor(m, seat, id);
      return `<button type="button" class="playing-card mini grid-card suit-${su}${c ? ' selected' : ''}" data-action="known-card" data-card="${id}" ${c >= max ? 'disabled' : ''}
        aria-label="${esc(cardNameFa(id))}${c ? `، ${fa(c)} نسخه معلوم` : ''}"><span class="rk">${rankLabel(rankIdx)}</span><span class="sym">${suitSymbol(su as Suit)}</span>${c > 1 ? `<span class="card-badge">${fa(c)}</span>` : ''}</button>`;
    }).join('');
    return `<div class="suit-group"><h3><span class="suit-${su}">${suitSymbol(su as Suit)}</span> ${suitName(su as Suit)}</h3><div class="cards-row">${cards}</div></div>`;
  }).join('');
  const total = ed.counts.reduce((a, b) => a + b, 0);
  const trayItems: string[] = [];
  for (let id = 0; id < 52; id++) {
    const c = ed.counts[id] ?? 0;
    if (c) trayItems.push(`<span class="chip">${esc(cardNameFa(id))} × ${fa(c)} <button type="button" class="mini-btn" data-action="known-minus" data-card="${id}" aria-label="کم کردن ${esc(cardNameFa(id))}">−</button></span>`);
  }
  return `
    <h3 style="margin-top:0">کارت‌های معلومِ ${esc(playerName(seat))}</h3>
    <p class="muted" style="font-size:13px">فقط کارت‌هایی را بزنید که در دست فعلیِ همین پخش، قطعاً دیده‌اید. برای چند دسته هر لمس یک نسخه است. مشاهدهٔ دوبارهٔ همان کارت، نسخهٔ تازه نیست.</p>
    <p>ثبت‌شده: <b>${fa(total)}</b> از ${fa(capacities(m)[seat])} ظرفیت باقی‌مانده</p>
    <div class="card-grid">${groups}</div>
    ${trayItems.length ? `<div class="selected-tray" style="margin-top:10px">${trayItems.join('')}</div>` : ''}
    <div class="btn-row" style="margin-top:14px">
      <button class="btn primary" data-action="known-save">ثبت</button>
      <button class="btn" data-action="known-clear">پاک کردن همه</button>
      <button class="btn ghost" data-action="modal-close">لغو</button>
    </div>`;
}

export function openPlayerPanel(seat: number): void {
  const m = App.match;
  if (!m) return;
  if (seat === m.userSeat) { App.show('analysis'); return; }
  App.knownEdit = { seat, counts: [...m.knownOthers[seat]] };
  openModal(knownEditHTML());
}

// ─── تاریخچه و بازپخش ────────────────────────────────────────────────
export function renderHistory(el: HTMLElement): void {
  const m = App.match;
  if (!m) { el.innerHTML = '<p>بازی فعالی نیست.</p>'; return; }
  const trickHtml = (plays: { seat: number; cardId: number; violation?: boolean }[], winner: number | null, idx: number, isCurrent: boolean) => {
    const entries = plays.map((p, pi) => `
      <button type="button" class="play-entry${winner === p.seat ? ' is-winner' : ''}" data-action="hist-edit" data-trick="${idx}" data-play="${pi}" data-current="${isCurrent ? 1 : 0}"
        aria-label="اصلاح ${esc(cardNameFa(p.cardId))} از ${esc(playerName(p.seat))}">
        ${cardHTML(p.cardId, { size: 'mini' })}
        <span class="who">${p.seat === m.userSeat ? 'من' : esc(playerName(p.seat))}</span>
        ${p.violation ? '<span class="viol">تخلف ثبت‌شده</span>' : ''}
        ${winner === p.seat ? '<span class="who" style="color:var(--gold)">♛ برنده</span>' : ''}
      </button>`).join('');
    return `<div class="trick-row">
      <div><b>دست ${fa(idx + 1)}</b> ${isCurrent ? '<span class="badge teamscore">در جریان</span>' : winner !== null ? `<span class="muted">• برنده: ${esc(playerName(winner))} (${esc(teamLabel(teamOfSeat(winner, m.config.nPlayers), m.players, m.config.nPlayers))})</span>` : ''}</div>
      <div class="trick-plays">${entries}</div>
    </div>`;
  };
  const done = m.tricks.map((t, i) => trickHtml(t.plays, t.winnerSeat, i, false)).join('');
  const current = m.currentTrick && m.currentTrick.plays.length ? trickHtml(m.currentTrick.plays, m.currentTrick.winnerSeat, m.tricks.length, true) : '';
  el.innerHTML = `
    <h2 style="margin-top:2px">تاریخچهٔ حرکت‌ها</h2>
    <p class="muted" style="font-size:13px">لمس هر کارت، اصلاح همان حرکت است. برندهٔ هر دست با اولین نسخهٔ هم‌قدرت تعیین شده است. پیشنهادِ نشان‌داده‌شده در لحظهٔ حرکت داخل رخدادها ثبت است و به تحلیلِ همان لحظه، اطلاعات بعدی نشت نمی‌کند.</p>
    <div class="btn-row" style="margin-bottom:12px">
      <button class="btn" data-action="undo" ${App.undoStack.length ? '' : 'disabled'}>↩ یک حرکت برگرد</button>
      <button class="btn" data-action="redo" ${App.redoStack.length ? '' : 'disabled'}>بازگردانی ↪</button>
      <button class="btn" data-action="export-match">خروجی پشتیبان</button>
      <button class="btn primary" data-action="replay-open">بازپخش قدم‌به‌قدم</button>
    </div>
    ${current}${[...m.tricks].reverse().map((t, ri) => trickHtml(t.plays, t.winnerSeat, m.tricks.length - 1 - ri, false)).join('')}
    ${!m.tricks.length && !current ? '<p class="muted">هنوز حرکتی ثبت نشده است.</p>' : ''}
    <button class="btn primary" data-action="nav" data-target="live" style="width:100%;margin-top:8px">بازگشت به میز</button>`;
}

function possibleTypesAfterEdit(m: MatchState, seat: number, excludeCard: number): number[] {
  if (m.practice) {
    const set = new Set([...(m.practice.hands[seat] ?? []), excludeCard]);
    return [...set];
  }
  if (seat === m.userSeat) {
    const set = new Set([...(m.userHand ?? []), excludeCard]);
    return [...set];
  }
  const played = playedCounts(m);
  played[excludeCard] = Math.max(0, played[excludeCard] - 1);
  const mine = m.userHand ? countCards(m.userHand) : new Array(52).fill(0);
  const out: number[] = [];
  for (let id = 0; id < 52; id++) {
    let known = 0;
    for (const k of m.knownOthers) known += k[id] ?? 0;
    const left = m.config.nDecks - played[id] - mine[id] - known - m.discardsKnown[id];
    if (left > 0 || (m.knownOthers[seat][id] ?? 0) > 0 || id === excludeCard) out.push(id);
  }
  return out;
}

export function openEditPlay(trickIndex: number, playIndex: number, isCurrent: boolean): void {
  const m = App.match;
  if (!m) return;
  const trick = isCurrent ? m.currentTrick : m.tricks[trickIndex];
  if (!trick || !trick.plays[playIndex]) return;
  const play = trick.plays[playIndex];
  const candidates = possibleTypesAfterEdit(m, play.seat, play.cardId).sort((a, b) => (b % 13) - (a % 13));
  openModal(`
    <h3 style="margin-top:0">اصلاح حرکت دست ${fa(trickIndex + 1)} — ${esc(playerName(play.seat))}</h3>
    <p class="muted" style="font-size:13px">کارت فعلی: <b>${esc(cardNameFa(play.cardId))}</b>. کارت تازه را انتخاب کنید. اگر برندهٔ دست عوض شود و دست‌های بعدی به آن وابسته باشند، برنامه ناسازگاری را نشان می‌دهد و بی‌صدا چیزی را جابه‌جا نمی‌کند.</p>
    <div class="cards-row" style="max-height:46dvh;overflow-y:auto">
      ${candidates.map((id) => `<button type="button" class="playing-card suit-${Math.floor(id / 13)}${id === play.cardId ? ' legal-rec' : ''}" data-action="edit-pick" data-trick="${trickIndex}" data-play="${playIndex}" data-current="${isCurrent ? 1 : 0}" data-card="${id}" aria-label="${esc(cardNameFa(id))}"><span class="rk">${rankLabel(id % 13)}</span><span class="sym">${suitSymbol(Math.floor(id / 13) as Suit)}</span></button>`).join('')}
    </div>
    <div class="btn-row" style="margin-top:12px"><button class="btn ghost" data-action="modal-close">لغو</button></div>`);
}

// ─── منوی میز ────────────────────────────────────────────────────────
export function openLiveMenu(): void {
  const m = App.match;
  if (!m) return;
  openModal(`
    <h3 style="margin-top:0">${esc(m.tableName)} — منوی میز</h3>
    <div style="display:flex;flex-direction:column;gap:10px">
      <button class="btn" data-action="menu-nav" data-target="analysis">تحلیل و کارت‌های معلوم</button>
      <button class="btn" data-action="menu-nav" data-target="history">تاریخچه و اصلاح حرکت</button>
      <button class="btn" data-action="menu-nav" data-target="coach">مربی، پیشرفت و تمرین موقعیت‌ها</button>
      <button class="btn" data-action="open-discards-edit">ویرایش حذفی‌های معلوم</button>
      <button class="btn" data-action="export-match">خروجی پشتیبان (JSON)</button>
      <button class="btn" data-action="menu-nav" data-target="settings">تنظیمات نمایش و بودجهٔ تحلیل</button>
      ${m.practice ? '<button class="btn" data-action="practice-restart">پخش تمرینی تازه با بذر تازه</button>' : ''}
      <button class="btn danger-btn" data-action="menu-end-match">پایان دادن به این بازی و بایگانی</button>
      <button class="btn ghost" data-action="modal-close">بستن</button>
    </div>`);
}

// ─── اکشن‌های این ماژول ──────────────────────────────────────────────
export const liveActions: Record<string, (el: HTMLElement) => void | Promise<void>> = {
  'undo': () => { undoLast(); },
  'replay-open': () => { const m = App.match; if (m) replayIdx = replayTotal(m) - 1; renderReplay(); },
  'replay-prev': () => { replayIdx--; renderReplay(); },
  'replay-next': () => { replayIdx++; renderReplay(); },
  'redo': () => { redoLast(); },
  'quick-suit': (el) => {
    App.quickSuit = Number(el.dataset.suit) as Suit;
    App.render();
  },
  'quick-rank': async (el) => {
    const m = App.match;
    if (!m) return;
    const cur = currentSeat(m);
    // خال از خودِ دکمه خوانده می‌شود (هنگام رندر ثبت شده است) تا تغییر App.quickSuit
    // بین رندر و کلیک، کارتِ خال اشتباه نسازد و حرکت سالم رد شود.
    const ds = el.dataset.suit !== undefined ? (Number(el.dataset.suit) as Suit) : null;
    const qs = ds ?? App.quickSuit ?? ensureQuickSuit(m, cur ?? 0);
    if (cur === null || qs === null) return;
    const cardId = qs * 13 + Number(el.dataset.rank);
    await attemptPlay(cur, cardId);
  },
  'other-card': async (el) => {
    const m = App.match;
    if (!m) return;
    const cur = currentSeat(m);
    if (cur === null) return;
    await attemptPlay(cur, Number(el.dataset.card));
  },
  'my-card': async (el) => {
    const m = App.match;
    if (!m) return;
    await attemptPlay(m.userSeat, Number(el.dataset.card));
  },
  'play-best': async () => {
    const rec = App.rec.rec;
    const m = App.match;
    if (!rec || rec.best === null || !m) { toast('هنوز پیشنهادی آماده نیست.'); return; }
    await attemptPlay(m.userSeat, rec.best);
  },
  'rec-retry': () => {
    App.rec = { key: '', rec: null, loading: false, error: null, forSeat: -1 };
    App.render();
  },
  'table-card': (el) => {
    const m = App.match;
    if (!m || !m.currentTrick) return;
    const seat = Number(el.dataset.seat);
    const playIndex = m.currentTrick.plays.findIndex((p) => p.seat === seat);
    if (playIndex >= 0) openEditPlay(m.tricks.length, playIndex, true);
  },
  'hist-edit': (el) => {
    openEditPlay(Number(el.dataset.trick), Number(el.dataset.play), el.dataset.current === '1');
  },
  'edit-pick': (el) => {
    const ok = commit((s) => editPlay(s, Number(el.dataset.trick), Number(el.dataset.play), Number(el.dataset.card)));
    if (ok) { closeModal(); toast('حرکت اصلاح شد.', 'ok'); }
  },
  'open-player': (el) => openPlayerPanel(Number(el.dataset.seat)),
  'known-card': (el) => {
    const m = App.match; const ed = App.knownEdit;
    if (!m || !ed) return;
    const id = Number(el.dataset.card);
    if ((ed.counts[id] ?? 0) >= knownMaxFor(m, ed.seat, id)) { toast('بیش از نسخه‌های ممکن نیست.', 'error'); return; }
    ed.counts[id] = (ed.counts[id] ?? 0) + 1;
    openModal(knownEditHTML());
  },
  'known-minus': (el) => {
    const ed = App.knownEdit;
    if (!ed) return;
    const id = Number(el.dataset.card);
    ed.counts[id] = Math.max(0, (ed.counts[id] ?? 0) - 1);
    openModal(knownEditHTML());
  },
  'known-clear': () => {
    const ed = App.knownEdit;
    if (!ed) return;
    ed.counts = new Array(52).fill(0);
    openModal(knownEditHTML());
  },
  'known-save': () => {
    const ed = App.knownEdit;
    if (!ed) return;
    const ok = commit((s) => setKnownCards(s, ed.seat, [...ed.counts]));
    if (ok) { App.knownEdit = null; closeModal(); toast('کارت‌های معلوم ثبت شد.', 'ok'); }
  },
  'open-discards-edit': () => {
    const m = App.match;
    if (!m) return;
    closeModal();
    App.reg = { mode: 'discards-edit', counts: [...m.discardsKnown], locked: new Array(52).fill(0) };
    App.show('register');
  },
  'live-menu': () => openLiveMenu(),
  'menu-nav': (el) => { closeModal(); App.show(el.dataset.target ?? 'home'); },
  'menu-end-match': async () => {
    const m = App.match;
    if (!m) return;
    const ok = await confirmModal('پایان این بازی؟', 'بازی در سوابق بایگانی می‌شود و از میز فعال کنار می‌رود.', 'بله، پایان بده');
    if (!ok) return;
    closeModal();
    addArchive(m, 'پایان‌داده‌شده توسط کاربر');
    const { wipeMatch } = await import('./ui-common');
    await wipeMatch();
    App.show('home');
  },
  'practice-restart': () => {
    closeModal();
    const seed = Math.floor(Math.random() * 2 ** 31);
    commit((s) => {
      s.hakimSeat = s.hakimSeat; // حاکم ثابت
      s.roundNumber = s.roundNumber;
      beginDeal(s);
      initPracticeDeal(s, seed);
    });
    if (App.match?.phase === 'hakim-decision') App.show('trump'); else App.show('live');
  },
  'goto-phase': () => {
    const m = App.match;
    if (!m) return;
    if (m.phase === 'playing') App.show('live');
    else if (m.phase === 'hakim-decision' || m.phase === 'trump-choice') App.show('trump');
    else if (m.phase === 'round-ended' || m.phase === 'match-ended') App.show('report');
    else App.show('register');
  },
};
