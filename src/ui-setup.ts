// ─── صفحات خانه، تنظیم میز، ثبت کارت، انتخاب حکم، گزارش، تنظیمات ────
import {
  SUIT_NAMES_FA, SUIT_SYMBOLS, cardNameFa, countCards,
} from './core/cards';
import {
  DEFAULT_RULES, deriveTable, validateTableConfig,
  teamOfSeat, type TableConfig,
} from './core/rules';
import {
  RuleError, beginDeal, chooseTrump, capacities, completeHand, createMatch,
  inferredDiscardCounts, playedCounts, recordEvent, registerDiscards,
  registerFullHand, registerInitialCards, requestRedeal, startNextRound,
  userDehlokamEligible, type MatchState, type Phase,
} from './core/engine';
import { mulberry32, suitStrengthScore, type TrumpAdvice } from './core/ai';
import { shuffleInPlace } from './core/ai-helpers';
import {
  App, BUDGET_MS, addArchive, cardHTML, commit, confirmModal, derivedFor,
  esc, fa, findDrillByMoment, parseFaInt, persistDraft, persistMatch, persistSettings,
  playerName, runAnalysis, suitName, suitSymbol, toast,
} from './ui-common';
import { classifyMistake } from './core/coach';
import { neuralAvailable } from './core/neural';
import { analyzeDecisions } from './core/inference';
import { deleteTableTemplate, downloadJson, saveTableTemplate, listTables, validateImport, type ExportFile, type SavedTable } from './core/storage';

export function routeForMatch(m: MatchState): string {
  switch (m.phase) {
    case 'playing': return 'live';
    case 'round-ended': case 'match-ended': return 'report';
    case 'hakim-decision': case 'trump-choice': return 'trump';
    default: return 'register';
  }
}

export function teamLabel(teamIdx: number, players: { name: string }[], nPlayers: number): string {
  const members: string[] = [];
  for (let seat = 0; seat < nPlayers; seat++) {
    if (teamOfSeat(seat, nPlayers) === teamIdx) members.push(players[seat].name);
  }
  return members.join(' + ') || `تیم ${fa(teamIdx + 1)}`;
}

const RANK_ORDER = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]; // A..2
const RANK_LABELS = ['A', 'K', 'Q', 'J', '10', '۹', '۸', '۷', '۶', '۵', '۴', '۳', '۲'];

/** شبکهٔ انتخاب کارت: چهار خال، ترتیب ثابت آس تا ۲ */
export function cardGridHTML(opts: {
  counts: number[];
  lockedCounts?: number[];
  maxFor: (cardId: number) => number;
  disabled?: (cardId: number) => boolean;
}): string {
  const groups = [0, 1, 2, 3].map((su) => {
    const cards = RANK_ORDER.map((rankIdx) => {
      const id = su * 13 + rankIdx;
      const count = opts.counts[id] ?? 0;
      const locked = opts.lockedCounts?.[id] ?? 0;
      const max = opts.maxFor(id);
      const lockedCls = locked > 0 ? ' locked' : '';
      const dis = opts.disabled?.(id) ?? count >= max;
      const sel = count > 0;
      return `<button type="button" class="playing-card mini grid-card suit-${su}${sel ? ' selected' : ''}${lockedCls}${dis && !sel ? ' impossible' : ''}"
        data-action="grid-card" data-card="${id}" ${dis && !sel ? 'disabled' : ''}
        aria-label="${esc(cardNameFa(id))}${count ? `، ${fa(count)} انتخاب‌شده` : ''}">${cardHTML(id, { size: 'mini', badge: count }).slice(
          cardHTML(id, { size: 'mini', badge: count }).indexOf('>') + 1,
        ).replace(/<\/span>$/, '')}</button>`;
    }).join('');
    return `<div class="suit-group"><h3><span class="suit-${su}" style="font-size:22px">${SUIT_SYMBOLS[su as 0 | 1 | 2 | 3]}</span> ${SUIT_NAMES_FA[su]}</h3><div class="cards-row">${cards}</div></div>`;
  }).join('');
  return `<div class="card-grid">${groups}</div>`;
}

function selectedTrayHTML(counts: number[], actionPrefix = 'grid'): string {
  const items: string[] = [];
  for (let id = 0; id < 52; id++) {
    const c = counts[id] ?? 0;
    if (!c) continue;
    items.push(`<span class="chip">${cardHTML(id, { size: 'mini' })} × ${fa(c)}
      <button type="button" class="mini-btn" data-action="${actionPrefix}-minus" data-card="${id}" aria-label="کم کردن ${esc(cardNameFa(id))}">−</button></span>`);
  }
  return items.length ? `<div class="selected-tray" style="margin-top:10px">${items.join('')}</div>` : '';
}

// ─── خانه ───────────────────────────────────────────────────────────
export function renderHome(el: HTMLElement): void {
  const m = App.match;
  const d = m ? deriveTable(m.config) : null;
  const target = m ? m.config.rules.targetScore : 3;
  const continueHtml = m && d ? `
    <div class="hero-card">
      <span class="hero-eyebrow">♠ بازی در جریان است</span>
      <div class="hero-title">${esc(m.tableName)} ${m.practice ? '<span class="badge partner">تمرین</span>' : ''}</div>
      <div class="hero-stats">
        <span class="chip">دور ${fa(m.roundNumber)}</span>
        <span class="chip">حکم: <b>${m.trump !== null ? `${suitSymbol(m.trump)} ${suitName(m.trump)}` : 'هنوز انتخاب نشده'}</b></span>
        <span class="chip">هدف مسابقه: ${fa(target)} امتیاز</span>
      </div>
      <div style="margin-top:12px">
        ${m.scores.map((sc, t) => `
          <div class="scorebar-row">
            <span class="sb-label" style="color:#EFF6F1">${esc(teamLabel(t, m.players, m.config.nPlayers))}</span>
            <span class="sb-val" style="color:#EFF6F1">${fa(sc)} / ${fa(target)}</span>
            <span class="scorebar" style="background:rgba(255,255,255,.18)"><i style="width:${Math.min(100, Math.round((sc / Math.max(1, target)) * 100))}%"></i></span>
          </div>`).join('')}
      </div>
      <div style="margin-top:14px" class="btn-row">
        <button class="btn gold-btn" data-action="continue-match">ادامهٔ بازی</button>
        <button class="btn ghost" data-action="nav" data-target="history" style="color:#EFF6F1;border-color:rgba(255,255,255,.4)">تاریخچه</button>
      </div>
    </div>` : `
    <div class="hero-card">
      <div class="hero-grid">
        <div class="hero-copy">
          <span class="hero-eyebrow">♠ مشاور آفلاین میز حکم</span>
          <div class="hero-title">حکم‌یار؛ حافظهٔ دومِ میز شما</div>
          <p class="hero-lead">کارت‌ها را با یک یا دو لمس ثبت کنید؛ حکم‌یار خالی‌ها را قطعی استنتاج می‌کند، قدرت هر کارت را نشان می‌دهد و دلیل پیشنهادش را می‌گوید. همه‌چیز آفلاین روی همین گوشی می‌ماند.</p>
          <div class="btn-row" style="max-width:420px">
            <button class="btn gold-btn" data-action="new-game">شروع بازی</button>
            <button class="btn ghost" data-action="practice-shortcut" style="color:#EFF6F1;border-color:rgba(255,255,255,.4)">تمرین با ربات‌ها</button>
          </div>
          <div class="hero-stats">
            <span class="chip">♥ قوانین خانوادگی شما</span>
            <span class="chip">♦ بدون نیاز به اینترنت</span>
            <span class="chip">♣ مربی و تمرین موقعیت</span>
          </div>
        </div>
        <div class="hero-fan" aria-hidden="true">
          <span class="hf hf1"><span class="hf-rk">A</span><span class="hf-sym">♠</span></span>
          <span class="hf hf2"><span class="hf-rk">K</span><span class="hf-sym">♥</span></span>
          <span class="hf hf3"><span class="hf-rk">Q</span><span class="hf-sym">♦</span></span>
        </div>
      </div>
    </div>`;

  const tablesHtml = App.tables.length ? `
    <div class="card-panel"><h3>میزهای ذخیره‌شده</h3>
    ${App.tables.map((t, i) => `
      <div class="switch-row">
        <div><b>${esc(t.tableName)}</b><div class="desc">${fa((t.config as TableConfig).nPlayers)} نفره • ${fa((t.config as TableConfig).nDecks)} دسته • ذخیره‌شده در ${fa(new Date(t.savedAt).toLocaleDateString('fa-IR'))}</div></div>
        <div class="btn-row" style="flex:none">
          <button class="btn" data-action="load-table" data-table="${i}">باز کردن</button>
          <button class="mini-btn" data-action="delete-table" data-table="${i}" aria-label="حذف میز ${esc(t.tableName)}">✕</button>
        </div>
      </div>`).join('')}
    </div>` : '';

  const archiveHtml = App.archive.length ? `
    <div class="card-panel"><h3>سوابق (بایگانی محلی)</h3>
    ${App.archive.map((a, i) => `
      <div class="switch-row">
        <div><b>${esc(a.tableName)}</b><div class="desc">${esc(a.summaryFa)} • ${fa(new Date(a.at).toLocaleDateString('fa-IR'))}</div></div>
        <div class="btn-row" style="flex:none">
          <button class="btn" data-action="load-archive" data-idx="${i}">بارگذاری</button>
          <button class="mini-btn" data-action="delete-archive" data-idx="${i}" aria-label="حذف سابقه">✕</button>
        </div>
      </div>`).join('')}
    </div>` : '';

  el.innerHTML = `
    ${continueHtml}
    <div class="menu-grid">
      <button class="menu-item" data-action="new-game"><span class="ic">♠</span>بازی جدید<span class="mi-desc">میز تازه با قوانین شما</span></button>
      <button class="menu-item" data-action="practice-shortcut"><span class="ic">▶</span>تمرین با ربات‌ها<span class="mi-desc">دست‌گرمی بدون مسابقه</span></button>
      <button class="menu-item" data-action="nav" data-target="coach"><span class="ic">✦</span>مربی و پیشرفت<span class="mi-desc">نقاط ضعف و تمرین موقعیت</span></button>
      <button class="menu-item" data-action="import-file"><span class="ic">⇪</span>ورود فایل (JSON)<span class="mi-desc">بازیابی پشتیبان</span></button>
      <button class="menu-item" data-action="nav" data-target="settings"><span class="ic">⚙</span>تنظیمات<span class="mi-desc">نمایش و بودجهٔ تحلیل</span></button>
    </div>
    ${m ? `<div class="btn-row" style="margin-bottom:12px">
      <button class="btn" data-action="export-match">خروجی پشتیبان این بازی</button>
      <button class="btn" data-action="save-template">ذخیرهٔ این میز</button>
    </div>` : ''}
    ${tablesHtml}
    ${archiveHtml}
    <div class="card-panel">
      <h3>نکتهٔ مهم</h3>
      <p>دادهٔ بازی فقط روی همین مرورگر ذخیره می‌شود. موقع تعویض گوشی یا پاک‌کردن دادهٔ مرورگر، از «خروجی پشتیبان» فایل بگیرید. برنامه بعد از نصب و اولین بارگذاری کاملاً آفلاین کار می‌کند.</p>
    </div>`;
}

// ─── تنظیم میز ──────────────────────────────────────────────────────
export function renderSetup(el: HTMLElement): void {
  const dr = App.draft;
  const cfg: TableConfig = { nPlayers: dr.nPlayers, nDecks: dr.nDecks, rules: dr.rules };
  const d = deriveTable(cfg);
  const err = validateTableConfig(cfg);
  const seatsHtml = dr.names.map((name, i) => {
    const team = teamOfSeat(i, dr.nPlayers);
    const partner = dr.nPlayers % 2 === 0 ? (i + dr.nPlayers / 2) % dr.nPlayers : -1;
    return `<div class="setup-seat" draggable="true" data-seat-row="${i}">
      <button class="mini-btn" data-action="seat-up" data-seat="${i}" aria-label="جابه‌جایی به بالا">↑</button>
      <button class="mini-btn" data-action="seat-down" data-seat="${i}" aria-label="جابه‌جایی به پایین">↓</button>
      <span class="team-dot team-${team}" title="${partner >= 0 ? `تیم ${fa(team + 1)}` : `تیم ${fa(team + 1)} (مستقل)`}" aria-hidden="true"></span>
      <span class="badge" title="ترتیب بازی">${fa(i + 1)}</span>
      <input type="text" value="${esc(name)}" data-name-input="${i}" maxlength="40" aria-label="نام نفر ${fa(i + 1)}" />
      <button class="tag-btn ${dr.hakimSeat === i ? 'on-hakim' : ''}" data-action="seat-hakim" data-seat="${i}" aria-label="حاکم: ${esc(name)}">♛ حاکم</button>
      <button class="tag-btn ${dr.userSeat === i ? 'on-me' : ''}" data-action="seat-me" data-seat="${i}" aria-label="من: ${esc(name)}">من</button>
      <span class="chip seat-team-note">${partner >= 0 ? `یار: صندلی ${fa(partner + 1)}` : `تیم ${fa(team + 1)}`}</span>
    </div>`;
  }).join('');

  el.innerHTML = `
    <h2 style="margin-top:2px">چیدن میز</h2>
    <div class="card-panel">
      <div class="field"><label for="table-name">نام میز</label>
        <input type="text" id="table-name" value="${esc(dr.tableName)}" data-draft-text="tableName" maxlength="40" /></div>
      <div class="field"><label>تعداد نفرات (حداقل ۳)</label>
        <div class="stepper" role="group" aria-label="تعداد نفرات">
          <button class="step-btn" data-action="step-n" data-delta="-1" aria-label="کم کردن نفرات">−</button>
          <input type="text" inputmode="numeric" value="${fa(dr.nPlayers)}" data-num-input="nPlayers" aria-label="تعداد نفرات با عدد" />
          <button class="step-btn" data-action="step-n" data-delta="1" aria-label="زیاد کردن نفرات">+</button>
        </div>
        <div class="muted" style="font-size:13px">عدد فارسی یا لاتین هر دو پذیرفته می‌شود. سقفی جز ظرفیت دسته‌ها نیست.</div>
      </div>
      <div class="field"><label>تعداد دستهٔ کامل (حداقل ۱)</label>
        <div class="stepper" role="group" aria-label="تعداد دسته">
          <button class="step-btn" data-action="step-d" data-delta="-1" aria-label="کم کردن دسته">−</button>
          <input type="text" inputmode="numeric" value="${fa(dr.nDecks)}" data-num-input="nDecks" aria-label="تعداد دسته با عدد" />
          <button class="step-btn" data-action="step-d" data-delta="1" aria-label="زیاد کردن دسته">+</button>
        </div>
      </div>
      <div class="derived-box" aria-live="polite">
        <div class="cell"><span class="muted">کارت هر نفر (H)</span><b>${fa(d.handSize)}</b></div>
        <div class="cell"><span class="muted">کارت حذفی (R)</span><b>${fa(d.discards)}</b></div>
        <div class="cell"><span class="muted">حد نصاب برد دور (W)</span><b>${fa(d.winTricks)}</b></div>
        <div class="cell"><span class="muted">تعداد تیم</span><b>${fa(d.teamCount)}</b></div>
      </div>
      <p class="muted" style="font-size:13px">جهت بازی خلاف عقربه‌های ساعت است؛ هر نفر کارت را به نفر سمت راستش می‌دهد. برای ${fa(dr.nPlayers)} نفره، ${dr.nPlayers % 2 === 0 ? `صندلی روبه‌رو یار است.` : 'همه تیم مستقل‌اند.'}</p>
    </div>

    <div class="card-panel">
      <h3>صندلی‌ها و نوبت</h3>
      <p class="muted" style="font-size:13px">نام هر نفر را بنویسید، «من» و تاج «حاکم» را بزنید. جابه‌جایی صندلی با کشیدن یا دکمه‌های ↑ ↓ انجام می‌شود. آس‌کشی بیرون برنامه انجام شده است.</p>
      <div class="setup-seats">${seatsHtml}</div>
    </div>

    <details class="adv">
      <summary>قواعد پیشرفته (اختیاری)</summary>
      <div style="margin-top:10px">
        ${ruleNumberField('targetScore', 'امتیاز هدف مسابقه', dr.rules.targetScore)}
        ${ruleNumberField('normalPoints', 'امتیاز برد عادی', dr.rules.normalPoints)}
        ${ruleNumberField('katPoints', 'امتیاز کت (تیم حاکم، همهٔ دیگران صفر)', dr.rules.katPoints)}
        ${ruleNumberField('hakimKatPoints', 'امتیاز حاکم‌کتی (تیم غیرحاکم)', dr.rules.hakimKatPoints)}
        ${ruleNumberField('initialCount', 'کارت اولیهٔ دید حاکم (F)', dr.rules.initialCount)}
        <div class="field"><label for="win-override">حد نصاب برد دور (W) — خالی یعنی پیش‌فرض خانواده</label>
          <input type="text" inputmode="numeric" id="win-override" value="${dr.rules.winTricksOverride === null ? '' : fa(dr.rules.winTricksOverride)}" data-rule-num="winTricksOverride" placeholder="پیش‌فرض" /></div>
        <div class="switch-row"><div>ده‌لو کم<div class="desc">حاکم می‌تواند قبل از انتخاب حکم، با نشان دادن کارت‌های اولیه پخش مجدد بخواهد.</div></div>
          <input type="checkbox" class="switch" data-rule-check="allowDehlokam" ${dr.rules.allowDehlokam ? 'checked' : ''} aria-label="فعال بودن ده‌لو کم" /></div>
        <div class="switch-row"><div>امتیاز ویژه وقتی فقط یک دست ممکن است<div class="desc">پیش‌فرض خانواده: بله (طبق تعریف، همهٔ دیگران صفرند).</div></div>
          <input type="checkbox" class="switch" data-rule-check="specialScoreSingleTrick" ${dr.rules.specialScoreSingleTrick ? 'checked' : ''} aria-label="امتیاز ویژه در تک‌دست" /></div>
        <button class="btn" data-action="reset-rules" style="margin-top:10px">بازگشت قواعد به پیش‌فرض خانواده</button>
      </div>
    </details>

    <div class="card-panel">
      <h3>حالت تمرین</h3>
      <div class="switch-row"><div>تمرین با ربات‌ها<div class="desc">برنامه خودش کارت می‌دهد و به جای بقیه بازی می‌کند؛ هرگز وارد مسابقهٔ واقعی نمی‌شود.</div></div>
        <input type="checkbox" class="switch" data-draft-check="practice" ${dr.practice ? 'checked' : ''} aria-label="حالت تمرین" /></div>
      <div class="switch-row"><div>ربات قوی (PIMC پیش‌فرض)<div class="desc">برای بازی مستقیم با قوی‌ترین موتور سنجش‌شده؛ خاموش یعنی بازی تاکتیکی سریع‌تر.</div></div>
        <input type="checkbox" class="switch" data-draft-check="practiceSmart" ${dr.practiceSmart ? 'checked' : ''} aria-label="ربات قوی" /></div>
      <div class="switch-row"><div>نمایش آموزشی دست‌ها<div class="desc">در پایان دور دست کامل همه دیده می‌شود.</div></div>
        <input type="checkbox" class="switch" data-draft-check="educational" ${dr.educational ? 'checked' : ''} aria-label="نمایش آموزشی" /></div>
    </div>

    ${err ? `<p class="danger" role="alert" style="font-weight:700">${esc(err)}</p>` : ''}
    <div class="btn-row">
      <button class="btn primary" data-action="start-match" ${err ? 'disabled' : ''}>شروع ${dr.practice ? 'تمرین' : 'مسابقه'}</button>
      <button class="btn" data-action="save-template-draft">ذخیرهٔ میز</button>
    </div>
    <p class="muted" style="font-size:13px">خلاصهٔ قوانین خانواده: زمینه باید پاسخ داده شود ولی لازم نیست بالاتر زده شود؛ اگر حکمی روی زمین باشد بالاترین حکم می‌برد. رسیدن به W دور را تمام می‌کند، وگرنه تا دست آخر ادامه دارد. تساوی رتبهٔ اول امتیازی ندارد.</p>`;
}

function ruleNumberField(key: keyof typeof DEFAULT_RULES, label: string, value: number): string {
  return `<div class="field"><label for="rule-${key}">${label}</label>
    <input type="text" inputmode="numeric" id="rule-${key}" value="${fa(value)}" data-rule-num="${key}" /></div>`;
}

export function syncDraftNames(): void {
  const dr = App.draft;
  while (dr.names.length < dr.nPlayers) dr.names.push(`نفر ${dr.names.length + 1}`);
  dr.names = dr.names.slice(0, dr.nPlayers);
  if (dr.userSeat >= dr.nPlayers) dr.userSeat = 0;
  if (dr.hakimSeat >= dr.nPlayers) dr.hakimSeat = 0;
}

export async function startMatchFromDraft(): Promise<void> {
  const dr = App.draft;
  syncDraftNames();
  const cfg: TableConfig = { nPlayers: dr.nPlayers, nDecks: dr.nDecks, rules: structuredClone(dr.rules) };
  const err = validateTableConfig(cfg);
  if (err) { toast(err, 'error'); return; }
  if (App.match && App.match.phase !== 'match-ended') {
    const ok = await confirmModal('جابه‌جایی بازی فعال؟', 'یک بازی در جریان است. بازی فعلی در سوابقِ همین مرورگر می‌ماند، اما جایگزین می‌شود. ادامه می‌دهید؟', 'بله، جایگزین کن');
    if (!ok) return;
    addArchive(App.match, 'ناتمام — هنگام شروع بازی تازه');
  }
  const practice = dr.practice;
  const state = createMatch({
    config: cfg,
    players: dr.names.map((name) => ({ name })),
    userSeat: dr.userSeat,
    hakimSeat: dr.hakimSeat,
    tableName: dr.tableName.trim() || 'میز حکم',
  });
  App.match = state;
  App.undoStack = [];
  App.redoStack = [];
  persistDraft();
  if (practice) {
    const seed = Math.floor(Math.random() * 2 ** 31);
    commit((s) => {
      beginDeal(s);
      initPracticeDeal(s, seed);
    }, { recordUndo: false });
    App.show('live');
  } else {
    const d = deriveTable(cfg);
    if (d.discards === 0) {
      commit((s) => { s.discardsKnown = new Array(52).fill(0); beginDeal(s); }, { recordUndo: false });
    } else {
      commit((_s) => { /* ثبت حذفی در صفحهٔ ثبت کارت */ }, { recordUndo: false });
    }
    App.show(routeForMatch(App.match));
  }
  void persistMatch();
}

/** ساخت پخش تمرین داخل وضعیت (بدون نشت به تحلیلگر کاربر: تحلیل‌گر فقط نمای کاربر را می‌گیرد) */
export function initPracticeDeal(s: MatchState, seed: number): void {
  const d = deriveTable(s.config);
  const rng = mulberry32(seed);
  const pool: number[] = [];
  for (let i = 0; i < 52; i++) for (let k = 0; k < s.config.nDecks; k++) pool.push(i);
  shuffleInPlace(pool, rng);
  let ptr = 0;
  ptr += d.discards; // حذفی‌های تمرین پنهان‌اند (کاربر از آن‌ها خبر ندارد)
  const hands: number[][] = [];
  for (let seat = 0; seat < s.config.nPlayers; seat++) {
    hands.push(pool.slice(ptr, ptr + d.handSize));
    ptr += d.handSize;
  }
  s.practice = { seed, hands: hands.map((h) => [...h]), educational: App.draft.educational, botSmart: App.draft.practiceSmart };
  s.discardsKnown = new Array(52).fill(0);
  recordEvent(s, 'practice-started', { seed });
  if (s.hakimSeat === s.userSeat) {
    s.userInitialCards = hands[s.userSeat].slice(0, d.initialCount);
    s.userHand = [...hands[s.userSeat]];
    s.phase = 'hakim-decision';
  } else {
    const hakimF = hands[s.hakimSeat].slice(0, d.initialCount);
    let bestSuit: 0 | 1 | 2 | 3 = 0; let bs = -Infinity;
    for (const su of [0, 1, 2, 3] as const) {
      const sc = suitStrengthScore(hakimF, su);
      if (sc > bs) { bs = sc; bestSuit = su; }
    }
    s.trump = bestSuit;
    s.userHand = [...hands[s.userSeat]];
    s.phase = 'playing';
    recordEvent(s, 'trump-chosen', { trump: bestSuit, bySeat: s.hakimSeat });
  }
}

// ─── ثبت کارت‌ها ────────────────────────────────────────────────────
type RegMode = 'discards' | 'discards-edit' | 'initial' | 'complete' | 'full-hand';

function regModeForPhase(m: MatchState): RegMode | null {
  switch (m.phase) {
    case 'discard-registration': return 'discards';
    case 'deal-initial': return 'initial';
    case 'complete-hand': return 'complete';
    case 'hand-registration': return 'full-hand';
    default: return null;
  }
}

export function maxCopiesForReg(m: MatchState, mode: RegMode, cardId: number): number {
  const D = m.config.nDecks;
  if (mode === 'discards') return D;
  if (mode === 'discards-edit') {
    const played = playedCounts(m);
    const mine = m.userHand ? countCards(m.userHand)[cardId] : 0;
    let known = 0;
    for (const k of m.knownOthers) known += k[cardId] ?? 0;
    const inferred = inferredDiscardCounts(m)[cardId];
    return Math.max(0, D - played[cardId] - mine - known - inferred);
  }
  let base = D - m.discardsKnown[cardId];
  if (mode === 'complete' && m.userInitialCards) base -= countCards(m.userInitialCards)[cardId];
  return Math.max(0, base);
}

export function renderRegister(el: HTMLElement): void {
  const m = App.match;
  if (!m) { el.innerHTML = '<p>بازی فعالی نیست.</p>'; return; }
  const editMode = App.reg?.mode === 'discards-edit';
  const mode: RegMode = editMode ? 'discards-edit' : (regModeForPhase(m) ?? 'discards');
  if (!App.reg || App.reg.mode !== mode) {
    App.reg = {
      mode,
      counts: mode === 'discards' || mode === 'discards-edit' ? [...m.discardsKnown] : new Array(52).fill(0),
      locked: mode === 'complete' && m.userInitialCards ? countCards(m.userInitialCards) : new Array(52).fill(0),
    };
  }
  const reg = App.reg;
  const d = deriveTable(m.config);
  const selected = reg.counts.reduce((a, b) => a + b, 0);
  const titles: Record<RegMode, string> = {
    'discards': 'کارت‌های کنار گذاشته‌شده (حذفی)',
    'discards-edit': 'ویرایش حذفی‌های معلوم',
    'initial': `کارت‌های اولیهٔ حاکم (${fa(d.initialCount)} کارت اول)`,
    'complete': `تکمیل دست من (${fa(d.handSize - d.initialCount)} کارت باقی‌مانده)`,
    'full-hand': `دست کامل من (${fa(d.handSize)} کارت)`,
  };
  const hints: Record<RegMode, string> = {
    'discards': `از ${fa(d.discards)} کارتِ بیرون‌رفته فقط آن‌هایی را بزنید که هویتشان معلوم است؛ بقیه «نامعلوم» می‌مانند.`,
    'discards-edit': 'حذفی‌های معلومِ کل مسابقه را در هر لحظه می‌توانید اصلاح کنید؛ این شاهد در همهٔ دورها ثابت می‌ماند.',
    'initial': 'فقط کارت‌های اولیه را ثبت کنید؛ بعد حکم انتخاب می‌شود و بقیهٔ دست تکمیل می‌گردد.',
    'complete': 'کارت‌های اولیه با حاشیهٔ طلایی قفل‌اند و جزو دست نهایی هستند؛ بقیه را اضافه کنید.',
    'full-hand': 'همهٔ کارت‌های دستتان را بزنید؛ حکم قبلاً اعلام شده است.',
  };
  const expected = mode === 'discards' || mode === 'discards-edit' ? d.discards
    : mode === 'initial' ? d.initialCount
    : mode === 'complete' ? d.handSize - d.initialCount
    : d.handSize;
  const needExact = !(mode === 'discards' || mode === 'discards-edit');
  const confirmDisabled = needExact ? selected !== expected : selected > expected;

  el.innerHTML = `
    <h2 style="margin-top:2px">${titles[mode]}</h2>
    <p class="muted">${hints[mode]}</p>
    <div class="live-statusbar" style="margin-bottom:12px">
      <span class="score-pill">ثبت‌شده: ${fa(selected)} از ${fa(expected)}</span>
      ${mode === 'complete' ? `<span class="chip">کارت‌های اولیه قفل‌اند</span>` : ''}
      ${mode === 'discards' || mode === 'discards-edit' ? `<span class="chip">باقی نامعلوم است: ${fa(Math.max(0, expected - selected))}</span>` : ''}
      <span class="muted" style="font-size:13px">برای چند دسته، هر لمس یک نسخه اضافه می‌کند؛ کم کردن با دکمهٔ «−» در فهرست پایین است.</span>
    </div>
    ${cardGridHTML({ counts: reg.counts, lockedCounts: reg.locked, maxFor: (id) => maxCopiesForReg(m, mode, id) })}
    ${selectedTrayHTML(reg.counts)}
    <div class="sticky-actions btn-row">
      <button class="btn" data-action="reg-clear">پاک کردن انتخاب</button>
      ${mode === 'discards' ? `<button class="btn" data-action="reg-confirm">ثبت و ادامه (با ${fa(selected)} معلوم)</button>` : ''}
      ${mode === 'discards-edit' ? `<button class="btn primary" data-action="reg-confirm" ${confirmDisabled ? 'disabled' : ''}>ثبت حذفی‌ها</button>` : ''}
      ${needExact ? `<button class="btn primary" data-action="reg-confirm" ${confirmDisabled ? 'disabled' : ''}>تأیید (${fa(selected)}/${fa(expected)})</button>` : ''}
    </div>`;
}

export function confirmRegister(): void {
  const m = App.match;
  const reg = App.reg;
  if (!m || !reg) return;
  const cards: number[] = [];
  for (let i = 0; i < 52; i++) for (let k = 0; k < (reg.counts[i] ?? 0); k++) cards.push(i);
  const mode = reg.mode;
  App.reg = null;
  const ok = commit((s) => {
    if (mode === 'discards' || mode === 'discards-edit') registerDiscards(s, [...reg.counts]);
    else if (mode === 'initial') registerInitialCards(s, cards);
    else if (mode === 'complete') completeHand(s, cards);
    else registerFullHand(s, cards);
  });
  if (!ok) { App.reg = { mode, counts: reg.counts, locked: reg.locked }; return; }
  App.trumpAdvice = null;
  App.show(routeForMatch(App.match!));
}

// ─── انتخاب حکم ─────────────────────────────────────────────────────
export function renderTrump(el: HTMLElement): void {
  const m = App.match;
  if (!m) { el.innerHTML = '<p>بازی فعالی نیست.</p>'; return; }
  const d = deriveTable(m.config);
  if (m.phase === 'trump-choice') {
    el.innerHTML = `
      <h2 style="margin-top:2px">حکم اعلام‌شده</h2>
      <p>حاکم <b>${esc(playerName(m.hakimSeat))}</b> حکم را انتخاب کرده است. یک خال را انتخاب کنید:</p>
      <div class="trump-choices">
        ${([0, 1, 2, 3] as const).map((su) => `
          <button class="trump-choice-btn suit-${su}" data-action="trump-pick" data-suit="${su}" aria-label="حکم ${SUIT_NAMES_FA[su]}"><span class="tc-sym" aria-hidden="true">${SUIT_SYMBOLS[su]}</span><span class="tc-name">${SUIT_NAMES_FA[su]}</span><span class="tc-hint">حکمِ اعلام‌شده</span></button>`).join('')}
      </div>
      <div class="card-panel" style="margin-top:14px">
        <p class="muted" style="margin-top:0">حکم می‌تواند هر چهار خال باشد، حتی اگر حاکم آن خال را ندارد.</p>
        <button class="btn" data-action="other-redeal-note">ثبت اینکه حاکم پخش مجدد خواست</button>
        <div class="muted" style="font-size:13px;margin-top:6px">این فقط در تاریخچه ثبت می‌شود و کارت‌های پخش باطل را به دست کسی نسبت نمی‌دهد.</div>
      </div>`;
    return;
  }
  if (m.phase !== 'hakim-decision') {
    el.innerHTML = `<p>در این مرحله انتخاب حکمی نیست.</p><button class="btn" data-action="nav" data-target="home">خانه</button>`;
    return;
  }
  const initial = m.userInitialCards ?? [];
  const eligible = m.practice ? isPracticeDehlokam(m) : userDehlokamEligible(m);
  const advice = App.trumpAdvice;
  const maxTricks = advice ? Math.max(0.1, ...advice.options.map((o) => o.expectedTricks)) : 0;
  const suitButtons = ([0, 1, 2, 3] as const).map((su) => {
    const opt = advice?.options.find((o) => o.suit === su);
    const rec = advice && advice.best === su;
    const bar = opt ? `<span class="tc-bar" role="img" aria-label="${fa(Math.round(opt.expectedTricks * 10) / 10)} دست تخمینی"><i style="width:${Math.max(4, Math.round((opt.expectedTricks / maxTricks) * 100))}%"></i></span>` : '';
    return `<button class="trump-choice-btn suit-${su}${rec ? ' rec' : ''}" data-action="trump-pick" data-suit="${su}" aria-label="حکم ${SUIT_NAMES_FA[su]}${opt ? `، تخمین ${fa(Math.round(opt.expectedTricks * 10) / 10)} دست تیم حاکم` : ''}">
      <span class="tc-sym" aria-hidden="true">${SUIT_SYMBOLS[su]}</span><span class="tc-name">${SUIT_NAMES_FA[su]}</span>
      ${bar}
      ${opt ? `<small class="tc-est">تخمین ${fa(Math.round(opt.expectedTricks * 10) / 10)} دست تیم حاکم</small>` : '<small class="tc-est">در حال مقایسهٔ خال‌ها…</small>'}
      ${rec ? '<small class="tc-rec">♛ پیشنهاد حکم‌یار</small>' : ''}
    </button>`;
  }).join('');

  el.innerHTML = `
    <h2 style="margin-top:2px">انتخاب حکم — شما حاکمید</h2>
    <p class="muted">کارت‌های اولیهٔ شما (${fa(d.initialCount)} کارت):</p>
    <div class="cards-row" style="margin-bottom:12px">${initial.map((c) => cardHTML(c)).join('')}</div>
    ${eligible ? `
      <div class="card-panel" style="border-color:var(--gold)">
        <h3 style="margin-top:0">ده‌لو کم؟</h3>
        <p style="margin-top:0">هیچ‌یک از کارت‌های اولیه‌تان J، Q، K یا A نیست (۱۰ مجاز است). می‌توانید همین حالا همه را نشان دهید و پخش مجدد بخواهید؛ دفعاتش نامحدود است و حاکم و حذفی‌ها ثابت می‌مانند.
        ${advice?.redealExpectedTricks != null ? `<br>تخمین پخش تازه: حدود <b>${fa(Math.round(advice.redealExpectedTricks * 10) / 10)}</b> دست برای تیم حاکم، در برابر حدود <b>${fa(Math.round((advice.options[0]?.expectedTricks ?? 0) * 10) / 10)}</b> دست با نگه‌داشتن همین دست.</br>` : ''}</p>
        <div class="btn-row">
          <button class="btn gold-btn" data-action="redeal">نشان دادم، دوباره پخش شود</button>
          <button class="btn" data-action="keep-hand">همین دست را نگه می‌دارم</button>
        </div>
      </div>` : ''}
    ${App.trumpLoading ? `<p class="thinking"><span class="spinner"></span> در حال مقایسهٔ چهار خال…</p>` : ''}
    <p><b>حکم را انتخاب کنید:</b></p>
    <div class="trump-choices">${suitButtons}</div>
    <p class="muted" style="font-size:13px">${advice ? esc(advice.explanationFa) : 'چهار خال بر اساس کارت‌های اولیه و شبیه‌سازی پخش‌های ممکن مقایسه می‌شوند؛ اعدادِ روی دکمه‌ها تخمین‌اند، نه قطعیت.'}</p>
    ${m.practice && !eligible ? '<p class="muted">در تمرین، پس از انتخاب حکم بقیهٔ دستتان کامل می‌شود.</p>' : ''}`;
}

export function isPracticeDehlokam(m: MatchState): boolean {
  if (!m.config.rules.allowDehlokam || !m.userInitialCards) return false;
  return m.userInitialCards.every((c) => (c % 13) <= 8);
}

export async function refreshTrumpAdvice(): Promise<void> {
  const m = App.match;
  if (!m || m.phase !== 'hakim-decision' || !m.userInitialCards || App.trumpLoading) return;
  App.trumpLoading = true;
  try {
    const budget = Math.max(400, Math.min(1500, BUDGET_MS[App.settings.budget]));
    const advice = await runAnalysis<TrumpAdvice>('trump-advice', {
      fCards: m.userInitialCards,
      nPlayers: m.config.nPlayers,
      nDecks: m.config.nDecks,
      handSize: deriveTable(m.config).handSize,
      winTricks: deriveTable(m.config).winTricks,
      hakimSeat: m.hakimSeat,
      userSeat: m.userSeat,
      scores: m.scores,
      discardsKnown: m.discardsKnown,
      rules: m.config.rules,
      budgetMs: budget,
      seed: (Date.now() % 100000) + m.events.length,
      dehlokamEligible: m.practice ? isPracticeDehlokam(m) : userDehlokamEligible(m),
    }, budget + 4000);
    if (App.match === m) App.trumpAdvice = advice;
  } catch {
    App.trumpAdvice = null;
  } finally {
    App.trumpLoading = false;
    if (App.view === 'trump') App.render();
  }
}

export function pickTrump(suit: 0 | 1 | 2 | 3): void {
  const m = App.match;
  if (!m) return;
  const ok = commit((s) => {
    chooseTrump(s, suit);
    if (s.practice && s.hakimSeat === s.userSeat) {
      // در تمرین دست کامل از قبل پخش شده است
      s.userHand = [...s.practice.hands[s.userSeat]];
      s.phase = 'playing';
    }
  });
  if (ok && App.match) {
    App.trumpAdvice = null;
    App.show(routeForMatch(App.match));
  }
}

export function doRedeal(): void {
  const m = App.match;
  if (!m) return;
  if (m.practice) {
    const ok = commit((s) => {
      if (!isPracticeDehlokam(s)) throw new RuleError('not-dehlokam', 'این دست شرایط ده‌لو کم را ندارد.');
      recordEvent(s, 'redeal-requested', { shownCards: [...(s.userInitialCards ?? [])], practice: true });
      const seed = (s.practice!.seed + 7919 * (s.dealAttempt + 1)) | 0;
      s.dealAttempt++;
      initPracticeDeal(s, seed);
    });
    if (ok) { App.trumpAdvice = null; void refreshTrumpAdvice(); }
    return;
  }
  const ok = commit((s) => requestRedeal(s));
  if (ok) { App.trumpAdvice = null; App.show('register'); }
}

function decisionReviewHTML(m: MatchState): string {
  const reviews = analyzeDecisions(m.events, m.userSeat);
  if (!reviews.length) return '';
  const withRegret = reviews.filter((r) => r.regret !== null).sort((a, b) => (b.regret ?? 0) - (a.regret ?? 0)).slice(0, 8);
  const trendPts = reviews.filter((r) => r.bestMatchValue !== null);
  let trend = '';
  if (trendPts.length >= 2) {
    const W = 300; const H = 74; const padT = 14; const padB = 16;
    const X = (i: number): number => (i / (trendPts.length - 1)) * (W - 16) + 8;
    const Y = (v: number): number => H - padB - Math.max(0, Math.min(1, v)) * (H - padT - padB);
    const line = trendPts.map((r, i) => `${X(i).toFixed(1)},${Y(r.bestMatchValue ?? 0).toFixed(1)}`).join(' ');
    const area = `${X(0).toFixed(1)},${(H - padB).toFixed(1)} ${line} ${X(trendPts.length - 1).toFixed(1)},${(H - padB).toFixed(1)}`;
    const first = trendPts[0].bestMatchValue ?? 0;
    const last = trendPts[trendPts.length - 1].bestMatchValue ?? 0;
    const grid = [0.25, 0.5, 0.75].map((g) => `<line x1="8" x2="${W - 8}" y1="${Y(g).toFixed(1)}" y2="${Y(g).toFixed(1)}" stroke="rgba(255,255,255,.08)" stroke-dasharray="3 4" />`).join('');
    trend = `<p style="margin:10px 0 4px"><b>روند تخمین برد مسابقه</b> <span class="muted">(در لحظهٔ هر تصمیم؛ بدون استفاده از اطلاعات آینده)</span></p>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:80px;background:var(--surface-2);border:1px solid var(--line);border-radius:10px" role="img" aria-label="نمودار روند تخمین برد مسابقه">
        <defs><linearGradient id="trendFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="var(--mint)" stop-opacity=".35" /><stop offset="100%" stop-color="var(--mint)" stop-opacity="0" /></linearGradient></defs>
        ${grid}
        <polygon points="${area}" fill="url(#trendFill)" />
        <polyline points="${line}" fill="none" stroke="var(--mint)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" />
        <circle cx="${X(0).toFixed(1)}" cy="${Y(first).toFixed(1)}" r="3" fill="var(--surface-2)" stroke="var(--mint)" stroke-width="2" />
        <circle cx="${X(trendPts.length - 1).toFixed(1)}" cy="${Y(last).toFixed(1)}" r="3.5" fill="var(--mint)" />
        <text x="${(X(0) + 2).toFixed(1)}" y="${Math.max(11, Y(first) - 6).toFixed(1)}" font-size="10" fill="var(--muted)">${fa(Math.round(first * 100))}٪</text>
        <text x="${(X(trendPts.length - 1) - 2).toFixed(1)}" y="${Math.max(11, Y(last) - 6).toFixed(1)}" font-size="10" font-weight="bold" fill="var(--text)" text-anchor="end">${fa(Math.round(last * 100))}٪</text>
        <text x="8" y="${H - 4}" font-size="9" fill="var(--muted)">۰٪</text>
        <text x="${W - 8}" y="${H - 4}" font-size="9" fill="var(--muted)" text-anchor="end">۱۰۰٪</text>
      </svg>`;
  }
  const rows = withRegret.map((r) => {
    let cls: ReturnType<typeof classifyMistake> | null = null;
    if (r.chosenCardId !== null && r.bestCardId !== null && r.regret !== null && m.trump !== null) {
      let playsBefore: { seat: number; cardId: number }[] = [];
      if (r.roundNumber === m.roundNumber) {
        const trick = m.tricks[r.trickIndex];
        if (trick) {
          const idx = trick.plays.findIndex((p) => p.seat === m.userSeat);
          if (idx > 0) playsBefore = trick.plays.slice(0, idx).map((p) => ({ seat: p.seat, cardId: p.cardId }));
        }
      }
      cls = classifyMistake({
        chosenCardId: r.chosenCardId, bestCardId: r.bestCardId, regret: r.regret,
        trump: m.trump, leadSuit: playsBefore.length ? Math.floor(playsBefore[0].cardId / 13) : null,
        userSeat: m.userSeat, nPlayers: m.config.nPlayers, playsBefore,
        confidenceTier: r.confidence, samples: r.samples,
      });
    }
    const drill = findDrillByMoment(r.roundNumber, r.trickIndex);
    return `
    <div class="switch-row">
      <div>دور ${fa(r.roundNumber)}، دست ${fa(r.trickIndex + 1)}: شما <b>${r.chosenCardId !== null ? esc(cardNameFa(r.chosenCardId)) : '—'}</b> زدید
        ${r.bestCardId !== null && r.bestCardId !== r.chosenCardId ? `• پیشنهاد همان لحظه: <b>${esc(cardNameFa(r.bestCardId))}</b>` : '• مطابق پیشنهاد'}
        ${cls && cls.kind !== 'minor' ? `<div class="desc" style="margin-top:3px"><span class="chip estimate">${esc(cls.labelFa)}</span> ${esc(cls.tipFa)}</div>` : ''}</div>
      <span class="btn-row" style="flex:none">
        <span class="chip ${(r.regret ?? 0) > 0.08 ? 'estimate' : ''}">${(r.regret ?? 0) > 0.005 ? `اختلاف تخمینی ${fa(Math.round((r.regret ?? 0) * 100))} واحد درصد` : 'هم‌سطح'}</span>
        ${drill ? `<button class="btn" data-action="drill-open" data-id="${esc(drill.id)}">تمرین این موقعیت</button>` : ''}
      </span>
    </div>`;
  }).join('');
  return `<div class="card-panel"><h3 style="margin-top:0">بازبینی تصمیم‌های شما</h3>
    <p class="muted" style="font-size:13px">فقط اختلاف ارزشِ تخمینیِ لحظهٔ تصمیم؛ باختن یک دست به‌تنهایی اشتباه نیست و اطلاعاتِ بعدی به گذشته نشت نمی‌کند.</p>
    ${trend}${rows}</div>`;
}

// ─── گزارش پایان دور/مسابقه ─────────────────────────────────────────
export function renderReport(el: HTMLElement): void {
  const m = App.match;
  if (!m) { el.innerHTML = '<p>بازی فعالی نیست.</p>'; return; }
  const result = m.roundResult;
  const d = deriveTable(m.config);
  const teamRows = m.scores.map((sc, t) => {
    const gained = result && result.kind === 'win' && result.winningTeam === t ? result.points : 0;
    return `<tr><td>${esc(teamLabel(t, m.players, m.config.nPlayers))}${t === teamOfSeat(m.hakimSeat, m.config.nPlayers) ? ' ♛' : ''}</td>
      <td>${fa(result ? result.tricksByTeam[t] : 0)}</td><td>${gained ? `+${fa(gained)}` : '۰'}</td><td><b>${fa(sc)}</b></td></tr>`;
  }).join('');

  const practiceHands = m.practice && m.practice.educational ? `
    <div class="card-panel"><h3>دست‌های کامل این پخش (آموزشی)</h3>
    ${m.players.map((p, seat) => {
      const played = m.tricks.flatMap((t) => t.plays.filter((x) => x.seat === seat).map((x) => x.cardId));
      const all = [...played, ...(m.practice!.hands[seat] ?? [])];
      const bySuit = [0, 1, 2, 3].map((su) => all.filter((c) => Math.floor(c / 13) === su).sort((a, b) => b - a));
      return `<div style="margin-bottom:10px"><b>${esc(playerName(seat))}</b>${seat === m.userSeat ? ' (من)' : ''}
        <div class="cards-row" style="margin-top:4px">${bySuit.flat().map((c) => cardHTML(c, { size: 'mini' })).join('')}</div></div>`;
    }).join('')}
    </div>` : '';

  const ended = m.phase === 'match-ended';
  el.innerHTML = `
    <h2 style="margin-top:2px">${ended ? 'پایان مسابقه' : 'پایان دور'} ${fa(m.roundNumber)}</h2>
    ${result ? `<div class="report-hero">
      <div style="display:flex;gap:14px;align-items:center">
        <span class="rh-trophy" aria-hidden="true">${result.kind === 'draw' ? '🤝' : '🏆'}</span>
        <div>
          <div class="rh-title">${result.kind === 'draw' ? 'تساوی رتبهٔ اول' : `برد ${esc(teamLabel(result.winningTeam!, m.players, m.config.nPlayers))}`}
          ${result.pointsKind === 'kat' ? '— کت' : result.pointsKind === 'hakimKat' ? '— حاکم‌کتی' : result.pointsKind === 'normal' ? '— برد عادی' : ''}</div>
          <p class="muted" style="margin:4px 0 0">${esc(result.reasonFa)}</p>
        </div>
      </div>
      <div>
        ${m.scores.map((sc, t) => `
          <div class="scorebar-row">
            <span class="sb-label">${esc(teamLabel(t, m.players, m.config.nPlayers))}</span>
            <span class="sb-val">${fa(sc)} / ${fa(m.config.rules.targetScore)}</span>
            <span class="scorebar"><i style="width:${Math.min(100, Math.round((sc / Math.max(1, m.config.rules.targetScore)) * 100))}%"></i></span>
          </div>`).join('')}
      </div>
    </div>
    <div class="card-panel">
      <table class="data"><thead><tr><th>تیم</th><th>دست‌های این دور</th><th>امتیاز این دور</th><th>امتیاز مسابقه</th></tr></thead><tbody>${teamRows}</tbody></table>
      ${!ended ? `<p>حاکم دور بعد: <b>${esc(playerName(m.nextHakimSeat ?? m.hakimSeat))}</b> ${result.kind === 'draw' ? '(در تساوی ثابت می‌ماند)' : ''}</p>` : `
      <p>برندهٔ مسابقه: <b>${esc(teamLabel(m.matchWinnerTeam!, m.players, m.config.nPlayers))}</b></p>`}
    </div>` : '<p>دور هنوز تمام نشده است.</p>'}
    ${practiceHands}
    ${decisionReviewHTML(m)}
    <div class="btn-row">
      ${!ended ? `<button class="btn primary" data-action="next-round">پخش دور بعد</button>` : `<button class="btn primary" data-action="new-match-same">بازی دوباره با همین میز</button>`}
      <button class="btn" data-action="nav" data-target="history">بازپخش حرکت‌ها</button>
      <button class="btn" data-action="export-match">خروجی پشتیبان</button>
      <button class="btn ghost" data-action="nav" data-target="home">خانه</button>
    </div>
    <p class="muted" style="font-size:13px">حد نصاب این میز ${fa(d.winTricks)} دست از ${fa(d.handSize)} دست و هدف مسابقه ${fa(m.config.rules.targetScore)} امتیاز است.</p>`;
}

export function nextRound(): void {
  const m = App.match;
  if (!m) return;
  const ok = commit((s) => {
    startNextRound(s);
    if (s.practice) {
      const seed = ((s.practice.seed + 104729 * s.roundNumber) | 0);
      initPracticeDeal(s, seed);
    }
  });
  if (!ok) return;
  App.trumpAdvice = null;
  capacities(App.match!); // (محاسبهٔ ظرفیت برای اطمینان از سلامت وضعیت)
  App.show(routeForMatch(App.match!));
  if (App.match?.phase === 'hakim-decision') void refreshTrumpAdvice();
}

export function newMatchSameTable(): void {
  const m = App.match;
  if (!m) return;
  const cfg = structuredClone(m.config);
  const players = m.players.map((p) => ({ name: p.name }));
  const { userSeat, hakimSeat, tableName, practice } = m;
  const wasPractice = !!practice;
  addArchive(m, wasPractice ? 'تمرین' : `مسابقهٔ تمام‌شده — برنده: ${m.matchWinnerTeam !== null ? teamLabel(m.matchWinnerTeam, m.players, m.config.nPlayers) : '—'}`);
  const state = createMatch({ config: cfg, players, userSeat, hakimSeat, tableName });
  App.match = state;
  App.undoStack = [];
  App.redoStack = [];
  if (wasPractice) {
    const seed = Math.floor(Math.random() * 2 ** 31);
    commit((s) => { beginDeal(s); initPracticeDeal(s, seed); }, { recordUndo: false });
    App.show('live');
  } else {
    const d = deriveTable(cfg);
    if (d.discards === 0) commit((s) => beginDeal(s), { recordUndo: false });
    else commit(() => undefined, { recordUndo: false });
    App.show(routeForMatch(App.match));
  }
  void persistMatch();
}

// ─── تنظیمات ────────────────────────────────────────────────────────
export function renderSettings(el: HTMLElement): void {
  const s = App.settings;
  el.innerHTML = `
    <h2 style="margin-top:2px">تنظیمات</h2>
    <div class="card-panel">
      <h3>نمایش</h3>
      <div class="switch-row"><div>حالت روشن<div class="desc">پیش‌فرض تاریک است؛ برای نور کم محیط تاریک بهتر است.</div></div>
        <input type="checkbox" class="switch" data-setting="lightTheme" ${s.theme === 'light' ? 'checked' : ''} aria-label="حالت روشن" /></div>
      <div class="switch-row"><div>چهاررنگ<div class="desc">پیک مشکی، دل قرمز، خشت آبی، گشنیز سبز. نام خال کنار نماد می‌ماند.</div></div>
        <input type="checkbox" class="switch" data-setting="fourColor" ${s.fourColor ? 'checked' : ''} aria-label="چهاررنگ" /></div>
      <div class="switch-row"><div>متن درشت</div>
        <input type="checkbox" class="switch" data-setting="bigText" ${s.bigText ? 'checked' : ''} aria-label="متن درشت" /></div>
      <div class="switch-row"><div>چیدمان چپ‌دست<div class="desc">دکمه‌های اصلی پایینِ سمت چپ قرار می‌گیرند.</div></div>
        <input type="checkbox" class="switch" data-setting="leftHanded" ${s.leftHanded ? 'checked' : ''} aria-label="چپ‌دست" /></div>
    </div>
    <div class="card-panel">
      <h3>بازی</h3>
      <div class="switch-row"><div>لرزش هنگام ثبت حرکت</div>
        <input type="checkbox" class="switch" data-setting="vibration" ${s.vibration ? 'checked' : ''} aria-label="لرزش" /></div>
      <div class="switch-row"><div>روشن ماندن صفحه (Wake Lock)<div class="desc">در صورت پشتیبانی مرورگر؛ روشنایی سیستم را تغییر نمی‌دهد.</div></div>
        <input type="checkbox" class="switch" data-setting="wakeLock" ${s.wakeLock ? 'checked' : ''} aria-label="روشن ماندن صفحه" /></div>
      <div class="field" style="margin-top:12px"><label for="kb-mode">ورود حرکت دیگران</label>
        <select id="kb-mode" data-setting-select="keyboardMode">
          <option value="quick" ${s.keyboardMode === 'quick' ? 'selected' : ''}>کیبورد سریع خال + رتبه (۱–۲ لمس)</option>
          <option value="grid" ${s.keyboardMode === 'grid' ? 'selected' : ''}>شبکهٔ مستقیم کارت‌ها</option>
        </select></div>
      <div class="field"><label for="budget-sel">بودجهٔ تحلیل</label>
        <select id="budget-sel" data-setting-select="budget">
          <option value="economy" ${s.budget === 'economy' ? 'selected' : ''}>اقتصادی (۱۸۰–۲۵۰ میلی‌ثانیه)</option>
          <option value="fast" ${s.budget === 'fast' ? 'selected' : ''}>سریع (۲۵۰–۵۰۰ میلی‌ثانیه)</option>
          <option value="smart" ${s.budget === 'smart' ? 'selected' : ''}>هوشمند، پیش‌فرض (۵۰۰–۱۵۰۰ میلی‌ثانیه)</option>
          <option value="max" ${s.budget === 'max' ? 'selected' : ''}>حداکثر (۲–۵ ثانیه)</option>
        </select>
        <div class="muted" style="font-size:13px">این‌ها سقف‌اند، نه تأخیر اجباری. حرکت یکتا بی‌درنگ داده می‌شود.</div></div>
      <div class="field"><label for="algo-sel">موتور تحلیل (آزمایشی)</label>
        <select id="algo-sel" data-setting-select="algorithm">
          <option value="pimc" ${!s.algorithm || s.algorithm === 'pimc' ? 'selected' : ''}>PIMC — قوی‌ترین موتور سنجش‌شده؛ پیش‌فرض</option>
          <option value="pimc2" ${s.algorithm === 'pimc2' ? 'selected' : ''}>PIMC2 — آزمایشی (بدون برتری معنادار در سنجش‌ها)</option>
          <option value="omega" ${s.algorithm === 'omega' ? 'selected' : ''}>PIMC پیشرفته (Omega) — آزمایشی؛ وزن‌دهی رفتاری نرم روی حرکت‌های دیده‌شده</option>
          <option value="neural" ${s.algorithm === 'neural' ? 'selected' : ''} ${neuralAvailable() ? '' : 'disabled'}>شبکهٔ عصبی آموزش‌دیده + جست‌وجو (آزمایشی)${neuralAvailable() ? '' : ' (وزن‌ها در این نسخه موجود نیست)'}</option>
        </select>
        <div class="muted" style="font-size:13px">PIMC بر اساس کمپین جفت‌شدهٔ ۶۰۰ مسابقه انتخاب شد؛ neural و PIMC2 آزمایشی‌اند و برتری معنادار نسبت به PIMC نشان نداده‌اند. Omega در سنجش‌های جفت‌شده در سطح دور برتر بود (۵۲٪ در برابر ۴۷٪ در ۹۱۰ دور تجمیعی) ولی برتری مسابقه‌اش هنوز قطعی نیست؛ جزئیات: docs/OMEGA-AI.md. برای تمرین مستقیم با ربات قوی، PIMC و «ربات قوی» را فعال کنید.</div></div>
      <div class="field"><label for="power-sel">حالت قدرت شبکهٔ عصبی</label>
        <select id="power-sel" data-setting-select="powerMode">
          <option value="fast" ${s.powerMode === 'fast' ? 'selected' : ''}>سریع — فقط شبکه، پاسخ آنی (مناسب گوشی ضعیف)</option>
          <option value="balanced" ${!s.powerMode || s.powerMode === 'balanced' ? 'selected' : ''}>متعادل — شبکه + جست‌وجوی محدود</option>
          <option value="pro" ${s.powerMode === 'pro' ? 'selected' : ''}>حرفه‌ای — جست‌وجوی عمیق‌تر</option>
          <option value="ultimate" ${s.powerMode === 'ultimate' ? 'selected' : ''}>نهایی — بیشترین نمونه و وزن‌دهی رفتاری</option>
        </select>
        <div class="muted" style="font-size:13px">فقط وقتی موتور «شبکهٔ عصبی» انتخاب شده باشد اثر دارد. بودجه‌های زمانی بالا روی گوشی ضعیف نتیجه را دیرتر نشان می‌دهند؛ ثبت کارت هرگز منتظر تحلیل نمی‌ماند.</div></div>
    </div>
    <div class="card-panel">
      <h3>داده‌ها</h3>
      <div class="btn-row">
        <button class="btn" data-action="export-match">خروجی بازی فعال</button>
        <button class="btn" data-action="import-file">ورود فایل</button>
      </div>
      <div class="btn-row" style="margin-top:10px">
        <button class="btn danger-btn" data-action="reset-all">بازنشانی همهٔ داده‌های محلی…</button>
        <button class="btn" data-action="reset-settings">بازگشت تنظیمات نمایش به پیش‌فرض</button>
      </div>
      <p class="muted" style="font-size:13px">تنظیمات نمایشی هیچ‌وقت روی قوانین بازی اثر نمی‌گذارند. تغییر افراد/دسته/قواعد برای مسابقهٔ جدید است.</p>
    </div>`;
}

// ─── اکشن‌های این ماژول ──────────────────────────────────────────────
export const setupActions: Record<string, (el: HTMLElement) => void | Promise<void>> = {
  'continue-match': () => { if (App.match) App.show(routeForMatch(App.match)); },
  'new-game': () => { App.draft.practice = false; persistDraft(); App.show('setup'); },
  'practice-shortcut': () => { App.draft.practice = true; persistDraft(); App.show('setup'); },
  'step-n': (el) => {
    const delta = Number(el.dataset.delta ?? 0);
    App.draft.nPlayers = Math.max(3, Math.min(200, App.draft.nPlayers + delta));
    syncDraftNames(); persistDraft(); App.render();
  },
  'step-d': (el) => {
    const delta = Number(el.dataset.delta ?? 0);
    App.draft.nDecks = Math.max(1, Math.min(20, App.draft.nDecks + delta));
    persistDraft(); App.render();
  },
  'seat-me': (el) => { App.draft.userSeat = Number(el.dataset.seat); persistDraft(); App.render(); },
  'seat-hakim': (el) => { App.draft.hakimSeat = Number(el.dataset.seat); persistDraft(); App.render(); },
  'seat-up': (el) => { swapSeats(Number(el.dataset.seat), -1); },
  'seat-down': (el) => { swapSeats(Number(el.dataset.seat), 1); },
  'reset-rules': () => { App.draft.rules = { ...DEFAULT_RULES }; persistDraft(); App.render(); },
  'start-match': async () => { await startMatchFromDraft(); },
  'save-template-draft': async () => {
    const dr = App.draft;
    await saveTableTemplate({
      tableId: `table-${Date.now()}`, tableName: dr.tableName.trim() || 'میز حکم',
      config: { nPlayers: dr.nPlayers, nDecks: dr.nDecks, rules: dr.rules },
      players: dr.names.map((name) => ({ name })), userSeat: dr.userSeat, hakimSeat: dr.hakimSeat, savedAt: Date.now(),
    });
    App.tables = await listTables().catch(() => App.tables);
    toast('میز ذخیره شد.', 'ok');
    App.render();
  },
  'save-template': async () => {
    await importUiCommonSaveTemplate();
    toast('این میز ذخیره شد.', 'ok');
    App.render();
  },
  'load-table': async (el) => {
    const t: SavedTable | undefined = App.tables[Number(el.dataset.table)];
    if (!t) return;
    if (App.match && App.match.phase !== 'match-ended') {
      const ok = await confirmModal('باز کردن میز ذخیره‌شده؟', 'تنظیمات این میز جای پیش‌نویس فعلی را می‌گیرد؛ بازی فعال دست نمی‌خورد مگر هنگام شروع.', 'باز کن');
      if (!ok) return;
    }
    const cfg = t.config as TableConfig;
    App.draft = {
      ...App.draft,
      nPlayers: cfg.nPlayers, nDecks: cfg.nDecks, rules: structuredClone(cfg.rules),
      names: t.players.map((p) => p.name), userSeat: t.userSeat, hakimSeat: t.hakimSeat, tableName: t.tableName,
    };
    syncDraftNames();
    persistDraft();
    App.show('setup');
  },
  'delete-table': async (el) => {
    const idx = Number(el.dataset.table);
    const t = App.tables[idx];
    if (!t) return;
    const ok = await confirmModal('حذف میز؟', `میز «${esc(t.tableName)}» حذف شود؟`, 'حذف کن');
    if (!ok) return;
    await deleteTableTemplate(t.tableId).catch(() => undefined);
    App.tables = await listTables().catch(() => App.tables.filter((_, i) => i !== idx));
    App.render();
  },
  'load-archive': async (el) => {
    const a = App.archive[Number(el.dataset.idx)];
    if (!a) return;
    const ok = await confirmModal('بارگذاری سابقه؟', 'بازی فعال فعلی با این سابقه جایگزین می‌شود.', 'بارگذاری کن');
    if (!ok) return;
    App.match = structuredClone(a.state);
    App.undoStack = []; App.redoStack = [];
    await persistMatch();
    App.show(routeForMatch(App.match));
  },
  'delete-archive': async (el) => {
    const idx = Number(el.dataset.idx);
    const ok = await confirmModal('حذف سابقه؟', 'این سابقهٔ محلی حذف شود؟', 'حذف کن');
    if (!ok) return;
    const { removeArchive } = await import('./ui-common');
    removeArchive(idx);
    App.render();
  },
  'import-file': () => { document.getElementById('file-input')?.click(); },
  'export-match': () => {
    const m = App.match;
    if (!m) { toast('بازی فعالی برای خروجی نیست.'); return; }
    const payload: ExportFile = { app: 'hokmyar', version: 1, exportedAt: new Date().toISOString(), kind: 'match', data: m };
    downloadJson(`hokmyar-${m.tableName.replace(/\s+/g, '-')}-دور${m.roundNumber}.json`, payload);
    toast('فایل پشتیبان ساخته شد.', 'ok');
  },
  'export-table': (el) => {
    const t = App.tables[Number(el.dataset.table)];
    if (!t) return;
    const payload: ExportFile = { app: 'hokmyar', version: 1, exportedAt: new Date().toISOString(), kind: 'table', data: t };
    downloadJson(`hokmyar-table-${t.tableName.replace(/\s+/g, '-')}.json`, payload);
  },
  'grid-card': (el) => {
    const reg = App.reg;
    if (!reg) return;
    const id = Number(el.dataset.card);
    const m = App.match;
    if (!m) return;
    const mode = reg.mode;
    const max = maxCopiesForReg(m, mode, id);
    const cur = reg.counts[id] ?? 0;
    if (cur >= max) { toast('بیش از موجودی نیست.', 'error'); return; }
    if (m.config.nDecks === 1 && mode !== 'discards' && mode !== 'discards-edit') {
      reg.counts[id] = cur === 1 ? 0 : 1;
    } else {
      reg.counts[id] = cur + 1;
    }
    App.render();
  },
  'grid-minus': (el) => {
    const reg = App.reg;
    if (!reg) return;
    const id = Number(el.dataset.card);
    reg.counts[id] = Math.max(0, (reg.counts[id] ?? 0) - 1);
    App.render();
  },
  'reg-clear': () => { if (App.reg) App.reg.counts = new Array(52).fill(0); App.render(); },
  'reg-confirm': () => confirmRegister(),
  'trump-pick': (el) => pickTrump(Number(el.dataset.suit) as 0 | 1 | 2 | 3),
  'keep-hand': () => { toast('دست نگه داشته شد؛ حکم را انتخاب کنید.'); },
  'redeal': async () => {
    const m = App.match;
    if (!m) return;
    const ok = await confirmModal('پخش مجدد؟', 'همهٔ کارت‌های اولیه را نشان می‌دهید و پخش از نو انجام می‌شود؟ حاکم و حذفی‌ها ثابت می‌مانند.', 'بله، دوباره پخش شود');
    if (ok) doRedeal();
  },
  'other-redeal-note': () => {
    commit((s) => recordEvent(s, 'hakim-redeal-shown', { bySeat: s.hakimSeat }), { recordUndo: false });
    toast('در تاریخچه ثبت شد.', 'ok');
  },
  'next-round': () => nextRound(),
  'new-match-same': () => newMatchSameTable(),
  'reset-settings': () => {
    App.settings = { theme: 'dark', fourColor: false, bigText: false, vibration: true, wakeLock: false, leftHanded: false, keyboardMode: 'quick', budget: 'smart' };
    persistSettings();
    App.render();
    toast('تنظیمات نمایش برگشت.', 'ok');
  },
  'reset-all': async () => {
    const ok = await confirmModal('بازنشانی همهٔ داده‌ها؟', 'بازی فعال، میزها و سوابق محلی پاک می‌شوند. این کار برگشت‌ناپذیر است؛ پیشنهاد می‌کنیم اول خروجی بگیرید.', 'پاک کن');
    if (!ok) return;
    const { wipeMatch } = await import('./ui-common');
    await wipeMatch();
    App.tables = [];
    App.archive = [];
    try { localStorage.removeItem('hokmyar-archive'); localStorage.removeItem('hokmyar:tables'); } catch { /* noop */ }
    App.show('home');
    toast('همهٔ داده‌های محلی پاک شد.');
  },
};

async function importUiCommonSaveTemplate(): Promise<void> {
  const mod = await import('./ui-common');
  await mod.saveCurrentAsTemplate();
}

function swapSeats(i: number, delta: number): void {
  const dr = App.draft;
  const j = i + delta;
  if (j < 0 || j >= dr.names.length) return;
  const tmp = dr.names[i]; dr.names[i] = dr.names[j]; dr.names[j] = tmp;
  if (dr.userSeat === i) dr.userSeat = j; else if (dr.userSeat === j) dr.userSeat = i;
  if (dr.hakimSeat === i) dr.hakimSeat = j; else if (dr.hakimSeat === j) dr.hakimSeat = i;
  persistDraft();
  App.render();
}

export function handleImportFile(file: File): void {
  if (file.size > 8 * 1024 * 1024) { toast('این فایل بزرگ‌تر از حد مجاز است.', 'error'); return; }
  file.text().then(async (text) => {
    let json: unknown;
    try { json = JSON.parse(text); } catch { toast('این فایل JSON معتبر نیست.', 'error'); return; }
    const res = validateImport(json);
    if (!res.ok) { toast(res.errorFa, 'error'); return; }
    const ok = await confirmModal('ورود فایل؟', res.kind === 'match' ? 'بازیِ داخل فایل جای بازی فعال فعلی را می‌گیرد. ادامه می‌دهید؟' : 'این میز به فهرست میزهای ذخیره‌شده اضافه می‌شود. ادامه می‌دهید؟', 'وارد کن');
    if (!ok) return;
    if (res.kind === 'match') {
      App.match = res.data as MatchState;
      App.undoStack = []; App.redoStack = [];
      await persistMatch();
      App.show(routeForMatch(App.match));
    } else {
      App.tables = [res.data as SavedTable, ...App.tables];
      App.show('home');
    }
    toast('فایل وارد شد.', 'ok');
  }).catch(() => toast('خواندن فایل ناموفق بود.', 'error'));
}

export function afterEnterView(view: string): void {
  const m = App.match;
  if (!m) return;
  if (view === 'trump' && m.phase === 'hakim-decision' && !App.trumpAdvice && !App.trumpLoading) {
    void refreshTrumpAdvice();
  }
  if (view === 'register') {
    const mode = App.reg?.mode;
    if (mode === 'discards-edit' && m.phase === 'playing') return;
    if (!mode || (mode !== 'discards-edit' && regModeForPhase(m) !== mode)) App.reg = null;
  }
}
