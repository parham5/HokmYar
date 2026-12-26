// ─── ماشین وضعیت مسابقه و رخدادها (مستقل از رابط و هوش) ─────────────
import {
  cardSuit, expandCounts, isValidCardId, type Suit,
} from './cards';
import {
  deriveTable, evaluateRound, isDehlokam, leftNeighbor, nextHakim,
  teamOfSeat, trickWinner, validateTableConfig, type RoundResult, type TableConfig,
} from './rules';

export type Phase =
  | 'discard-registration'
  | 'deal-initial'
  | 'hakim-decision'
  | 'trump-choice'
  | 'complete-hand'
  | 'hand-registration'
  | 'playing'
  | 'round-ended'
  | 'match-ended';

export interface PlayerInfo { seat: number; id: string; name: string }
export interface TrickPlay { seat: number; cardId: number; violation?: boolean }
export interface Trick { leader: number; plays: TrickPlay[]; winnerSeat: number | null }
export interface GameEvent { seq: number; type: string; payload: Record<string, unknown>; at: number }

export interface PracticeInfo {
  seed: number;
  hands: number[][]; // دست باقی‌ماندهٔ هر صندلی (فقط در تمرین؛ هرگز وارد مسابقهٔ واقعی نمی‌شود)
  educational: boolean;
  botSmart: boolean;
}

export interface MatchState {
  version: 1;
  tableId: string;
  tableName: string;
  config: TableConfig;
  players: PlayerInfo[];
  userSeat: number;
  scores: number[];
  phase: Phase;
  roundNumber: number;
  hakimSeat: number;
  nextHakimSeat: number | null;
  trump: Suit | null;
  dealAttempt: number;
  discardsKnown: number[]; // ۵۲ شمارنده: حذفی‌های معلومِ ثبت‌شده توسط کاربر
  userHand: number[] | null; // کارت‌های باقی‌ماندهٔ من در پخش فعلی (پس از تکمیل دست)
  userInitialCards: number[] | null; // F کارت اول وقتی من حاکمم
  knownOthers: number[][]; // به ازای هر صندلی: شمارندهٔ ۵۲تایی کارت‌های معلومِ فعلی او
  tricks: Trick[];
  currentTrick: Trick | null;
  tricksByTeam: number[];
  roundResult: (RoundResult & { tricksByTeam: number[] }) | null;
  matchWinnerTeam: number | null;
  events: GameEvent[];
  practice: PracticeInfo | null;
  createdAt: number;
  updatedAt: number;
}

export class RuleError extends Error {
  code: string;
  constructor(code: string, messageFa: string) {
    super(messageFa);
    this.code = code;
  }
}

function uid(): string {
  return Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
}

function pushEvent(s: MatchState, type: string, payload: Record<string, unknown> = {}): void {
  s.events.push({ seq: s.events.length + 1, type, payload, at: Date.now() });
  s.updatedAt = Date.now();
}

export function recordEvent(s: MatchState, type: string, payload: Record<string, unknown> = {}): void {
  pushEvent(s, type, payload);
}

export function snapshot(s: MatchState): MatchState {
  return structuredClone(s);
}

export function createMatch(opts: {
  config: TableConfig;
  players: { name: string }[];
  userSeat: number;
  hakimSeat: number;
  tableName?: string;
  tableId?: string;
}): MatchState {
  const { config } = opts;
  // دفاع در عمق: موتور خودش پیکربندی را اعتبارسنجی می‌کند (نه فقط رابط) تا
  // هیچ فراخواننده‌ای نتواند مسابقهٔ نامعتبر بسازد (یافتهٔ ممیزی فاز ۳).
  const cfgError = validateTableConfig(config);
  if (cfgError) throw new RuleError('invalid-config', cfgError);
  if (opts.players.length !== config.nPlayers)
    throw new RuleError('invalid-players', 'تعداد بازیکنان با تنظیمات میز سازگار نیست.');
  if (!Number.isInteger(opts.userSeat) || opts.userSeat < 0 || opts.userSeat >= config.nPlayers)
    throw new RuleError('invalid-user-seat', 'صندلی کاربر نامعتبر است.');
  if (!Number.isInteger(opts.hakimSeat) || opts.hakimSeat < 0 || opts.hakimSeat >= config.nPlayers)
    throw new RuleError('invalid-hakim-seat', 'صندلی حاکم نامعتبر است.');
  const d = deriveTable(config);
  const players: PlayerInfo[] = opts.players.map((p, i) => ({
    seat: i, id: `seat-${i}`, name: (p.name || '').trim() || `نفر ${i + 1}`,
  }));
  const s: MatchState = {
    version: 1,
    tableId: opts.tableId ?? uid(),
    tableName: opts.tableName ?? 'میز حکم',
    config: structuredClone(config),
    players,
    userSeat: opts.userSeat,
    scores: new Array(d.teamCount).fill(0),
    phase: 'discard-registration',
    roundNumber: 1,
    hakimSeat: opts.hakimSeat,
    nextHakimSeat: null,
    trump: null,
    dealAttempt: 1,
    discardsKnown: new Array(52).fill(0),
    userHand: null,
    userInitialCards: null,
    knownOthers: players.map(() => new Array(52).fill(0)),
    tricks: [],
    currentTrick: null,
    tricksByTeam: new Array(d.teamCount).fill(0),
    roundResult: null,
    matchWinnerTeam: null,
    events: [],
    practice: null,
    createdAt: Date.now(),
    updatedAt: Date.now(),
  };
  pushEvent(s, 'match-created', { hakimSeat: opts.hakimSeat, userSeat: opts.userSeat });
  return s;
}

function dealPhaseFor(s: MatchState): Phase {
  return s.hakimSeat === s.userSeat ? 'deal-initial' : 'trump-choice';
}

/** شروع پخش جدید (پس از ثبت حذفی‌ها یا در دور بعد) */
export function beginDeal(s: MatchState): void {
  const d = deriveTable(s.config);
  // کارت‌های معلومِ دیگران فقط برای پخشِ جاری معتبرند؛ دور تازه = صفرِ تازه.
  // (بدون این پاک‌سازی، معلوم‌های دور قبل به‌اشتباه وارد استنتاج دور بعد می‌شدند.)
  s.knownOthers = s.players.map(() => new Array(52).fill(0));
  s.tricks = [];
  s.currentTrick = null;
  s.tricksByTeam = new Array(d.teamCount).fill(0);
  s.trump = null;
  s.userHand = null;
  s.userInitialCards = null;
  s.roundResult = null;
  s.nextHakimSeat = null;
  s.phase = dealPhaseFor(s);
  pushEvent(s, 'deal-started', { round: s.roundNumber, hakimSeat: s.hakimSeat, attempt: s.dealAttempt });
}

export function registerDiscards(s: MatchState, counts: number[]): void {
  const d = deriveTable(s.config);
  if (counts.length !== 52) throw new RuleError('bad-counts', 'دادهٔ کارت‌های حذفی نامعتبر است.');
  let total = 0;
  for (let i = 0; i < 52; i++) {
    const c = counts[i] ?? 0;
    if (!Number.isInteger(c) || c < 0 || c > s.config.nDecks)
      throw new RuleError('discard-overflow', 'تعداد نسخهٔ یک کارت حذفی از تعداد دسته‌ها بیشتر است.');
    total += c;
  }
  if (total > d.discards)
    throw new RuleError('discard-too-many', `فقط ${d.discards} کارت کنار گذاشته می‌شود؛ ${total} کارت انتخاب کرده‌اید.`);
  s.discardsKnown = [...counts];
  pushEvent(s, 'discards-registered', { counts: [...counts] });
  if (s.phase === 'discard-registration') beginDeal(s);
}

/** حذفی‌های استنتاج‌شده (حداقل قطعی) بر اساس حساب نسخه‌ها و ظرفیت‌ها */
export function inferredDiscardCounts(s: MatchState): number[] {
  const counts = new Array(52).fill(0);
  const d = deriveTable(s.config);
  if (s.practice) return counts;
  const played = playedCounts(s);
  const mine = s.userHand ? countOf(s.userHand) : countOf(s.userInitialCards ?? []);
  const knownSum = new Array(52).fill(0);
  for (const k of s.knownOthers) for (let i = 0; i < 52; i++) knownSum[i] += k[i] ?? 0;
  const caps = capacities(s);
  let unknownHandSlots = 0;
  for (let seat = 0; seat < s.config.nPlayers; seat++) {
    if (seat === s.userSeat) continue;
    const knownTotal = s.knownOthers[seat].reduce((a, b) => a + b, 0);
    unknownHandSlots += Math.max(0, caps[seat] - knownTotal);
  }
  // در مراحل پیش از تکمیل دست کاربر، دست او هنوز کامل معلوم نیست؛ استنتاج را متوقف کن
  const userHandKnown = s.userHand !== null || s.phase === 'playing' || s.phase === 'round-ended' || s.phase === 'match-ended';
  if (!userHandKnown) return counts;
  for (let i = 0; i < 52; i++) {
    const unaccounted = s.config.nDecks - played[i] - mine[i] - knownSum[i] - s.discardsKnown[i];
    if (unaccounted > 0) counts[i] = Math.max(0, unaccounted - unknownHandSlots);
  }
  void d;
  return counts;
}

export function countOf(cards: number[]): number[] {
  const c = new Array(52).fill(0);
  for (const id of cards) if (isValidCardId(id)) c[id]++;
  return c;
}

export function playedCounts(s: MatchState): number[] {
  const c = new Array(52).fill(0);
  const tally = (t: Trick) => { for (const p of t.plays) c[p.cardId]++; };
  s.tricks.forEach(tally);
  if (s.currentTrick) tally(s.currentTrick);
  return c;
}

export function playsMadeBySeat(s: MatchState): number[] {
  const n = s.config.nPlayers;
  const out = new Array(n).fill(0);
  const tally = (t: Trick) => { for (const p of t.plays) out[p.seat]++; };
  s.tricks.forEach(tally);
  if (s.currentTrick) tally(s.currentTrick);
  return out;
}

/** ظرفیت باقی‌ماندهٔ هر صندلی در پخش فعلی */
export function capacities(s: MatchState): number[] {
  const d = deriveTable(s.config);
  const made = playsMadeBySeat(s);
  return made.map((m) => Math.max(0, d.handSize - m));
}

export function leaderSeat(s: MatchState): number {
  if (s.currentTrick) return s.currentTrick.leader;
  if (s.tricks.length > 0) {
    const last = s.tricks[s.tricks.length - 1];
    return last.winnerSeat ?? s.hakimSeat;
  }
  return s.hakimSeat;
}

export function currentSeat(s: MatchState): number | null {
  if (s.phase !== 'playing' || s.trump === null) return null;
  const leader = leaderSeat(s);
  const played = s.currentTrick ? s.currentTrick.plays.length : 0;
  if (played >= s.config.nPlayers) return null;
  return (leader + played) % s.config.nPlayers;
}

export function leadSuit(s: MatchState): Suit | null {
  if (s.currentTrick && s.currentTrick.plays.length > 0) return cardSuit(s.currentTrick.plays[0].cardId);
  return null;
}

/** خال‌های خالی‌شدهٔ قطعی هر صندلی در پخش فعلی (از تخلفِ پذیرفته‌شده استنتاج نمی‌شود) */
export function voidSuits(s: MatchState): Suit[][] {
  const out: Suit[][] = s.players.map(() => []);
  const seen = s.players.map(() => new Set<Suit>());
  const scan = (t: Trick) => {
    if (t.plays.length === 0) return;
    const lead = cardSuit(t.plays[0].cardId);
    for (let i = 1; i < t.plays.length; i++) {
      const p = t.plays[i];
      if (!p.violation && cardSuit(p.cardId) !== lead && !seen[p.seat].has(lead)) {
        seen[p.seat].add(lead);
        out[p.seat].push(lead);
      }
    }
  };
  s.tricks.forEach(scan);
  if (s.currentTrick) scan(s.currentTrick);
  return out;
}

function validateCardMultiset(s: MatchState, cards: number[], expected: number, what: string): void {
  if (cards.length !== expected)
    throw new RuleError('hand-size', `${what} باید دقیقاً ${expected} کارت باشد؛ ${cards.length} کارت ثبت شده است.`);
  const c = countOf(cards);
  for (let i = 0; i < 52; i++) {
    if (c[i] > s.config.nDecks - s.discardsKnown[i])
      throw new RuleError('copy-overflow', `تعداد نسخهٔ یک کارت در ${what} از موجودی دسته‌ها بیشتر است.`);
  }
}

export function registerInitialCards(s: MatchState, cards: number[]): void {
  if (s.phase !== 'deal-initial') throw new RuleError('bad-phase', 'در این مرحله ثبت کارت اولیه ممکن نیست.');
  const d = deriveTable(s.config);
  validateCardMultiset(s, cards, d.initialCount, 'کارت‌های اولیه');
  s.userInitialCards = [...cards];
  s.phase = 'hakim-decision';
  pushEvent(s, 'initial-seen', { cards: [...cards] });
}

/** آیا کاربر (حاکم) با کارت‌های اولیه‌اش شرایط ده‌لو کم را دارد؟ */
export function userDehlokamEligible(s: MatchState): boolean {
  if (!s.config.rules.allowDehlokam) return false;
  if (s.hakimSeat !== s.userSeat || !s.userInitialCards) return false;
  return isDehlokam(s.userInitialCards);
}

/** درخواست پخش مجدد ده‌لو کم: حاکم و حذفی‌ها ثابت، اطلاعات مالکیت پخش باطل پاک می‌شود */
export function requestRedeal(s: MatchState): void {
  if (s.phase !== 'hakim-decision') throw new RuleError('bad-phase', 'پخش مجدد فقط در مرحلهٔ تصمیم حاکم ممکن است.');
  if (!userDehlokamEligible(s))
    throw new RuleError('not-dehlokam', 'این دست شرایط «ده‌لو کم» را ندارد و پخش مجدد مجاز نیست.');
  const shown = [...(s.userInitialCards ?? [])];
  s.userInitialCards = null;
  s.dealAttempt++;
  s.phase = 'deal-initial';
  pushEvent(s, 'redeal-requested', { shownCards: shown, attempt: s.dealAttempt });
}

export function chooseTrump(s: MatchState, trump: Suit): void {
  if (![0, 1, 2, 3].includes(trump)) throw new RuleError('bad-suit', 'خال حکم نامعتبر است.');
  if (s.phase !== 'hakim-decision' && s.phase !== 'trump-choice')
    throw new RuleError('bad-phase', 'در این مرحله انتخاب حکم ممکن نیست.');
  s.trump = trump;
  const d = deriveTable(s.config);
  pushEvent(s, 'trump-chosen', { trump, bySeat: s.hakimSeat });
  if (s.hakimSeat === s.userSeat) {
    if (d.handSize === d.initialCount) {
      s.userHand = [...(s.userInitialCards ?? [])];
      s.phase = 'playing';
      pushEvent(s, 'hand-completed', { cards: [...s.userHand] });
    } else {
      s.phase = 'complete-hand';
    }
  } else {
    s.phase = 'hand-registration';
  }
}

export function completeHand(s: MatchState, cards: number[]): void {
  if (s.phase !== 'complete-hand') throw new RuleError('bad-phase', 'در این مرحله تکمیل دست ممکن نیست.');
  const d = deriveTable(s.config);
  const total = [...(s.userInitialCards ?? []), ...cards];
  validateCardMultiset(s, total, d.handSize, 'دست کامل');
  s.userHand = total;
  s.phase = 'playing';
  pushEvent(s, 'hand-completed', { cards: [...cards] });
}

export function registerFullHand(s: MatchState, cards: number[]): void {
  if (s.phase !== 'hand-registration') throw new RuleError('bad-phase', 'در این مرحله ثبت دست کامل ممکن نیست.');
  const d = deriveTable(s.config);
  validateCardMultiset(s, cards, d.handSize, 'دست من');
  s.userHand = [...cards];
  s.phase = 'playing';
  pushEvent(s, 'hand-completed', { cards: [...cards] });
}

/** کارت‌های قانونیِ قابل بازی برای دارندهٔ دست معلوم (کاربر یا ربات تمرین) */
export function legalCards(hand: number[], lead: Suit | null): number[] {
  if (lead === null) return [...hand];
  const follow = hand.filter((c) => cardSuit(c) === lead);
  return follow.length > 0 ? follow : [...hand];
}

/** آیا دست‌کم یک نسخه از این کارت برای این صندلی (غیر از من) هنوز ممکن است؟ */
export function cardPossibleForSeat(s: MatchState, seat: number, cardId: number): boolean {
  if (s.practice) {
    const h = s.practice.hands[seat];
    return h ? h.includes(cardId) : false;
  }
  const played = playedCounts(s);
  const mineCount = s.userHand ? countOf(s.userHand)[cardId] : 0;
  let knownSum = 0;
  for (const k of s.knownOthers) knownSum += k[cardId] ?? 0;
  const remaining = s.config.nDecks - played[cardId] - mineCount - knownSum - s.discardsKnown[cardId];
  // A known card is already included in knownSum, so remaining may be zero;
  // a negative value means the serialized/known inventory is over capacity.
  if (remaining < 0) return false;
  return knownOthersHas(s, seat, cardId) || remaining > 0;
}

export function knownOthersHas(s: MatchState, seat: number, cardId: number): boolean {
  return (s.knownOthers[seat]?.[cardId] ?? 0) > 0;
}

export interface PlayOptions {
  /** تخلف پذیرفته‌شده (ثبت ادامه با تخلف) */
  violationAccepted?: boolean;
  source?: 'user-entry' | 'practice-bot' | 'correction';
}

/**
 * ثبت یک حرکت. خطای فیزیکی (بیش از D نسخه / کارت ناموجود در دست خودم) رد می‌شود؛
 * عدم رعایت زمینه فقط وقتی «تخلف» است که کارت زمینه نزد بازیکن قطعاً معلوم باشد،
 * وگرنه به‌عنوان شاهد خالی بودن ثبت می‌شود.
 */
export function playCard(s: MatchState, seat: number, cardId: number, opts: PlayOptions = {}): void {
  if (s.phase === 'round-ended' || s.phase === 'match-ended')
    throw new RuleError('round-over', 'این دور تمام شده است؛ حرکت تازه‌ای نمی‌توان ثبت کرد.');
  if (s.phase !== 'playing' || s.trump === null)
    throw new RuleError('bad-phase', 'بازی هنوز در مرحلهٔ حرکت نیست.');
  if (!isValidCardId(cardId)) throw new RuleError('bad-card', 'کارت نامعتبر است.');
  const turn = currentSeat(s);
  if (turn === null) throw new RuleError('no-turn', 'نوبتی برای ثبت حرکت نیست.');
  if (seat !== turn)
    throw new RuleError('wrong-turn', `نوبت ${s.players[turn].name} است، نه ${s.players[seat]?.name ?? seat}. ابتدا جای خالی را اصلاح کنید.`);

  const lead = leadSuit(s);

  if (s.practice) {
    const hand = s.practice.hands[seat];
    const idx = hand.indexOf(cardId);
    if (idx < 0) throw new RuleError('card-not-held', 'این کارت در دست بازی‌شدهٔ این بازیکن نیست.');
    if (lead !== null && cardSuit(cardId) !== lead && hand.some((c) => cardSuit(c) === lead) && !opts.violationAccepted)
      throw new RuleError('must-follow', 'این بازیکن کارت زمینه دارد و باید از زمینه بدهد.');
    hand.splice(idx, 1);
    if (seat === s.userSeat && s.userHand) {
      const ui = s.userHand.indexOf(cardId);
      if (ui >= 0) s.userHand.splice(ui, 1);
    }
  } else if (seat === s.userSeat) {
    if (!s.userHand) throw new RuleError('no-hand', 'دست من هنوز ثبت نشده است.');
    const idx = s.userHand.indexOf(cardId);
    if (idx < 0) throw new RuleError('card-not-held', 'این کارت در دست من نیست.');
    if (lead !== null && cardSuit(cardId) !== lead && s.userHand.some((c) => cardSuit(c) === lead))
      throw new RuleError('must-follow', 'از زمینه کارت دارم و باید از همان خال بازی کنم.');
    s.userHand.splice(idx, 1);
  } else {
    // بازیکن دیگر: سقف نسخه‌ها و کارت معلوم نزد او
    let violation = false;
    if (lead !== null && cardSuit(cardId) !== lead) {
      const knownLead = knownOthersHasSuit(s, seat, lead);
      if (knownLead && !opts.violationAccepted)
        throw new RuleError('violation-known', 'این کارت با کارت زمینهٔ معلومِ نزد این بازیکن نمی‌خواند؛ یا کارت دیگری انتخاب کنید یا با پذیرش تخلف ادامه دهید.');
      violation = knownLead && !!opts.violationAccepted;
    }
    // Accepting a suit violation must never bypass physical inventory:
    // it only waives the follow-suit rule, not the existence of a copy.
    if (!cardPossibleForSeat(s, seat, cardId))
      throw new RuleError('impossible-card', 'این کارت با حساب همهٔ نسخه‌ها برای این بازیکن ناممکن است.');
    if (knownOthersHas(s, seat, cardId)) s.knownOthers[seat][cardId]--;
    // «تخلف» فقط یعنی کارت زمینه نزد او معلوم بود و پذیرفت؛ پرچم اضافیِ فراخوان معتبر نیست
    pushPlay(s, seat, cardId, violation);
    pushEvent(s, 'play', { seat, cardId, violation });
    afterPlay(s);
    return;
  }
  pushPlay(s, seat, cardId, false);
  pushEvent(s, 'play', { seat, cardId, source: opts.source ?? 'user-entry' });
  afterPlay(s);
}

function knownOthersHasSuit(s: MatchState, seat: number, suit: Suit): boolean {
  for (let r = 0; r < 13; r++) if ((s.knownOthers[seat]?.[suit * 13 + r] ?? 0) > 0) return true;
  return false;
}

function pushPlay(s: MatchState, seat: number, cardId: number, violation: boolean): void {
  if (!s.currentTrick) {
    s.currentTrick = { leader: seat, plays: [], winnerSeat: null };
  }
  s.currentTrick.plays.push(violation ? { seat, cardId, violation: true } : { seat, cardId });
}

function afterPlay(s: MatchState): void {
  const t = s.currentTrick;
  if (!t || s.trump === null) return;
  const winner = trickWinner(t.plays, s.trump);
  t.winnerSeat = winner;
  if (t.plays.length < s.config.nPlayers) return;
  // دست کامل شد
  s.tricks.push(t);
  s.currentTrick = null;
  const d = deriveTable(s.config);
  const winningTeam = teamOfSeat(winner!, s.config.nPlayers);
  s.tricksByTeam[winningTeam]++;
  pushEvent(s, 'trick-won', { winnerSeat: winner, team: winningTeam, trickIndex: s.tricks.length - 1 });

  const reachedWin = s.tricksByTeam.some((x) => x >= d.winTricks);
  if (reachedWin || s.tricks.length >= d.handSize) {
    finishRound(s);
  }
}

function finishRound(s: MatchState): void {
  const d = deriveTable(s.config);
  const hakimTeam = teamOfSeat(s.hakimSeat, s.config.nPlayers);
  const result = evaluateRound(s.tricksByTeam, hakimTeam, s.config.rules, d.handSize);
  s.roundResult = { ...result, tricksByTeam: [...s.tricksByTeam] };
  if (result.kind === 'win' && result.winningTeam !== null) {
    s.scores[result.winningTeam] += result.points;
    s.nextHakimSeat = nextHakim(s.hakimSeat, result.winningTeam, hakimTeam, s.config.nPlayers);
  } else {
    s.nextHakimSeat = s.hakimSeat;
  }
  const matchWinner = s.scores.findIndex((sc) => sc >= s.config.rules.targetScore);
  if (matchWinner >= 0) {
    s.matchWinnerTeam = matchWinner;
    s.phase = 'match-ended';
  } else {
    s.phase = 'round-ended';
  }
  pushEvent(s, 'round-ended', { result: s.roundResult, scores: [...s.scores], nextHakimSeat: s.nextHakimSeat });
}

/** آغاز دور بعد پس از پایان دور (حذفی‌ها و امتیازها ثابت می‌مانند) */
export function startNextRound(s: MatchState): void {
  if (s.phase !== 'round-ended') throw new RuleError('bad-phase', 'دور فعلی هنوز تمام نشده است.');
  s.hakimSeat = s.nextHakimSeat ?? s.hakimSeat;
  s.roundNumber++;
  s.dealAttempt = 1;
  beginDeal(s);
  pushEvent(s, 'round-started', { round: s.roundNumber, hakimSeat: s.hakimSeat });
}

/** ثبت گروهی کارت‌های معلومِ فعلی یک بازیکن دیگر (مشاهدهٔ قطعی) */
export function setKnownCards(s: MatchState, seat: number, counts: number[]): void {
  if (seat === s.userSeat) throw new RuleError('bad-seat', 'کارت‌های خودم از مسیر دست من ثبت می‌شوند.');
  const caps = capacities(s);
  const total = counts.reduce((a, b) => a + b, 0);
  if (total > caps[seat])
    throw new RuleError('capacity', 'تعداد کارت‌های معلوم از ظرفیت باقی‌ماندهٔ این بازیکن بیشتر است.');
  const played = playedCounts(s);
  const mine = s.userHand ? countOf(s.userHand) : new Array(52).fill(0);
  const inferred = inferredDiscardCounts(s);
  for (let i = 0; i < 52; i++) {
    const othersKnown = s.knownOthers.reduce((a, k, st) => a + (st === seat ? 0 : (k[i] ?? 0)), 0);
    const used = played[i] + mine[i] + othersKnown + s.discardsKnown[i] + inferred[i] + (counts[i] ?? 0);
    if (used > s.config.nDecks)
      throw new RuleError('copy-overflow', 'این ثبت با حساب نسخه‌های کارت ناسازگار است.');
  }
  s.knownOthers[seat] = [...counts];
  pushEvent(s, 'known-cards', { seat, counts: [...counts] });
}

export function setPlayerName(s: MatchState, seat: number, name: string): void {
  const clean = name.trim();
  if (clean) s.players[seat].name = clean.slice(0, 40);
  pushEvent(s, 'rename', { seat });
}

/** ویرایش یک حرکت ثبت‌شده؛ اگر برندهٔ دست عوض شود و دست‌های بعدی به آن وابسته باشند، خطا با راه اصلاح */
export function editPlay(s: MatchState, trickIndex: number, playIndex: number, newCardId: number): void {
  if (!isValidCardId(newCardId)) throw new RuleError('bad-card', 'کارت تازه نامعتبر است.');
  const isCurrent = trickIndex === s.tricks.length && s.currentTrick !== null;
  const trick = isCurrent ? s.currentTrick! : s.tricks[trickIndex];
  if (!trick || !trick.plays[playIndex]) throw new RuleError('bad-move', 'این حرکت برای ویرایش یافت نشد.');
  if (s.phase === 'round-ended' || s.phase === 'match-ended')
    throw new RuleError('round-over', 'برای ویرایش حرکتِ دور تمام‌شده، ابتدا از تاریخچه «بازگردانی» را بزنید.');
  const play = trick.plays[playIndex];
  const seat = play.seat;
  const oldCard = play.cardId;
  if (oldCard === newCardId) return;

  // برندهٔ جدیدِ همین دست
  const newPlays = trick.plays.map((p, i) => (i === playIndex ? { ...p, cardId: newCardId, violation: false } : p));
  const newWinner = trickWinner(newPlays, s.trump ?? 0);
  const oldWinner = trick.winnerSeat ?? trickWinner(trick.plays, s.trump ?? 0);
  const hasLaterTricks = !isCurrent && (trickIndex < s.tricks.length - 1 || s.currentTrick !== null);
  if (hasLaterTricks && newWinner !== oldWinner) {
    throw new RuleError(
      'edit-breaks-flow',
      `با این اصلاح، برندهٔ دست ${trickIndex + 1} عوض می‌شود و شروع دست‌های بعدی به‌هم می‌ریزد. ابتدا حرکت‌های بعدی را از تاریخچه اصلاح کنید یا از «بازگردانی» استفاده کنید.`,
    );
  }

  // جابه‌جایی کارت در موجودی‌ها
  if (s.practice) {
    const idx = s.practice.hands[seat].indexOf(newCardId);
    if (idx < 0) throw new RuleError('card-not-held', 'کارت تازه در دست باقی‌ماندهٔ این بازیکن نیست.');
    s.practice.hands[seat].splice(idx, 1);
    s.practice.hands[seat].push(oldCard);
    if (seat === s.userSeat && s.userHand) {
      const ui = s.userHand.indexOf(newCardId);
      if (ui >= 0) s.userHand.splice(ui, 1);
      s.userHand.push(oldCard);
    }
  } else if (seat === s.userSeat) {
    if (!s.userHand) throw new RuleError('no-hand', 'دست من ثبت نشده است.');
    const idx = s.userHand.indexOf(newCardId);
    if (idx < 0) throw new RuleError('card-not-held', 'کارت تازه در دست باقی‌ماندهٔ من نیست.');
    s.userHand.splice(idx, 1);
    s.userHand.push(oldCard);
  } else {
    if (knownOthersHas(s, seat, oldCard)) s.knownOthers[seat][oldCard]--;
    if (!playCardPossibleAfterEdit(s, seat, newCardId, oldCard)) {
      if (knownOthersHas(s, seat, oldCard)) s.knownOthers[seat][oldCard]++;
      throw new RuleError('impossible-card', 'کارت تازه با حساب نسخه‌ها ناممکن است.');
    }
  }

  trick.plays[playIndex] = { seat, cardId: newCardId };
  trick.winnerSeat = newWinner;
  if (!isCurrent) {
    s.tricksByTeam = new Array(deriveTable(s.config).teamCount).fill(0);
    for (const t of s.tricks) if (t.winnerSeat !== null) s.tricksByTeam[teamOfSeat(t.winnerSeat, s.config.nPlayers)]++;
  }
  pushEvent(s, 'play-edited', { trickIndex, playIndex, seat, oldCard, newCardId });
}

function playCardPossibleAfterEdit(s: MatchState, seat: number, cardId: number, excludingPlayedCard: number): boolean {
  const played = playedCounts(s);
  played[excludingPlayedCard]--;
  const mine = s.userHand ? countOf(s.userHand)[cardId] : 0;
  let knownExcludingSeat = 0;
  s.knownOthers.forEach((k, st) => { if (st !== seat) knownExcludingSeat += k[cardId] ?? 0; });
  // نسخهٔ در حال بازیِ این صندلی باید دست‌کم یک نسخهٔ آزاد باقی بگذارد
  const available = s.config.nDecks - played[cardId] - mine - knownExcludingSeat - s.discardsKnown[cardId];
  return available >= 1;
}

/** کارت‌های معلوم فعلی یک بازیکن دیگر به‌صورت فهرست cardId */
export function knownCardsList(s: MatchState, seat: number): number[] {
  return expandCounts(s.knownOthers[seat] ?? []);
}

export function dealerSeat(s: MatchState): number {
  return leftNeighbor(s.hakimSeat, s.config.nPlayers);
}
