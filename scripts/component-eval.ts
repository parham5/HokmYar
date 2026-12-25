// ─── ارزیابی اجزای بازی: یار، حکم/آس، استنتاج، پایان بازی ───────────
// اجرا: npm run component-eval -- --matches=150
// همهٔ شمارنده‌ها فقط از اطلاعات عمومی (بازی‌های روی میز، خالی‌های قطعی از
// روی امتناع‌ها) یا از جایگاه داورِ شبیه‌سازی برای سنجش نهایی ساخته می‌شوند؛
// هیچ کارت پنهانی وارد تصمیم هیچ سیاستی نمی‌شود.
import { tacticalMove, tacticalMoveV3, sampleWorld, type Observable } from '../src/core/ai';
import { playMatch, zooPolicy, type SeatInfo } from '../src/core/simulate';
import { mulberry32 } from '../src/core/ai-helpers';
import { cardSuit, cardRankIdx } from '../src/core/cards';
import { DEFAULT_RULES, teamOfSeat, trickWinner } from '../src/core/rules';
import { writeFileSync } from 'node:fs';

interface Counters {
  decisions: number;
  partnerWinningMoments: number;
  overtrumpPartner: number;
  overtrumpPartnerWithTrump: number;
  duckedUnderPartner: number;
  leads: number;
  leadIntoPartnerVoid: number;
  aceLeadIntoPartnerVoid: number;
  endgameDecisions: number;
  endgameOvertrumpPartner: number;
  voidInfoAvailableDecisions: number;
  voidClaimsChecked: number;
  voidClaimsCorrect: number;
}
function newCounters(): Counters {
  return {
    decisions: 0, partnerWinningMoments: 0, overtrumpPartner: 0, overtrumpPartnerWithTrump: 0,
    duckedUnderPartner: 0, leads: 0, leadIntoPartnerVoid: 0, aceLeadIntoPartnerVoid: 0,
    endgameDecisions: 0, endgameOvertrumpPartner: 0, voidInfoAvailableDecisions: 0,
    voidClaimsChecked: 0, voidClaimsCorrect: 0,
  };
}

function instrumented(kind: 'v2' | 'v3', c: Counters): (info: SeatInfo) => number {
  const move = kind === 'v2' ? tacticalMove : tacticalMoveV3;
  return (info) => {
    const ctx = info.ctx;
    const chosen = move(info.hand, ctx);
    c.decisions++;
    const partner = ctx.partnerSeat;
    const isEndgame = info.hand.length <= 3;
    if (isEndgame) c.endgameDecisions++;
    if ((ctx.voidSuits ?? []).some((v) => v.length > 0)) c.voidInfoAvailableDecisions++;
    if (partner !== null) {
      const before = ctx.plays.length ? trickWinner(ctx.plays, ctx.trump) : null;
      const partnerWinning = before === partner && ctx.plays.length > 0;
      if (partnerWinning) {
        c.partnerWinningMoments++;
        const after = trickWinner([...ctx.plays, { seat: info.seat, cardId: chosen }], ctx.trump);
        if (after === info.seat) {
          c.overtrumpPartner++;
          if (isEndgame) c.endgameOvertrumpPartner++;
          if (cardSuit(chosen) === ctx.trump) c.overtrumpPartnerWithTrump++;
        } else {
          c.duckedUnderPartner++;
        }
      }
      if (ctx.plays.length === 0) {
        c.leads++;
        const su = cardSuit(chosen);
        const partnerVoid = (ctx.voidSuits?.[partner] ?? []).includes(su);
        if (partnerVoid) {
          c.leadIntoPartnerVoid++;
          if (cardRankIdx(chosen) === 12) c.aceLeadIntoPartnerVoid++;
        }
      }
    }
    return chosen;
  };
}

interface Args { matches: number; seedBase: number; out: string }
function parseArgs(): Args {
  const a: Args = { matches: 150, seedBase: 51000001, out: 'docs/component-eval.json' };
  for (const raw of process.argv.slice(2)) {
    const m = raw.match(/^--([^=]+)=(.*)$/);
    if (!m) continue;
    const [, k, v] = m;
    if (k === 'matches') a.matches = Math.max(20, parseInt(v, 10) || 150);
    else if (k === 'seed-base') a.seedBase = parseInt(v, 10) || a.seedBase;
    else if (k === 'out') a.out = v;
  }
  return a;
}

function runCandidate(kind: 'v2' | 'v3', args: Args) {
  const c = newCounters();
  let wins = 0; let played = 0; let illegalTotal = 0;
  let rounds = 0; let candRoundWins = 0; let roundsDecided = 0;
  for (let i = 0; i < args.matches; i++) {
    for (const swap of [0, 1]) {
      const seed = (args.seedBase + i * 1009 + swap * 1013904223) | 0;
      const candidateTeam = swap;
      const candidateSeats = new Set([0, 1, 2, 3].filter((s) => teamOfSeat(s, 4) === candidateTeam));
      const candPolicy = instrumented(kind, c);
      const oppPolicy = zooPolicy('tactical-v2');
      // صحت خالی‌ها فقط روی صندلی‌های کاندید سنجیده می‌شود (دست واقعی خودش معتبر است).
      const checkingPolicy = (info: SeatInfo): number => {
        for (const su of ctxVoidOf(info)) {
          c.voidClaimsChecked++;
          if (!info.hand.some((card) => cardSuit(card) === su)) c.voidClaimsCorrect++;
        }
        return candPolicy(info);
      };
      const policies = [0, 1, 2, 3].map((s) => (candidateSeats.has(s) ? checkingPolicy : oppPolicy));
      const out = playMatch({
        nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES }, seed, hakimSeat: i % 4, policies,
        collectDecisionsFor: candidateSeats,
      });
      played++;
      illegalTotal += out.illegalMoves;
      rounds += out.roundResults.length;
      roundsDecided += out.roundsWonByTeam.reduce((x, y) => x + y, 0);
      candRoundWins += out.roundsWonByTeam[candidateTeam] ?? 0;
      if (out.winnerTeam === candidateTeam) wins++;
    }
  }
  return { counters: c, wins, played, illegalTotal, rounds, candRoundWins, roundsDecided };
}

function ctxVoidOf(info: SeatInfo): import('../src/core/cards').Suit[] {
  return info.ctx.voidSuits?.[info.seat] ?? [];
}

function rates(c: Counters) {
  const per100 = (x: number, base: number) => (base ? Math.round((x / base) * 10000) / 100 : 0);
  return {
    overtrumpPartnerPer100PartnerWinning: per100(c.overtrumpPartner, c.partnerWinningMoments),
    overtrumpWithTrumpPer100PartnerWinning: per100(c.overtrumpPartnerWithTrump, c.partnerWinningMoments),
    duckUnderPartnerPer100PartnerWinning: per100(c.duckedUnderPartner, c.partnerWinningMoments),
    leadIntoPartnerVoidPer100Leads: per100(c.leadIntoPartnerVoid, c.leads),
    aceLeadIntoPartnerVoidPer100Leads: per100(c.aceLeadIntoPartnerVoid, c.leads),
    endgameOvertrumpPer100EndgameDecisions: per100(c.endgameOvertrumpPartner, c.endgameDecisions),
    voidCorrectRate: c.voidClaimsChecked ? Math.round((c.voidClaimsCorrect / c.voidClaimsChecked) * 10000) / 10000 : null,
    voidInfoAvailableRate: Math.round((c.voidInfoAvailableDecisions / Math.max(1, c.decisions)) * 1000) / 1000,
  };
}

function sampleWorldCheck(): { sampled: number; violations: number; capturedVoidSuits: number; capturedCapacities: number[]; noteFa: string } {
  // یک نمای واقعیِ میانهٔ بازی از محیط شبیه‌سازی می‌گیریم (هیچ کارت پنهانی در نما نیست)
  const cell: { obs: Observable | null } = { obs: null };
  const capturer = (info: SeatInfo): number => {
    if (!cell.obs && info.hand.length <= 9 && info.hand.length >= 5) {
      cell.obs = info.buildObservable();
    }
    return tacticalMoveV3(info.hand, info.ctx);
  };
  playMatch({
    nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES }, seed: 616001, hakimSeat: 0,
    policies: [capturer, zooPolicy('tactical-v2'), zooPolicy('tactical-v2'), zooPolicy('tactical-v2')],
  });
  if (!cell.obs) return { sampled: 0, violations: -1, capturedVoidSuits: 0, capturedCapacities: [], noteFa: 'نما گرفته نشد.' };
  const obs: Observable = cell.obs;
  const rng = mulberry32(20240);
  let sampled = 0; let violations = 0;
  for (let i = 0; i < 300; i++) {
    const w = sampleWorld(obs, rng);
    if (!w) continue;
    sampled++;
    for (let sIdx = 0; sIdx < 4; sIdx++) {
      if (w.hands[sIdx].length !== obs.capacities[sIdx]) violations++;
    }
    for (let sIdx = 0; sIdx < 4; sIdx++) {
      for (const su of obs.voidSuits[sIdx] ?? []) {
        if (w.hands[sIdx].some((card) => cardSuit(card) === su)) violations++;
      }
    }
    if ([...w.hands[obs.userSeat]].sort((a, b) => a - b).join(',') !== [...obs.userHand].sort((a, b) => a - b).join(',')) violations++;
  }
  return {
    sampled, violations,
    capturedVoidSuits: (obs.voidSuits ?? []).reduce((a, v) => a + v.length, 0),
    capturedCapacities: [...obs.capacities],
    noteFa: 'جهان‌های نمونه‌گیری‌شده باید ظرفیت‌ها و خالی‌های قطعیِ علنی را رعایت کنند و دست خودم دقیقاً همان بماند.',
  };
}

function main(): void {
  const args = parseArgs();
  const t0 = performance.now();
  const v3 = runCandidate('v3', args);
  const v2 = runCandidate('v2', args);
  const sw = sampleWorldCheck();
  const report = {
    generatedAt: new Date().toISOString(),
    args,
    elapsedMs: Math.round(performance.now() - t0),
    tacticalV3Tuned: {
      matchesWon: v3.wins, played: v3.played, illegal: v3.illegalTotal,
      roundWinRate: v3.roundsDecided ? Math.round((v3.candRoundWins / v3.roundsDecided) * 1000) / 1000 : null,
      counters: v3.counters, rates: rates(v3.counters),
    },
    tacticalV2: {
      matchesWon: v2.wins, played: v2.played, illegal: v2.illegalTotal,
      roundWinRate: v2.roundsDecided ? Math.round((v2.candRoundWins / v2.roundsDecided) * 1000) / 1000 : null,
      counters: v2.counters, rates: rates(v2.counters),
    },
    sampleWorldCheck: sw,
    noteFa: 'حریف هر دو نسخه tactical-v2 بود؛ صندلی/تیم جابه‌جا شد؛ شمارنده‌های یار فقط از اطلاعات عمومی می‌آیند و صحت خالی‌ها سنجش داور روی دست واقعی خودِ تصمیم‌گیرنده است.',
  };
  writeFileSync(args.out, JSON.stringify(report, null, 2), 'utf-8');
  console.log('v3 rates:', report.tacticalV3Tuned.rates);
  console.log('v2 rates:', report.tacticalV2.rates);
  console.log(`برد مسابقه: v3 ${v3.wins}/${v3.played} • v2 ${v2.wins}/${v2.played}`);
  console.log('sampleWorld:', sw);
  console.log(`گزارش در ${args.out} ذخیره شد.`);
}

main();
