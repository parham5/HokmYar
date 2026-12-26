// پروفایل گونه‌های Omega روی موقعیت‌های میانی واقعی (فقط زمان/نمونه؛ بدون ادعای قدرت)
import { beginDeal, createMatch, currentSeat, playCard } from '../src/core/engine';
import { buildObservable, tacticalMove } from '../src/core/ai';
import { DEFAULT_RULES, deriveTable, partnerSeat, type TableConfig } from '../src/core/rules';
import { mulberry32, shuffleInPlace } from '../src/core/ai-helpers';
import { recommendOmega, type OmegaOptions } from '../src/core/omega';
import type { Suit } from '../src/core/cards';

function stateAt(seed: number, targetTrick: number) {
  const cfg: TableConfig = { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } };
  const d = deriveTable(cfg);
  const pool: number[] = [];
  for (let i = 0; i < 52; i++) pool.push(i);
  shuffleInPlace(pool, mulberry32(seed));
  const hands = Array.from({ length: 4 }, (_, i) => pool.slice(i * d.handSize, (i + 1) * d.handSize));
  const s = createMatch({ config: cfg, players: [0, 1, 2, 3].map((i) => ({ name: `ن${i}` })), userSeat: 0, hakimSeat: 0 });
  beginDeal(s);
  s.trump = 0 as Suit;
  s.userHand = [...hands[0]];
  s.phase = 'playing';
  const remaining = hands.map((h) => [...h]);
  let guard = 0;
  while (s.tricks.length < targetTrick && guard++ < 200) {
    const seat = currentSeat(s)!;
    const card = tacticalMove(remaining[seat], {
      trump: 0 as Suit, plays: s.currentTrick?.plays ?? [], leader: s.currentTrick?.leader ?? seat,
      mySeat: seat, partnerSeat: partnerSeat(seat, 4), nPlayers: 4, tricksByTeam: [...s.tricksByTeam],
      scores: [...s.scores], hakimSeat: 0, handSize: 13, winTricks: 7,
      voidSuits: undefined, trumpPlayedCount: 0, totalTrumpCopies: 13,
    });
    remaining[seat] = remaining[seat].filter((c) => c !== card);
    playCard(s, seat, card);
    if (seat === 0 && s.userHand) s.userHand = s.userHand.filter((c) => c !== card);
    // playedCounts/voids خودشان از روی tricks در buildObservable ساخته می‌شوند؛
    // اما capacities هم از tricks می‌آید و userHand را دستی کم کردیم تا نوبت ۰ برسد.
    if (s.phase !== 'playing') break;
    if (currentSeat(s) === 0 && s.tricks.length >= targetTrick) break;
  }
  // مطمئن شو نوبت کاربر است؛ اگر نه یک دست تاکتیکی جلو برو
  guard = 0;
  while (currentSeat(s) !== 0 && s.phase === 'playing' && guard++ < 10) {
    const seat = currentSeat(s)!;
    const card = tacticalMove(remaining[seat], {
      trump: 0 as Suit, plays: s.currentTrick?.plays ?? [], leader: s.currentTrick?.leader ?? seat,
      mySeat: seat, partnerSeat: partnerSeat(seat, 4), nPlayers: 4, tricksByTeam: [...s.tricksByTeam],
      scores: [...s.scores], hakimSeat: 0, handSize: 13, winTricks: 7,
    });
    remaining[seat] = remaining[seat].filter((c) => c !== card);
    playCard(s, seat, card);
  }
  return s;
}

const variants: Array<[string, Partial<OmegaOptions>]> = [
  ['v3/all', { rollout: 'v3', allocation: 'all' }],
  ['v3/seq', { rollout: 'v3', allocation: 'seq' }],
  ['v3/seq/zoo', { rollout: 'v3', allocation: 'seq', behavior: 'zoo' }],
  ['ab4/seq', { rollout: 'ab4', allocation: 'seq', abNodeLimit: 400 }],
  ['ab8/seq', { rollout: 'ab8', allocation: 'seq', abNodeLimit: 600 }],
  ['abFull/seq', { rollout: 'abFull', allocation: 'seq', abNodeLimit: 4000 }],
];

for (const trick of [0, 3, 7, 10]) {
  const s = stateAt(1234 + trick * 77, trick);
  if (s.phase !== 'playing' || currentSeat(s) !== 0) { console.log(`trick ${trick}: skip (phase=${s.phase})`); continue; }
  const obs = buildObservable(s)!;
  console.log(`\n== trick ${trick}, myHand=${obs.userHand.length}, remaining=${obs.capacities.reduce((a, b) => a + b, 0)} ==`);
  for (const [name, v] of variants) {
    const t0 = performance.now();
    const rec = recommendOmega(obs, { budgetMs: 250, seed: 42, fixedSamples: 16, ...v });
    const rec2 = recommendOmega(obs, { budgetMs: 250, seed: 43, ...v });
    console.log(`${name}: fixed16=${(performance.now() - t0).toFixed(0)}ms total | latency250: ${rec2.elapsedMs.toFixed(0)}ms worlds=${rec2.samples} | best fixed=${rec.best} lat=${rec2.best}`);
  }
}
