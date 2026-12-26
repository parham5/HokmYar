// ─── آداپتور DeepHokm Q-Hybrid K6144 (اختیاری، گیت‌شده از نظر مجوز) ───
// forward و کدگذاری ویژگی دقیقاً هم‌ارز پیاده‌سازی NumPy مخزن DeepHokm در
// revision پین‌شده 029facf است (features.py + public_features.py trick_context
// + numpy_qnet.py RankCNN). تست parity با بردارهای طلایی در
// training/bridge/deephokm-golden.json (tests/deephokm.test.ts) قفل شده است.
//
// مجوز: وزن‌های qhybrid_k6144 در این ریپو commit نمی‌شوند؛ مالک انتشار باید
// پیش از هر بازتوزیع، اجازهٔ صریح صاحب وزن‌ها را تأیید کند (مأموریت Omega).
// این ماژول فقط وقتی فعال است که وزن‌ها از مسیر خارجی (JSON تبدیل‌شده از
// npz با scripts/deephokm-convert.py) بارگذاری شوند؛ در غیر این صورت caller
// باید fallback کند. شبکه فقط برای پیکربندی 4×1 آموزش دیده است.
import { legalFromHand, type Observable, type Recommendation } from './ai';
import { distinctSorted } from './ai-helpers';
import { cardSuit, rankStrength, type Suit } from './cards';
import { teamOfSeat } from './rules';

export const DH_INPUT_PLANES = 36;
export const DH_SCALARS = 10;
export const DH_HISTORY_SLOTS = 48;
const SUITS = 4;
const RANKS = 13;
const CELLS = SUITS * RANKS; // 52

const dhSuitOf = (hySuit: number): number => 3 - hySuit;
const hySuitOfDh = (dhSuit: number): number => 3 - dhSuit;

export function dhSupported(o: Observable): boolean {
  return o.nPlayers === 4 && o.nDecks === 1;
}

function cell(plane: number, suit: number, rank: number): number {
  return (plane * SUITS + suit) * RANKS + rank;
}

/** کدگذاری دقیقاً هم‌ارز build_features(feature_mode='trick_context') در DeepHokm. */
export function encodeDHFeatures(o: Observable): { planes: Float32Array; scalars: Float32Array } {
  if (!dhSupported(o)) throw new Error('deephokm adapter supports only 4x1');
  const actor = o.userSeat;
  const planes = new Float32Array(DH_INPUT_PLANES * CELLS);
  const setCard = (plane: number, hyCard: number, v = 1) => {
    planes[cell(plane, dhSuitOf(cardSuit(hyCard)), hyCard % RANKS)] = v;
  };
  const fillPlane = (plane: number, v = 1) => {
    const base = plane * CELLS;
    for (let i = 0; i < CELLS; i++) planes[base + i] = v;
  };

  // 0 hand، 1 seen (hand + played)، 2 trick، 3 trump
  for (const c of o.userHand) setCard(0, c);
  for (let i = 0; i < 52; i++) if ((o.playedCounts[i] ?? 0) > 0) setCard(1, i);
  for (const c of o.userHand) setCard(1, c);
  for (const p of o.currentPlays) setCard(2, p.cardId);
  const dhTrump = dhSuitOf(o.trump);
  for (let r = 0; r < RANKS; r++) planes[cell(3, dhTrump, r)] = 1;

  // history: فقط دست‌های کامل‌شده، در ترتیب معکوس بازی (جدیدترین اول)، پدینگ ۴۸
  const completedCount = (o.trickWinners?.length ?? 0) * 4;
  const histAll = o.history ?? [];
  const completed = histAll.slice(0, Math.min(completedCount, histAll.length));
  const recent = [...completed].reverse().slice(0, DH_HISTORY_SLOTS);
  recent.forEach((h, pos) => {
    setCard(4, h.cardId, 1 - pos / DH_HISTORY_SLOTS);
    const rel = ((h.seat - actor) % 4 + 4) % 4;
    setCard(5 + rel, h.cardId);
  });

  // 9-12 نقش در دست جاری
  for (const p of o.currentPlays) {
    const rel = ((p.seat - actor) % 4 + 4) % 4;
    setCard(9 + rel, p.cardId);
  }

  // 13 قانونی
  const legal = distinctSorted(legalFromHand(o.userHand, o.leadSuit));
  for (const c of legal) setCard(13, c);

  // 14-17 خالی‌های قطعی به ازای صندلی نسبی (پخش روی رتبه‌ها)
  for (let seat = 0; seat < 4; seat++) {
    const rel = ((seat - actor) % 4 + 4) % 4;
    for (const hySuit of o.voidSuits[seat] ?? []) {
      const ds = dhSuitOf(hySuit);
      for (let r = 0; r < RANKS; r++) planes[cell(14 + rel, ds, r)] = 1;
    }
  }

  // 18-35 trick_context (CONTEXT_NAMES در public_features.py)
  const ctx0 = 18;
  const nPlayed = o.currentPlays.length;
  fillPlane(ctx0 + 7 + nPlayed);
  for (let rel = 1; rel < 4 - nPlayed; rel++) fillPlane(ctx0 + 10 + rel);
  for (const c of legal) {
    if (cardSuit(c) === o.trump) planes[cell(ctx0 + 16, dhSuitOf(cardSuit(c)), c % RANKS)] = 1;
  }
  const handSuitCount = [0, 0, 0, 0];
  for (const c of o.userHand) handSuitCount[cardSuit(c)]++;
  for (const c of legal) {
    if (handSuitCount[cardSuit(c)] === 1) setCard(ctx0 + 17, c);
  }
  if (nPlayed > 0) {
    const ledHy = cardSuit(o.currentPlays[0].cardId);
    const dhLed = dhSuitOf(ledHy);
    for (let r = 0; r < RANKS; r++) planes[cell(ctx0 + 0, dhLed, r)] = 1;
    const strength = (hyCard: number): [number, number] => {
      const su = cardSuit(hyCard);
      return [su === o.trump ? 2 : su === ledHy ? 1 : 0, hyCard % RANKS];
    };
    let winnerPlay = o.currentPlays[0];
    let winnerStrength = strength(winnerPlay.cardId);
    for (const p of o.currentPlays) {
      const st = strength(p.cardId);
      if (st[0] > winnerStrength[0] || (st[0] === winnerStrength[0] && st[1] > winnerStrength[1])) {
        winnerPlay = p; winnerStrength = st;
      }
    }
    setCard(ctx0 + 1, winnerPlay.cardId);
    const relWinner = ((winnerPlay.seat - actor) % 4 + 4) % 4;
    fillPlane(ctx0 + 2 + relWinner);
    const partnerWinning = relWinner === 2;
    if (partnerWinning) fillPlane(ctx0 + 6);
    for (const c of legal) {
      const st = strength(c);
      if (st[0] > winnerStrength[0] || (st[0] === winnerStrength[0] && st[1] > winnerStrength[1])) {
        setCard(ctx0 + 14, c);
        if (partnerWinning) setCard(ctx0 + 15, c);
      }
    }
  }

  const myTeam = teamOfSeat(actor, 4);
  const oppTeam = 1 - myTeam;
  const scalars = new Float32Array(DH_SCALARS);
  scalars[0] = 0; scalars[1] = 1;
  scalars[2] = (o.tricksByTeam[myTeam] ?? 0) / 13;
  scalars[3] = (o.tricksByTeam[oppTeam] ?? 0) / 13;
  scalars[4] = Math.min(7, o.scores[myTeam] ?? 0) / 7;
  scalars[5] = Math.min(7, o.scores[oppTeam] ?? 0) / 7;
  scalars[6 + actor] = 1;
  return { planes, scalars };
}

// ─── وزن‌ها و forward ────────────────────────────────────────────────
export interface DHWeights {
  channels: number;
  nBlocks: number;
  inputPlanes: number;
  /** blocks[i].weight به ترتیب channel-major: [out][in*3] با in = concat(h, suitMean) */
  blockW: Float32Array[];
  blockB: Float32Array[];
  scalarW: Float32Array; // [channels][10]
  scalarB: Float32Array;
  cardHeadW: Float32Array; // [channels]
  cardHeadB: number;
  trump0W: Float32Array; // [256][2*channels+10]
  trump0B: Float32Array;
  trump2W: Float32Array; // [4][256]
  trump2B: Float32Array;
}

type RawWeights = Record<string, number[]>;

export function decodeDHWeights(raw: unknown): DHWeights {
  const rec = raw as RawWeights;
  const need = (k: string): number[] => {
    const v = rec[k];
    if (!v || !Array.isArray(v)) throw new Error(`deephokm weights missing ${k}`);
    return v;
  };
  const blockW: Float32Array[] = [];
  const blockB: Float32Array[] = [];
  let nBlocks = 0;
  while (rec[`blocks.${nBlocks}.weight`]) {
    blockW.push(Float32Array.from(need(`blocks.${nBlocks}.weight`)));
    blockB.push(Float32Array.from(need(`blocks.${nBlocks}.bias`)));
    nBlocks++;
  }
  if (!nBlocks) throw new Error('no deephokm blocks');
  const firstW = need('blocks.0.weight');
  // channels از bias بلوک اول
  const channels = need('blocks.0.bias').length;
  const inputPlanes = firstW.length / (channels * 3 * 2);
  if (!Number.isInteger(inputPlanes)) throw new Error('deephokm weight shape mismatch');
  return {
    channels, nBlocks, inputPlanes,
    blockW, blockB,
    scalarW: Float32Array.from(need('scalar_proj.weight')),
    scalarB: Float32Array.from(need('scalar_proj.bias')),
    cardHeadW: Float32Array.from(need('card_head.weight')),
    cardHeadB: need('card_head.bias')[0] ?? 0,
    trump0W: Float32Array.from(need('trump_head.0.weight')),
    trump0B: Float32Array.from(need('trump_head.0.bias')),
    trump2W: Float32Array.from(need('trump_head.2.weight')),
    trump2B: Float32Array.from(need('trump_head.2.bias')),
  };
}

// erf با تقریب Abramowitz–Stegun 7.1.26 (خطای ≤ 1.5e-7)
function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  if (ax > 6) return sign;
  const t = 1 / (1 + 0.3275911 * ax);
  const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  const y = 1 - poly * Math.exp(-ax * ax);
  return sign * y;
}
const INV_SQRT2 = 1 / Math.SQRT2;
function gelu(x: number): number {
  return 0.5 * x * (1 + erfApprox(x * INV_SQRT2));
}

/**
 * forward دقیق (از نظر ریاضی) RankCNN روی یک نمونه:
 * خروجی ۵۶تایی = [Q کارت‌های DH به ترتیب suit×rank، ‏۴ مقدار حکم].
 */
export function dhForward(w: DHWeights, planes: Float32Array, scalars: Float32Array): Float32Array {
  const C = w.channels;
  if (w.inputPlanes !== DH_INPUT_PLANES) throw new Error(`deephokm checkpoint expects ${w.inputPlanes} planes, adapter provides ${DH_INPUT_PLANES}`);
  // h: [ch][suit][rank]
  let h = new Float32Array(planes);
  let inCh = DH_INPUT_PLANES;
  const ctxBuf = new Float32Array(C * CELLS);
  for (let b = 0; b < w.nBlocks; b++) {
    const W = w.blockW[b];
    const B = w.blockB[b];
    const inX = inCh * 2;
    const out = new Float32Array(C * CELLS);
    // context = میانگین روی خال‌ها، broadcast روی هر خال
    const curCh = inCh;
    for (let ch = 0; ch < curCh; ch++) {
      for (let r = 0; r < RANKS; r++) {
        let sum = 0;
        for (let s = 0; s < SUITS; s++) sum += h[(ch * SUITS + s) * RANKS + r];
        const mean = sum / SUITS;
        for (let s = 0; s < SUITS; s++) ctxBuf[(ch * SUITS + s) * RANKS + r] = mean;
      }
    }
    // conv روی محور رتبه با کرنل ۳تایی (پدینگ صفر)؛ ورودی = [h | ctx]
    for (let oc = 0; oc < C; oc++) {
      const wBase = oc * inX * 3;
      const oBase = oc * CELLS;
      for (let i = 0; i < CELLS; i++) out[oBase + i] = B[oc];
      for (let ic = 0; ic < inX; ic++) {
        const src = ic < curCh ? h : ctxBuf;
        const sBase = (ic < curCh ? ic : ic - curCh) * CELLS;
        const w0 = W[wBase + ic * 3];
        const w1 = W[wBase + ic * 3 + 1];
        const w2 = W[wBase + ic * 3 + 2];
        for (let s = 0; s < SUITS; s++) {
          const sb = sBase + s * RANKS;
          const ob = oBase + s * RANKS;
          for (let r = 0; r < RANKS; r++) {
            let v = w1 * src[sb + r];
            if (r > 0) v += w0 * src[sb + r - 1];
            if (r < RANKS - 1) v += w2 * src[sb + r + 1];
            out[ob + r] += v;
          }
        }
      }
      for (let i = 0; i < CELLS; i++) out[oBase + i] = gelu(out[oBase + i]);
    }
    h = out;
    inCh = C;
  }
  // scalar_proj broadcast روی همهٔ سلول‌ها
  for (let oc = 0; oc < C; oc++) {
    let proj = w.scalarB[oc];
    const base = oc * DH_SCALARS;
    for (let j = 0; j < DH_SCALARS; j++) proj += w.scalarW[base + j] * scalars[j];
    const oBase = oc * CELLS;
    for (let i = 0; i < CELLS; i++) h[oBase + i] += proj;
  }
  const values = new Float32Array(56);
  // card head نقطه‌ای
  for (let cellIdx = 0; cellIdx < CELLS; cellIdx++) {
    let v = w.cardHeadB;
    for (let ch = 0; ch < C; ch++) v += w.cardHeadW[ch] * h[ch * CELLS + cellIdx];
    values[cellIdx] = v;
  }
  // pooled mean+max روی (suit,rank) + scalars → trump head
  const pooledDim = C * 2;
  const pooled = new Float32Array(pooledDim + DH_SCALARS);
  for (let ch = 0; ch < C; ch++) {
    let sum = 0; let mx = -Infinity;
    const base = ch * CELLS;
    for (let i = 0; i < CELLS; i++) {
      const v = h[base + i];
      sum += v;
      if (v > mx) mx = v;
    }
    pooled[ch] = sum / CELLS;
    pooled[C + ch] = mx;
  }
  for (let j = 0; j < DH_SCALARS; j++) pooled[pooledDim + j] = scalars[j];
  const hiddenDim = w.trump0B.length;
  const hidden = new Float32Array(hiddenDim);
  for (let i = 0; i < hiddenDim; i++) {
    let v = w.trump0B[i];
    const base = i * pooled.length;
    for (let j = 0; j < pooled.length; j++) v += w.trump0W[base + j] * pooled[j];
    hidden[i] = gelu(v);
  }
  for (let i = 0; i < 4; i++) {
    let v = w.trump2B[i];
    const base = i * hiddenDim;
    for (let j = 0; j < hiddenDim; j++) v += w.trump2W[base + j] * hidden[j];
    values[52 + i] = v;
  }
  return values;
}

/** مقادیر Q هر کارت قانونی حکم‌یار (نگاشت خال DH→HY) */
export function dhLegalQValues(o: Observable, w: DHWeights): Map<number, number> {
  const { planes, scalars } = encodeDHFeatures(o);
  const values = dhForward(w, planes, scalars);
  const out = new Map<number, number>();
  for (const c of distinctSorted(legalFromHand(o.userHand, o.leadSuit))) {
    const dhSuit = dhSuitOf(cardSuit(c));
    out.set(c, values[dhSuit * RANKS + (c % RANKS)] ?? -Infinity);
  }
  return out;
}

/** سیاست خالص شبکه: بیشینهٔ Q روی کارت‌های قانونی (بدون جست‌وجو) */
export function dhRecommend(o: Observable, w: DHWeights): Recommendation {
  const t0 = performance.now();
  const legal = distinctSorted(legalFromHand(o.userHand, o.leadSuit));
  if (legal.length === 0) {
    return {
      kind: 'single', options: [], best: null, second: null, immediate: true, samples: 0,
      elapsedMs: performance.now() - t0, confidenceTier: 'پایین', confidenceNoteFa: 'دست من خالی است.',
      trumpRemainingExpected: -1, trumpProbBySeat: [], explanationFa: 'دست من خالی است.', reasonShortFa: '', riskFa: '',
    };
  }
  const q = dhLegalQValues(o, w);
  const sorted = [...legal].sort((a, b) => (q.get(b)! - q.get(a)!) || a - b);
  // احتمال نرم‌افزار روی Q برای نمایش (دمای ۱ روی مقیاس Q)؛ best همان argmax است.
  let mx = -Infinity;
  for (const c of legal) mx = Math.max(mx, q.get(c)!);
  let sum = 0;
  const exps = new Map<number, number>();
  for (const c of legal) { const e = Math.exp(q.get(c)! - mx); exps.set(c, e); sum += e; }
  const options = sorted.map((c) => ({
    cardId: c,
    matchValue: sum > 0 ? (exps.get(c)! / sum) : 0,
    roundWinProb: sum > 0 ? (exps.get(c)! / sum) : 0,
    expectedTeamTricks: 0,
    samples: 0,
  }));
  const best = sorted[0];
  return {
    kind: 'mc', options, best, second: sorted[1] ?? null, immediate: legal.length === 1,
    samples: 0, elapsedMs: performance.now() - t0,
    confidenceTier: 'متوسط', confidenceNoteFa: 'فقط شبکهٔ DeepHokm (بدون جست‌وجو).',
    trumpRemainingExpected: -1, trumpProbBySeat: [],
    explanationFa: 'شبکهٔ Q DeepHokm این حرکت را بهترین می‌داند.',
    reasonShortFa: 'پیشنهاد شبکهٔ DeepHokm.',
    riskFa: '',
  };
}

export { hySuitOfDh };
export function dhRankGain(cardId: number): number {
  return rankStrength(cardId % RANKS);
}
export type { Suit };
