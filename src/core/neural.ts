// ─── شبکهٔ عصبی حکم‌یار: کدگذاری بدون نشت + اجرای رو به جلو + جست‌وجوی PIMC هدایت‌شده ───
// اصل طلایی (دقیقاً مانند ai.ts): ورودی فقط Observable است؛ یعنی دست خود کاربر +
// اطلاعات عمومی. هیچ کارت پنهانی وارد کدگذاری نمی‌شود.
// ترتیب ویژگی‌ها عیناً همان training/nn_ai/features.py است و با تست parity
// (tests/neural.test.ts روی training/bridge/obs_cases.json) قفل شده است.
import {
  cloneSim, exactSolve, finalRoundGains, legalFromHand, matchOutcomeKey, matchValueDP, metaFromObservable, sampleWorld, simulateToEnd,
  suitStrengthScore, tacticalMove, tacticalMoveV3, worldBehaviorWeight,
  type Observable, type Recommendation, type MoveOption, type SimState,
} from './ai';
import { mulberry32, distinctSorted } from './ai-helpers';
import { cardSuit, rankStrength, type Suit } from './cards';
import { partnerSeat, teamOfSeat, trickWinner } from './rules';
import { NEURAL_PACKED, type PackedNet } from './neural-weights';
import { simulateToEndFast } from './sim-fast';

export const NEURAL_DIM = 405;
export const TRUMP_DIM = 90;
const MAXP = 8;

export interface DecodedNet {
  dim: number; hidden: number;
  mean: Float32Array; std: Float32Array;
  W1: Float32Array; W1cols: number; b1: Float32Array;
  W2: Float32Array; W2cols: number; b2: Float32Array;
  Wp: Float32Array; Wpcols: number; bp: Float32Array;
  Wv: Float32Array; Wvcols: number; bv: Float32Array;
}
export interface DecodedTrumpNet {
  dim: number; hidden: number;
  mean: Float32Array; std: Float32Array;
  W1: Float32Array; W1cols: number; b1: Float32Array;
  W2: Float32Array; W2cols: number; b2: Float32Array;
  Wo: Float32Array; WoCols: number; bo: Float32Array;
}
export interface NeuralWeights { policy: DecodedNet; trump: DecodedTrumpNet | null }

// پایتون ماتریس را به شکل (in × out) با مقیاس per-output-column ذخیره می‌کند؛
// اینجا به چیدمان (out × in) برای matVec تبدیل می‌شود.
function decodeMatrix(packed: { shape: [number, number]; data: string; scales: number[] }): { data: Float32Array; cols: number } {
  const bin = atob(packed.data);
  const bytes = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i) << 24 >> 24;
  const [rows, cols] = packed.shape; // rows=in, cols=out
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const s = packed.scales[c] ?? 1;
      out[c * rows + r] = bytes[r * cols + c] * s;
    }
  }
  return { data: out, cols: rows };
}

export function decodePackedPolicy(p: NonNullable<PackedNet['policy']>): DecodedNet {
  const W1 = decodeMatrix(p.W1); const W2 = decodeMatrix(p.W2);
  const Wp = decodeMatrix(p.Wp); const Wv = decodeMatrix(p.Wv);
  return {
    dim: p.dim, hidden: p.hidden,
    mean: Float32Array.from(p.mean), std: Float32Array.from(p.std),
    W1: W1.data, W1cols: W1.cols, b1: Float32Array.from(p.b1),
    W2: W2.data, W2cols: W2.cols, b2: Float32Array.from(p.b2),
    Wp: Wp.data, Wpcols: Wp.cols, bp: Float32Array.from(p.bp),
    Wv: Wv.data, Wvcols: Wv.cols, bv: Float32Array.from(p.bv),
  };
}
function decodeTrump(p: NonNullable<PackedNet['trump']>): DecodedTrumpNet {
  const W1 = decodeMatrix(p.W1); const W2 = decodeMatrix(p.W2); const Wo = decodeMatrix(p.Wo);
  return {
    dim: p.dim, hidden: p.hidden,
    mean: Float32Array.from(p.mean), std: Float32Array.from(p.std),
    W1: W1.data, W1cols: W1.cols, b1: Float32Array.from(p.b1),
    W2: W2.data, W2cols: W2.cols, b2: Float32Array.from(p.b2),
    Wo: Wo.data, WoCols: Wo.cols, bo: Float32Array.from(p.bo),
  };
}

let cachedWeights: NeuralWeights | null | undefined;
export function getNeuralWeights(): NeuralWeights | null {
  if (cachedWeights !== undefined) return cachedWeights;
  try {
    if (!NEURAL_PACKED || !NEURAL_PACKED.policy) { cachedWeights = null; return null; }
    cachedWeights = {
      policy: decodePackedPolicy(NEURAL_PACKED.policy!),
      trump: NEURAL_PACKED.trump ? decodeTrump(NEURAL_PACKED.trump) : null,
    };
  } catch { cachedWeights = null; }
  return cachedWeights;
}

/** برای تست/جایگزینی وزن‌ها */
export function setNeuralWeightsForTest(w: NeuralWeights | null): void { cachedWeights = w; }

function unseenCounts(o: Observable): number[] {
  const mine = new Array<number>(52).fill(0);
  for (const c of o.userHand) mine[c]++;
  const out = new Array<number>(52).fill(0);
  for (let i = 0; i < 52; i++) {
    let known = 0;
    for (const k of o.knownOthers) known += k[i] ?? 0;
    out[i] = Math.max(0, o.nDecks - o.playedCounts[i] - mine[i] - known - (o.discardsKnown[i] ?? 0) - (o.inferredDiscards[i] ?? 0));
  }
  return out;
}

/** کدگذاری دقیقاً هم‌ارز training/nn_ai/features.encode */
export function encodeNeuralFeatures(o: Observable): Float32Array {
  const n = o.nPlayers; const me = o.userSeat; const D = o.nDecks;
  const H0 = o.handSize; const W = o.winTricks; const target = o.rules.targetScore;
  const x = new Float32Array(NEURAL_DIM);
  let idx = 0;
  const put = (v: number) => { x[idx++] = v; };
  const handCounts = new Array<number>(52).fill(0);
  for (const c of o.userHand) handCounts[c]++;
  for (let i = 0; i < 52; i++) put(handCounts[i] / D);
  const unseen = unseenCounts(o);
  for (let i = 0; i < 52; i++) put(unseen[i] / D);
  for (let i = 0; i < 52; i++) put(o.playedCounts[i] / D);
  for (let su = 0; su < 4; su++) {
    const cards = o.userHand.filter((c) => cardSuit(c) === su);
    put(cards.length / Math.max(1, H0));
    put(cards.length ? Math.max(...cards.map((c) => rankStrength(c % 13))) / 13 : 0);
    put(cards.reduce((a, c) => a + rankStrength(c % 13), 0) / 169);
    put(cards.some((c) => c % 13 === 12) ? 1 : 0);
    put(cards.some((c) => c % 13 === 11) ? 1 : 0);
    put(cards.filter((c) => c % 13 >= 10).length / Math.max(1, H0));
  }
  for (let i = 0; i < 4; i++) put(o.trump === i ? 1 : 0);
  const partner = partnerSeat(me, n);
  const myTeam = teamOfSeat(me, n);
  const trumpPlayedBy = new Array<number>(n).fill(0);
  const playedBy = new Array<number>(n).fill(0);
  for (const h of o.history ?? []) {
    playedBy[h.seat]++;
    if (cardSuit(h.cardId) === o.trump) trumpPlayedBy[h.seat]++;
  }
  for (let rel = 0; rel < MAXP; rel++) {
    if (rel < n) {
      const seat = (me + rel) % n;
      const voids = o.voidSuits[seat] ?? [];
      const team = teamOfSeat(seat, n);
      put(1); put(o.capacities[seat] / Math.max(1, H0));
      put(voids.includes(0 as Suit) ? 1 : 0); put(voids.includes(1 as Suit) ? 1 : 0);
      put(voids.includes(2 as Suit) ? 1 : 0); put(voids.includes(3 as Suit) ? 1 : 0);
      put(seat === partner ? 1 : 0);
      put(seat === o.hakimSeat ? 1 : 0);
      put(seat === o.leader && o.currentPlays.length > 0 ? 1 : 0);
      put(trumpPlayedBy[seat] / (13 * D));
      put(playedBy[seat] / Math.max(1, H0));
      put((o.tricksByTeam[team] ?? 0) / W);
    } else { for (let k = 0; k < 12; k++) put(0); }
  }
  const cur = o.currentPlays;
  const leadSuit: number | null = cur.length ? cardSuit(cur[0].cardId) : null;
  const winSeat = cur.length ? trickWinner(cur, o.trump) : null;
  for (let pos = 0; pos < MAXP; pos++) {
    if (pos < cur.length) {
      const { seat, cardId } = cur[pos];
      const rel = (seat - me + n) % n;
      const su = cardSuit(cardId);
      put(1); put(rel / 7); put(seat === partner ? 1 : 0);
      for (let k = 0; k < 4; k++) put(su === k ? 1 : 0);
      put(rankStrength(cardId % 13) / 13);
      put(su === o.trump ? 1 : 0);
      put(leadSuit !== null && su === leadSuit ? 1 : 0);
      put(seat === winSeat ? 1 : 0);
    } else { for (let k = 0; k < 11; k++) put(0); }
  }
  for (let i = 0; i < 4; i++) put(leadSuit === i ? 1 : 0);
  put(leadSuit === null ? 1 : 0);
  const myTricks = o.tricksByTeam[myTeam] ?? 0;
  const oppTricks = o.tricksByTeam.filter((_, ti) => ti !== myTeam);
  const oppBestTricks = oppTricks.length ? Math.max(...oppTricks) : 0;
  const myScore = o.scores[myTeam] ?? 0;
  const oppScores = o.scores.filter((_, ti) => ti !== myTeam);
  const oppBestScore = oppScores.length ? Math.max(...oppScores) : 0;
  const tricksRemaining = Math.max(0, H0 - o.tricksPlayed);
  const legal = legalFromHand(o.userHand, leadSuit as Suit | null);
  const nLegalDistinct = new Set(legal).size;
  const trumpInHand = o.userHand.filter((c) => cardSuit(c) === o.trump).length;
  let trumpPlayedTotal = 0; let unseenTrump = 0;
  for (let i = 0; i < 52; i++) if (cardSuit(i) === o.trump) { trumpPlayedTotal += o.playedCounts[i]; unseenTrump += unseen[i]; }
  const playedSeatsNow = new Set(cur.map((p) => p.seat));
  const katMe = myTricks > 0 && o.tricksByTeam.every((t, ti) => ti === myTeam || t === 0) ? 1 : 0;
  const katOpp = myTricks === 0 && oppTricks.some((t) => t > 0) ? 1 : 0;
  const scalars = [
    o.tricksPlayed / Math.max(1, H0), tricksRemaining / Math.max(1, H0),
    myTricks / W, oppBestTricks / W,
    Math.max(0, W - myTricks) / W, Math.max(0, W - oppBestTricks) / W,
    myScore / target, oppBestScore / target, (myScore - oppBestScore) / target,
    teamOfSeat(o.hakimSeat, n) === myTeam ? 1 : 0,
    o.hakimSeat === me ? 1 : 0,
    o.leader === me ? 1 : 0,
    partner !== null && o.leader === partner ? 1 : 0,
    cur.length / Math.max(1, n),
    cur.length === n - 1 ? 1 : 0,
    partner !== null && !playedSeatsNow.has(partner) && partner !== me ? 1 : 0,
    leadSuit !== null && o.userHand.some((c) => cardSuit(c) === leadSuit) ? 1 : 0,
    nLegalDistinct / Math.max(1, H0),
    trumpPlayedTotal / (13 * D), trumpInHand / (13 * D), unseenTrump / (13 * D),
    katMe, katOpp,
    W - myTricks === 1 ? 1 : 0, W - oppBestTricks === 1 ? 1 : 0,
    (o.capacities.reduce((a, b) => a + b, 0) / Math.max(1, n)) / Math.max(1, H0),
    o.userHand.some((c) => cardSuit(c) === o.trump && c % 13 === 12) ? 1 : 0,
    o.userHand.some((c) => cardSuit(c) === o.trump && c % 13 === 11) ? 1 : 0,
    H0 / 26, D / 2, n / 8, o.teamCount / 4,
  ];
  for (const v of scalars) put(v);
  return x;
}

export function legalMask52(o: Observable): boolean[] {
  const lead = o.currentPlays.length ? cardSuit(o.currentPlays[0].cardId) : null;
  const legal = new Set(legalFromHand(o.userHand, lead as Suit | null));
  const m = new Array<boolean>(52).fill(false);
  for (const c of legal) m[c] = true;
  return m;
}

function matVec(W: Float32Array, cols: number, x: Float32Array, b: Float32Array, out: Float32Array): void {
  const rows = W.length / cols;
  for (let r = 0; r < rows; r++) {
    let s = b[r];
    const base = r * cols;
    for (let c = 0; c < cols; c++) s += W[base + c] * x[c];
    out[r] = s;
  }
}
function reluInPlace(v: Float32Array): void { for (let i = 0; i < v.length; i++) if (v[i] < 0) v[i] = 0; }

export interface NeuralOut { logits: Float32Array; roundWinProb: number; trickDiff: number; probsLegal: Float32Array }

export function neuralForward(net: DecodedNet, features: Float32Array, legal: boolean[]): NeuralOut {
  const xs = new Float32Array(net.dim);
  for (let i = 0; i < net.dim; i++) xs[i] = (features[i] - net.mean[i]) / net.std[i];
  const h1 = new Float32Array(net.hidden); matVec(net.W1, net.W1cols, xs, net.b1, h1); reluInPlace(h1);
  const h2 = new Float32Array(net.hidden); matVec(net.W2, net.W2cols, h1, net.b2, h2); reluInPlace(h2);
  const logits = new Float32Array(net.bp.length); matVec(net.Wp, net.Wpcols, h2, net.bp, logits);
  const vals = new Float32Array(net.bv.length); matVec(net.Wv, net.Wvcols, h2, net.bv, vals);
  let mx = -Infinity;
  for (let c = 0; c < 52; c++) if (legal[c] && logits[c] > mx) mx = logits[c];
  const probs = new Float32Array(52);
  let sum = 0;
  for (let c = 0; c < 52; c++) if (legal[c]) { probs[c] = Math.exp(logits[c] - mx); sum += probs[c]; }
  for (let c = 0; c < 52; c++) probs[c] = sum > 0 ? probs[c] / sum : 0;
  return { logits, roundWinProb: 1 / (1 + Math.exp(-vals[0])), trickDiff: vals[1] * 13, probsLegal: probs };
}

/** ویژگی‌های انتخاب حکم؛ هم‌ارز encode_trump در پایتون */
export function encodeTrumpFeatures(input: {
  fCards: number[]; nPlayers: number; nDecks: number; handSize: number; winTricks: number;
  scores: number[]; hakimSeat: number; targetScore: number;
}): Float32Array {
  const { fCards, nPlayers, nDecks, handSize, winTricks, scores, hakimSeat, targetScore } = input;
  const x = new Float32Array(TRUMP_DIM);
  let idx = 0; const put = (v: number) => { x[idx++] = v; };
  const counts = new Array<number>(52).fill(0);
  for (const c of fCards) counts[c]++;
  for (let i = 0; i < 52; i++) put(counts[i] / Math.max(1, nDecks));
  const F = Math.max(1, fCards.length);
  for (let su = 0; su < 4; su++) {
    const cards = fCards.filter((c) => cardSuit(c) === su);
    put(cards.length / F);
    put(cards.length ? Math.max(...cards.map((c) => rankStrength(c % 13))) / 13 : 0);
    put(cards.reduce((a, c) => a + rankStrength(c % 13), 0) / 169);
    put(cards.some((c) => c % 13 === 12) ? 1 : 0);
    put(cards.some((c) => c % 13 === 11) ? 1 : 0);
    put(cards.filter((c) => c % 13 >= 10).length / F);
  }
  for (let su = 0; su < 4; su++) put(suitStrengthScore(fCards, su as Suit) / 200);
  const ht = teamOfSeat(hakimSeat, nPlayers);
  const myS = scores[ht] ?? 0;
  const opp = scores.filter((_, ti) => ti !== ht);
  const oppS = opp.length ? Math.max(...opp) : 0;
  const dehlokam = fCards.every((c) => c % 13 <= 8) ? 1 : 0;
  put(myS / targetScore); put(oppS / targetScore); put((myS - oppS) / targetScore);
  put(nPlayers / 8); put(nDecks / 2); put(handSize / 26); put(winTricks / 13); put(dehlokam);
  put(fCards.length / 13);
  put(fCards.length ? fCards.reduce((a, c) => a + rankStrength(c % 13), 0) / F / 13 : 0);
  return x;
}
export function trumpMargins(net: DecodedTrumpNet, features: Float32Array): number[] {
  const xs = new Float32Array(net.dim);
  for (let i = 0; i < net.dim; i++) xs[i] = (features[i] - net.mean[i]) / net.std[i];
  const h1 = new Float32Array(net.hidden); matVec(net.W1, net.W1cols, xs, net.b1, h1); reluInPlace(h1);
  const h2 = new Float32Array(net.hidden); matVec(net.W2, net.W2cols, h1, net.b2, h2); reluInPlace(h2);
  const out = new Float32Array(net.bo.length); matVec(net.Wo, net.WoCols, h2, net.bo, out);
  return Array.from(out).map((v) => v * 13);
}

export type NeuralPowerMode = 'fast' | 'balanced' | 'pro' | 'ultimate';
export interface NeuralRecommendOptions {
  budgetMs: number; seed: number; powerMode?: NeuralPowerMode; useExactEndgame?: boolean;
  /** Evaluation-only world cap override; normal UI calls keep the power preset. */
  maxWorlds?: number;
}
export const POWER_PRESETS: Record<NeuralPowerMode, { maxWorlds: number; topK: number; exactMaxCards: number; behaviorWeights: boolean; rolloutV3: boolean; searchPlies: number; searchMaxCards: number }> = {
  fast: { maxWorlds: 0, topK: 99, exactMaxCards: 0, behaviorWeights: false, rolloutV3: true, searchPlies: 0, searchMaxCards: 0 },
  balanced: { maxWorlds: 48, topK: 4, exactMaxCards: 14, behaviorWeights: false, rolloutV3: true, searchPlies: 0, searchMaxCards: 0 },
  pro: { maxWorlds: 160, topK: 5, exactMaxCards: 16, behaviorWeights: false, rolloutV3: true, searchPlies: 10, searchMaxCards: 24 },
  ultimate: { maxWorlds: 400, topK: 99, exactMaxCards: 16, behaviorWeights: true, rolloutV3: true, searchPlies: 12, searchMaxCards: 24 },
};

/**
 * جست‌وجوی آلفا-بتا در جهانِ تعیین‌شده (هر دو تیم در جهان بهینه بازی می‌کنند؛
 * برخلاف رول‌اوت تاکتیکی که حریف در جهان «احمق» فرض می‌شود). در مرز عمق/گره
 * با رول‌اوت تاکتیکی v3 ادامه می‌یابد. خروجی: بردار دست‌های نهاییِ تخمینی.
 */
interface DSearchState { hands: number[][]; plays: { seat: number; cardId: number }[]; leader: number; tricksByTeam: number[]; tricksPlayed: number }
function determinizedSearch(
  init: DSearchState,
  meta: ReturnType<typeof metaFromObservable>,
  rootSeat: number,
  maxPlies: number,
  nodeLimit: number,
  rollout: (seat: number, hand: number[], ctx: Parameters<typeof tacticalMoveV3>[1]) => number,
): number[] {
  const n = meta.nPlayers;
  const rootTeam = teamOfSeat(rootSeat, n);
  let oppTeam = -1; let oppBest = -1;
  meta.scores.forEach((sc, ti) => { if (ti !== rootTeam && sc > oppBest) { oppBest = sc; oppTeam = ti; } });
  const utility = (finalTricks: number[]): number => {
    const { gains, winningTeam } = finalRoundGains(finalTricks, meta);
    const myP = winningTeam === rootTeam ? (gains[rootTeam] ?? 0) : 0;
    const oppP = winningTeam !== null && winningTeam !== rootTeam ? (gains[winningTeam] ?? 0) : 0;
    return (myP - oppP) * 100 + (finalTricks[rootTeam] - (oppTeam >= 0 ? finalTricks[oppTeam] : 0));
  };
  const finished = (st: DSearchState) => st.tricksPlayed >= meta.handSize || st.tricksByTeam.some((t) => t >= meta.winTricks);
  const leafRollout = (st: DSearchState): number[] => {
    const sim: SimState = {
      hands: st.hands.map((h) => [...h]), plays: st.plays.map((x) => ({ ...x })), leader: st.leader,
      tricksByTeam: [...st.tricksByTeam], tricksPlayed: st.tricksPlayed,
      voids: Array.from({ length: n }, () => []), trumpPlayed: 0,
    };
    return simulateToEndFast(sim, meta, rollout);
  };
  let nodes = 0;
  const search = (st: DSearchState, plies: number, alpha: number, beta: number): { u: number; final: number[] } => {
    if (finished(st)) { const f = [...st.tricksByTeam]; return { u: utility(f), final: f }; }
    nodes++;
    if (plies <= 0 || nodes > nodeLimit) { const f = leafRollout(st); return { u: utility(f), final: f }; }
    const off = st.plays.length;
    const turnSeat = (st.leader + off) % n;
    const maximizing = teamOfSeat(turnSeat, n) === rootTeam;
    const hand = st.hands[turnSeat];
    const lead = st.plays.length ? cardSuit(st.plays[0].cardId) : null;
    const legal = distinctSorted(legalFromHand(hand, lead));
    // مرتب‌سازی حرکت: برنده‌های ارزان اول (هرس آلفا-بتا بهتر)
    legal.sort((a, b) => {
      const wa = trickWinner([...st.plays, { seat: turnSeat, cardId: a }], meta.trump) === turnSeat ? 0 : 1;
      const wb = trickWinner([...st.plays, { seat: turnSeat, cardId: b }], meta.trump) === turnSeat ? 0 : 1;
      if (wa !== wb) return wa - wb;
      return (rankStrength(a % 13) + (cardSuit(a) === meta.trump ? 20 : 0)) - (rankStrength(b % 13) + (cardSuit(b) === meta.trump ? 20 : 0));
    });
    let best: { u: number; final: number[] } | null = null;
    let aBound = alpha; let bBound = beta;
    for (const card of legal) {
      const nhands = st.hands.map((h, i) => (i === turnSeat ? h.filter((c, ci, arr) => c !== card || arr.indexOf(c) !== ci) : [...h]));
      const nst: DSearchState = {
        hands: nhands, plays: [...st.plays, { seat: turnSeat, cardId: card }],
        leader: st.leader, tricksByTeam: [...st.tricksByTeam], tricksPlayed: st.tricksPlayed,
      };
      if (nst.plays.length === n) {
        const winner = trickWinner(nst.plays, meta.trump) ?? nst.leader;
        nst.tricksByTeam[teamOfSeat(winner, n)]++;
        nst.tricksPlayed++; nst.plays = []; nst.leader = winner;
      }
      const res = search(nst, plies - 1, aBound, bBound);
      if (!best || (maximizing ? res.u > best.u : res.u < best.u)) best = res;
      if (maximizing) { if (best.u > aBound) aBound = best.u; } else if (best.u < bBound) bBound = best.u;
      if (bBound <= aBound) break;
    }
    void cloneSim;
    return best ?? (() => { const f = leafRollout(st); return { u: utility(f), final: f }; })();
  };
  return search(init, maxPlies, -Infinity, Infinity).final;
}

function emptyRec(o: Observable, t0: number, msg: string): Recommendation {
  void o;
  return {
    kind: 'single', options: [], best: null, second: null, immediate: true, samples: 0,
    elapsedMs: performance.now() - t0, confidenceTier: 'پایین', confidenceNoteFa: msg,
    trumpRemainingExpected: -1, trumpProbBySeat: [], explanationFa: msg, reasonShortFa: msg, riskFa: msg,
  };
}

/**
 * توصیهٔ شبکهٔ عصبی + جست‌وجو: شبکه نامزدها را رتبه‌بندی می‌کند، جهان‌های مقید
 * نمونه‌گیری می‌شوند و ادامه با تاکتیکی v3 (و حل دقیق پایان) ارزیابی می‌شود؛
 * انتخاب نهایی با ارزش مسابقه (DP روی توزیع نتایج دور) مانند PIMC است.
 * اگر وزن‌ها موجود نباشند، به PIMC برمی‌گردد (فراخواننده تصمیم می‌گیرد).
 */
export function neuralRecommend(o: Observable, opts: NeuralRecommendOptions, weights?: NeuralWeights | null): Recommendation {
  const t0 = performance.now();
  const w = weights ?? getNeuralWeights();
  if (!w) throw new Error('neural weights unavailable');
  const mode = opts.powerMode ?? 'balanced';
  const preset = POWER_PRESETS[mode];
  const maxWorlds = opts.maxWorlds ?? preset.maxWorlds;
  if (maxWorlds < 0 || Number.isNaN(maxWorlds)) throw new Error('maxWorlds must be non-negative');
  const net = w.policy;
  const legalTypes = distinctSorted(legalFromHand(o.userHand, o.leadSuit));
  if (legalTypes.length === 0) return emptyRec(o, t0, 'دست من خالی است.');
  const features = encodeNeuralFeatures(o);
  const legal = legalMask52(o);
  const out = neuralForward(net, features, legal);
  if (legalTypes.length === 1) {
    const c = legalTypes[0];
    return {
      kind: 'single', options: [{ cardId: c, matchValue: 0.5, roundWinProb: 0.5, expectedTeamTricks: 0, samples: 0 }],
      best: c, second: null, immediate: true, samples: 0, elapsedMs: performance.now() - t0,
      confidenceTier: 'بالا', confidenceNoteFa: 'فقط یک حرکت قانونی وجود دارد.',
      trumpRemainingExpected: -1, trumpProbBySeat: [], explanationFa: 'فقط یک حرکت قانونی دارید؛ همان را بزنید.',
      reasonShortFa: 'تنها حرکت قانونی.', riskFa: '',
    };
  }
  const byProb = [...legalTypes].sort((a, b) => out.probsLegal[b] - out.probsLegal[a]);
  const nnBest = byProb[0];
  if (maxWorlds === 0) {
    const optsSorted: MoveOption[] = [...legalTypes].sort((a, b) => out.probsLegal[b] - out.probsLegal[a])
      .map((c) => ({ cardId: c, matchValue: out.roundWinProb, roundWinProb: out.roundWinProb, expectedTeamTricks: out.trickDiff, samples: 0 }));
    return {
      kind: 'mc', options: optsSorted, best: nnBest, second: optsSorted[1]?.cardId ?? null,
      immediate: false, samples: 0, elapsedMs: performance.now() - t0,
      confidenceTier: 'متوسط', confidenceNoteFa: 'حالت سریع: فقط شبکهٔ عصبی، بدون جست‌وجو.',
      trumpRemainingExpected: -1, trumpProbBySeat: [],
      explanationFa: 'شبکهٔ عصبی آموزش‌دیده این حرکت را بهترین می‌داند (بدون شبیه‌سازی).',
      reasonShortFa: 'پیشنهاد شبکهٔ عصبی.', riskFa: '',
    };
  }
  // بقیه: جست‌وجو روی نامزدهای منتخب شبکه (+ تاکتیکی v2 همیشه برای مقایسه/شکستن تساوی)
  const meta = metaFromObservable(o);
  const myTeam = teamOfSeat(o.userSeat, o.nPlayers);
  let oppTeam = -1; let oppBest = -1;
  o.scores.forEach((sc, ti) => { if (ti !== myTeam && sc > oppBest) { oppBest = sc; oppTeam = ti; } });
  const rng = mulberry32(opts.seed);
  const rollout = (seat: number, hand: number[], ctx: Parameters<typeof tacticalMoveV3>[1]) =>
    preset.rolloutV3 ? tacticalMoveV3(hand, ctx) : tacticalMove(hand, ctx);
  const tactCtx = {
    trump: o.trump, plays: [...o.currentPlays], leader: o.leader, mySeat: o.userSeat,
    partnerSeat: partnerSeat(o.userSeat, o.nPlayers), nPlayers: o.nPlayers,
    tricksByTeam: [...o.tricksByTeam], scores: [...o.scores], hakimSeat: o.hakimSeat,
    handSize: o.handSize, winTricks: o.winTricks, voidSuits: o.voidSuits,
    trumpPlayedCount: o.playedCounts.reduce((a, c, i) => a + (cardSuit(i) === o.trump ? c : 0), 0),
    totalTrumpCopies: o.nDecks * 13,
  };
  const tacticalCard = tacticalMove(o.userHand, tactCtx);
  const candSet = new Set<number>(byProb.slice(0, Math.min(preset.topK, legalTypes.length)));
  candSet.add(tacticalCard); candSet.add(nnBest);
  const candidates = legalTypes.filter((c) => candSet.has(c));
  const remainingTotal = o.capacities.reduce((a, b) => a + b, 0);
  const useExact = (opts.useExactEndgame ?? true) && remainingTotal <= preset.exactMaxCards;
  const useWeights = preset.behaviorWeights && (o.history?.length ?? 0) >= 3;
  const trumpBase = o.playedCounts.reduce((a, c, i) => a + (cardSuit(i) === o.trump ? c : 0), 0);
  const acc = new Map<number, { gains: Map<string, number>; roundWins: number; tricksSum: number; n: number }>();
  for (const c of candidates) acc.set(c, { gains: new Map(), roundWins: 0, tricksSum: 0, n: 0 });
  const deadline = t0 + Math.max(30, opts.budgetMs);
  let worldsUsed = 0;
  const evaluateWorld = (world: { hands: number[][] }) => {
    worldsUsed++;
    for (const cand of candidates) {
      const voidsInit = o.voidSuits.map((v) => [...v]);
      if (o.leadSuit !== null && cardSuit(cand) !== o.leadSuit && !voidsInit[o.userSeat].includes(o.leadSuit)) {
        voidsInit[o.userSeat].push(o.leadSuit);
      }
      const sim: SimState = {
        hands: world.hands.map((h) => [...h]), plays: [...o.currentPlays], leader: o.leader,
        tricksByTeam: [...o.tricksByTeam], tricksPlayed: o.tricksPlayed, voids: voidsInit,
        trumpPlayed: trumpBase + (cardSuit(cand) === o.trump ? 1 : 0),
      };
      const ix = sim.hands[o.userSeat].indexOf(cand);
      if (ix < 0) continue;
      sim.hands[o.userSeat].splice(ix, 1);
      sim.plays.push({ seat: o.userSeat, cardId: cand });
      if (sim.plays.length === o.nPlayers) {
        const ordered = [...sim.plays].sort((a, b) => ((a.seat - o.leader + o.nPlayers) % o.nPlayers) - ((b.seat - o.leader + o.nPlayers) % o.nPlayers));
        const winner = trickWinner(ordered, o.trump) ?? o.leader;
        sim.tricksByTeam[teamOfSeat(winner, o.nPlayers)]++;
        sim.tricksPlayed++; sim.plays = []; sim.leader = winner;
      }
      let finalTricks: number[] | null = null;
      if (useExact) {
        finalTricks = exactSolve({ hands: sim.hands, plays: sim.plays, leader: sim.leader, tricksByTeam: sim.tricksByTeam, tricksPlayed: sim.tricksPlayed }, meta, o.userSeat, 8000);
      }
      if (!finalTricks && preset.searchPlies > 0 && remainingTotal <= preset.searchMaxCards) {
        finalTricks = determinizedSearch(
          { hands: sim.hands.map((h) => [...h]), plays: sim.plays.map((x) => ({ ...x })), leader: sim.leader, tricksByTeam: [...sim.tricksByTeam], tricksPlayed: sim.tricksPlayed },
          meta, o.userSeat, preset.searchPlies, 700, rollout,
        );
      }
      if (!finalTricks) finalTricks = simulateToEndFast(sim, meta, rollout);
      const { gains, winningTeam } = finalRoundGains(finalTricks, meta);
      const rec = acc.get(cand)!;
      rec.n++;
      rec.tricksSum += finalTricks[myTeam] - o.tricksByTeam[myTeam];
      if (winningTeam === myTeam) rec.roundWins++;
      const gk = matchOutcomeKey(gains, myTeam, oppTeam);
      rec.gains.set(gk, (rec.gains.get(gk) ?? 0) + 1);
    }
  };

  let nullStreak = 0;
  while (worldsUsed < maxWorlds) {
    if (performance.now() >= deadline && worldsUsed >= 8) break;
    if (useWeights) {
      const BATCH = 12;
      const batch: { hands: number[][] }[] = [];
      const weights: number[] = [];
      let guard = 0;
      while (batch.length < BATCH && guard++ < BATCH * 3) {
        const wld = sampleWorld(o, rng);
        if (!wld) continue;
        batch.push(wld);
        weights.push(worldBehaviorWeight(o, wld));
      }
      if (!batch.length) { if (++nullStreak > 20) break; continue; }
      nullStreak = 0;
      const totalW = weights.reduce((a, b) => a + b, 0);
      const pick = (): { hands: number[][] } => {
        if (totalW <= 0) return batch[Math.floor(rng() * batch.length)];
        let r = rng() * totalW;
        for (let i = 0; i < weights.length; i++) { r -= weights[i]; if (r <= 0) return batch[i]; }
        return batch[batch.length - 1];
      };
      for (let k = 0; k < BATCH && worldsUsed < maxWorlds; k++) evaluateWorld(pick());
    } else {
      const wld = sampleWorld(o, rng);
      if (!wld) { if (++nullStreak > 60) break; continue; }
      nullStreak = 0;
      evaluateWorld(wld);
    }
  }

  const options: MoveOption[] = [];
  for (const cand of candidates) {
    const rec = acc.get(cand)!;
    const mv = matchValueDP(o.scores, myTeam, oppTeam, o.rules.targetScore, rec.gains);
    options.push({
      cardId: cand, matchValue: mv,
      roundWinProb: rec.n ? rec.roundWins / rec.n : 0,
      expectedTeamTricks: rec.n ? rec.tricksSum / rec.n : 0,
      samples: rec.n,
    });
  }
  options.sort((a, b) => b.matchValue - a.matchValue || a.cardId - b.cardId);
  const best = options[0];
  const se = best.samples > 1 ? Math.sqrt(Math.max(0.0001, best.matchValue * (1 - best.matchValue)) / best.samples) : 0.5;
  const near = options.filter((op) => best.matchValue - op.matchValue <= Math.max(0.01, 0.5 * se));
  const cardCost = (c: number) => rankStrength(c % 13) + (cardSuit(c) === o.trump ? 20 : 0);
  near.sort((a, b) => cardCost(a.cardId) - cardCost(b.cardId));
  const chosen = near.find((op) => op.cardId === tacticalCard) ?? near[0];
  const second = options.find((op) => op.cardId !== chosen.cardId) ?? null;
  const margin = best.matchValue - (options[1]?.matchValue ?? 0);
  const tier: Recommendation['confidenceTier'] = worldsUsed >= 150 && margin > 2 * se ? 'بالا'
    : worldsUsed >= 40 && margin > se ? 'متوسط' : 'پایین';
  return {
    kind: useExact ? 'exact-endgame' : 'mc',
    options, best: chosen.cardId, second: second?.cardId ?? null, immediate: false,
    samples: worldsUsed, elapsedMs: performance.now() - t0,
    confidenceTier: tier,
    confidenceNoteFa: tier === 'بالا' ? 'اختلاف با گزینهٔ دوم از خطای نمونه‌گیری بیشتر است.'
      : tier === 'متوسط' ? 'برتری محدود است؛ گزینه‌های نزدیک هم‌سطح‌اند.' : 'نمونه‌ها کم یا اختلاف نزدیک است؛ با احتیاط نگاه کنید.',
    trumpRemainingExpected: -1, trumpProbBySeat: [],
    explanationFa: `شبکهٔ عصبی نامزدها را غربال کرد و موتور جست‌وجو روی ${worldsUsed} جهان ممکن (با حل دقیق پایان بازی در صورت کوچکی) بهترین را با ارزش مسابقه سنجید. این تخمین است، نه اثبات.`,
    reasonShortFa: 'پیشنهاد شبکهٔ عصبی + جست‌وجو.', riskFa: '',
  };
}

/** توصیهٔ حکم با شبکهٔ عصبی (جایگزین اختیاری adviseTrump) */
export function neuralTrumpAdvice(input: {
  fCards: number[]; nPlayers: number; nDecks: number; handSize: number; winTricks: number;
  hakimSeat: number; userSeat: number; scores: number[]; rules: Observable['rules'];
}): { best: Suit; expectedTricksBySuit: number[]; margins: number[] } {
  const w = getNeuralWeights();
  if (!w || !w.trump) throw new Error('neural trump weights unavailable');
  const feats = encodeTrumpFeatures({
    fCards: input.fCards, nPlayers: input.nPlayers, nDecks: input.nDecks,
    handSize: input.handSize, winTricks: input.winTricks, scores: input.scores,
    hakimSeat: input.hakimSeat, targetScore: input.rules.targetScore,
  });
  const margins = trumpMargins(w.trump, feats);
  let best = 0;
  for (let i = 1; i < 4; i++) if (margins[i] > margins[best]) best = i;
  const expected = margins.map((m) => Math.max(0, Math.min(input.handSize, (input.handSize + m) / 2)));
  return { best: best as Suit, expectedTricksBySuit: expected, margins };
}

/** سیاست صندلی برای محیط شبیه‌سازی/ارزیابی (بدون وابستگی به simulate.ts: از Observable می‌گیرد) */
export function neuralPolicyCard(o: Observable, opts: NeuralRecommendOptions): number {
  const rec = neuralRecommend(o, opts);
  if (rec.best !== null && o.userHand.includes(rec.best)) return rec.best;
  return legalFromHand(o.userHand, o.leadSuit)[0];
}

export function neuralAvailable(): boolean { return getNeuralWeights() !== null; }
