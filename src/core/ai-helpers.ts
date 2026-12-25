// توابع کمکی کوچک موتور هوش (بدون وابستگی به رابط)
import { cardSuit, type Suit } from './cards';

export function cardRankIdxSafe(cardId: number): number {
  return cardId % 13;
}

/** نسخه‌های یکسان یک انتخاب‌اند؛ مرتب‌شده بر اساس قدرت نزولی */
export function distinctSorted(hand: number[]): number[] {
  return [...new Set(hand)].sort((a, b) => (b % 13) - (a % 13));
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffleInPlace(arr: number[], rng: () => number): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
  }
}

export { cardSuit, type Suit };
