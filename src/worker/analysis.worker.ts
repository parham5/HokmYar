// ─── Web Worker تحلیل: موتور کامل TypeScript، بدون نیاز به WASM ─────
// رابط (نمایش) از این Worker جدا است؛ اگر Worker در دسترس نبود،
// رابط همان توابع را روی نخ اصلی اجرا می‌کند.
import { adviseTrump, adviseTrumpV2, ismctsRecommend, recommendMove, recommendMoveV2, suitStrengthScore, type IsmctsOptions, type Observable } from '../core/ai';
import { recommendOmega } from '../core/omega';
import { neuralAvailable, neuralRecommend, neuralTrumpAdvice, type NeuralPowerMode } from '../core/neural';

interface WorkerRequest {
  id: number;
  kind: 'recommend' | 'trump-advice';
  payload: unknown;
}

const ctx: Worker = self as unknown as Worker;

ctx.onmessage = (e: MessageEvent<WorkerRequest>) => {
  const { id, kind, payload } = e.data;
  try {
    if (kind === 'recommend') {
      const p = payload as { observable: Observable; budgetMs: number; seed: number; useExactEndgame?: boolean; useBehaviorWeights?: boolean; algorithm?: 'pimc' | 'pimc2' | 'ismcts' | 'neural' | 'omega'; powerMode?: NeuralPowerMode; trumpVersion?: 'v1' | 'v2' | 'neural' };
      const effBudget = p.powerMode === 'pro' ? Math.max(p.budgetMs, 1500) : p.powerMode === 'ultimate' ? Math.max(p.budgetMs * 2, 3000) : p.powerMode === 'fast' ? Math.min(p.budgetMs, 120) : p.budgetMs;
      const result = p.algorithm === 'neural' && neuralAvailable()
        ? neuralRecommend(p.observable, { budgetMs: effBudget, seed: p.seed, powerMode: p.powerMode ?? 'balanced', useExactEndgame: p.useExactEndgame })
        : p.algorithm === 'ismcts'
        ? ismctsRecommend(p.observable, { budgetMs: p.budgetMs, seed: p.seed, useBehaviorWeights: p.useBehaviorWeights })
        : p.algorithm === 'omega'
          ? recommendOmega(p.observable, { budgetMs: p.budgetMs, seed: p.seed, useExactEndgame: p.useExactEndgame, rollout: 'v3', allocation: 'seq', behavior: 'zoo' })
          : p.algorithm === 'pimc2'
          ? recommendMoveV2(p.observable, { budgetMs: p.budgetMs, seed: p.seed, useExactEndgame: p.useExactEndgame })
          : recommendMove(p.observable, {
              budgetMs: p.budgetMs, seed: p.seed, useExactEndgame: p.useExactEndgame, useBehaviorWeights: p.useBehaviorWeights,
            });
      ctx.postMessage({ id, ok: true, result });
    } else if (kind === 'trump-advice') {
      const p = payload as Parameters<typeof adviseTrump>[0];
      const tp = payload as { trumpVersion?: 'v1' | 'v2' | 'neural' };
      let result;
      if (tp.trumpVersion === 'neural' && neuralAvailable()) {
        const t0 = performance.now();
        const na = neuralTrumpAdvice({
          fCards: (p as Parameters<typeof adviseTrump>[0]).fCards, nPlayers: (p as any).nPlayers,
          nDecks: (p as any).nDecks, handSize: (p as any).handSize, winTricks: (p as any).winTricks,
          hakimSeat: (p as any).hakimSeat, userSeat: (p as any).userSeat, scores: (p as any).scores, rules: (p as any).rules,
        });
        result = {
          options: ([0, 1, 2, 3] as const).map((su) => ({
            suit: su, expectedTricks: na.expectedTricksBySuit[su],
            strengthScore: suitStrengthScore((p as Parameters<typeof adviseTrump>[0]).fCards, su),
          })).sort((x, y) => y.expectedTricks - x.expectedTricks),
          best: na.best, samples: 0, elapsedMs: performance.now() - t0,
          redealExpectedTricks: null,
          explanationFa: 'شبکهٔ عصبی از روی پنج کارت اول، ارزش موردانتظار هر حکم را پیش‌بینی کرد.',
        };
      } else {
        result = tp.trumpVersion === 'v2' ? adviseTrumpV2(p) : adviseTrump(p);
      }
      ctx.postMessage({ id, ok: true, result });
    }
  } catch (err) {
    ctx.postMessage({ id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
