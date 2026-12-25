// ─── Web Worker تحلیل: موتور کامل TypeScript، بدون نیاز به WASM ─────
// رابط (نمایش) از این Worker جدا است؛ اگر Worker در دسترس نبود،
// رابط همان توابع را روی نخ اصلی اجرا می‌کند.
import { adviseTrump, adviseTrumpV2, ismctsRecommend, recommendMove, recommendMoveV2, type IsmctsOptions, type Observable } from '../core/ai';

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
      const p = payload as { observable: Observable; budgetMs: number; seed: number; useExactEndgame?: boolean; useBehaviorWeights?: boolean; algorithm?: 'pimc' | 'pimc2' | 'ismcts'; trumpVersion?: 'v1' | 'v2' };
      const result = p.algorithm === 'ismcts'
        ? ismctsRecommend(p.observable, { budgetMs: p.budgetMs, seed: p.seed, useBehaviorWeights: p.useBehaviorWeights })
        : p.algorithm === 'pimc2'
          ? recommendMoveV2(p.observable, { budgetMs: p.budgetMs, seed: p.seed, useExactEndgame: p.useExactEndgame })
          : recommendMove(p.observable, {
              budgetMs: p.budgetMs, seed: p.seed, useExactEndgame: p.useExactEndgame, useBehaviorWeights: p.useBehaviorWeights,
            });
      ctx.postMessage({ id, ok: true, result });
    } else if (kind === 'trump-advice') {
      const p = payload as Parameters<typeof adviseTrump>[0];
      const tp = payload as { trumpVersion?: 'v1' | 'v2' };
      const result = tp.trumpVersion === 'v2' ? adviseTrumpV2(p) : adviseTrump(p);
      ctx.postMessage({ id, ok: true, result });
    }
  } catch (err) {
    ctx.postMessage({ id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
