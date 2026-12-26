# COUNCIL_STATUS — Hokm Omega II (recovery record)

Branch: `arena/abe9bb2e-hokmyar` (base `main @ 46212e3`, PR #10 merged).
Frozen baseline: PIMC v1 at `09ac17699290693d3966d0c53e8aee86ed82035d`.
The frozen archive was rebuilt with `git archive` and all 8 source SHA-256 hashes in
`docs/BASELINE-FREEZE.json` match (verified in this session).

## Status at a glance

| Item | State |
|---|---|
| Production default (UI, bots, recommendations) | **PIMC v1, unchanged** |
| Council aggregation library (`src/core/council-vote.ts`) | implemented, 12 unit tests |
| Council real-expert adapters (`src/core/council.ts`) | implemented, 5 tests |
| Council candidate in independent harness (`--candidate=council`) | implemented |
| Council in UI / worker | **not integrated** (experimental, harness-only) |
| Promotion evidence | held-out final (150000001+) shows no advantage on A or B; **not promoted** |
| DeepHokm Q-Hybrid K6144 | adapter exists (`src/core/deephokm.ts`), weights **not in repo** (owner gate) |
| 5000-match / 80% target | **not reached**; held-out final used 192 primary matches total |

## Expert registry

| id | Entry point | In repo | Family | Notes / measured strength |
|---|---|---|---|---|
| `pimc` (PIMC v1) | `src/core/ai.ts:recommendMove` | yes (frozen primary) | pimc | Production default. Baseline for all comparisons. |
| `omega` (v3/seq/zoo) | `src/core/omega.ts:recommendOmega` | yes | pimc | Previous session: 131/248 match wins (52.8%, CI 46.6–58.9). Family-shared with PIMC. |
| `ismcts` | `src/core/ai.ts:ismctsRecommend` | yes | ismcts | Experimental in frozen manifest. Probabilities are very spread (median range ~0.64 per decision), so a fixed-temperature softmax over-weights it. |
| `neural` (int8 policy) | `src/core/neural.ts:neuralRecommend` | yes (`neural-weights.ts`, trained in `training/nn_ai`) | neural | Frozen manifest: parity/inconclusive, not shown superior to PIMC. Probability range is narrow (~0.06). |
| `pimc2` (PIMC v2) | `src/core/ai.ts:recommendMoveV2` | yes | pimc2 (not in council) | Experimental. Available as harness candidate only. |
| `tactical v3` | `src/core/ai.ts:tacticalMoveV3` | yes | heuristic | Used as fallback and rollout policy; no probability output, so not a council expert. |
| `deephokm` (Q-Hybrid K6144) | `src/core/deephokm.ts` | adapter only | dh | Weights are external and owner-gated. Pure DH: 13/32 match wins in the earlier session (worse than PIMC). |

### Research (external, read-only, nothing copied)
- AlphaHokm (`vd1371/AlphaHokm`): A2C/DQN agent vs MCTS, reported >93% vs MCTS. Not reproduced here; no code or weights used.
- DeepHokm (`IlyaKhalafi/DeepHokm`, MIT): NumPy inference, RankCNN; repo is the source of the in-progress adapter. Weights remain gated.
- `mvonline/hokmTUIGo`: compact linear actor-critic; no measured comparison here.
- `farshadpasbani/Hokm`: NFSP + PIMC opponent; reports PIMC beats their nets.
- A Varaq Hokm project was not found by search. Neural Pensieve is a video-streaming paper and is not a Hokm model.

## Council design (what is implemented)

1. Each expert reports legal actions with `roundWinProb`, cost, samples, and best action. Only legal cards are kept.
2. Family-level anti-correlation: members of one family share one family weight (max member weight), split equally. PIMC and Omega therefore do not get two votes.
3. Rules:
   - `majority`: weighted vote for each expert's best action.
   - `calibrated`: per-expert softmax over regret in probability units (temperature 0.02), then a weighted mixture.
   - `rank`: per-expert Borda points over legal actions (scale-free), then a weighted mixture.
4. Calibrated per-expert weights (`--experts=id:weight`). Weights are per-expert priors, not learned.
5. Escalation flag: near-tie with low agreement. The flag is computed but **no deeper re-search is run yet**.
6. Not implemented yet: shared-world adjudication, learned gating, context-dependent MoE, pondering, persistence across turns, and the learned meta-controller.

## Results (independent harness, protocol A, fixed 32 samples per expert, 4-player, 1 deck)

All runs are paired against frozen PIMC v1 on identical deals with balanced seats. Primary = X-run candidate vs Y-run baseline (McNemar on discordant pairs).

Screen seeds `145000001` (same seeds reused for selection, so these are **not** unbiased):

| Run | Config | Match wins (cand / base, n=32) | Discordant (cand vs base) | McNemar p |
|---|---|---|---|---|
| S1 | all 4, calibrated, equal weights | 11 / 21 (34%) vs 21 / 11 | 2 vs 12 | 0.013 (worse) |
| A1 | pimc+omega | 14 vs 18 | 8 vs 12 | 0.50 |
| A2 | pimc+omega+ismcts | 12 vs 20 | 0 vs 8 | 0.008 (worse) |
| A3 | pimc+ismcts+neural | 14 vs 18 | 2 vs 6 | 0.29 |
| R1 | all 4, **rank** | 18 vs 14 | 10 vs 6 | 0.45 |
| R2 | all 4, calibrated, weights ismcts 0.2 / neural 0.5 | 18 vs 14 | 8 vs 4 | 0.39 |
| R3 | all 4, **rank + weights** | 20 vs 12 | 10 vs 2 | 0.039 |

Diagnostic (30 first-lead deals, 32 samples): median roundWinProb range per expert: PIMC 0.19, Omega 0.13, ISMCTS 0.64, neural 0.06. Pairwise best-card agreement was low (10–27%), showing that first-lead decisions are close and noisy at 32 samples.

Fresh-seed confirmation (seed base `146000001`, configuration fixed before running):

| Protocol | Config | Match wins (cand / base) | Discordant (cand vs base) | McNemar p | Result |
|---|---|---|---|---|---|
| A, 32 seeds (64 primary matches) | R3 config | 36 / 28 (56.2%, CI 44.1–67.7%) | 10 vs 2 | 0.039 | CI lower bound < 50%: fails pre-registered rule |
| B, 16 seeds (32 matches) | R3 config | 15 / 17 (46.9%, CI 30.9–63.6%) | 3 vs 5 | 0.73 | no edge |

**Held-out final (reserved seeds `150000001+`, the only range valid for final claims; configuration unchanged):**

| Protocol | Seeds | Primary matches | Match wins (cand / base) | Candidate rate, CI | Discordant | McNemar p | Result |
|---|---|---|---|---|---|---|---|
| A (2v2) | 64 | 128 | 61 / 67 | 47.7%, [39.2, 56.3] | 16 vs 22 | 0.42 | no edge (fresh-seed +56% did not replicate) |
| B (1+fixed partner) | 32 | 64 | 31 / 29 | 48.4%, [36.6, 60.4] | 9 vs 7 | 0.80 | no edge |

Cost (fixed 32 samples per expert, same screen): council decision median 22 ms, p95 ~70 ms; PIMC v1 median ~10 ms, p95 ~48 ms. The council is about 2.2× the cost of PIMC at equal samples per expert.

**Verdict: the council does not beat frozen PIMC v1 on held-out seeds (protocol A or B). The apparent screen and confirmation gains were not reproduced. PIMC v1 remains the production default. The council stays an experimental library and harness option; it is not promoted.**

Honest interpretation: the earlier 'significant' results came from variant selection on reused seeds plus a small confirmation. Under the pre-registered rule they fail. The fixed-temperature aggregation, the ISMCTS and neural experts (not equal in strength to PIMC), and the lack of shared-world adjudication are the likely reasons the council does not add strength. Improving it needs learned calibration and weights from much more data, not more seeds on the same protocol.

## Decision rule (pre-registered)
- Promote a council only if: fresh-seed match win rate CI lower bound > 50% AND paired McNemar p < 0.05 on fresh seeds, with no illegal moves and no invalid matches.
- Otherwise PIMC v1 stays the default, and the council stays an experimental harness option.
- The 80% / 5000-match target is a research target. It has not been measured or reached, and nothing here claims it.

## Known gaps
- Latency: the council runs all experts in sequence, so one decision costs the sum of the expert costs. The 250 ms / 1 s targets are not met by the council.
- Budget split: latency-mode budgets are divided among experts (not yet tuned).
- No browser E2E or UI integration for the council. The product default is unchanged.
- Evidence totals are far below the 5000-match target (the held-out final used 192 primary matches).

## Reproduce

```
npm ci
# rebuild frozen archive and verify hashes (done once per session)
rm -rf /tmp/hokm-frozen && mkdir -p /tmp/hokm-frozen && git archive 09ac17699290693d3966d0c53e8aee86ed82035d | tar -x -C /tmp/hokm-frozen
# R3 council screen (screening seeds)
npx tsx scripts/evaluate-independent.ts --protocol=A --seeds=16 --seed-base=145000001 --candidate=council --experts=pimc,omega,ismcts:0.2,neural:0.5 --vote=rank --fixed-samples=32 --out=docs/council-screens/r2-weights-rank.json
```

## Session 3: PIMC-anchored adjudicator (`adjudicatedRecommend`)

Design: PIMC v1 decides every move. Only when PIMC's top-2 margin is below `marginTrigger`, Omega (v3/seq/zoo) re-estimates the same legal cards with a new seed, and the decision is the argmax of the mean round-win probability of the two estimates (same quantity, same scale; this is variance reduction, not a vote). Otherwise the PIMC move is returned unchanged.

Fresh screening seeds `147000001`, protocol A, 32 seeds (64 primary matches), fixed 32 samples per engine:

| Trigger margin | Cand / base (primary) | Discordant | McNemar p | Median decision |
|---|---|---|---|---|
| 0.05 | 33 / 31 (51.6%, CI 39.6–63.4%) | 12 vs 10 | 0.83 | 13.6 ms (PIMC ~10 ms) |
| 0.15 | 33 / 31 (51.6%) | 10 vs 8 | 0.81 | 14.0 ms |

Verdict: no detectable gain over PIMC v1. Not promoted. Raw JSON: `docs/council-screens/adjudicator-*.json`.

Status of the brief's remaining items (honest):
- Done: adjudicator PIMC-anchored escalation (above), with tests.
- Not done: learned gating/calibration, counterfactual value learning, persistent information-set trees, particle filter, opponent models, training factory, DeepHokm optimization, WASM/SIMD, latency-mode comparison, browser E2E, GitHub Pages deploy.
- Evidence is far below the 5000-match target. Fresh final seeds for any future claim must come from the reserved range `300000001+` (confirmation stage), since `150000001+` is now exposed.

Next experiments (only if a new signal source is added): specialists evaluated in their own situations (opening, endgame), not in full matches only; a learned trigger fitted on a separate tuning seed range before any held-out test.
