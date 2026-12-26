# AI benchmarks and measurement protocol

## Frozen reference

The primary frozen baseline is **PIMC v1 / production default**, recorded in
`docs/BASELINE-FREEZE.json`. Its authoritative source is commit
`09ac17699290693d3966d0c53e8aee86ed82035d`; the manifest also records SHA-256
hashes of the engine files so later edits cannot be mistaken for the frozen
implementation. PIMC2, ISMCTS, tactical policies, and neural modes remain
secondary baselines, not replacements for the primary comparison.

The historical claim in `TRAINING_STATUS.md` that the previous stable revision
was `2bc1ac4` is not assumed here. This checkout's actual base commit is
`09ac17699290693d3966d0c53e8aee86ed82035d` (PR #8 merge), and that is the
revision frozen for this mission.

## Evaluation requirements

- Use the same rules, deal, and seed for paired candidate and baseline matches.
- Rotate teams and seats. For Protocol B keep the partner and opposing team
  fixed and identical between candidate and baseline runs.
- Keep final evaluation seeds separate from league, teacher, self-play, and
  tuning seeds. The final TS ranges start at 150,000,001 and 260,000,001 for
  the independent confirmation run.
- Report match wins, losses, Wilson 95% intervals, paired McNemar results where
  applicable, latency median/p95, CPU/memory, illegal moves, and failures.
- Protocol A and Protocol B are separate results. Equal-compute, equal-latency,
  and maximum-strength comparisons must be labeled separately.
- The 80% target is claimed only when the lower 95% confidence bound is at
  least 80%; otherwise it is explicitly unverified. At least 5,000 final
  independent matches are sought if resources permit.

## Current local profile (before optimization)

Command:

```bash
npx tsx scripts/profile.ts --matches=2 --samples=12 --out=docs/profile-before.json
```

Actual measurements on the Arena CPU (2 virtual CPUs, no GPU) are stored in
`docs/profile-before.json`. The run reported:

- `sampleWorld`: approximately 0.014 ms per sample.
- tactical-v3 rollout: approximately 0.55 ms per complete round rollout.
- `recommendMove` with 12 fixed worlds: median approximately 25 ms.
- tactical-v3 all-seat match: median approximately 3.8 ms.
- PIMC v1 fixed-world policy with tactical opponents: median approximately
  795 ms per match; zero illegal moves in this small profiling run.

These are local profiling measurements, not browser, physical-device, or
playing-strength claims. A CPU profile also showed allocation/GC and tactical
rollout work as important costs. The next engineering step is to optimize those
paths while retaining a parity test against the frozen implementation.

## Optimized rollout result (actual A/B run)

The optimized implementation adds `src/core/sim-fast.ts` and
`src/core/tactical-fast.ts`. The original tactical functions remain available as
`tacticalMoveReference` and `tacticalMoveV3Reference`; the public policy names
use the optimized versions only after parity checks.

Comparable commands were run in the frozen archive and the working checkout:

```bash
npx tsx scripts/profile.ts --matches=4 --samples=48 --out=docs/profile-frozen-final.json
npx tsx scripts/profile.ts --matches=4 --samples=48 --out=docs/profile-after.json
```

| Measurement | Frozen | Optimized | Ratio |
|---|---:|---:|---:|
| Fixed-world `recommendMove` median (48 worlds) | 59.64 ms | 24.58 ms | 2.43× faster |
| Fixed-world PIMC match median | 1965.98 ms | 1244.09 ms | 1.58× faster |
| tactical-v3 all-seat match median | 3.36 ms | 2.31 ms | 1.46× faster |
| Complete tactical-v3 rollout (frozen vs combined fast path) | 0.508 ms | 0.187 ms | 2.71× faster |

Both runs used 4 matches and 48 fixed worlds, with zero illegal moves in the
reported match profiles. These are CPU measurements, not browser latency or
playing-strength results. Raw values, including p95 and individual samples, are
in the two JSON files.

## Cross-revision behavioral parity

`scripts/parity-snapshot.ts` was run unchanged in the archived frozen checkout
and the optimized checkout. It compared fixed-seed PIMC, PIMC2, and ISMCTS
recommendations on six mid-game states and three complete fixed-sample PIMC
matches. The complete JSON documents were **identical** (`equal: True`), including
chosen cards, option values, scores, and decision records. This is a deterministic
parity check, not a claim of equal playing strength or statistical evaluation.

The tactical fast path also has a 5,000-case randomized card-by-card parity test
against the reference policies, and the rollout has state-equivalence tests plus
a regression test for shared observable play objects.

## Independent paired evaluation harness

`scripts/evaluate-independent.ts` compares a candidate policy in the current
checkout with the archived frozen PIMC v1 baseline. It verifies the frozen
source hashes from `BASELINE-FREEZE.json` before loading the archive. The frozen
archive is also the common referee; candidate policy code still comes from the
current checkout. No engine baseline is replaced.

A pair uses one precomputed round plan, including hands, trump choices, round
seeds, and hakim seats. This is stronger than reusing only the initial `playMatch`
seed: later deals in an ordinary match can differ after an earlier winner differs.
The hakim rotates by round index in this controlled referee so the plan remains
independent of the policies. The initial hakim and match/deal seed are based on
`seedIdx` only: **`swap` is never included in the deal seed and changes seats only**,
as required by the freeze contract. The plan hash and raw outcomes are saved in the
JSON report.

- **Protocol A:** X has the candidate on team `swap` and frozen PIMC on the other
  team; Y reverses those roles. X candidate and Y baseline therefore occupy the
  same physical team/seats for the primary paired comparison.
- **Protocol B:** X uses the candidate at one seat; Y replaces only that policy
  with frozen PIMC at the same seat. The tactical-v3 partner and frozen PIMC
  opponents are unchanged. Seats, teams, and partners rotate across pairs.
- **Primary statistic:** compare X candidate with Y baseline on the same physical
  team/seat. Report Wilson 95% intervals and exact McNemar p-values for small
  discordant counts (continuity-corrected normal approximation for larger
  counts). Invalid matches with illegal moves or policy errors are excluded from
  the statistical rates and counted separately in the raw report.

Screening uses seed base **140000001**, separate from the reserved final
(**150000001+**) and confirmation (**260000001+**) ranges. The harness rejects
accidental use of reserved ranges with the wrong `--stage`. Example commands:

```bash
# Small smoke test
npx tsx scripts/evaluate-independent.ts --protocol=both --seeds=1 \
  --candidate=pimc --fixed-samples=12 --seed-base=140000001 --stage=screen \
  --out=/tmp/eval-independent-smoke.json

# Fixed-compute screen (equal sampled-world budget)
npx tsx scripts/evaluate-independent.ts --protocol=both --seeds=20 \
  --candidate=pimc --fixed-samples=12 --seed-base=140000001 --stage=screen \
  --out=docs/eval-independent-fixed-20.json

# Equal-wall-clock screen; label separately from equal compute
npx tsx scripts/evaluate-independent.ts --protocol=both --seeds=20 \
  --candidate=pimc --mode=latency --budget=50 --seed-base=140000001 --stage=screen \
  --out=docs/eval-independent-latency-20.json

# Validate raw pair and aggregate invariants
node scripts/validate-evaluation.mjs docs/eval-independent-fixed-20.json
```

The `allRuns` fields are supplementary. In Protocol A they include both role
orientations; the primary comparison is always X candidate versus Y baseline on
the same physical team/seat, as described above.

The 100-seed fixed-compute screen used **800 matches** (400 per protocol) and
**400 paired observations**. Both protocols had zero illegal moves, zero
failures, and zero discordant paired outcomes for optimized versus frozen PIMC
(exact McNemar p=1). This is sampled behavioral parity, not evidence of a
playing-strength improvement. Decision-call CPU timings were:

| Protocol | Optimized median / p95 | Frozen median / p95 |
|---|---:|---:|
| A | 1.12 / 7.26 ms | 2.59 / 17.62 ms |
| B | 1.10 / 7.27 ms | 2.50 / 17.23 ms |

The raw report is `docs/eval-independent-fixed-100.json`; the smaller
`docs/eval-independent-fixed-20.json` is also retained. Both contain raw pair
outcomes, plan hashes, decision latencies, and CPU/memory resources.

A separate **5-seed, 50 ms equal-wall-clock screen** used 40 matches and 20
paired observations. Each protocol had one candidate-discordant pair and zero
baseline-discordant pairs (exact McNemar p=1). Median policy-call times were
approximately 50.15 ms optimized versus 50.19 ms frozen in Protocol A, and
50.15 ms versus 50.18 ms in Protocol B. This small screen is inconclusive for
playing strength and is not a browser-latency measurement. Its raw report is
`docs/eval-independent-latency-5.json`.

Browser latency was not measured, and no final 5,000-match confirmation has been
run. The 80% target remains unverified.

## Release engine selection

PIMC v1 remains the default and the strongest **validated** existing engine for
highest difficulty. The preserved paired campaign reports PIMC 399/600 versus
ISMCTS 239/600 at 50 ms in 4x1 (Wilson 95% intervals in
`docs/bench-campaign-summary.json`). Neural production and candidate screens are
small, parity/inconclusive results; they do not justify replacing PIMC. Neural
Ultimate remains available as an experimental user-selectable mode, and the
practice-bot path honors the selected engine and budget. The unproven candidate
fine-tune is not promoted and production weights are unchanged.
