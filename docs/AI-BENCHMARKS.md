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
