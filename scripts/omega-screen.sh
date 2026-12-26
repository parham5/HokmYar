#!/usr/bin/env bash
# کمپین غربال Omega (پروتکل A، fixed-samples برابر=۳۲، بذر screen)
set -u
cd "$(dirname "$0")/.."
mkdir -p docs/omega-screens
run() {
  local name="$1"; shift
  echo "=== $name $(date -Is) ==="
  npx tsx scripts/evaluate-independent.ts --protocol=A --seeds=16 --candidate=omega \
    --fixed-samples=32 --seed-base=140000001 --stage=screen \
    --out="docs/omega-screens/screen-${name}.json" "$@" > "docs/omega-screens/screen-${name}.log" 2>&1
  echo "done $name rc=$?"
}
run ctrl-v3all   --omega=rollout=v3,alloc=all
run v3seq        --omega=rollout=v3,alloc=seq
run ab4seq       --omega=rollout=ab4,alloc=seq,nodes=400
run ab8seq       --omega=rollout=ab8,alloc=seq,nodes=600
run v3seqzoo     --omega=rollout=v3,alloc=seq,behavior=zoo
run ab4seqzoo    --omega=rollout=ab4,alloc=seq,nodes=400,behavior=zoo
run v3seq-exact20 --omega=rollout=v3,alloc=seq,exact=20
echo "ALL DONE $(date -Is)"
