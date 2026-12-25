#!/usr/bin/env bash
# ─── کمپین سنجش مرحله‌ای و قابل ادامه ─────────────────────────────────
# هر تکه (chunk) فایل خروجی جدا دارد؛ اگر فایل موجود بود رد می‌شود، پس با توقف/راه‌اندازی مجدد
# از آخرین نقطهٔ معتبر ادامه پیدا می‌کند. بذرها ثابت و بین سیاست‌ها جفت‌شده‌اند (داخل benchmark.ts).
# مصرف: bash scripts/bench-campaign.sh A|B
set -u
STREAM="${1:-A}"
mkdir -p docs/bench-chunks logs

run_chunk() {
  local seed="$1" budget="$2" configs="$3" cands="$4" matches="$5"
  local tag="${configs//,/+}"
  local out="docs/bench-chunks/b${budget}-s${seed}-${tag}.json"
  if [ -s "$out" ]; then echo "SKIP $out (موجود است)"; return 0; fi
  echo "RUN $out $(date +%H:%M:%S)"
  npm run benchmark -- --matches="$matches" --budget="$budget" --seed="$seed" \
    --configs="$configs" --candidates="$cands" --out="$out" >>"logs/bench-${STREAM}.log" 2>&1
  echo "DONE $out $(date +%H:%M:%S)"
}

if [ "$STREAM" = "A" ]; then
  for s in 101 202 303 404 505 606; do run_chunk "$s" 50 "4x1" "mc,ismcts" 25; done
  run_chunk 7001 250 "4x1" "mc,ismcts" 5
  run_chunk 7002 1000 "4x1" "mc,ismcts" 2
else
  for s in 707 808 909 111 222 333; do run_chunk "$s" 50 "4x1" "mc,ismcts" 25; done
  run_chunk 7111 250 "6x1" "mc,ismcts" 5
  run_chunk 7222 50 "6x1" "mc,ismcts" 10
fi
echo "STREAM $STREAM COMPLETE $(date +%H:%M:%S)"
