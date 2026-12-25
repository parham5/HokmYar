# TRAINING_STATUS — مأموریت هوش مصنوعی نهایی حکم‌یار

این فایل مرجع زندهٔ وضعیت آموزش است: هر نشست بعدی باید از همین‌جا ادامه دهد (بدون تکرار کارهای انجام‌شده).

## سخت‌افزار محیط (اندازه‌گیری‌شده ۲۰۲۶-۱۲-۲۵)
- CPU: Intel Xeon 2.60GHz، **۲ هستهٔ مجازی** (1 socket × 1 core × 2 threads نمایان)، AVX2/AVX512
- RAM: **۳٫۸ GiB** (بدون Swap) — شبکه و بچ‌ها باید سبک باشند
- Disk: ۲۰ GiB آزاد
- GPU: **وجود ندارد** (بدون CUDA/ROCm/Metal)؛ PyTorch نصب نیست و با این RAM توجیه ندارد
- Node v22، Python 3.11 + NumPy 2.4 (BLAS چندرشته‌ای روی ۲ هسته)
- نتیجهٔ طراحی: آموزش روی CPU با NumPy MLP دسته‌ای + چندپردازه‌ای (۲ worker)؛ موتور شبیه‌سازی پایتون با اثبات هم‌ارزی بیت‌به‌بیت با TS.

## خط مبنای ثابت (قبل از هر آموزش — فریز شد)
قوی‌ترین موتور نسخهٔ پایدار طبق مستندات و سنجش‌های موجود (`docs/PHASE2-AI-REPORT.md`، `docs/bench-campaign-summary.json`):
- **PIMC (v1)** با بودجهٔ پیش‌فرض رابط (economy/fast/smart/max)؛ در سنجش ۵۰ms روی 4x1 برابر تاکتیکی v3 ‏**۶۶٫۵٪ [۰٫۶۲۶, ۰٫۷۰۲]** (۶۰۰ مسابقه). ISMCTS (۳۹٫۸٪) و PIMC2 (برتری غیرمعنادار، p=۰٫۳۲۷ تجمیعی) خط مبنا نیستند.
- ارزیابی نهایی کاندید: در برابر **PIMC با بودجهٔ برابر کاندید** (همان بودجهٔ زمانی که کاندید می‌گیرد)، 4x1، دو پروتکل جدا (2v2 و 1+یار ثابت)، بذرهای مستقل §رجیستر بذر زیر. اسکریپت: `npm run evaluate-neural`.
- نسخهٔ پایدار مرجع: commit `2bc1ac4` روی `main` (PR #7 merged). شاخهٔ توسعه: `arena/ec3957b9-hokmyar`.

## رجیستر بذرها (جداسازی آموزش/ارزیابی — نقض = باطل‌بودن نتیجه)
| مجموعه | بازهٔ seedBase | کاربرد |
|---|---|---|
| bridge/parity | ثابت‌های کوچک | تست هم‌ارزی |
| league داده | 11,000,001 | بازی‌های ارزان لیگ (value) |
| trump oracle | 12,000,001 | برچسب حکم |
| teacher A | 20,000,001 | تقطیر PIMC-معلم |
| teacher B | 21,000,001 | تقطیر PIMC-معلم |
| self-play expert-iter | 30,000,001+ | تولید دادهٔ دورهای بعدی |
| eval پایتون (میانی) | 90,000,001 | مقایسهٔ سریع توسعه |
| **eval نهایی TS** | **150,000,001+** | گزارش رسمی (هرگز در آموزش نیست) |
| eval نهایی دوم (تأییدی) | 260,000,001+ | تکرار مستقل گزارش رسمی |

فرمول بذر هر مسابقه (مشابه evaluate.ts): `seedBase + seedIdx*1009 + cfgHash*7919 + swap*1013904223`.

## معماری (انتخاب‌شده پس از آزمایش معماری‌های کاندید — جزئیات docs/NEURAL-AI.md)
- محیط آموزشی پایتون سریع (`training/nn_ai/hokm_env.py`) + سیاست‌های تاکتیکی v2/v3 پورت‌شده و **راستی‌آزمایی‌شده کارت‌به‌کارت با TS روی ۹٬۸۸۰ تصمیم**.
- شبکه: MLP‏ [405→384→384] با سرهای Policy (۵۲ کارت)، Value برد دور، Value اختلاف دست؛ شبکهٔ جدا برای انتخاب حکم [90→128→128→۴]. آموزش NumPy با Adam و بچ دسته‌ای (BLAS).
- عامل نهایی: **NN + نمونه‌گیری مقید باور + PIMC جست‌وجو (رول‌اوت تاکتیکی v3) + حل دقیق پایان‌بازی + DP ارزش مسابقه**؛ حالت‌های Fast/Balanced/Pro/Ultimate در `src/core/neural.ts` (POWER_PRESETS).
- عدم نشت: ورودی مدل فقط `Observable` (دست خود + عمومی)؛ تست چرخش صندلی + parity در `tests/neural.test.ts` و `training/tests/test_equivalence_and_leak.py`.

## چرخهٔ آموزش و وضعیت چک‌پوینت‌ها
- [x] فاز ۰: ممیزی مخزن، فریز خط مبنا، اثبات هم‌ارزی محیط پایتون با TS (RNG/پخش/تاکتیکی)
- [~] فاز ۱: تولید دادهٔ معلم (teacher_a/b: هرکدام ۱۶۰ مسابقه 4x1، ۲۸ جهان، رول‌اوت v3) — در حال اجرا پس‌زمینه
- [ ] فاز ۲: آموزش نظارت‌شدهٔ اول (nn_v1) + شبکهٔ حکم (trump_v1) روی دادهٔ لیگ+اوراکل
- [ ] فاز ۳: ارزیابی پایتون (nn-raw / nn-search در برابر pimc-py و تاکتیکی v3)
- [ ] فاز ۴: Expert Iteration / Self-Play×N با لیگ حریفان (PIMC، تاکتیکی‌ها، چک‌پوینت‌های قبلی، exploiterها)
- [ ] فاز ۵: export وزن‌ها به TS (int8)، ارزیابی رسمی TS در برابر PIMC برابر بودجه (هدف ≥۸۰٪؛ کران پایین CI مطلوب)
- [ ] فاز ۶: ممیزی نهایی (تست‌ها، مرورگرها، اندازه‌ها)، حالت‌های قدرت، گزارش نهایی

## دستورهای ادامه (از هر نشست)
```bash
# تولید داده (resume-safe: فایل‌های موجود دوباره ساخته نمی‌شوند مگر حذف شوند)
python3 training/nn_ai/gen_data.py teacher --start-seed 22000001 --matches 160 --worlds 28 --rollout v3 --out teacher_c
python3 training/nn_ai/gen_data.py league  --start-seed 11000001 --matches 3000 --out league_a
python3 training/nn_ai/gen_data.py trump   --start-seed 12000001 --matches 4000 --reps 2 --out trump_a
# آموزش
python3 training/nn_ai/train.py fit --teacher teacher_a.npz teacher_b.npz --league league_a.npz --epochs 24 --out nn_v1
python3 training/nn_ai/train.py fit-trump --teacher trump_a.npz --epochs 30 --out trump_v1
# ارزیابی پایتون
python3 training/nn_ai/evaluate.py --candidates pimc-py,nn,nn-search --opponents pimc-py,tactical-v3 --seeds 25 --ckpt nn_v1.npz
# export به TS و ارزیابی رسمی
python3 training/nn_ai/export_weights.py --ckpt training/checkpoints/nn_v1.npz --trump training/checkpoints/trump_v1.npz
npm run evaluate-neural -- --seeds=100 --budget=250 --mode=pro --seed-base=150000001
npm test
```

## نتایج (به‌روز شود — فقط اندازه‌گیری واقعی)
- (خالی — پس از فاز ۲ پر می‌شود)

## محدودیت‌های صادقانه
- ۲ هسته/۳٫۸GB RAM و بدون GPU: سقف عملی دادهٔ معلم در هر نشست محدود است؛ آموزش در چرخه‌های ادامه‌پذیر طراحی شده.
- هدف ۸۰٪ فقط با ارزیابی TS مستقل بالا و حداقل ۵۰۰۰ مسابقه (در صورت کفایت منابع) ادعا می‌شود؛ در غیر این صورت بهترین مدل + شواهد + مسیر ادامه گزارش می‌شود. هیچ نتیجه‌ای جعل نمی‌شود و حریف ضعیف نمی‌شود.
