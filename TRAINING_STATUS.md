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
- [x] فاز ۱: دادهٔ معلم teacher_a/b — هرکدام ۱۶۰ مسابقه 4x1 (۲۸ جهان، رول‌اوت v3): مجموع **۵۵٬۵۲۰ تصمیم** در ~۳۱ دقیقه (۲ هسته)
- [x] فاز ۲: nn_v1 آموزش‌دیده (۳۲۴٬۵۳۴ پارامتر؛ ۱۸ epoch روی ۵۵٫۵k معلم + ۱۸۰k لیگ؛ val top1 ترکیبی ۰٫۷۰). trump_v1 ضعیف (regret=۲٫۴۴ در برابر هیوریستیک ۱٫۹۵) → بازتولید اوراکل با ۶ تکرار (trump_b) در دست انجام
- [x] فاز ۳ (اولیه، ۳۲ مسابقه/کاندید، بذر 90,000,001): nn-raw برابر PIMC-py ‏۳۱٪ و تاکتیکی ۳۱٪؛ **nn-search برابر PIMC-py ‏۳۷٫۵٪ [۰٫۱۸,۰٫۶۱] و تاکتیکی ۵۶٪** — شروع کار، نیازمند Expert Iteration (فایل: training/data/eval_py_v1_small.json)
- [x] مقایسهٔ معلم‌ها (پایتون، ۲۸ مسابقه/کاندید برابر تاکتیکی v3): pimc-py ‏۷۱٪، pimc-teacher (رول‌اوت v3) ‏۷۵٪، +وزن رفتاری ۷۱٪ — تفاوت‌ها غیرمعنادار؛ وزن رفتاری سودی نداد (همسو با A/B قبلی TS)
- [x] **ارزیابی TS واقعی nn_v1 (حالت Pro، بودجهٔ ۲۵۰ms هر دو طرف، ۲۴ مسابقه/کاندید، بذر 150,000,001)**: neural ‏۱۱/۲۴ (۴۵٫۸٪) در برابر آینهٔ PIMC ‏۹/۲۴ (۳۷٫۵٪)؛ McNemar ‏۶ در برابر ۴، p=۰٫۷۵ → **برابری تقریبی با PIMC در بودجهٔ برابر** (فایل docs/eval-neural-v1.json)
- [x] Self-Play دور ۱ و ۲: تیم NN برابر لیگ ۶۹/۱۱۰ و ۷۹/۱۱۰ برد مسابقه؛ nn_v2 و nn_v3 آموزش‌دیده‌اند
- [x] Self-Play دور ۳ + nn_v4 (در هد‌به‌هد ۲۲–۲۶ از v3 عقب؛ صادر نشد)
- [x] **ارزیابی TS nn_v3 حالت Pro ‏۲۵۰ms (بذر 180000001، ۴۴ مسابقه/کاندید): neural ‏۱۹/۴۴، آینهٔ PIMC ‏۱۹/۴۴، McNemar ‏۵v۵ (p=۱) — برابری کامل در بودجهٔ برابر** (docs/eval-neural-v3-large.json). تجمیع دو اجرای v3: ‏۱۴v۱۱ ناهمخوان.
- [x] پروتکل ۱+یار ثابت (پایتون، nn_v3 برابر PIMC-py): ۱۰/۲۴ (۴۱٫۷٪) — جدا از 2v2 گزارش شد.
- [!] **هدف ۸۰٪ اثبات نشد** (با منابع این نشست: ۲ هسته، بدون GPU؛ هر مسابقهٔ TS ‏۲۵۰ms حدود ۳۰ ثانیه). بهترین مدل (nn_v3) صادر و متصل است؛ مسیر ادامه در docs/ULTIMATE-AI.md بخش محدودیت‌ها.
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
- هم‌ارزی محیط پایتون با TS: RNG و پخش بیت‌به‌بیت؛ تاکتیکی v2/v3 روی ۹٬۸۸۰ تصمیم **صفر اختلاف**.
- سرعت TS: forward+decode بار اول ~۷ms؛ Balanced (۴۸ جهان) ~۴۸ms؛ Pro (۱۶۰ جهان) ~۱۳۶ms روی این CPU.
- کوانتیزاسیون int8 شبکهٔ nn_v1: توافق top-1 با fp32 روی ۴۰۰۰ وضعیت واقعی **۹۸٫۵٪**، حداکثر اختلاف لاجیت ۰٫۱۱۲.
- nn_v1+Search در برابر PIMC-py (۲۴ جهان): ۶/۱۶ (۳۷٫۵٪) — نمونه کوچک؛ خط مبنا هنوز جلو است. (`eval_py_v1_small.json`)
- حکم: هیوریستیک suitStrength regret=۱٫۹۵ روی اوراکل ۲-تکراری؛ شبکهٔ v1 ‏۲٫۴۴ و v2 (اوراکل ۶-تکراری، val) ‏۲٫۵۷ — بدتر از هیوریستیک → **حکم عصبی در برنامه فعال نیست** (تصمیم مهندسی مستند؛ برچسب‌ها بیش‌ازحد نویزی‌اند و سیگنال پنج کارت اول ذاتاً محدود است).
- تحلیل خطا (۴۱۸ وضعیت نگه‌داشته‌شده، معلم ۶۴جهانی): regret میانگین nn-search=۰٫۰۱۰۴ < pimc-py32=۰٫۰۱۷۱ = تاکتیکی v3 < nn-raw=۰٫۰۲۵۶؛ خطای بزرگ: ۱۸ در برابر ۲۳ و ۳۱.

## محدودیت‌های صادقانه
- ۲ هسته/۳٫۸GB RAM و بدون GPU: سقف عملی دادهٔ معلم در هر نشست محدود است؛ آموزش در چرخه‌های ادامه‌پذیر طراحی شده.
- هدف ۸۰٪ فقط با ارزیابی TS مستقل بالا و حداقل ۵۰۰۰ مسابقه (در صورت کفایت منابع) ادعا می‌شود؛ در غیر این صورت بهترین مدل + شواهد + مسیر ادامه گزارش می‌شود. هیچ نتیجه‌ای جعل نمی‌شود و حریف ضعیف نمی‌شود.

## ادامهٔ ۲۰۲۶-۱۲-۲۶ — بازیابی، دادهٔ واقعی و resume
- وزن‌های تولیدی از `src/core/neural-weights.ts` بدون تغییر به `training/checkpoints/nn_production_recovered.npz` بازیابی شد (SHA-256 منبع `dc7f706b5f204f3bcb46c4aa2b17e00312665894dc9a8c51f5581bd1e42fe8b4`؛ ۳۲۴٬۵۳۴ پارامتر؛ `trump:null`). ابزار: `training/nn_ai/production.py`.
- `training/nn_ai/checkpoint.py` و `train.py` حالا مدل، Adam، RNG NumPy، تقسیم داده، ترتیب epoch و موقعیت بچ را به‌صورت اتمیک ذخیره/ازسرگیری می‌کنند. `--max-steps` توقف کنترل‌شده و `--resume` ادامهٔ دقیق را می‌دهد؛ تست exact resume برای policy و trump در `training/tests/test_training_infrastructure.py` گذشت.
- Self-Play دور جدید با وزن بازیابی‌شده، ۸ جهان و top-k=۳: **۶۴ مسابقه، ۵٬۱۵۰ تصمیم، ۲۳۸ دور** با بذرهای `30001001+i*1009`؛ تیم NN **۳۱/۶۴** برد و **صفر حرکت غیرقانونی**. داده و ژورنال per-match در `training/data/` (gitignored) و خلاصهٔ کامل در `docs/selfplay-prod-v2.json` است. آرایه‌های v1 و v2 یکسان‌اند؛ v2 لاگ `illegalMoves` را اضافه کرد. بازاجرای resume همهٔ ۶۴ ژورنال کامل را بدون تغییر داده (SHA-256 `3a9e214e1a88dda656369c4493e15dd82ece4309e036058230f881f9884e28bf`) skip کرد.
- آزمون رفتاری `gen_match_manual` با یک سیاست عمداً غیرقانونی: ۴ دور و ۴۵ حرکت غیرقانونی، با برابری جمع کل و جمع هر دور؛ این آزمون دائمی در `training/tests/test_training_infrastructure.py` است.
- fine-tune دو epoch روی آن داده با `--preserve-normalization` ساخته شد ولی صادر/جایگزین نشد: در هد‌به‌هد ۶۴ مسابقهٔ جفت‌شده، candidate **۳۳** برد و production **۳۱** برد (sign test `p=0.90065`، صفر illegal). بنابراین برتری معنادار سنجیده نشد و مدل تولیدی حفظ شد. گزارش: `docs/eval-neural-candidate-screen-32.json`. مقدار `lr:1e-05` در metadata مقدار نهایی برنامهٔ cosine است (کف ۵٪ نرخ پایهٔ `0.0002`)، نه نادیده‌گرفتن `--lr`.
- ارزیابی مستقل TS عصبی با داور frozen و طرح پخش مشترک اضافه شد (`--candidate=neural --mode=latency --power-mode=balanced`). اسکرین اولیهٔ ۵ بذر/دو پروتکل تولیدی: A **۶/۱۰ در برابر ۴/۱۰ PIMC** (McNemar ۲ بر ۰، p=۰٫۵)، B **۴/۱۰ در برابر ۴/۱۰** (p=۱)، صفر illegal؛ نسخهٔ قدیمی بدون hash در `docs/eval-independent-neural-screen-5-initial.json` نگه داشته شده است.
- بازاجرای همان اسکرین با کد فعلی و provenance کامل: SHA-256 وزن منبع `dc7f706b5f204f3bcb46c4aa2b17e00312665894dc9a8c51f5581bd1e42fe8b4`؛ A **۵/۱۰ در برابر ۴/۱۰ PIMC** (ناهمخوان ۱/۰، p=۱)، B **۵/۱۰ در برابر ۶/۱۰** (ناهمخوان ۱/۲، p=۱)، صفر illegal و failure. گزارش جاری: `docs/eval-independent-neural-screen-5.json`. هر دو نمونه بسیار کوچک‌اند و هدف ۸۰٪ همچنان اثبات نشده است. اسکرین candidate نیز در `docs/eval-independent-neural-candidate-screen-5.json` است.
- verification روی tree فعلی: `npm test -- --run` **۱۴ فایل/۱۲۵ تست**، `npm run typecheck` و `npm run build`، audit وابستگی **۰ آسیب‌پذیری**، تست‌های infrastructure/equivalence و validation همهٔ گزارش‌های عصبی گذشتند. `git diff --check` نیز پاک است.
- دستورهای ادامه:
```bash
.venv/bin/python -m training.nn_ai.production
.venv/bin/python training/nn_ai/selfplay.py --start-seed 30001001 --matches 64 --out selfplay_prod_v2 --ckpt nn_production_recovered.npz --worlds 8 --topk 3 --record-seats nn
.venv/bin/python training/nn_ai/train.py fit --teacher selfplay_prod_v2.npz --init nn_production_recovered.npz --preserve-normalization --epochs 2 --batch 256 --checkpoint-every 25 --lr 0.0002 --out nn_v5_candidate
# ادامهٔ همان اجرا بدون از دست رفتن optimizer/RNG:
.venv/bin/python training/nn_ai/train.py fit --teacher selfplay_prod_v2.npz --resume nn_v5_candidate.state.npz --epochs 2 --batch 256 --checkpoint-every 25 --out nn_v5_candidate
npx tsx scripts/evaluate-independent.ts --protocol=both --seeds=5 --candidate=neural --mode=latency --budget=30 --power-mode=balanced --seed-base=140000001 --stage=screen --out=docs/eval-independent-neural-screen-5.json
```
- چک‌پوینت‌ها و داده‌های بزرگ همچنان gitignored هستند؛ گزارش‌های قابل بازتولید و لاگ‌های عمومی در `docs/` نگهداری می‌شوند. هیچ ادعای ۸۰٪ انجام نشده است؛ وضعیت Merge و Deploy در PR و workflow ثبت می‌شود.
- انتخاب انتشار بر اساس شواهد موجود: **PIMC v1 پیش‌فرض و قوی‌ترین موتور معتبر** باقی می‌ماند (کمپین ۶۰۰ مسابقه/سیاست در برابر ISMCTS)؛ neural Ultimate و PIMC2 آزمایشی‌اند و برتری معنادار نسبت به PIMC نشان نداده‌اند. fine-tuneٔ کاندید ارتقا نیافت و وزن تولیدی تغییر نکرد.
- ربات تمرین اکنون بودجهٔ انتخاب‌شده (از جمله `max`) را رعایت می‌کند و timeoutٔ neural متناسب با بودجهٔ مؤثر تنظیم شده است. E2E کامل محلی Chromium شامل بازی کامل، آفلاین و **۳ حرکت واقعی ربات PIMC + ۱ حرکت کاربر** گذشت؛ smokeٔ مرورگری neural Ultimate نیز بدون خطای کنسول و بدون جایگزینی وزن‌ها گذشت. سه‌مرورگر CI در این کامیت هنوز اجرا نشده است و نتیجه باید از workflow گرفته شود.
