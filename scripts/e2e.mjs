// ─── تست مرورگری واقعی (Playwright/Chromium) ─────────────────────────
// اجرا در CI یا محلی: BASE_URL=http://127.0.0.1:8899/HokmYar/ node scripts/e2e.mjs
// اسکرین‌شات‌ها در test-results/ ذخیره می‌شوند؛ خطای JS یا شبکهٔ ناموفق = شکست تست.
import { chromium, firefox, webkit } from 'playwright';
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';

const BASE = process.env.E2E_BASE_URL ?? 'http://127.0.0.1:8899/HokmYar/';
const OUT = 'test-results';
mkdirSync(OUT, { recursive: true });

const consoleErrors = [];
const pageErrors = [];
const failedRequests = [];
const steps = [];
writeFileSync(`${OUT}/e2e-log.txt`, '');
function log(msg) {
  steps.push(msg);
  console.log(`• ${msg}`);
  try { appendFileSync(`${OUT}/e2e-log.txt`, `${msg}\n`); } catch { /* noop */ }
}

const BROWSER_NAME = process.env.E2E_BROWSER ?? 'chromium';
const launcher = BROWSER_NAME === 'firefox' ? firefox : BROWSER_NAME === 'webkit' ? webkit : chromium;
const browser = await launcher.launch({ headless: true });
const ctx = await browser.newContext(BROWSER_NAME === 'firefox'
  ? { viewport: { width: 412, height: 915 }, hasTouch: true }
  : {
      viewport: { width: 412, height: 915 },
      isMobile: true,
      hasTouch: true,
      userAgent: 'Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 Chrome/120 Mobile Safari/537.36',
    });
const page = await ctx.newPage();
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
page.on('requestfailed', (r) => failedRequests.push(`${r.url()} :: ${r.failure()?.errorText ?? ''}`));
page.on('response', (r) => { if (r.status() >= 400) failedRequests.push(`${r.url()} :: HTTP ${r.status()}`); });

// animations:'disabled' حیاتی است: نماها با fadeIn (از opacity صفر) وارد می‌شوند و
// اسکرین‌شاتِ بدون این گزینه لحظهٔ آغاز انیمیشن، یعنی صفحهٔ کاملاً خالی، را ثبت می‌کند.
const shot = async (name) => { await page.screenshot({ path: `${OUT}/${name}.png`, animations: 'disabled' }); log(`اسکرین‌شات: ${name}`); };
const waitText = async (parts, timeout = 15000) => {
  await page.waitForFunction(
    (needles) => needles.some((n) => document.body.innerText.includes(n)),
    parts,
    { timeout },
  );
};

try {
  await page.goto(BASE, { waitUntil: 'networkidle', timeout: 30000 });
  await waitText(['حکم‌یار']);
  log('خانه بارگذاری شد');
  await shot('01-home-dark');

  await page.click('[data-action="new-game"]');
  await waitText(['چیدن میز']);
  await shot('02-setup');

  await page.click('[data-action="start-match"]');
  await waitText(['حکم اعلام‌شده', 'ثبت کارت', 'کارت‌های اولیه']);
  log('مسابقه شروع شد (حاکم شخص دیگر، انتخاب حکم)');
  await shot('03-trump');

  await page.click('[data-action="trump-pick"][data-suit="0"]');
  await waitText(['دست کامل من']);
  log('حکم پیک انتخاب شد؛ ثبت دست کامل');

  // ۱۳ کارت متمایز از شبکه (دستهٔ اول پیک‌ها دستِ کاربر می‌شود و برای ادامهٔ تست کافی است)
  for (let i = 0; i < 13; i++) {
    const btn = page.locator('[data-action="grid-card"]:not(.selected):not([disabled])').first();
    await btn.click();
    await page.waitForTimeout(40);
  }
  await shot('04-register-fullhand');
  await page.click('[data-action="reg-confirm"]');
  await waitText(['نوبت']);
  log('میز زنده فعال شد');
  await shot('05-live');

  // هشت حرکت را بر اساس نوبتِ واقعی ثبت کن: نوبت من = کارت دستم؛ نوبت دیگران = کیبورد سریع.
  // «پذیرش» یعنی مجموع کارت‌های باقی‌مانده (از نوار بازیکنان) دقیقاً یکی کم شده باشد؛
  // کلیکِ ردشده با توست در لاگ ثبت می‌شود و کارتِ بعدی امتحان می‌شود (نه اینکه حرکت موفق فرض شود).
  async function remainingTotal() {
    return page.evaluate(() => {
      const conv = (t) => t.replace(/[۰-۹]/g, (d) => String('۰۱۲۳۴۵۶۷۸۹'.indexOf(d)));
      let sum = 0;
      document.querySelectorAll('.strip-chip').forEach((c) => {
        const mm = conv(c.textContent ?? '').match(/•\s*(\d+)\s*کارت/);
        if (mm) sum += Number(mm[1]);
      });
      return sum;
    }).catch(() => -1);
  }
  async function toastTexts() {
    return page.evaluate(() => [...document.querySelectorAll('#toast-box .toast')].map((t) => t.textContent ?? '')).catch(() => []);
  }
  async function tryClickAccept(loc) {
    const before = await remainingTotal();
    const toastsBefore = new Set(await toastTexts());
    await loc.click();
    await page.waitForTimeout(350);
    const after = await remainingTotal();
    (await toastTexts()).filter((t) => !toastsBefore.has(t)).forEach((t) => log(`توست پس از کلیک: ${t}`));
    if (before >= 0 && after === before - 1) return true;
    // حرکتِ پایانیِ دور/مسابقه: گزارش فعال شده و نوار بازیکنان دیگر نیست؛ این هم پذیرش است
    const reportActive = await page.evaluate(() => !!document.querySelector('[data-view="report"].active')).catch(() => false);
    return reportActive;
  }
  async function pickUntried(locator, attr, tried, prefix) {
    const n = await locator.count();
    for (let i = 0; i < n; i++) {
      const parts = [];
      for (const a of attr) parts.push(await locator.nth(i).getAttribute(a));
      const key = `${prefix}:${parts.join('/')}`;
      if (!tried.has(key)) { tried.add(key); return locator.nth(i); }
    }
    return null;
  }
  async function playOtherCard(tried) {
    const grid = page.locator('[data-action="other-card"]');
    if ((await grid.count()) > 0) {
      const g = await pickUntried(grid, ['data-card'], tried, 'g');
      if (g) return tryClickAccept(g);
    }
    const ranks = page.locator('[data-action="quick-rank"]:not([disabled])');
    let r = await pickUntried(ranks, ['data-suit', 'data-rank'], tried, 'r');
    if (r) return tryClickAccept(r);
    const suits = page.locator('[data-action="quick-suit"]:not(.void-mark)');
    const n = await suits.count();
    for (let i = 0; i < n; i++) {
      await suits.nth(i).click();
      await page.waitForTimeout(200);
      r = await pickUntried(ranks, ['data-suit', 'data-rank'], tried, 'r');
      if (r) return tryClickAccept(r);
    }
    return false;
  }
  async function playOneMove(label) {
    const tried = new Set();
    for (let attempt = 0; attempt < 40; attempt++) {
      await page.waitForTimeout(200);
      // حرکتِ پایانیِ دور ممکن است در تلاش اول ثبت شده باشد ولی گزارش با تأخیر بیاید؛ این‌جا تشخیص بده
      const reportActive = await page.evaluate(() => !!document.querySelector('[data-view="report"].active')).catch(() => false);
      if (reportActive) { log(`${label}: حرکت پایانی دور ثبت شد (گزارش فعال)`); return; }
      const mine = page.locator('[data-action="my-card"]:not([disabled])');
      if ((await mine.count()) > 0) {
        const mcard = await pickUntried(mine, ['data-card'], tried, 'm');
        if (mcard && (await tryClickAccept(mcard))) { log(`${label}: کارت من بازی شد`); return; }
        if (mcard) log(`${label}: کارت من رد شد، تلاش دوباره`);
        continue;
      }
      if (await playOtherCard(tried)) { log(`${label}: کارت بازیکن دیگر ثبت شد`); return; }
    }
    throw new Error(`امکان ثبت پذیرفته‌شدهٔ حرکت پیدا نشد: ${label}`);
  }
  for (let i = 1; i <= 4; i++) await playOneMove(`حرکت ${i} (دست اول)`);
  await page.waitForTimeout(600);
  await shot('06-live-after-trick');
  for (let i = 5; i <= 8; i++) await playOneMove(`حرکت ${i} (دست دوم)`);
  await page.waitForTimeout(600);
  await shot('07-live-trick2');

  await page.click('[data-action="nav"][data-target="analysis"]');
  await waitText(['تحلیل زنده', 'حساب نسخه‌ها']);
  log('صفحهٔ تحلیل باز شد');
  await shot('08-analysis');

  await page.goto(`${BASE}#/history`, { waitUntil: 'commit' }).catch(() => undefined);
  await page.waitForTimeout(600);
  await shot('09-history');
  await page.click('[data-action="replay-open"]');
  await page.waitForTimeout(500);
  await shot('16-replay');
  await page.click('[data-action="replay-prev"]');
  await page.waitForTimeout(300);
  await page.click('[data-action="modal-close"]');
  await page.waitForTimeout(300);
  log('بازپخش قدم‌به‌قدم امتحان شد');

  await page.goto(`${BASE}#/live`, { waitUntil: 'commit' }).catch(() => undefined);
  await page.waitForTimeout(600);
  log('بازگشت به میز زنده');

  await page.goto(`${BASE}#/settings`, { waitUntil: 'commit' }).catch(() => undefined);
  await page.waitForTimeout(500);
  await shot('10-settings-dark');
  await page.click('[data-action="toggle-theme"]');
  await page.waitForTimeout(400);
  await shot('11-settings-light');
  await page.click('[data-action="toggle-theme"]');

  // مربی: درجه، نقاط ضعف و تمرین موقعیت واقعی (اگر تصمیمی ذخیره شده باشد)
  await page.goto(`${BASE}#/coach`, { waitUntil: 'commit' }).catch(() => undefined);
  await page.waitForTimeout(700);
  await waitText(['مربی حکم‌یار']);
  log('صفحهٔ مربی باز شد');
  await shot('17-coach');
  const drillBtn = page.locator('[data-action="drill-open"]').first();
  if ((await drillBtn.count()) > 0) {
    await drillBtn.click();
    await page.waitForTimeout(600);
    await shot('18-drill');
    const pick = page.locator('[data-action="drill-pick"]:not([disabled])').first();
    if ((await pick.count()) > 0) {
      await pick.click();
      await page.waitForTimeout(500);
      await shot('19-drill-verdict');
      log('تمرین موقعیت: انتخاب کارت و داوری مربی امتحان شد');
    }
    await page.click('[data-action="modal-close"]').catch(() => undefined);
    await page.waitForTimeout(300);
  } else {
    log('موقعیت تمرینی ذخیره نشده بود (بدون تحلیل در حرکت‌ها)؛ رد کردن اجرای تمرین');
  }

  // نمای دسکتاپِ میز زنده (دو ستون ≥۹۰۰px) با همان مسابقهٔ در جریان
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto(`${BASE}#/live`, { waitUntil: 'commit' }).catch(() => undefined);
  await page.waitForTimeout(900);
  await shot('22-desktop-live');
  log('اسکرین‌شات: 22-desktop-live');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(300);

  // ماندگاری پس از بارگذاری مجدد: وضعیت مسابقه از ذخیره‌سازی برمی‌گردد و مجموع کارت‌ها ثابت می‌ماند
  await page.goto(`${BASE}#/live`, { waitUntil: 'commit' });
  await page.waitForTimeout(500);
  const beforeReload = await remainingTotal();
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForTimeout(800);
  await page.goto(`${BASE}#/live`, { waitUntil: 'commit' });
  await page.waitForTimeout(600);
  const afterReload = await remainingTotal();
  log(`ماندگاری پس از reload: قبل=${beforeReload} بعد=${afterReload}`);
  if (!(beforeReload > 0 && afterReload === beforeReload)) throw new Error(`ماندگاری مسابقه پس از reload برقرار نیست: ${beforeReload} → ${afterReload}`);

  // آفلاین واقعی: با Service Worker و کش، بارگذاری مجدد بدون شبکه هم پوستهٔ برنامه را می‌دهد
  // (در WebKitِ Playwright رفتار SW کامل نیست؛ آن موتور با E2E_SKIP_OFFLINE=1 رد می‌شود و جداگانه گزارش می‌شود)
  if (process.env.E2E_SKIP_OFFLINE === '1') {
    log('آزمون آفلاین SW در این موتور رد شد (E2E_SKIP_OFFLINE=1)');
  } else {
    await ctx.setOffline(true);
    await page.reload({ waitUntil: 'load', timeout: 20000 });
    await waitText(['حکم‌یار']);
    await shot('12-offline');
    await ctx.setOffline(false);
    log('بارگذاری آفلاین (از کش SW) موفق بود');
  }

  // نمای دسکتاپ: خانه و تنظیمات در عرض بزرگ
  const ctx2 = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page2 = await ctx2.newPage();
  await page2.goto(BASE, { waitUntil: 'networkidle', timeout: 30000 });
  await page2.waitForTimeout(700);
  await page2.screenshot({ path: `${OUT}/13-desktop-home.png`, animations: 'disabled' });
  log('اسکرین‌شات: 13-desktop-home');
  await page2.goto(`${BASE}#/settings`, { waitUntil: 'commit' });
  await page2.waitForTimeout(600);
  await page2.screenshot({ path: `${OUT}/14-desktop-settings.png`, animations: 'disabled' });
  log('اسکرین‌شات: 14-desktop-settings');
  await ctx2.close();

  // نمای تبلت (۸۳۴px): خانه و مربی
  const ctxT = await browser.newContext({ viewport: { width: 834, height: 1112 } });
  const pageT = await ctxT.newPage();
  await pageT.goto(BASE, { waitUntil: 'networkidle', timeout: 30000 });
  await pageT.waitForTimeout(700);
  await pageT.screenshot({ path: `${OUT}/20-tablet-home.png`, animations: 'disabled' });
  log('اسکرین‌شات: 20-tablet-home');
  await pageT.goto(`${BASE}#/coach`, { waitUntil: 'commit' });
  await pageT.waitForTimeout(700);
  await pageT.screenshot({ path: `${OUT}/21-tablet-coach.png`, animations: 'disabled' });
  log('اسکرین‌شات: 21-tablet-coach');
  await ctxT.close();

  // ─── مسابقهٔ کامل از ابتدا تا پایان ────────────────────────────────
  // بین حرکت‌ها فازهای میانی (گزارش دور، انتخاب حکم، ثبت دست تازه) خودکار رد می‌شوند.
  async function advancePhaseIfNeeded() {
    const view = await page.evaluate(() => document.querySelector('[data-view].active')?.dataset.view ?? '');
    if (view === 'report') {
      const reportText = await page.evaluate(() => document.querySelector('[data-view="report"]')?.textContent ?? '');
      if (reportText.includes('پایان مسابقه')) { log('پایان مسابقه در گزارش تشخیص داده شد'); return true; }
      const nr = page.locator('[data-action="next-round"]');
      if ((await nr.count()) > 0) { await nr.first().click(); log('پخش دور بعد'); await page.waitForTimeout(700); return false; }
      const again = page.locator('[data-action="new-match-same"]');
      if ((await again.count()) > 0) { log('مسابقه تمام شد (دکمهٔ بازی دوباره)'); return true; }
      log('گزارش فعال اما بدون دکمهٔ ادامه/پایان — یک گام صبر');
      return false;
    }
    if (view === 'live') {
      const gp = page.locator('[data-action="goto-phase"]');
      if (await gp.isVisible().catch(() => false)) { await gp.click(); await page.waitForTimeout(500); }
      return false;
    }
    if (view === 'trump') {
      const pick = page.locator('[data-action="trump-pick"]').first();
      if (await pick.isVisible().catch(() => false)) { await pick.click(); log('حکم دور تازه انتخاب شد'); await page.waitForTimeout(450); }
      return false;
    }
    if (view === 'register') {
      // کارت به‌اندازهٔ کافی انتخاب کن تا دکمهٔ تأیید فعال شود (همهٔ حالت‌های ثبت)، بعد تأیید
      const conf = page.locator('[data-action="reg-confirm"]');
      for (let i = 0; i < 20; i++) {
        if (await conf.isEnabled().catch(() => false)) break;
        const b = page.locator('[data-action="grid-card"]:not(.selected):not([disabled])').first();
        if (!(await b.isVisible().catch(() => false))) break;
        await b.click();
        await page.waitForTimeout(40);
      }
      if (await conf.isEnabled().catch(() => false)) { await conf.click(); log('ثبت دور تازه انجام شد'); await page.waitForTimeout(500); }
      return false;
    }
    return false;
  }
  async function hasMoveControl() {
    return page.evaluate(() => {
      if (!document.querySelector('[data-view="live"].active')) return false;
      return !!document.querySelector('[data-action="my-card"]:not([disabled])')
        || !!document.querySelector('[data-action="quick-suit"]')
        || !!document.querySelector('[data-action="other-card"]');
    }).catch(() => false);
  }
  let guard = 0;
  let matchEnded = false;
  while (guard++ < 1400) {
    if (await advancePhaseIfNeeded()) { matchEnded = true; break; }
    if (!(await hasMoveControl())) { await page.waitForTimeout(450); continue; }
    await playOneMove(`مسابقهٔ کامل ${guard}`);
  }
  if (!matchEnded) throw new Error('مسابقهٔ کامل در سقف گام‌ها تمام نشد');
  await shot('15-match-end-report');
  log('مسابقهٔ کامل تا پایان بازی شد');

  const perf = await page.evaluate(() => {
    const nav = performance.getEntriesByType('navigation')[0];
    return {
      domContentLoadedMs: nav ? Math.round(nav.domContentLoadedEventEnd) : null,
      loadMs: nav ? Math.round(nav.loadEventEnd) : null,
      heapUsedMb: performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null,
    };
  }).catch(() => ({}));
  log(`عملکرد: ${JSON.stringify(perf)}`);

  // A fresh practice match verifies the validated PIMC engine is reachable
  // directly from the UI and, importantly, that a bot really commits a move.
  // Read the persisted public event stream rather than inferring play from UI text.
  const botCtx = await browser.newContext({ viewport: { width: 412, height: 915 }, hasTouch: true });
  const botPage = await botCtx.newPage();
  const botPageErrors = [];
  botPage.on('pageerror', (error) => botPageErrors.push(String(error)));
  botPage.on('console', (message) => { if (message.type() === 'error') botPageErrors.push(message.text()); });
  const readActiveMatch = async () => botPage.evaluate(async () => {
    if ('indexedDB' in window) {
      try {
        const stored = await new Promise((resolve) => {
          const request = indexedDB.open('hokmyar', 1);
          request.onerror = () => resolve(null);
          request.onsuccess = () => {
            const db = request.result;
            if (!db.objectStoreNames.contains('matches')) { db.close(); resolve(null); return; }
            const get = db.transaction('matches', 'readonly').objectStore('matches').get('active-match');
            get.onsuccess = () => { resolve(get.result?.value ?? null); db.close(); };
            get.onerror = () => { db.close(); resolve(null); };
          };
        });
        if (stored) return stored;
      } catch { /* use the localStorage fallback below */ }
    }
    const raw = localStorage.getItem('hokmyar:active-match');
    return raw ? JSON.parse(raw) : null;
  });
  const waitForMatch = async (predicate, timeout = 90000) => {
    const deadline = Date.now() + timeout;
    while (Date.now() < deadline) {
      const match = await readActiveMatch();
      if (match && predicate(match)) return match;
      await botPage.waitForTimeout(200);
    }
    throw new Error('the expected practice move was not persisted');
  };
  await botPage.goto(`${BASE}#/settings`, { waitUntil: 'networkidle', timeout: 30000 });
  await botPage.selectOption('#algo-sel', 'pimc');
  await botPage.selectOption('#budget-sel', 'max');
  await botPage.click('[data-action="nav-home"]');
  await botPage.locator('[data-action="practice-shortcut"]').first().click();
  await botPage.waitForFunction(() => document.body.innerText.includes('چیدن میز'));
  if (!(await botPage.locator('[data-draft-check="practice"]').isChecked())
      || !(await botPage.locator('[data-draft-check="practiceSmart"]').isChecked())) {
    throw new Error('practice mode or strong-bot mode was not enabled');
  }
  await botPage.click('[data-action="start-match"]');
  await botPage.waitForSelector('[data-view="live"].active', { timeout: 15000 });
  await waitForMatch((match) => match.practice && match.events.some((event) =>
    event.type === 'play' && event.payload?.source === 'practice-bot'));
  await botPage.waitForSelector('[data-action="my-card"]:not([disabled])', { timeout: 90000 });
  await botPage.locator('[data-action="my-card"]:not([disabled])').first().click();
  const played = await waitForMatch((match) => match.events.some((event) =>
    event.type === 'play' && event.payload?.seat === match.userSeat && event.payload?.source === 'user-entry'));
  const botMoves = played.events.filter((event) => event.type === 'play' && event.payload?.source === 'practice-bot').length;
  if (botMoves < 1) throw new Error('no practice-bot move was recorded');
  const botSettings = await botPage.evaluate(() => JSON.parse(localStorage.getItem('hokmyar-settings') ?? '{}'));
  if (botSettings.algorithm !== 'pimc' || botSettings.budget !== 'max') {
    throw new Error(`PIMC settings were not retained: ${JSON.stringify(botSettings)}`);
  }
  if (botPageErrors.length) throw new Error(`practice bot browser errors: ${botPageErrors.join(' | ')}`);
  await botPage.screenshot({ path: `${OUT}/23-practice-pimc.png`, animations: 'disabled' });
  log(`بازی مستقیم تمرین با ربات PIMC موفق بود؛ ${botMoves} حرکت ربات و یک حرکت کاربر ثبت شد`);
  await botCtx.close();

  await browser.close();

  try { writeFileSync(`${OUT}/e2e-summary.json`, JSON.stringify({ steps, consoleErrors, pageErrors, failedRequests, perf }, null, 2)); } catch { /* noop */ }
  const fatalConsole = consoleErrors.filter((e) => !/favicon|serviceWorker|ERR_FAILED.*manifest/i.test(e));
  console.log('\nمراحل:\n' + steps.join('\n'));
  if (fatalConsole.length) console.log(`\nخطاهای کنسول:\n${fatalConsole.slice(0, 10).join('\n')}`);
  if (pageErrors.length) console.log(`\nخطاهای صفحه:\n${pageErrors.slice(0, 10).join('\n')}`);
  if (failedRequests.length) console.log(`\nدرخواست‌های ناموفق:\n${failedRequests.slice(0, 10).join('\n')}`);
  if (fatalConsole.length || pageErrors.length || failedRequests.length) {
    console.log('\nE2E FAIL');
    process.exit(1);
  }
  console.log('\nE2E PASS');
} catch (err) {
  const msg = `E2E ERROR: ${err instanceof Error ? err.message : String(err)}`;
  console.error(msg);
  try {
    appendFileSync(`${OUT}/e2e-log.txt`, `${msg}\nکنسول: ${JSON.stringify(consoleErrors.slice(0, 6))}\nصفحه: ${JSON.stringify(pageErrors.slice(0, 6))}\nشبکه: ${JSON.stringify(failedRequests.slice(0, 6))}\nآخرین مراحل: ${JSON.stringify(steps.slice(-4))}\n`);
  } catch { /* noop */ }
  await page.screenshot({ path: `${OUT}/99-failure.png` }).catch(() => undefined);
  await browser.close().catch(() => undefined);
  process.exit(2);
}
