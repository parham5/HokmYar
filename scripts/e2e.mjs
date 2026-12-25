// ─── تست مرورگری واقعی (Playwright/Chromium) ─────────────────────────
// اجرا در CI یا محلی: BASE_URL=http://127.0.0.1:8899/hokmyar/ node scripts/e2e.mjs
// اسکرین‌شات‌ها در test-results/ ذخیره می‌شوند؛ خطای JS یا شبکهٔ ناموفق = شکست تست.
import { chromium } from 'playwright';
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';

const BASE = process.env.E2E_BASE_URL ?? 'http://127.0.0.1:8899/hokmyar/';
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

const browser = await chromium.launch({ headless: true });
const ctx = await browser.newContext({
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

const shot = async (name) => { await page.screenshot({ path: `${OUT}/${name}.png` }); log(`اسکرین‌شات: ${name}`); };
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

  // چهار حرکتِ دست اول را خودکار ثبت کن: آغازگر خال+رتبه، بقیه عمدتاً فقط رتبه
  async function playOneTurn(label) {
    await page.waitForTimeout(250);
    const myCard = page.locator('[data-action="my-card"]:not([disabled])').first();
    if (await myCard.isVisible().catch(() => false)) {
      await myCard.click();
      log(`${label}: کارت من بازی شد`);
      return;
    }
    const rank = page.locator('[data-action="quick-rank"]:not([disabled])').first();
    if (await rank.isVisible().catch(() => false)) {
      await rank.click();
      log(`${label}: رتبه ثبت شد`);
      return;
    }
    const suit = page.locator('[data-action="quick-suit"]').first();
    await suit.click();
    await page.waitForTimeout(150);
    await page.locator('[data-action="quick-rank"]:not([disabled])').first().click();
    log(`${label}: خال+رتبه ثبت شد`);
  }
  await playOneTurn('حرکت ۱ (آغازگر)');
  await playOneTurn('حرکت ۲');
  await playOneTurn('حرکت ۳');
  await playOneTurn('حرکت ۴ (من)');
  await page.waitForTimeout(800);
  await shot('06-live-after-trick');
  await playOneTurn('حرکت ۵ (دست دوم)');
  await shot('07-live-trick2');

  await page.click('[data-action="nav"][data-target="analysis"]');
  await waitText(['تحلیل زنده', 'حساب نسخه‌ها']);
  log('صفحهٔ تحلیل باز شد');
  await shot('08-analysis');

  await page.goto(`${BASE}#/history`, { waitUntil: 'commit' }).catch(() => undefined);
  await page.waitForTimeout(600);
  await shot('09-history');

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

  const perf = await page.evaluate(() => {
    const nav = performance.getEntriesByType('navigation')[0];
    return {
      domContentLoadedMs: nav ? Math.round(nav.domContentLoadedEventEnd) : null,
      loadMs: nav ? Math.round(nav.loadEventEnd) : null,
      heapUsedMb: performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null,
    };
  }).catch(() => ({}));
  log(`عملکرد: ${JSON.stringify(perf)}`);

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
