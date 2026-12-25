// ─── اسکرین‌شات واقعی همهٔ نماها (Playwright) ───────────────────────
// اجرا: BASE_URL=http://127.0.0.1:4173/ node scripts/screenshots.mjs
// در CI مرورگر آماده است؛ محلی می‌توان CHROME_EXE را به یک Chromium داد.
// خروجی: پوشهٔ OUT (پیش‌فرض docs/screenshots) — موبایل همهٔ نماها،
// تبلت و دسکتاپ نماهای کلیدی، به‌علاوهٔ نسخهٔ روشن خانه/میز.
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';

const BASE = process.env.BASE_URL ?? 'http://127.0.0.1:4173/';
const OUT = process.env.OUT ?? 'docs/screenshots';
const MAX = Number(process.env.MAX_VIEWS ?? 99);
mkdirSync(OUT, { recursive: true });

const exe = process.env.CHROME_EXE;
const browser = await chromium.launch({
  ...(exe ? { executablePath: exe } : {}),
  headless: true,
  args: ['--no-sandbox', '--disable-gpu'],
});

const errors = [];
let shotNo = 0;
async function shot(page, name) {
  shotNo++;
  if (shotNo > MAX) return;
  const file = `${OUT}/${String(shotNo).padStart(2, '0')}-${name}.png`;
  await page.screenshot({ path: file, animations: 'disabled' });
  console.log('•', file);
}

async function newPage(w, h, mobile, label) {
  const ctx = await browser.newContext({
    viewport: { width: w, height: h },
    isMobile: mobile,
    hasTouch: true,
    locale: 'fa-IR',
  });
  const page = await ctx.newPage();
  page.on('pageerror', (e) => errors.push(`${label}: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(`${label}: ${m.text()}`); });
  await page.goto(BASE, { waitUntil: 'networkidle', timeout: 30000 });
  await page.waitForTimeout(650);
  return { ctx, page };
}

async function toMyTurn(page) {
  // تا رسیدن به نوبت من، حرکت دیگران را با کیبورد سریع ثبت کن (حداکثر ۳۰ حرکت)
  const LIVE = '[data-view="live"].active';
  for (let i = 0; i < 30; i++) {
    const myTurn = await page.evaluate((sel) => !!document.querySelector(`${sel} [data-action="my-card"]`), LIVE);
    if (myTurn) return true;
    let moved = false;
    // خال‌ها را یکی‌یکی امتحان کن تا رتبهٔ ممکن پیدا شود (کارت‌های من ممکن است یک خال را تمام کرده باشند)
    const suits = page.locator(`${LIVE} .kb-suit-btn`);
    const nSuits = await suits.count();
    for (let sIdx = 0; sIdx < nSuits; sIdx++) {
      let rank = page.locator(`${LIVE} .kb-rank-btn:not([disabled])`).first();
      if ((await rank.count()) === 0) {
        await suits.nth(sIdx).click().catch(() => {});
        await page.waitForTimeout(260);
        rank = page.locator(`${LIVE} .kb-rank-btn:not([disabled])`).first();
      }
      if ((await rank.count()) > 0) {
        await rank.click({ timeout: 4000 }).catch(() => {});
        moved = true;
        break;
      }
    }
    if (!moved) return false;
    await page.waitForTimeout(450);
  }
  return false;
}

async function fullFlow(page, label, { light = false } = {}) {
  if (light) {
    await page.click('[data-action="toggle-theme"]').catch(() => {});
    await page.waitForTimeout(350);
  }
  await shot(page, `${label}-home`);

  await page.click('[data-action="new-game"]').catch((e) => errors.push(`${label} new-game: ${e.message}`));
  await page.waitForTimeout(450);
  await shot(page, `${label}-setup`);

  await page.click('[data-action="start-match"]').catch(() => {});
  await page.waitForTimeout(600);
  await shot(page, `${label}-trump`);
  await page.click('[data-action="trump-pick"][data-suit="0"]').catch(() => {});
  await page.waitForTimeout(500);
  await shot(page, `${label}-register`);

  // دست کامل متنوع (از هر خال چند کارت) تا گردش کیبورد سریع در اسکرین‌شات ممکن باشد
  for (const cid of [12, 11, 10, 25, 24, 38, 37, 36, 51, 50, 49, 48, 7]) {
    const btn = page.locator(`[data-view="register"].active [data-action="grid-card"][data-card="${cid}"]`);
    if ((await btn.count()) === 0) break;
    await btn.click().catch(() => {});
    await page.waitForTimeout(45);
  }
  await page.click('[data-action="reg-confirm"]').catch(() => {});
  await page.waitForTimeout(800);
  await shot(page, `${label}-live`);
  const mine = await toMyTurn(page);
  if (mine) {
    // منتظر ماندن برای توصیهٔ تحلیل (حداکثر ~۴ ثانیه)
    await page.waitForFunction(
      () => document.body.innerText.includes('احتمال برد مسابقه') || !!document.querySelector('.rec-card [data-action="play-best"]'),
      undefined, { timeout: 6000 },
    ).catch(() => {});
    await page.waitForTimeout(400);
  }
  await shot(page, `${label}-live-myturn`);

  await page.click('[data-action="nav"][data-target="analysis"]').catch(() => {});
  await page.waitForTimeout(550);
  await shot(page, `${label}-analysis`);

  await page.click('[data-action="nav"][data-target="history"]').catch(() => {});
  await page.waitForTimeout(450);
  await shot(page, `${label}-history`);

  await page.click('[data-action="nav-home"]').catch(() => {});
  await page.waitForTimeout(400);
  await page.click('.menu-item[data-action="nav"][data-target="settings"], .menu-item[data-action="nav"]').catch(() => {});
  // تنظیمات از منوی خانه (data-target=settings)
  await page.evaluate(() => {
    const b = [...document.querySelectorAll('[data-action="nav"]')].find((x) => x.dataset.target === 'settings');
    b?.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await page.waitForTimeout(450);
  await shot(page, `${label}-settings`);

  await page.evaluate(() => {
    const b = [...document.querySelectorAll('[data-action="nav"]')].find((x) => x.dataset.target === 'coach');
    b?.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await page.waitForTimeout(450);
  await shot(page, `${label}-coach`);
}

// موبایل: همهٔ نماها
{
  const { ctx, page } = await newPage(390, 844, true, 'mobile');
  await fullFlow(page, 'mobile');
  await ctx.close();
}
// موبایل روشن: خانه + میز
{
  const { ctx, page } = await newPage(390, 844, true, 'mobile-light');
  await fullFlow(page, 'mobile-light', { light: true });
  await ctx.close();
}
// تبلت: نماهای کلیدی
{
  const { ctx, page } = await newPage(820, 1180, true, 'tablet');
  await fullFlow(page, 'tablet');
  await ctx.close();
}
// دسکتاپ: نماهای کلیدی
{
  const { ctx, page } = await newPage(1280, 800, false, 'desktop');
  await fullFlow(page, 'desktop');
  await ctx.close();
}

console.log('errors:', JSON.stringify(errors.slice(0, 30)));
await browser.close();
process.exit(errors.length ? 1 : 0);
