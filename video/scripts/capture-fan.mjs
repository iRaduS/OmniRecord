// Walks the fan upload flow on demo data (VITE_USE_FIXTURES=true on :5176) on a phone-sized screen and
// saves a still at every step. Usage: node scripts/capture-fan.mjs <clip.mp4>... (a clip over 15 s shows the rejection)
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

const BASE = process.env.FAN_URL ?? 'http://localhost:5176';
const OUT = join(import.meta.dirname, '..', 'public', 'screens', 'fan');
mkdirSync(OUT, { recursive: true });
const files = process.argv.slice(2);

const browser = await chromium.launch({ channel: 'chrome', headless: true });
const ctx = await browser.newContext({
  viewport: { width: 390, height: 844 },
  deviceScaleFactor: 3,
  isMobile: true,
  hasTouch: true,
  colorScheme: 'dark',
});
const page = await ctx.newPage();
const shot = async (name, wait = 700) => {
  await page.waitForTimeout(wait);
  await page.screenshot({ path: join(OUT, `${name}.png`) });
  console.log('saved', name);
};

await page.goto(`${BASE}/u/selene-arena`, { waitUntil: 'networkidle' });
await shot('1-landing', 1200);
await page.getByRole('button', { name: 'Add your clips' }).click();
await page.fill('#n0', 'Ioana Pop');
await page.fill('#e0', 'ioana.pop@example.com');
await page.getByRole('button', { name: 'Add a friend' }).click();
await page.fill('#n1', 'Mihai Radu');
await page.fill('#e1', 'mihai.radu@example.com');
await shot('2-who');
await page.getByRole('button', { name: 'Continue' }).click();
await shot('3-consent-empty');
await page.check('#consent');
await shot('3-consent');
await page.getByRole('button', { name: 'I agree' }).click();
await shot('4-pick-empty');
if (files.length) {
  await page.setInputFiles('input[type="file"]', files);
  await shot('5-checking', 150);
  await shot('5-picked', 2500);
  await page.screenshot({ path: join(OUT, '5-picked-full.png'), fullPage: true });
  await page.evaluate(() => {
    const el = [...document.querySelectorAll('*')].find((n) => n.textContent?.trim().startsWith('Clip 3, 17'));
    if (el) window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 220);
  });
  await shot('5-rejected', 500);
  await page.evaluate(() => window.scrollTo(0, 0));
  const send = page.getByRole('button', { name: /^Send \d+ clips?$/ });
  await send.click();
  for (let i = 0; i < 6; i++) await shot(`6-sending-${i}`, 450);
  await shot('7-sent', 4000);
  await shot('8-done', 6000);
  await shot('9-done', 6000);
}
await browser.close();
