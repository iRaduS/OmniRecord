// The dashboard's interactive moments on demo data: a filled-in new event, the pick and its toast,
// the "Why?" popover. Usage: node scripts/capture-admin-extra.mjs [light|dark]
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

const theme = process.argv[2] ?? 'light';
const BASE = process.env.ADMIN_URL ?? 'http://localhost:5174';
const OUT = join(import.meta.dirname, '..', 'public', 'screens', theme);
mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch({ channel: 'chrome', headless: true });
const ctx = await browser.newContext({
  viewport: { width: 1440, height: 900 },
  deviceScaleFactor: 2,
  colorScheme: theme,
});
await ctx.addInitScript((t) => {
  localStorage.setItem('omni-demo-data', 'on');
  localStorage.setItem('omni-theme', t);
}, theme);
const page = await ctx.newPage();
const shot = async (name, wait = 900) => {
  await page.waitForTimeout(wait);
  await page.screenshot({ path: join(OUT, `${name}.png`) });
  console.log('saved', theme, name);
};

// New event, filled in.
await page.goto(BASE + '/o/org-northside', { waitUntil: 'networkidle' });
await page.getByRole('button', { name: /create event/i }).first().click();
await page.waitForTimeout(500);
const dialog = page.getByRole('dialog');
const fill = async (label, value) => {
  const f = dialog.getByLabel(label, { exact: true });
  if (await f.count()) await f.first().fill(value);
  else console.log('no field', label);
};
await fill('Artist', 'Selene Arcade');
await fill('Event name', 'Live at Arena');
await fill('Venue', 'Arena');
await fill('City', 'Bucharest');
await fill('YouTube link', 'https://www.youtube.com/@selenearcade');
await fill('Instagram link', 'https://www.instagram.com/selenearcade');
await fill('TikTok link', 'https://www.tiktok.com/@selenearcade');
await shot('create-event-filled');
await page.keyboard.press('Escape');

// Results: "Why?" and the pick.
const ev = '/o/org-northside/events/ev-selene';
await page.goto(BASE + `${ev}/results`, { waitUntil: 'networkidle' });
await page.waitForTimeout(800);
const buttons = await page.getByRole('button').allInnerTexts();
console.log('buttons:', buttons.map((b) => b.trim()).filter(Boolean).join(' | '));
const feo = page.getByRole('button', { name: /FEO score 84/i }).first();
if (await feo.count()) {
  await feo.click();
  await shot('results-why');
  await page.keyboard.press('Escape');
} else console.log('no FEO trigger');
const pick = page.getByText('Pick Video A', { exact: true }).first();
await pick.scrollIntoViewIfNeeded();
await shot('results-before-pick', 400);
await pick.click();
await shot('results-picked', 700);
await page.screenshot({ path: join(OUT, 'results-picked-full.png'), fullPage: true });

await browser.close();
