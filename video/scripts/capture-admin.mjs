// Captures the dashboard on demo data (the fictional Selene Arcade show) as crisp stills for the video.
// Needs the admin dev server on :5174. Uses the installed Chrome with a throwaway profile.
// Usage: node scripts/capture-admin.mjs [light|dark]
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
  reducedMotion: 'reduce',
});
await ctx.addInitScript((t) => {
  localStorage.setItem('omni-demo-data', 'on');
  localStorage.setItem('omni-theme', t);
}, theme);
const page = await ctx.newPage();

async function shot(name, opts = {}) {
  await page.waitForTimeout(opts.wait ?? 900);
  await page.screenshot({ path: join(OUT, `${name}.png`), fullPage: !!opts.full });
  console.log('saved', theme, name);
}
async function go(path, name, opts) {
  await page.goto(BASE + path, { waitUntil: 'networkidle' });
  await shot(name, opts);
  if (opts?.full) await shot(`${name}-full`, { full: true, wait: 200 });
}

const ev = '/o/org-northside/events/ev-selene';
await go('/o/org-northside', 'events');
await go(ev, 'overview', { full: true });
await go(`${ev}/link`, 'link', { full: true });
await go(`${ev}/clips`, 'clips', { full: true });
await go(`${ev}/personas`, 'personas', { full: true });
await go(`${ev}/renders`, 'renders', { full: true });
await go(`${ev}/results`, 'results', { full: true });
await go(`${ev}/jobs`, 'jobs');
await go('/o/org-northside/members', 'members');

// The new-event dialog, filled in.
await page.goto(BASE + '/o/org-northside', { waitUntil: 'networkidle' });
const create = page.getByRole('button', { name: /new event|create event|add event/i }).first();
if (await create.count()) {
  await create.click();
  await page.waitForTimeout(500);
  await shot('create-event-empty');
}

// Results: the "Why?" popover on the winning score, then the pick.
await page.goto(BASE + `${ev}/results`, { waitUntil: 'networkidle' });
const why = page.getByRole('button', { name: /why/i }).first();
if (await why.count()) {
  await why.click();
  await shot('results-why');
  await page.keyboard.press('Escape');
}
const pick = page.getByRole('button', { name: /^pick video a/i }).first();
if (await pick.count()) {
  await pick.scrollIntoViewIfNeeded();
  await shot('results-before-pick');
  await pick.click();
  await shot('results-picked', { wait: 600 });
  await shot('results-picked-full', { full: true, wait: 200 });
}

await browser.close();
