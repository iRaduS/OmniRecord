// Renders the 1200 × 630 share images from the brand with the self-hosted fonts.
// Run from the repo root: node design/brand/og/build_og.mjs  (needs playwright and Chrome)
import { chromium } from 'playwright';
import { pathToFileURL } from 'node:url';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';

const fonts = resolve('node_modules/@fontsource-variable');
const MARK =
  'M48.15 99.97L83.38 12.77A50 50 0 1 0 48.15 99.97ZM53.58 99.87L87.22 16.61A50 50 0 0 1 53.58 99.87Z';
const grad = (id) =>
  `<linearGradient id="${id}" x1="10" y1="8" x2="92" y2="94" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="#3C5FCB"/><stop offset=".4" stop-color="#943498"/><stop offset=".72" stop-color="#DA677A"/><stop offset="1" stop-color="#FA9452"/></linearGradient>`;
const disc = (id, size, style) =>
  `<svg viewBox="0 0 100 100" width="${size}" height="${size}" style="position:absolute;${style}"><defs>${grad(id)}</defs><path fill="url(#${id})" fill-rule="evenodd" d="${MARK}"/></svg>`;
const base = (bg, fg) => `
<style>
@font-face{font-family:Anybody;src:url(${pathToFileURL(fonts + '/anybody/files/anybody-latin-standard-normal.woff2')}) format('woff2');font-weight:100 900;font-stretch:50% 150%}
@font-face{font-family:Onest;src:url(${pathToFileURL(fonts + '/onest/files/onest-latin-wght-normal.woff2')}) format('woff2');font-weight:100 900}
*{margin:0;box-sizing:border-box}
body{width:1200px;height:630px;overflow:hidden;position:relative;background:${bg};color:${fg};font-family:Onest}
.lock{position:absolute;left:72px;top:64px;display:flex;align-items:center;gap:14px;font:800 34px Anybody;font-stretch:112%;letter-spacing:-.02em}
h1{position:absolute;left:72px;bottom:72px;width:600px;font:900 72px/0.94 Anybody;font-stretch:125%;letter-spacing:-.03em}
p{position:absolute;left:72px;top:128px;font:500 24px Onest;opacity:.8}
</style>`;
const pages = {
  'og-web': `${base('#FBF7FF', '#1D1026')}${disc('d', 720, 'right:-250px;top:-20px')}
    <div class="lock"><svg viewBox="0 0 100 100" width="48" height="48"><defs>${grad('m')}</defs><path fill="url(#m)" fill-rule="evenodd" d="${MARK}"/></svg>OmniRecord</div>
    <h1>Made by the crowd. Ranked by the fans it is for.</h1>`,
  'og-upload': `${base('#1C0B16', '#FFF1F6')}${disc('d', 680, 'right:-250px;top:-230px;opacity:.9')}
    <div class="lock"><svg viewBox="0 0 100 100" width="48" height="48"><path fill="#FFFFFF" fill-rule="evenodd" d="${MARK}"/></svg>OmniRecord</div>
    <h1>You filmed it. Add your clips.</h1>
    <p style="top:auto;bottom:40px;left:auto;right:72px">Up to 10 clips of 15 seconds, credited to you</p>`,
};
const b = await chromium.launch({ channel: 'chrome' });
const p = await b.newPage({ viewport: { width: 1200, height: 630 } });
for (const [name, html] of Object.entries(pages)) {
  // Load from a file URL so Chrome lets the page read the font files next to it.
  const file = resolve(mkdtempSync(resolve(tmpdir(), 'og-')), `${name}.html`);
  writeFileSync(
    file,
    `<!doctype html><html><head><meta charset="utf-8"></head><body>${html}</body></html>`,
  );
  await p.goto(pathToFileURL(file).href, { waitUntil: 'load' });
  await p.evaluate(async () => {
    await document.fonts.load('900 72px Anybody');
    await document.fonts.load('500 24px Onest');
    await document.fonts.ready;
  });
  await p.waitForTimeout(300);
  await p.screenshot({ path: `design/brand/og/${name}.png` });
  console.log('wrote', name);
}
await b.close();
