// Screen-records an end-to-end walkthrough of the running platform on a real event: the dashboard at
// 1920×1080 and the fan upload page on a phone, each as a constant-frame-rate mp4, plus marks.json with the
// moment of every beat for scripts/cut-demo.mjs. A fan really uploads the given clips through the event's link.
// The pick is staged but never committed: the selection request is blocked and the page leaves inside the undo window.
// Usage: node scripts/record-demo.mjs --event <eventId> [--from <section>] [--take <name>] [--dry] <clip>...
// --dry stops before Send and the pick; --from signs in off camera and starts recording at that section.
import { chromium } from 'playwright-core';
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { performance } from 'node:perf_hooks';

const args = process.argv.slice(2);
const flag = (n) => {
  const i = args.indexOf(n);
  return i >= 0 ? args.splice(i, 2)[1] : undefined;
};
const EVENT = flag('--event');
const DRY = args.includes('--dry') ? (args.splice(args.indexOf('--dry'), 1), true) : false;
const SECTIONS = ['signin', 'members', 'create', 'overview', 'link', 'fan', 'clips', 'personas', 'renders', 'jobs', 'results'];
const FROM = flag('--from') ?? 'signin';
const TAKE = flag('--take') ?? (DRY ? 'dry' : 'take');
if (!SECTIONS.includes(FROM)) throw new Error(`--from is one of ${SECTIONS.join(', ')}`);
const CLIPS = args;
if (!EVENT || (!CLIPS.length && SECTIONS.indexOf(FROM) <= SECTIONS.indexOf('fan')))
  throw new Error('usage: record-demo.mjs --event <eventId> [--from <section>] [--take <name>] [--dry] <clip>...');

const ROOT = join(import.meta.dirname, '..', '..');
const ENV_FILE = process.env.ENV_FILE ?? join(ROOT, '.env');
const env = Object.fromEntries(
  readFileSync(ENV_FILE, 'utf8')
    .split('\n')
    .filter((l) => /^[A-Z0-9_]+=/.test(l))
    .map((l) => [l.slice(0, l.indexOf('=')), l.slice(l.indexOf('=') + 1).replace(/^"|"$/g, '')]),
);
const ADMIN = process.env.ADMIN_URL ?? 'http://localhost:5174';
const OUT = join(import.meta.dirname, '..', 'out', 'demo', TAKE);
mkdirSync(OUT, { recursive: true });

const FPS = 30;
const T0 = performance.now();
const now = () => (performance.now() - T0) / 1000;
const marks = [];
const mark = (name, extra = {}) => {
  marks.push({ name, t: +now().toFixed(3), ...extra });
  console.log(now().toFixed(1).padStart(6), name);
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Streams a page's screencast into an mp4 at a constant frame rate, repeating the last frame while nothing changes. */
class Recorder {
  constructor(page, name, { width, height, quality = 92 }) {
    Object.assign(this, { page, name, width, height, quality, written: 0, last: null });
    this.file = join(OUT, `${name}.mp4`);
  }
  async start() {
    this.ff = spawn('ffmpeg', [
      '-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(FPS), '-i', '-',
      '-vf', `scale=${this.width}:${this.height}:flags=lanczos`, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '12',
      '-pix_fmt', 'yuv420p', this.file,
    ]);
    this.ff.stdin.on('error', () => {});
    this.cdp = await this.page.context().newCDPSession(this.page);
    this.cdp.on('Page.screencastFrame', ({ data, sessionId }) => {
      this.last = Buffer.from(data, 'base64');
      this.cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {});
    });
    this.page.on('framenavigated', (f) => {
      if (f === this.page.mainFrame()) this.cast().catch(() => {});
    });
    await this.cast();
    while (!this.last) await sleep(10);
    this.t0 = now();
    this.timer = setInterval(() => this.pump(), 8);
  }
  cast() {
    return this.cdp.send('Page.startScreencast', {
      format: 'jpeg', quality: this.quality, maxWidth: this.width * 2, maxHeight: this.height * 2, everyNthFrame: 1,
    });
  }
  pump() {
    const due = Math.floor((now() - this.t0) * FPS);
    while (this.written < due) {
      this.ff.stdin.write(this.last);
      this.written++;
    }
  }
  async stop() {
    clearInterval(this.timer);
    this.pump();
    await this.cdp.send('Page.stopScreencast').catch(() => {});
    this.ff.stdin.end();
    await new Promise((r) => this.ff.on('close', r));
    return { file: basename(this.file), t0: this.t0, frames: this.written };
  }
}

/** A drawn pointer (an arrow, or a tap ring on the phone), since a screencast has none. */
const pointer = (mode) => {
  const KEY = '__pointer';
  const pos = JSON.parse(sessionStorage.getItem(KEY) ?? '{"x":-80,"y":-80}');
  const put = (el) => {
    if (!document.documentElement.contains(el)) document.documentElement.appendChild(el);
  };
  const arrow = document.createElement('div');
  arrow.innerHTML =
    '<svg width="30" height="30" viewBox="0 0 24 24"><path d="M4 2l15 10.5-6.6 1.2L9.6 21 4 2z" fill="#1D1026" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
  Object.assign(arrow.style, {
    position: 'fixed', left: '0', top: '0', zIndex: '2147483647', pointerEvents: 'none',
    filter: 'drop-shadow(0 2px 3px rgba(0,0,0,.35))', transition: 'transform 90ms ease-out',
  });
  const place = () => {
    arrow.style.translate = `${pos.x - 5}px ${pos.y - 3}px`;
  };
  const ring = (x, y) => {
    const r = document.createElement('div');
    const size = mode === 'touch' ? 46 : 34;
    Object.assign(r.style, {
      position: 'fixed', left: `${x - size / 2}px`, top: `${y - size / 2}px`, width: `${size}px`, height: `${size}px`,
      borderRadius: '50%', zIndex: '2147483646', pointerEvents: 'none',
      background: mode === 'touch' ? 'rgba(255,255,255,.35)' : 'rgba(109,58,232,.18)',
      border: mode === 'touch' ? '2px solid rgba(255,255,255,.8)' : '2px solid rgba(109,58,232,.7)',
      transition: 'transform 420ms ease-out, opacity 420ms ease-out',
    });
    put(r);
    requestAnimationFrame(() => {
      r.style.transform = 'scale(1.6)';
      r.style.opacity = '0';
    });
    setTimeout(() => r.remove(), 500);
  };
  const ready = () => {
    if (mode === 'arrow') {
      put(arrow);
      place();
    }
  };
  addEventListener('mousemove', (e) => {
    pos.x = e.clientX;
    pos.y = e.clientY;
    sessionStorage.setItem(KEY, JSON.stringify(pos));
    if (mode === 'arrow') {
      put(arrow);
      place();
    }
  }, true);
  addEventListener('mousedown', (e) => {
    ring(e.clientX, e.clientY);
    arrow.style.transform = 'scale(.86)';
  }, true);
  addEventListener('mouseup', () => {
    arrow.style.transform = '';
  }, true);
  if (document.readyState === 'loading') addEventListener('DOMContentLoaded', ready);
  else ready();
};

const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

function actor(page) {
  const at = { x: page.viewportSize().width / 2, y: page.viewportSize().height / 2 };
  const a = {
    async move(x, y, ms = 650) {
      const n = Math.max(6, Math.round(ms / 16));
      const from = { ...at };
      for (let i = 1; i <= n; i++) {
        const e = ease(i / n);
        await page.mouse.move(from.x + (x - from.x) * e, from.y + (y - from.y) * e);
        await sleep(ms / n);
      }
      Object.assign(at, { x, y });
    },
    async box(loc) {
      await loc.waitFor({ state: 'visible', timeout: 20_000 }).catch(async (e) => {
        await page.screenshot({ path: join(OUT, 'failed.png') });
        throw e;
      });
      await loc.evaluate(
        (el, ms) =>
          new Promise((res) => {
            let sp = el.parentElement;
            while (sp && !(/(auto|scroll)/.test(getComputedStyle(sp).overflowY) && sp.scrollHeight > sp.clientHeight)) sp = sp.parentElement;
            const r = el.getBoundingClientRect();
            const box = sp ? sp.getBoundingClientRect() : { top: 0, bottom: innerHeight };
            const top = Math.max(box.top, 0) + 60;
            const bottom = Math.min(box.bottom, innerHeight) - 60;
            if (r.top >= top && r.bottom <= bottom) return res();
            const target = sp ?? document.scrollingElement;
            const s = target.scrollTop;
            const d = r.top < top ? r.top - top : r.bottom - bottom;
            const t0 = performance.now();
            const step = (t) => {
              const p = Math.min(1, (t - t0) / ms);
              target.scrollTop = s + d * (p < 0.5 ? 4 * p * p * p : 1 - (-2 * p + 2) ** 3 / 2);
              if (p < 1) requestAnimationFrame(step);
              else res();
            };
            requestAnimationFrame(step);
          }),
        600,
      );
      const b = await loc.boundingBox();
      if (!b) throw new Error('no box');
      return b;
    },
    async to(loc, { dx = 0, dy = 0, ms } = {}) {
      const b = await a.box(loc);
      await a.move(b.x + b.width / 2 + dx, b.y + b.height / 2 + dy, ms);
    },
    async click(loc, opts = {}) {
      await a.to(loc, opts);
      await sleep(opts.settle ?? 160);
      await page.mouse.down();
      await sleep(70);
      await page.mouse.up();
    },
    async type(loc, text, delay = 42) {
      await a.click(loc);
      await sleep(120);
      await page.keyboard.type(text, { delay });
    },
    async scrollTo(y, ms = 1200) {
      await page.evaluate(
        ([y, ms]) =>
          new Promise((res) => {
            const s = scrollY;
            const d = Math.max(0, Math.min(y, document.documentElement.scrollHeight - innerHeight)) - s;
            const t0 = performance.now();
            const step = (t) => {
              const p = Math.min(1, (t - t0) / ms);
              const e = p < 0.5 ? 4 * p * p * p : 1 - (-2 * p + 2) ** 3 / 2;
              scrollTo(0, s + d * e);
              if (p < 1) requestAnimationFrame(step);
              else res();
            };
            requestAnimationFrame(step);
          }),
        [y, ms],
      );
    },
    async scrollToEl(loc, offset = 90, ms) {
      const y = await loc.evaluate((el) => el.getBoundingClientRect().top + scrollY);
      await a.scrollTo(y - offset, ms);
    },
  };
  return a;
}

const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--autoplay-policy=no-user-gesture-required', '--hide-scrollbars'],
});
const desk = await browser.newContext({
  viewport: { width: 1440, height: 810 },
  deviceScaleFactor: 4 / 3,
  colorScheme: 'light',
});
await desk.addInitScript(pointer, 'arrow');
await desk.addInitScript(() => localStorage.setItem('omni-theme', 'light'));
await desk.route('**/selection', (r) => (r.request().method() === 'POST' ? r.abort() : r.continue()));
const phoneCtx = await browser.newContext({
  viewport: { width: 390, height: 844 },
  deviceScaleFactor: 3,
  isMobile: true,
  hasTouch: true,
  colorScheme: 'dark',
});
await phoneCtx.addInitScript(pointer, 'touch');

const page = await desk.newPage();
const A = actor(page);
const rec = new Recorder(page, 'desktop', { width: 1920, height: 1080 });
const tab = (name) => page.getByRole('link', { name, exact: true });
const card = page.locator(`a[href$="/events/${EVENT}"]`).first();
const runs = (name) => SECTIONS.indexOf(name) >= SECTIONS.indexOf(FROM);
let ORG, LINK, prec, phoneTrack, deskTrack;
let toastSeen = false;

async function signIn(onCamera) {
  if (!onCamera) {
    await page.getByLabel('Email').fill(env.SEED_DEMO_EMAIL);
    await page.getByLabel('Password').fill(env.SEED_DEMO_PASSWORD);
    await page.getByRole('button', { name: /^sign in$/i }).click();
  } else {
    await A.type(page.getByLabel('Email'), env.SEED_DEMO_EMAIL, 38);
    await A.click(page.getByLabel('Password'));
    await page.keyboard.type(env.SEED_DEMO_PASSWORD, { delay: 30 });
    await sleep(300);
    await A.click(page.getByRole('button', { name: /^sign in$/i }));
  }
  await page.waitForURL(/\/o\/[^/]+$/);
  ORG = page.url().match(/\/o\/([^/]+)/)[1];
  await card.waitFor();
}

const steps = {
  async signin() {
    await signIn(true);
    mark('events');
    await sleep(1500);
    await A.to(page.getByRole('button', { name: /create event/i }).first(), { ms: 900 });
    await A.to(card, { dy: -60, ms: 900 });
    await sleep(900);
  },

  async members() {
    await A.click(page.getByRole('button', { name: /OmniRecord Demo/ }).first());
    await sleep(500);
    await A.click(page.getByRole('menuitem', { name: 'Members' }));
    await page.waitForURL(/\/members$/);
    await sleep(1300);
    await A.type(page.getByLabel('Email'), 'label.manager@example.com', 34);
    await sleep(700);
    await A.to(page.getByRole('button', { name: /^invite$/i }));
    await sleep(1100);
    await A.click(page.getByRole('link', { name: 'OmniRecord, all events' }));
    await card.waitFor();
    await sleep(600);
  },

  // A new event: the form, left unsent.
  async create() {
    await A.click(page.getByRole('button', { name: /create event/i }).first());
    const dialog = page.getByRole('dialog');
    await dialog.waitFor();
    await sleep(700);
    await A.type(dialog.getByLabel('Artist', { exact: true }), 'Killa Fonic');
    await A.type(dialog.getByLabel('Event name', { exact: true }), 'Ceva Event Smecher');
    await A.type(dialog.getByLabel('Venue', { exact: true }), 'Nibiru');
    await A.type(dialog.getByLabel('City', { exact: true }), 'Constanta');
    const when = dialog.getByLabel('Date and start time');
    await A.to(when);
    await when.fill('2026-12-13T22:00');
    await sleep(300);
    await A.type(dialog.getByLabel(/youtube/i), 'https://www.youtube.com/@killafonicofficial', 22);
    await A.type(dialog.getByLabel(/instagram/i), 'https://www.instagram.com/killafonic/', 22);
    await sleep(500);
    await A.to(dialog.getByRole('button', { name: 'Create event' }));
    mark('create-filled');
    await sleep(1200);
    await A.click(dialog.getByRole('button', { name: 'Cancel' }));
    await dialog.waitFor({ state: 'detached' });
    mark('create-closed');
    await sleep(500);
  },

  async overview() {
    await A.click(card, { dy: -60 });
    await page.waitForURL(new RegExp(`/events/${EVENT}$`));
    await sleep(1600);
    await A.to(page.getByText('Artist and songs: done', { exact: true }).first(), { ms: 800 });
    await sleep(900);
    await A.to(page.getByText('Upload link live: done', { exact: true }).first(), { ms: 700 });
    await sleep(700);
    await A.to(page.getByText('Personas ready: done', { exact: true }).first(), { ms: 600 });
    await sleep(600);
    await A.scrollTo(260, 900);
    await A.to(page.getByRole('button', { name: /generate/i }), { ms: 800 });
    await sleep(1500);
    await A.scrollTo(0, 800);
  },

  async link() {
    await A.click(tab('Upload link'));
    const linkText = page.getByText(/\/u\/[A-Za-z0-9]{10,}/).first();
    await linkText.waitFor();
    LINK = 'http://' + (await linkText.innerText()).trim().replace(/^https?:\/\//, '');
    await sleep(1200);
    const lb = await A.box(linkText);
    await A.move(lb.x - 200, lb.y + 60, 800);
    await sleep(500);
    await A.click(page.getByRole('button', { name: /copy link/i }));
    await sleep(1800);
    await A.to(page.getByRole('button', { name: /download png/i }), { ms: 600 });
    await sleep(900);
    // Back on the overview while the fan uploads: its counters and a toast update live.
    await A.click(tab('Overview'));
    await page.getByText('Ready clips', { exact: true }).waitFor();
    mark('overview-wait');
    await A.move(1180, 470, 700);
  },

  async fan() {
    const phone = await phoneCtx.newPage();
    const P = actor(phone);
    prec = new Recorder(phone, 'phone', { width: 498, height: 1078 });
    await phone.goto(LINK, { waitUntil: 'networkidle' });
    await prec.start();
    mark('fan-start');
    await sleep(2200);
    await P.click(phone.getByRole('button', { name: 'Add your clips' }), { ms: 500 });
    await phone.locator('#n0').waitFor();
    await sleep(800);
    await P.type(phone.locator('#n0'), 'Andrei Pavel', 55);
    await P.type(phone.locator('#e0'), 'andrei.pavel@example.com', 40);
    await sleep(400);
    await P.click(phone.getByRole('button', { name: 'Add a friend' }));
    await phone.locator('#n1').waitFor();
    await P.type(phone.locator('#n1'), 'Maria Enache', 55);
    await P.type(phone.locator('#e1'), 'maria.enache@example.com', 40);
    await sleep(600);
    await P.click(phone.getByRole('button', { name: 'Continue' }));
    mark('fan-consent');
    await phone.locator('#consent').waitFor();
    await sleep(1800);
    await P.click(phone.locator('#consent'));
    await sleep(700);
    await P.click(phone.getByRole('button', { name: 'I agree' }));
    mark('fan-pick');
    await sleep(1300);
    const chooser = phone.waitForEvent('filechooser');
    await P.click(phone.getByRole('button', { name: 'Choose clips' }));
    await (await chooser).setFiles(CLIPS);
    await sleep(3200);
    const send = phone.getByRole('button', { name: /^Send \d+ clips?$/ });
    await P.to(send);
    await sleep(600);
    if (DRY) {
      mark('fan-dry-stop');
      await sleep(1500);
    } else {
      await P.click(send);
      mark('fan-sent');
      const allIn = phone.getByText(/^\d+ clips? (is|are) in$/).first();
      await phone.getByText('In. Thank you!').first().or(allIn).first().waitFor({ timeout: 120_000 });
      mark('fan-first-in');
      if (await allIn.waitFor({ timeout: 30_000 }).then(() => true, () => false)) {
        mark('fan-in');
        await sleep(2400);
        await P.click(phone.getByRole('button', { name: 'Done' }));
        await phone.getByText(/You filmed .+\./).last().waitFor();
        mark('fan-done');
        await sleep(3500);
      }
    }
    phoneTrack = await prec.stop();
    await phone.close();
    mark('fan-end');
  },

  async clips() {
    const toast = page.locator('[data-sonner-toast]').filter({ hasText: /new clips? for/ }).first();
    if (!DRY && runs('fan') && FROM !== 'clips') {
      toastSeen = await toast.waitFor({ timeout: 90_000 }).then(() => true, () => false);
      mark(toastSeen ? 'clips-toast' : 'clips-toast-missing');
      await sleep(2400);
    }
    if (toastSeen) await A.click(toast.getByRole('button', { name: 'View' }));
    else await A.click(tab('Clips'));
    await page.waitForURL(/\/clips$/);
    await page.getByText('Ready', { exact: true }).first().waitFor();
    await sleep(1200);
    await A.scrollTo(99999, 3800);
    mark('clips-bottom');
    const shown = Number((await page.getByText(/^\d+ shown$/).first().innerText()).split(' ')[0]);
    for (let i = 0; i < 180 && (await page.getByText('Ready', { exact: true }).count()) < shown + 1; i++) await sleep(500);
    mark('clips-ready');
    await sleep(1200);
    const plays = page.getByRole('button', { name: /^Play / });
    await A.click(plays.last());
    const video = page.locator('[role="dialog"] video');
    await video.waitFor();
    await video.evaluate(
      (v) => new Promise((r) => (v.readyState > 2 && !v.paused ? r() : v.addEventListener('playing', () => r(), { once: true }))),
    );
    mark('clip-playing');
    await sleep(4500);
    await page.keyboard.press('Escape');
    await sleep(600);
    await A.scrollTo(0, 1000);
  },

  async personas() {
    await A.click(tab('Personas'));
    await page.getByText('The fan base', { exact: true }).first().waitFor();
    await sleep(2200);
    await A.to(page.getByText(/people read, out of/).first(), { ms: 700 });
    await sleep(1200);
    await A.to(page.getByText('Most viewed of the posts we read', { exact: true }).first(), { ms: 700 });
    await sleep(1000);
    await A.scrollToEl(page.getByRole('heading', { name: 'Personas', exact: true }), 40, 1500);
    await sleep(1400);
    await A.to(page.getByText(/^Community Fan$/).first(), { ms: 700 });
    await sleep(900);
    await A.to(page.getByText(/^Hooks that work$/).first(), { dx: 40, ms: 700 });
    await sleep(900);
    await A.to(page.getByRole('slider').first(), { ms: 700 });
    await sleep(1200);
    await A.scrollTo((await page.evaluate(() => scrollY)) + 560, 1500);
    await sleep(1400);
    await A.scrollTo(0, 1100);
  },

  // OmniMix-1 and the Swarm.
  async renders() {
    await A.click(tab('Renders'));
    await page.getByText('Clips snapshot: done', { exact: true }).first().waitFor();
    await sleep(1800);
    await A.to(page.getByText('OmniMix-1 cutting candidates: done', { exact: true }).first(), { ms: 700 });
    await sleep(900);
    await A.to(page.getByText('The Swarm: done', { exact: true }).first(), { ms: 700 });
    await sleep(900);
    await A.to(page.getByText(/^Latest verdict$/).first(), { dx: 260, dy: 30, ms: 800 });
    await sleep(1500);
    await A.scrollToEl(page.getByText('Verdicts as they land', { exact: true }).first(), 60, 1600);
    await sleep(2200);
    await A.scrollTo(0, 1100);
  },

  async jobs() {
    await A.click(tab('Jobs'));
    await sleep(1600);
    await A.scrollTo(700, 1800);
    await sleep(900);
    await A.scrollTo(0, 900);
  },

  async results() {
    await A.click(tab('Results'));
    const pick = page.getByRole('button', { name: /^Pick Video/ }).first();
    await pick.waitFor();
    await sleep(1500);
    await A.scrollTo(300, 1100);
    await sleep(500);
    await A.to(page.getByText('FEO score', { exact: true }).first(), { ms: 700 });
    await sleep(1200);
    await A.to(page.getByText('Predicted retention', { exact: true }).first(), { dx: 60, dy: 90, ms: 700 });
    await sleep(1300);
    await A.to(page.getByText(/^Editor's notes/).first(), { dx: 120, ms: 700 });
    await sleep(1600);
    await A.to(page.getByText('What the personas rate', { exact: true }).first(), { dy: 160, ms: 800 });
    await sleep(1100);
    await A.to(page.getByRole('button', { name: /^Pick Video A$/ }), { dy: -240, ms: 800 });
    await sleep(1000);
    await A.scrollToEl(page.getByRole('heading', { name: /^What they said about Video/ }).first(), 70, 1500);
    mark('results-said');
    await sleep(2600);
    await A.scrollToEl(page.getByText('Persona scores', { exact: true }).first(), 70, 1300);
    await sleep(2000);
    await A.scrollToEl(pick, 420, 1400);
    await sleep(600);
    if (DRY) {
      await A.to(pick);
      mark('pick-dry-stop');
      await sleep(1500);
      return;
    }
    // Inside the 6 s undo window: the pick is staged, and leaving for the video means it is never sent.
    await A.click(pick);
    mark('picked');
    await A.scrollTo(0, 900);
    const dl = page.getByRole('button', { name: 'Download video' });
    await A.to(dl, { ms: 700 });
    await sleep(1000);
    await A.click(dl);
    await page.waitForURL(/\.mp4/, { timeout: 15_000 });
    const video = page.locator('video');
    await video.waitFor();
    const at = await video.evaluate(
      (v) => new Promise((r) => (!v.paused && v.currentTime > 0 ? r(v.currentTime) : v.addEventListener('playing', () => r(v.currentTime), { once: true }))),
    );
    mark('video-playing', { at });
    await sleep(14_000);
  },
};

try {
  await page.goto(`${ADMIN}/login`, { waitUntil: 'networkidle' });
  if (FROM !== 'signin') {
    await signIn(false);
    if (SECTIONS.indexOf(FROM) > SECTIONS.indexOf('overview')) {
      await page.goto(`${ADMIN}/o/${ORG}/events/${EVENT}`);
      await page.getByText('Ready clips', { exact: true }).waitFor();
    }
    await sleep(1500);
  }
  await page.mouse.move(1100, 600);
  await rec.start();
  mark('start');
  await sleep(1200);
  for (const name of SECTIONS.slice(SECTIONS.indexOf(FROM))) {
    mark(name);
    await steps[name]();
  }
  mark('end');
} catch (e) {
  mark('failed', { error: String(e).slice(0, 300) });
  console.error(e);
  process.exitCode = 1;
} finally {
  if (prec && !phoneTrack) phoneTrack = await prec.stop().catch(() => undefined);
  deskTrack = await rec.stop().catch(() => undefined);
  await browser.close();
}
writeFileSync(
  join(OUT, 'marks.json'),
  JSON.stringify({ fps: FPS, event: EVENT, org: ORG, from: FROM, tracks: { desktop: deskTrack, phone: phoneTrack }, marks }, null, 2),
);
console.log('saved', OUT);
