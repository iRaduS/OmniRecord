// Renders preview stills of every scene (or the ones named) at a few points, for review.
// Usage: node scripts/stills.mjs [sceneId…] [--at=0.3,0.6,0.9] [--scale=0.5]
import { bundle } from '@remotion/bundler';
import { renderStill, selectComposition, getCompositions } from '@remotion/renderer';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

const ROOT = join(import.meta.dirname, '..');
const OUT = join(ROOT, 'out', 'stills');
mkdirSync(OUT, { recursive: true });
const args = process.argv.slice(2);
const opt = (k, d) => args.find((a) => a.startsWith(`--${k}=`))?.split('=')[1] ?? d;
const fractions = opt('at', '0.35,0.65,0.92').split(',').map(Number);
const scale = Number(opt('scale', '0.5'));
const only = args.filter((a) => !a.startsWith('--'));

const serveUrl = await bundle({ entryPoint: join(ROOT, 'src', 'index.ts') });
const comps = (await getCompositions(serveUrl)).filter((c) => c.id.startsWith('scene-'));
for (const c of comps) {
  const id = c.id.slice(6);
  if (only.length && !only.includes(id)) continue;
  const composition = await selectComposition({ serveUrl, id: c.id, inputProps: c.defaultProps });
  for (const fr of fractions) {
    const frame = Math.min(c.durationInFrames - 1, Math.round(c.durationInFrames * fr));
    const output = join(OUT, `${id}-${String(frame).padStart(4, '0')}.png`);
    await renderStill({ serveUrl, composition, frame, output, scale, inputProps: c.defaultProps });
    console.log('still', id, frame);
  }
}
