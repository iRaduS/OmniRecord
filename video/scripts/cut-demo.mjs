// Cuts the recordings from scripts/record-demo.mjs into one 1920×1080 video, following an edit list
// (demo-edl.json): plain cuts, a short crossfade where the footage jumps between takes, the phone centred on
// the dashboard's background, and the sound of the clips that play on screen. Nothing is added on top.
// Usage: node scripts/cut-demo.mjs [demo-edl.json]
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const ROOT = join(import.meta.dirname, '..');
const edl = JSON.parse(readFileSync(resolve(ROOT, process.argv[2] ?? 'demo-edl.json'), 'utf8'));
const FPS = 30;
const takes = new Map();
const take = (name) => {
  if (!takes.has(name)) takes.set(name, JSON.parse(readFileSync(join(ROOT, 'out', 'demo', name, 'marks.json'), 'utf8')));
  return takes.get(name);
};

/** A time like "fan-sent+6.4" or "start" as seconds on the take's clock. */
function when(name, spec) {
  const m = /^(.+?)([+-]\d+(?:\.\d+)?)?$/.exec(spec);
  const mk = take(name).marks.find((x) => x.name === m[1]);
  if (!mk) throw new Error(`no mark "${m[1]}" in take ${name}`);
  return mk.t + Number(m[2] ?? 0);
}

const inputs = [];
const input = (file, seek = 0, length) => inputs.push(['-ss', seek.toFixed(3), ...(length ? ['-t', length.toFixed(3)] : []), '-i', file]) - 1;

const fade = edl.fadeSeconds;
const filters = [];
let acc = null;
let total = 0;
const placed = new Map();

edl.segments.forEach((s, i) => {
  const t = take(s.take);
  const track = t.tracks[s.track];
  const from = when(s.take, s.from);
  const to = when(s.take, s.to);
  const a = from - track.t0;
  const b = to - track.t0;
  if (a < 0 || b <= a) throw new Error(`segment "${s.name}" is empty or before its track starts`);
  const dur = (b - a) / s.speed;
  const k = input(join(ROOT, 'out', 'demo', s.take, track.file), a, b - a);
  const frame =
    s.track === 'phone'
      ? `scale=-2:1000:flags=lanczos,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=${edl.background}`
      : 'scale=1920:1080:flags=lanczos';
  filters.push(
    `[${k}:v]setpts=(PTS-STARTPTS)/${s.speed},${frame},fps=${FPS},setsar=1,format=yuv420p,settb=AVTB[s${i}]`,
  );
  let start;
  if (!acc) {
    acc = `s${i}`;
    start = 0;
    total = dur;
  } else if (s.fade) {
    start = total - fade;
    filters.push(`[${acc}][s${i}]xfade=transition=fade:duration=${fade}:offset=${start.toFixed(3)}[j${i}]`);
    acc = `j${i}`;
    total += dur - fade;
  } else {
    start = total;
    filters.push(`[${acc}][s${i}]concat=n=2:v=1:a=0[j${i}]`);
    acc = `j${i}`;
    total += dur;
  }
  placed.set(s.name, { start, from, speed: s.speed, take: s.take });
  console.log(`${start.toFixed(1).padStart(6)}  ${s.name} (${dur.toFixed(1)} s)`);
});

const endFade = edl.endFadeSeconds;
filters.push(`[${acc}]fade=t=out:st=${(total - endFade).toFixed(3)}:d=${endFade}[v]`);

const mix = [];
(edl.audio ?? []).forEach((c, i) => {
  const seg = placed.get(c.segment);
  if (!seg) throw new Error(`no segment "${c.segment}" for ${c.file}`);
  const at = seg.start + (when(seg.take, c.at) - seg.from) / seg.speed;
  const len = Math.min(c.seconds, total - at);
  const k = input(resolve(ROOT, c.file), c.from ?? 0, len);
  const ms = Math.round(at * 1000);
  filters.push(
    `[${k}:a]asetpts=PTS-STARTPTS,aresample=48000,` +
      `afade=t=in:d=0.25,afade=t=out:st=${Math.max(0, len - 0.8).toFixed(3)}:d=0.8,volume=${c.volume},adelay=${ms}|${ms}[a${i}]`,
  );
  mix.push(`[a${i}]`);
});
filters.push(`anullsrc=r=48000:cl=stereo,atrim=duration=${total.toFixed(3)}[silence]`);
filters.push(`[silence]${mix.join('')}amix=inputs=${mix.length + 1}:normalize=0:duration=first[a]`);

const out = resolve(ROOT, edl.output);
const args = [
  '-y', '-loglevel', 'error',
  ...inputs.flat(),
  '-filter_complex', filters.join(';'),
  '-map', '[v]', '-map', '[a]',
  '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p', '-r', String(FPS),
  '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', out,
];
console.log(`total ${total.toFixed(1)} s → ${out}`);
const r = spawnSync('ffmpeg', args, { stdio: 'inherit' });
process.exit(r.status ?? 1);
