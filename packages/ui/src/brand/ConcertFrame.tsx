import { useId, useMemo } from 'react';
import { fmt } from './geometry';

/** mulberry32: a tiny seeded RNG, so a frame looks the same on every render. */
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const HUE_SETS = [
  ['#943498', '#3C5FCB', '#DA677A'],
  ['#3C5FCB', '#943498', '#FA9452'],
  ['#DA677A', '#943498', '#3C5FCB'],
  ['#943498', '#DA677A', '#FA9452'],
  ['#3C5FCB', '#DA677A', '#943498'],
] as const;

/**
 * A drawn concert frame (scene_svg in design/reference/encore_geometry.py): stage glow, light beams,
 * an anonymous artist silhouette, a crowd and raised phones. A stand-in until real demo footage exists.
 * Decorative: aria-hidden. Colours are the sunset stops, fixed for this artwork.
 */
export function ConcertFrame({
  seed,
  w = 320,
  h = 520,
  hues,
  artist = true,
  phones = 3,
  className,
}: {
  seed: number;
  w?: number;
  h?: number;
  hues?: readonly [string, string, string];
  artist?: boolean;
  phones?: number;
  className?: string;
}) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '');
  const [h1, h2, h3] = hues ?? HUE_SETS[seed % HUE_SETS.length]!;
  const scene = useMemo(() => {
    const r = rng(seed * 9973 + 17);
    const u = (a: number, b: number) => a + (b - a) * r();
    const pick = <T,>(xs: readonly T[]) => xs[Math.floor(r() * xs.length)]!;
    const sy = h * u(0.4, 0.52);
    const glow = { cx: w * u(0.38, 0.62), cy: sy, rx: w * 0.55, ry: h * 0.16 };
    const beams = Array.from({ length: 3 + Math.floor(r() * 3) }, () => {
      const ox = w * u(0.1, 0.9);
      const spread = w * u(0.1, 0.22);
      const tilt = w * u(-0.35, 0.35);
      return {
        points: `${fmt(ox)},-5 ${fmt(ox + tilt - spread)},${fmt(sy + h * 0.1)} ${fmt(ox + tilt + spread)},${fmt(sy + h * 0.1)}`,
        lamp: { cx: ox, color: pick([h2, h3, '#FFFFFF']) },
        opacity: u(0.25, 0.5),
      };
    });
    const ax = w * u(0.42, 0.58);
    const s = h * 0.075;
    const base = h * 0.8;
    const heads: { x: number; y: number; r: number }[] = [];
    for (let x = -10; x < w + 10;) {
      const rr = u(h * 0.032, h * 0.05);
      heads.push({ x, y: base + u(-h * 0.03, h * 0.03), r: rr });
      x += rr * u(1.7, 2.3);
    }
    const ph = Array.from({ length: phones }, () => {
      const px = w * u(0.1, 0.9);
      const py = base - h * u(0.08, 0.16);
      return { px, py, pw: w * 0.07, lean: u(-8, 8) };
    });
    return { sy, glow, beams, ax, s, base, heads, ph };
  }, [seed, w, h, h2, h3, phones]);
  const { sy, glow, beams, ax, s, base, heads, ph } = scene;

  return (
    <svg
      aria-hidden
      viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio="xMidYMid slice"
      className={className}
      width="100%"
      height="100%"
    >
      <defs>
        <linearGradient id={`${uid}bg`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#07040D" />
          <stop offset="0.62" stopColor={h1} stopOpacity={0.55} />
          <stop offset="1" stopColor="#07040D" />
        </linearGradient>
        <radialGradient id={`${uid}glow`} cx="0.5" cy="0.5" r="0.5">
          <stop offset="0" stopColor={h3} stopOpacity={0.95} />
          <stop offset="1" stopColor={h3} stopOpacity={0} />
        </radialGradient>
        <linearGradient id={`${uid}beam`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#FFFFFF" stopOpacity={0.55} />
          <stop offset="1" stopColor="#FFFFFF" stopOpacity={0} />
        </linearGradient>
      </defs>
      <rect width={w} height={h} fill={`url(#${uid}bg)`} />
      <ellipse cx={glow.cx} cy={glow.cy} rx={glow.rx} ry={glow.ry} fill={`url(#${uid}glow)`} />
      {beams.map((b, i) => (
        <g key={i}>
          <polygon points={b.points} fill={`url(#${uid}beam)`} opacity={b.opacity} />
          <circle cx={b.lamp.cx} cy={2} r={w * 0.018} fill={b.lamp.color} />
        </g>
      ))}
      {artist && (
        <g fill="#05030A" opacity={0.92}>
          <circle cx={ax} cy={sy - s * 1.9} r={s * 0.32} />
          <path
            d={`M${fmt(ax - s * 0.45)} ${fmt(sy + s * 0.6)} L${fmt(ax - s * 0.35)} ${fmt(sy - s * 1.45)} Q${fmt(ax)} ${fmt(sy - s * 1.7)} ${fmt(ax + s * 0.35)} ${fmt(sy - s * 1.45)} L${fmt(ax + s * 0.45)} ${fmt(sy + s * 0.6)} Z`}
          />
          <path
            d={`M${fmt(ax + s * 0.3)} ${fmt(sy - s * 1.3)} L${fmt(ax + s * 0.95)} ${fmt(sy - s * 2.4)}`}
            stroke="#05030A"
            strokeWidth={s * 0.16}
            strokeLinecap="round"
          />
        </g>
      )}
      <g fill="#030208">
        {heads.map((hd, i) => (
          <g key={i}>
            <circle cx={hd.x} cy={hd.y} r={hd.r} />
            <rect
              x={hd.x - hd.r * 1.5}
              y={hd.y + hd.r * 0.6}
              width={hd.r * 3}
              height={h}
              rx={hd.r}
            />
          </g>
        ))}
      </g>
      {ph.map((p, i) => (
        <g key={i}>
          <line
            x1={p.px}
            y1={p.py + p.pw * 1.6}
            x2={p.px + p.lean}
            y2={base + 6}
            stroke="#030208"
            strokeWidth={p.pw * 0.45}
            strokeLinecap="round"
          />
          <rect
            x={p.px - p.pw / 2}
            y={p.py}
            width={p.pw}
            height={p.pw * 1.7}
            rx={p.pw * 0.18}
            fill="#030208"
          />
          <rect
            x={p.px - p.pw * 0.4}
            y={p.py + p.pw * 0.12}
            width={p.pw * 0.8}
            height={p.pw * 1.46}
            rx={p.pw * 0.1}
            fill={h3}
            opacity={0.9}
          />
        </g>
      ))}
    </svg>
  );
}
