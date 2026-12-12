import React, { type CSSProperties, type ReactNode } from 'react';
import {
  AbsoluteFill,
  Audio,
  Easing,
  Img,
  Sequence,
  interpolate,
  random,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import { C, MARK_PATH, SUNSET, SUNSET_STOPS, body, discPieces, display, sigilPath } from './brand';
import { MANIFEST } from './timeline';

export const ease = Easing.bezier(0.22, 1, 0.36, 1);
export const easeInOut = Easing.bezier(0.65, 0, 0.35, 1);

/** 0→1 over [start, start+dur] with the house ease. */
export function useProgress(start: number, dur = 18, easing = ease): number {
  const f = useCurrentFrame();
  return interpolate(f, [start, start + dur], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing,
  });
}

export function useSpring(start: number, config: { damping?: number; mass?: number; stiffness?: number } = {}) {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  return spring({ frame: f - start, fps, config: { damping: 16, mass: 0.7, stiffness: 140, ...config } });
}

/** Piecewise interpolation over keyframes [[frame, value], …] with the house ease between each pair. */
export function keys(frame: number, k: Array<[number, number]>, easing = easeInOut): number {
  if (frame <= k[0]![0]) return k[0]![1];
  for (let i = 0; i < k.length - 1; i++) {
    const [f0, v0] = k[i]!;
    const [f1, v1] = k[i + 1]!;
    if (frame <= f1) return interpolate(frame, [f0, f1], [v0, v1], { easing });
  }
  return k[k.length - 1]![1];
}

/* ---------- Grounds ---------- */

export const WineBg: React.FC<{ glow?: number; children?: ReactNode }> = ({ glow = 1, children }) => {
  const f = useCurrentFrame();
  const dx = Math.sin(f / 90) * 60;
  return (
    <AbsoluteFill style={{ backgroundColor: C.wine }}>
      <AbsoluteFill
        style={{
          opacity: 0.55 * glow,
          background: `radial-gradient(900px 700px at ${1500 + dx}px 120px, rgba(148,52,152,.55), transparent 70%),
            radial-gradient(800px 600px at ${300 - dx}px 1000px, rgba(218,103,122,.35), transparent 70%),
            radial-gradient(700px 500px at 1000px 600px, rgba(60,95,203,.18), transparent 70%)`,
        }}
      />
      {children}
    </AbsoluteFill>
  );
};

export const PaperBg: React.FC<{ children?: ReactNode }> = ({ children }) => (
  <AbsoluteFill
    style={{
      background: `radial-gradient(1200px 800px at 85% 0%, #F1E4FF 0%, transparent 60%),
        radial-gradient(900px 700px at 0% 100%, #FCE6EE 0%, transparent 60%), ${C.paper}`,
    }}
  >
    {children}
  </AbsoluteFill>
);

/** A full-bleed still that drifts slowly, darkened for text on top. */
export const PhotoBg: React.FC<{
  src: string;
  dim?: number;
  blur?: number;
  zoom?: [number, number];
  pan?: [number, number];
  style?: CSSProperties;
}> = ({ src, dim = 0.5, blur = 0, zoom = [1.06, 1.16], pan = [0, -30], style }) => {
  const f = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  const t = f / Math.max(1, durationInFrames);
  const s = zoom[0] + (zoom[1] - zoom[0]) * t;
  const x = pan[0] * t;
  const y = pan[1] * t;
  return (
    <AbsoluteFill style={{ overflow: 'hidden', backgroundColor: C.wine, ...style }}>
      <Img
        src={staticFile(src)}
        style={{
          width: '100%',
          height: '100%',
          objectFit: 'cover',
          transform: `translate(${x}px, ${y}px) scale(${s})`,
          filter: blur ? `blur(${blur}px)` : undefined,
        }}
      />
      <AbsoluteFill style={{ backgroundColor: `rgba(28,11,22,${dim})` }} />
    </AbsoluteFill>
  );
};

export const Grain: React.FC<{ opacity?: number }> = ({ opacity = 0.07 }) => {
  const f = useCurrentFrame();
  const ox = Math.floor(random(`gx${Math.floor(f / 2)}`) * 512);
  const oy = Math.floor(random(`gy${Math.floor(f / 2)}`) * 512);
  return (
    <AbsoluteFill
      style={{
        backgroundImage: `url(${staticFile('img/grain.png')})`,
        backgroundPosition: `${ox}px ${oy}px`,
        mixBlendMode: 'overlay',
        opacity,
        pointerEvents: 'none',
      }}
    />
  );
};

export const Vignette: React.FC<{ strength?: number }> = ({ strength = 0.55 }) => (
  <AbsoluteFill
    style={{
      background: `radial-gradient(ellipse at center, transparent 55%, rgba(10,4,8,${strength}) 100%)`,
      pointerEvents: 'none',
    }}
  />
);

/* ---------- Scene entrance: the brand cut ---------- */

const CUT_K = 1080 * Math.tan((22 * Math.PI) / 180);

/**
 * Wraps a scene: it enters by the logo's 112° cut sweeping across (with a sunset seam), a fade or a rise,
 * and fades out at the very end only if asked.
 */
export const Enter: React.FC<{
  kind?: 'cut' | 'fade' | 'rise' | 'none';
  dur?: number;
  children: ReactNode;
}> = ({ kind = 'cut', dur = 16, children }) => {
  const f = useCurrentFrame();
  const p = interpolate(f, [0, dur], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: easeInOut });
  if (kind === 'none' || p >= 1) return <AbsoluteFill>{children}</AbsoluteFill>;
  if (kind === 'fade') return <AbsoluteFill style={{ opacity: p }}>{children}</AbsoluteFill>;
  if (kind === 'rise')
    return (
      <AbsoluteFill style={{ opacity: p, transform: `translateY(${(1 - p) * 60}px) scale(${1.03 - 0.03 * p})` }}>
        {children}
      </AbsoluteFill>
    );
  const x0 = p * (1920 + CUT_K);
  return (
    <AbsoluteFill>
      <AbsoluteFill style={{ clipPath: `polygon(0 0, ${x0}px 0, ${x0 - CUT_K}px 1080px, 0 1080px)` }}>
        {children}
      </AbsoluteFill>
      <div
        style={{
          position: 'absolute',
          top: -100,
          left: x0 - CUT_K / 2 - 14,
          width: 28,
          height: 1280,
          background: SUNSET,
          transform: 'rotate(22deg)',
          transformOrigin: 'center',
          boxShadow: '0 0 60px 20px rgba(218,103,122,.35)',
        }}
      />
    </AbsoluteFill>
  );
};

/* ---------- Brand marks ---------- */

let gid = 0;
const SunsetDefs: React.FC<{ id: string; x1?: number; y1?: number; x2?: number; y2?: number }> = ({
  id,
  x1 = 10,
  y1 = 8,
  x2 = 92,
  y2 = 94,
}) => (
  <defs>
    <linearGradient id={id} x1={x1} y1={y1} x2={x2} y2={y2} gradientUnits="userSpaceOnUse">
      {SUNSET_STOPS.map(([o, c]) => (
        <stop key={o} offset={o} stopColor={c} />
      ))}
    </linearGradient>
  </defs>
);

export const Mark: React.FC<{ size: number; fill?: string; style?: CSSProperties; gap?: number }> = ({
  size,
  fill,
  style,
  gap,
}) => {
  const id = React.useMemo(() => `mk${gid++}`, []);
  return (
    <svg viewBox="0 0 100 100" width={size} height={size} style={{ display: 'block', ...style }}>
      {!fill && <SunsetDefs id={id} />}
      <path fillRule="evenodd" fill={fill ?? `url(#${id})`} d={gap === undefined ? MARK_PATH : discPieces(112, 0.39, gap)} />
    </svg>
  );
};

export const Wordmark: React.FC<{ size: number; color?: string }> = ({ size, color = C.ink }) => (
  <span style={{ ...display(112, 800), fontSize: size, letterSpacing: '-0.02em', color, lineHeight: 1 }}>OmniRecord</span>
);

export const Lockup: React.FC<{ size: number; color?: string; style?: CSSProperties }> = ({ size, color, style }) => (
  <div style={{ display: 'flex', alignItems: 'center', gap: size * 0.45, ...style }}>
    <Mark size={size * 1.15} />
    <Wordmark size={size} color={color} />
  </div>
);

export const Sigil: React.FC<{ k: string; color: string; size: number; style?: CSSProperties }> = ({ k, color, size, style }) => (
  <svg viewBox="0 0 100 100" width={size} height={size} style={{ display: 'block', flex: 'none', ...style }}>
    <path fillRule="evenodd" fill={color} d={sigilPath(k)} />
  </svg>
);

/** The FEO score disc: the gradient disc with the cut, the number set over it. */
export const ScoreDisc: React.FC<{ size: number; value: number }> = ({ size, value }) => {
  const id = React.useMemo(() => `sd${gid++}`, []);
  return (
    <div style={{ position: 'relative', width: size, height: size }}>
      <svg viewBox="0 0 100 100" width={size} height={size} style={{ position: 'absolute', inset: 0 }}>
        <SunsetDefs id={id} />
        <path fillRule="evenodd" fill={`url(#${id})`} d={discPieces(112, 0.39, 0.06)} />
      </svg>
      <div
        style={{
          position: 'absolute',
          inset: 0,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'flex-start',
          paddingLeft: size * 0.1,
          ...display(118, 900),
          fontSize: size * 0.46,
          color: C.white,
          fontVariantNumeric: 'tabular-nums',
        }}
      >
        {Math.round(value)}
      </div>
    </div>
  );
};

/* ---------- Devices ---------- */

/** A laptop with a 16:10 screen. `screenWidth` is the visible screen in px. */
export const Laptop: React.FC<{ screenWidth: number; children: ReactNode; style?: CSSProperties }> = ({
  screenWidth,
  children,
  style,
}) => {
  const sh = (screenWidth * 10) / 16;
  const bezel = Math.round(screenWidth * 0.018);
  const baseW = screenWidth * 1.16;
  return (
    <div style={{ position: 'relative', width: baseW, ...style }}>
      <div
        style={{
          margin: '0 auto',
          width: screenWidth + bezel * 2,
          padding: bezel,
          paddingTop: bezel * 1.4,
          borderRadius: bezel * 1.6,
          background: 'linear-gradient(180deg,#1b1420,#0d0a10)',
          boxShadow: '0 60px 120px -40px rgba(29,16,38,.6), inset 0 0 0 2px #2c2432',
        }}
      >
        <div style={{ width: screenWidth, height: sh, borderRadius: 6, overflow: 'hidden', position: 'relative', background: C.paper }}>
          {children}
        </div>
      </div>
      <div
        style={{
          width: baseW,
          height: screenWidth * 0.032,
          marginTop: -2,
          borderRadius: `2px 2px ${screenWidth * 0.03}px ${screenWidth * 0.03}px`,
          background: 'linear-gradient(180deg,#e9e3ee 0%,#b9b1c2 70%,#8e8698 100%)',
          boxShadow: '0 30px 50px -20px rgba(29,16,38,.5)',
          position: 'relative',
        }}
      >
        <div
          style={{
            position: 'absolute',
            left: '50%',
            top: 0,
            width: screenWidth * 0.16,
            height: screenWidth * 0.011,
            transform: 'translateX(-50%)',
            borderRadius: '0 0 10px 10px',
            background: '#a39bab',
          }}
        />
      </div>
    </div>
  );
};

/** A phone with a 390×844 screen. `width` is the visible screen width in px. */
export const Phone: React.FC<{ width: number; children: ReactNode; style?: CSSProperties }> = ({ width, children, style }) => {
  const h = (width * 844) / 390;
  const bezel = Math.round(width * 0.035);
  const r = width * 0.16;
  return (
    <div
      style={{
        position: 'relative',
        width: width + bezel * 2,
        height: h + bezel * 2,
        padding: bezel,
        borderRadius: r + bezel,
        background: 'linear-gradient(160deg,#2a2230,#0b080d)',
        boxShadow: '0 60px 120px -30px rgba(0,0,0,.65), inset 0 0 0 2px #3a3040',
        ...style,
      }}
    >
      <div style={{ width, height: h, borderRadius: r, overflow: 'hidden', position: 'relative', background: C.wine }}>
        {children}
        <div
          style={{
            position: 'absolute',
            top: width * 0.03,
            left: '50%',
            transform: 'translateX(-50%)',
            width: width * 0.3,
            height: width * 0.085,
            borderRadius: 999,
            background: '#000',
          }}
        />
      </div>
    </div>
  );
};

export type View = { x: number; y: number; w: number };

/**
 * A screenshot inside a device screen, showing the region `view` (in the image's own pixels).
 * `keys` animates between views: [[frame, view], …].
 */
export const ScreenImg: React.FC<{
  src: string;
  imgW: number;
  screenW: number;
  views: Array<[number, View]>;
  style?: CSSProperties;
}> = ({ src, imgW, screenW, views, style }) => {
  const f = useCurrentFrame();
  const x = keys(f, views.map(([k, v]) => [k, v.x]));
  const y = keys(f, views.map(([k, v]) => [k, v.y]));
  const w = keys(f, views.map(([k, v]) => [k, v.w]));
  const scale = screenW / w;
  return (
    <Img
      src={staticFile(src)}
      style={{
        position: 'absolute',
        left: 0,
        top: 0,
        width: imgW * scale,
        maxWidth: 'none',
        transform: `translate(${-x * scale}px, ${-y * scale}px)`,
        ...style,
      }}
    />
  );
};

/** Screens that replace each other like app navigation: each slides in from the right at its frame. */
export const SlideStack: React.FC<{
  items: Array<{ at: number; node: ReactNode }>;
  width: number;
  dur?: number;
  mode?: 'slide' | 'fade';
}> = ({ items, width, dur = 12, mode = 'slide' }) => {
  const f = useCurrentFrame();
  let cur = 0;
  items.forEach((it, i) => {
    if (f >= it.at) cur = i;
  });
  return (
    <AbsoluteFill>
      {items.map((it, i) => {
        if (i < cur - 1 || i > cur) return null;
        const p = interpolate(f, [it.at, it.at + dur], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: easeInOut });
        const next = items[i + 1];
        const pOut = next
          ? interpolate(f, [next.at, next.at + dur], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: easeInOut })
          : 0;
        const style: CSSProperties =
          mode === 'slide'
            ? { transform: `translateX(${i === 0 ? -pOut * width * 0.3 : (1 - p) * width - pOut * width * 0.3}px)`, filter: `brightness(${1 - pOut * 0.4})` }
            : { opacity: i === 0 ? 1 : p };
        return (
          <AbsoluteFill key={i} style={style}>
            {it.node}
          </AbsoluteFill>
        );
      })}
    </AbsoluteFill>
  );
};

/* ---------- Type ---------- */

/** A headline whose words rise in one after another, or each at its own frame. */
export const Words: React.FC<{
  text: string;
  start: number;
  stagger?: number;
  times?: number[];
  style?: CSSProperties;
  wordStyle?: (i: number, w: string) => CSSProperties | undefined;
}> = ({ text, start, stagger = 3, times, style, wordStyle }) => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const words = text.split(' ');
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', columnGap: '0.24em', ...style }}>
      {words.map((w, i) => {
        const t = times?.[i] ?? start + i * stagger;
        const s = spring({ frame: f - t, fps, config: { damping: 18, mass: 0.6, stiffness: 160 } });
        return (
          <span key={i} style={{ display: 'inline-block', overflow: 'hidden', paddingBottom: '0.08em', marginBottom: '-0.08em' }}>
            <span
              style={{
                display: 'inline-block',
                transform: `translateY(${(1 - s) * 105}%)`,
                opacity: s > 0.01 ? 1 : 0,
                ...wordStyle?.(i, w),
              }}
            >
              {w}
            </span>
          </span>
        );
      })}
    </div>
  );
};

export const Kicker: React.FC<{ children: ReactNode; color?: string; style?: CSSProperties }> = ({ children, color = C.rose, style }) => (
  <div style={{ ...body(600), fontSize: 26, letterSpacing: '0.02em', color, ...style }}>{children}</div>
);

export const Chip: React.FC<{ children: ReactNode; bg?: string; fg?: string; style?: CSSProperties; size?: number }> = ({
  children,
  bg = C.white,
  fg = C.ink,
  style,
  size = 24,
}) => (
  <div
    style={{
      display: 'inline-flex',
      alignItems: 'center',
      gap: size * 0.4,
      padding: `${size * 0.42}px ${size * 0.8}px`,
      borderRadius: 999,
      background: bg,
      color: fg,
      ...body(600),
      fontSize: size,
      lineHeight: 1,
      whiteSpace: 'nowrap',
      ...style,
    }}
  >
    {children}
  </div>
);

/* ---------- Pointer ---------- */

export const Cursor: React.FC<{ path: Array<[number, number, number]>; clicks?: number[]; scale?: number }> = ({
  path,
  clicks = [],
  scale = 1,
}) => {
  const f = useCurrentFrame();
  if (f < path[0]![0] - 4) return null;
  const x = keys(f, path.map(([k, px]) => [k, px]));
  const y = keys(f, path.map(([k, , py]) => [k, py]));
  const press = clicks.some((c) => f >= c && f < c + 5);
  return (
    <>
      {clicks.map((c) => {
        const p = interpolate(f, [c, c + 16], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
        if (f < c || p >= 1) return null;
        return (
          <div
            key={c}
            style={{
              position: 'absolute',
              left: x - 40 * p * scale,
              top: y - 40 * p * scale,
              width: 80 * p * scale,
              height: 80 * p * scale,
              borderRadius: '50%',
              border: `${3 * scale}px solid rgba(109,58,232,${1 - p})`,
            }}
          />
        );
      })}
      <svg
        width={36 * scale}
        height={36 * scale}
        viewBox="0 0 24 24"
        style={{ position: 'absolute', left: x - 4 * scale, top: y - 2 * scale, transform: `scale(${press ? 0.86 : 1})`, filter: 'drop-shadow(0 4px 6px rgba(0,0,0,.35))' }}
      >
        <path d="M4 2l15 10.5-6.6 1.2L9.6 21 4 2z" fill="#1D1026" stroke="#fff" strokeWidth={1.6} strokeLinejoin="round" />
      </svg>
    </>
  );
};

/* ---------- Sound ---------- */

/** A sound effect at a frame, if scripts/eleven.mjs sfx has made it. */
export const Sfx: React.FC<{ name: string; at: number; volume?: number }> = ({ name, at, volume = 0.5 }) => {
  const file = MANIFEST.sfx?.[name];
  if (!file) return null;
  return (
    <Sequence from={Math.max(0, Math.round(at))} durationInFrames={150} layout="none">
      <Audio src={staticFile(file)} volume={volume} />
    </Sequence>
  );
};
