// Scenes 1–3: the comments under every post, what comes back, and OmniRecord.
import React from 'react';
import { AbsoluteFill, Img, interpolate, staticFile, useCurrentFrame } from 'remotion';
import { C, body, display, gradientText } from '../brand';
import { Grain, Kicker, Lockup, Mark, PaperBg, PhotoBg, Sfx, Vignette, WineBg, Words, ease, keys, useProgress, useSpring } from '../kit';
import { at, timesFrom } from '../timeline';

/* ---------- 1. Open: "Send us your videos." ---------- */

const COMMENTS = [
  { who: 'SA', name: 'selene.arcade', text: 'send us your videos from last night!!', x: 150, y: 120, r: -2.5, artist: true },
  { who: 'AP', name: 'andreea.p', text: 'where do I send my clip? DMs?', x: 1130, y: 190, r: 2 },
  { who: 'RS', name: 'radu_s', text: 'my video is 4 minutes, is that ok', x: 200, y: 800, r: 1.5 },
  { who: 'IT', name: 'ioana.t', text: 'can you post the one from the front row', x: 1040, y: 820, r: -2 },
];

const Bubble: React.FC<{ c: (typeof COMMENTS)[number]; start: number; dim: number }> = ({ c, start, dim }) => {
  const s = useSpring(start, { damping: 13, stiffness: 170 });
  return (
    <div
      style={{
        position: 'absolute',
        left: c.x,
        top: c.y,
        display: 'flex',
        alignItems: 'center',
        gap: 20,
        padding: '22px 30px 22px 22px',
        borderRadius: 34,
        background: c.artist ? 'rgba(255,241,246,.97)' : 'rgba(43,20,36,.9)',
        color: c.artist ? C.ink : C.blush,
        boxShadow: '0 30px 60px -20px rgba(0,0,0,.55)',
        border: c.artist ? 'none' : '1.5px solid rgba(255,241,246,.16)',
        transform: `translateY(${(1 - s) * 40}px) scale(${(0.7 + 0.3 * s) * (1 - dim * 0.08)}) rotate(${c.r}deg)`,
        opacity: Math.min(1, s * 1.4) * (1 - dim * 0.6),
        filter: dim ? `blur(${dim * 3}px)` : undefined,
      }}
    >
      <div
        style={{
          width: 60,
          height: 60,
          borderRadius: '50%',
          flex: 'none',
          display: 'grid',
          placeItems: 'center',
          background: c.artist ? 'linear-gradient(135deg,#943498,#FA9452)' : C.wine4,
          color: C.white,
          ...body(700),
          fontSize: 22,
        }}
      >
        {c.who}
      </div>
      <div>
        <div style={{ ...body(700), fontSize: 22, opacity: 0.7 }}>{c.name}</div>
        <div style={{ ...body(500), fontSize: 32, marginTop: 2 }}>{c.text}</div>
      </div>
    </div>
  );
};

export const Open: React.FC = () => {
  const f = useCurrentFrame();
  const tQuote = at('open', 'send us');
  const dim = interpolate(f, [tQuote - 4, tQuote + 10], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const quote = useSpring(tQuote, { damping: 14, stiffness: 120 });
  const fadeIn = interpolate(f, [0, 18], [0, 1], { extrapolateRight: 'clamp' });
  const kick = useProgress(6, 16);
  const starts = [22, 40, 58, 74];
  return (
    <AbsoluteFill style={{ opacity: fadeIn }}>
      <PhotoBg src="footage/after-show.png" dim={0.5} blur={2} zoom={[1.04, 1.14]} />
      <Vignette strength={0.7} />
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          top: 470,
          textAlign: 'center',
          ...body(600),
          fontSize: 34,
          color: C.blushSoft,
          opacity: kick * (1 - dim),
          transform: `translateY(${(1 - kick) * 20}px)`,
        }}
      >
        After every concert…
      </div>
      {COMMENTS.map((c, i) => (
        <Bubble key={c.name} c={c} start={starts[i]!} dim={dim} />
      ))}
      <AbsoluteFill style={{ justifyContent: 'center', alignItems: 'center' }}>
        <div
          style={{
            ...display(125, 900),
            fontSize: 168,
            color: C.blush,
            textAlign: 'center',
            opacity: quote,
            transform: `scale(${0.86 + 0.14 * quote})`,
            letterSpacing: `${-0.06 + 0.03 * quote}em`,
            textShadow: '0 20px 80px rgba(0,0,0,.6)',
          }}
        >
          “Send us your <span style={gradientText}>videos.</span>”
        </div>
      </AbsoluteFill>
      {starts.map((s) => (
        <Sfx key={s} name="ping" at={s} volume={0.35} />
      ))}
      <Sfx name="whoosh" at={tQuote - 6} volume={0.4} />
    </AbsoluteFill>
  );
};

/* ---------- 2. Problem: what comes back ---------- */

const LINES = ['Clips in the DMs.', 'Random quality.', 'No consent.', 'No idea which edit works.'];
const DM_ROWS = [
  ['MR', 'mihai.r', 'fan-2'],
  ['AP', 'andreea.p', 'fan-5'],
  ['DS', 'dan_s', 'clip-3'],
  ['IT', 'ioana.t', 'fan-6'],
  ['VL', 'vlad.l', 'clip-7'],
  ['CM', 'cristina.m', 'fan-1'],
  ['EN', 'elena.n', 'clip-5'],
  ['RS', 'radu_s', 'fan-3'],
  ['TT', 'tudor.t', 'clip-9'],
  ['LL', 'laura.l', 'fan-4'],
  ['BR', 'bogdan.r', 'clip-2'],
  ['SF', 'sofia.f', 'clip-8'],
];
const src = (k: string) => (k.startsWith('fan') ? `footage/${k}.png` : `img/${k}.webp`);

const DmPanel: React.FC<{ start: number; out: number }> = ({ start, out }) => {
  const f = useCurrentFrame();
  const s = useSpring(start, { damping: 18 });
  const scroll = Math.max(0, f - start) * 3.2;
  const count = Math.min(47, Math.floor(3 + Math.max(0, f - start) * 0.55));
  const o = interpolate(f, [out, out + 14], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  return (
    <div
      style={{
        position: 'absolute',
        left: 1060,
        top: 110,
        width: 700,
        height: 860,
        borderRadius: 44,
        background: C.wine2,
        border: '1.5px solid rgba(255,241,246,.12)',
        overflow: 'hidden',
        transform: `translateX(${(1 - s) * 200}px) scale(${1 - (1 - o) * 0.1})`,
        opacity: s * o,
        boxShadow: '0 50px 100px -30px rgba(0,0,0,.6)',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '34px 36px 20px' }}>
        <div style={{ ...display(110, 800), fontSize: 40, color: C.blush }}>Messages</div>
        <div style={{ ...body(700), fontSize: 24, color: C.wine, background: C.danger, borderRadius: 999, padding: '6px 16px' }}>
          {count} new
        </div>
      </div>
      <div style={{ position: 'relative', height: 760, overflow: 'hidden', maskImage: 'linear-gradient(180deg, transparent 0, #000 40px)', WebkitMaskImage: 'linear-gradient(180deg, transparent 0, #000 40px)' }}>
      <div style={{ transform: `translateY(${-scroll}px)` }}>
        {[...DM_ROWS, ...DM_ROWS].map(([who, name, img], i) => (
          <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 20, padding: '16px 36px' }}>
            <div style={{ width: 64, height: 64, borderRadius: '50%', background: C.wine4, display: 'grid', placeItems: 'center', color: C.blush, ...body(700), fontSize: 22 }}>
              {who}
            </div>
            <div style={{ flex: 1 }}>
              <div style={{ ...body(700), fontSize: 26, color: C.blush }}>{name}</div>
              <div style={{ ...body(450), fontSize: 22, color: C.blushSoft }}>sent a video · {(i * 7) % 59 + 1}m</div>
            </div>
            <Img src={staticFile(src(img!))} style={{ width: 62, height: 96, objectFit: 'cover', borderRadius: 12 }} />
          </div>
        ))}
      </div>
      </div>
    </div>
  );
};

const PILE = [
  { img: 'footage/fan-3.png', chip: '4:12', x: 1050, y: 140, r: -8, blur: 0, w: 300 },
  { img: 'footage/crowd-phones.png', chip: 'sideways', x: 1380, y: 120, r: 7, blur: 0, w: 340, land: true },
  { img: 'footage/fan-4.png', chip: 'back of a head', x: 1180, y: 520, r: 4, blur: 0, w: 290 },
  { img: 'footage/fan-2.png', chip: 'blurry', x: 1500, y: 520, r: -5, blur: 7, w: 280 },
];

const Pile: React.FC<{ start: number; stamp: number; out: number }> = ({ start, stamp, out }) => {
  const f = useCurrentFrame();
  const o = interpolate(f, [out, out + 12], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const st = useSpring(stamp, { damping: 11, stiffness: 220 });
  return (
    <AbsoluteFill style={{ opacity: o }}>
      {PILE.map((p, i) => (
        <PileCard key={i} p={p} start={start + i * 5} />
      ))}
      {f >= stamp && (
        <div
          style={{
            position: 'absolute',
            left: 1010,
            top: 430,
            padding: '22px 36px',
            border: `8px solid ${C.danger}`,
            borderRadius: 24,
            color: C.danger,
            ...display(115, 900),
            fontSize: 62,
            background: 'rgba(28,11,22,.82)',
            transform: `rotate(-9deg) scale(${2 - st})`,
            opacity: Math.min(1, st * 2),
            whiteSpace: 'nowrap',
          }}
        >
          Consent: ?
        </div>
      )}
    </AbsoluteFill>
  );
};

const PileCard: React.FC<{ p: (typeof PILE)[number]; start: number }> = ({ p, start }) => {
  const s = useSpring(start, { damping: 14, stiffness: 150 });
  const h = p.land ? p.w * 0.56 : p.w * 1.6;
  return (
    <div
      style={{
        position: 'absolute',
        left: p.x,
        top: p.y,
        transform: `translateY(${(1 - s) * -500}px) rotate(${p.r * s + (p.land ? 90 * (1 - s) : 0)}deg)`,
        opacity: s > 0.02 ? 1 : 0,
      }}
    >
      <div style={{ width: p.w, height: h, borderRadius: 20, overflow: 'hidden', boxShadow: '0 40px 80px -20px rgba(0,0,0,.7)', border: '6px solid #fff' }}>
        <Img src={staticFile(p.img)} style={{ width: '100%', height: '100%', objectFit: 'cover', filter: p.blur ? `blur(${p.blur}px)` : undefined }} />
      </div>
      <div style={{ position: 'absolute', left: 18, bottom: -22, ...body(700), fontSize: 26, background: C.ink, color: C.blush, padding: '10px 18px', borderRadius: 999 }}>
        {p.chip}
      </div>
    </div>
  );
};

const EditGrid: React.FC<{ start: number }> = ({ start }) => {
  const f = useCurrentFrame();
  const imgs = ['clip-1', 'clip-2', 'clip-3', 'clip-4', 'clip-5', 'clip-6', 'clip-7', 'clip-8', 'clip-9', 'clip-10'];
  return (
    <div style={{ position: 'absolute', left: 1000, top: 170, width: 820, display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 18 }}>
      {imgs.map((k, i) => {
        const t = start + i * 2;
        const p = interpolate(f, [t, t + 12], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease });
        const blink = Math.sin((f - t) / 4 + i) > 0.6 ? 1 : 0.55;
        return (
          <div
            key={k}
            style={{
              position: 'relative',
              height: 280,
              borderRadius: 18,
              overflow: 'hidden',
              transform: `rotateY(${(1 - p) * 90}deg)`,
              opacity: p,
            }}
          >
            <Img src={staticFile(`img/${k}.webp`)} style={{ width: '100%', height: '100%', objectFit: 'cover', filter: 'saturate(.7) brightness(.6)' }} />
            <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', ...display(120, 900), fontSize: 90, color: C.blush, opacity: blink }}>?</div>
            <div style={{ position: 'absolute', left: 12, bottom: 10, ...body(600), fontSize: 20, color: C.blush }}>Edit {i + 1}</div>
          </div>
        );
      })}
    </div>
  );
};

export const Problem: React.FC = () => {
  const f = useCurrentFrame();
  const b = [at('problem', 'clips'), at('problem', 'four minutes'), at('problem', 'nobody asked'), at('problem', 'nobody knows')];
  const kick = useProgress(4, 14);
  return (
    <AbsoluteFill>
      <WineBg glow={0.7} />
      <Kicker style={{ position: 'absolute', left: 120, top: 150, opacity: kick }}>What comes back</Kicker>
      <div style={{ position: 'absolute', left: 120, top: 230, width: 840, display: 'flex', flexDirection: 'column', gap: 26 }}>
        {LINES.map((l, i) => {
          const s = interpolate(f, [b[i]!, b[i]! + 14], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease });
          const next = b[i + 1];
          const dimmed = next !== undefined && f > next ? 0.32 : 1;
          return (
            <div
              key={l}
              style={{
                ...display(112, 900),
                fontSize: 92,
                color: i === 2 ? C.danger : C.blush,
                opacity: s * dimmed,
                transform: `translateX(${(1 - s) * -60}px)`,
              }}
            >
              {l}
            </div>
          );
        })}
      </div>
      {f < b[1]! + 20 && <DmPanel start={Math.min(12, b[0]! - 8)} out={b[1]!} />}
      {f >= b[1]! - 2 && f < b[3]! + 20 && <Pile start={b[1]!} stamp={b[2]!} out={b[3]! - 4} />}
      {f >= b[3]! && <EditGrid start={b[3]!} />}
      <Grain opacity={0.05} />
      <Sfx name="whoosh" at={b[0]! - 8} volume={0.3} />
      {PILE.map((_, i) => (
        <Sfx key={i} name="pop" at={b[1]! + i * 5 + 6} volume={0.3} />
      ))}
      <Sfx name="boom" at={b[2]!} volume={0.35} />
      <Sfx name="whoosh" at={b[3]!} volume={0.25} />
    </AbsoluteFill>
  );
};

/* ---------- 3. Reveal ---------- */

const HERO_CLIPS = [1, 2, 3, 4, 5, 6];

export const Reveal: React.FC = () => {
  const f = useCurrentFrame();
  const tMark = Math.max(6, at('reveal', 'omnirecord') - 8);
  const mark = useSpring(tMark, { damping: 12, stiffness: 120 });
  const wipe = interpolate(f, [tMark + 6, tMark + 26], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease });
  const slide = interpolate(f, [tMark + 22, tMark + 40], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease });
  const word = interpolate(f, [tMark + 28, tMark + 46], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease });
  const markSize = 340 - 150 * slide;
  const tagTimes = timesFrom('reveal', 'made', 11, -2);
  return (
    <AbsoluteFill>
      <WineBg />
      <AbsoluteFill style={{ clipPath: `circle(${wipe * 2300}px at 960px 470px)` }}>
        <PaperBg />
        {HERO_CLIPS.map((n, i) => {
          const t = tMark + 40 + i * 4;
          const p = interpolate(f, [t, t + 30], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease });
          const drift = Math.sin((f + i * 20) / 40) * 8;
          const h = [250, 300, 340, 300, 250, 220][i]!;
          return (
            <div
              key={n}
              style={{
                position: 'absolute',
                left: 250 + i * 245,
                bottom: -40 + (i === 2 || i === 3 ? 30 : 0),
                width: h * 0.56,
                height: h,
                borderRadius: 18,
                overflow: 'hidden',
                boxShadow: '0 30px 60px -30px rgba(29,16,38,.6)',
                transform: `translateY(${(1 - p) * 300 + drift}px) rotate(${(i - 2.5) * 2}deg)`,
              }}
            >
              <Img src={staticFile(`footage/fan-${n}.png`)} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
            </div>
          );
        })}
      </AbsoluteFill>
      <div
        style={{
          position: 'absolute',
          left: 960 - markSize / 2 - slide * 585,
          top: 470 - markSize / 2 - slide * 60,
          transform: `scale(${mark})`,
        }}
      >
        <Mark size={markSize} />
      </div>
      <div
        style={{
          position: 'absolute',
          left: 520,
          top: 410 - 60 + 8,
          clipPath: `inset(0 ${(1 - word) * 100}% 0 0)`,
        }}
      >
        <span style={{ ...display(112, 800), fontSize: 150, color: C.ink, letterSpacing: '-0.02em' }}>OmniRecord</span>
      </div>
      <div style={{ position: 'absolute', left: 0, right: 0, top: 600, display: 'flex', justifyContent: 'center' }}>
        <Words
          text="Made by the crowd. Ranked by the fans it is for."
          start={0}
          times={tagTimes}
          style={{ ...display(110, 800), fontSize: 64, color: C.ink, justifyContent: 'center' }}
          wordStyle={(_, w) => (w.startsWith('crowd') || w === 'fans' ? { color: C.burgundy } : undefined)}
        />
      </div>
      <Sfx name="boom" at={tMark} volume={0.55} />
      <Sfx name="whoosh" at={tMark + 6} volume={0.3} />
    </AbsoluteFill>
  );
};
