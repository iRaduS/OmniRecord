// Scenes 7–9: personas from the real fan base, OmniMix-1, the Swarm.
import React from 'react';
import { AbsoluteFill, Img, interpolate, random, staticFile, useCurrentFrame } from 'remotion';
import { C, PERSONAS, body, display, gradientText } from '../brand';
import { Grain, Kicker, Mark, PaperBg, Sfx, Sigil, WineBg, ease, useProgress, useSpring } from '../kit';
import { at } from '../timeline';

const clamp = { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' } as const;

/* ---------- 7. Personas ---------- */

const SOURCES = [
  { name: 'YouTube', phrase: 'youtube', followers: 156000, color: '#E0473C' },
  { name: 'Instagram', phrase: 'instagram', followers: 412000, color: '#C2307F' },
  { name: 'TikTok', phrase: 'tiktok', followers: 986000, color: '#1D1026' },
];

const FOCUS = [
  {
    i: 0,
    phrase: 'the rave kid',
    quote: '“that drop with the whole floor jumping. need to be in this crowd”',
    evidence: 'Most comments land on drop moments (1,200 comments sampled)',
  },
  {
    i: 1,
    phrase: 'the superfan',
    quote: '“you can hear the entire arena sing the chorus”',
    evidence: 'Saves and shares peak on singalong clips',
  },
  {
    i: 2,
    phrase: 'the casual scroller',
    quote: '“first minute had me, then it slowed down”',
    evidence: 'Median watch time on long posts is 7 seconds',
  },
];

/** Thirty personas from the fan base; five of them become the Swarm. */
const CHOSEN = [3, 11, 16, 22, 27];
const ThirtyGrid: React.FC<{ build: number; pick: number; out: number }> = ({ build, pick, out }) => {
  const f = useCurrentFrame();
  const gone = interpolate(f, [out - 2, out + 10], [1, 0], clamp);
  if (f < build || gone <= 0) return null;
  const picked = interpolate(f, [pick, pick + 12], [0, 1], { ...clamp, easing: ease });
  return (
    <div style={{ position: 'absolute', left: 820, top: 270, width: 1000, opacity: gone }}>
      <div style={{ ...display(112, 900), fontSize: 46, color: C.ink, marginBottom: 22, height: 56 }}>
        {picked < 0.5 ? (
          <span style={{ opacity: interpolate(f, [build, build + 10], [0, 1], clamp) }}>30 personas</span>
        ) : (
          <span>
            5 in the <span style={gradientText}>Swarm</span>
          </span>
        )}
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(10, 1fr)', gap: 18 }}>
        {Array.from({ length: 30 }, (_, i) => {
          const order = Math.floor(random(`o30${i}`) * 18);
          const p = interpolate(f, [build + order, build + order + 10], [0, 1], { ...clamp, easing: ease });
          const c = CHOSEN.indexOf(i);
          const persona = c >= 0 ? PERSONAS[c]! : null;
          const color = persona ? (picked > 0.3 ? persona.color : '#B9A6C9') : '#CDBDDE';
          const fade = persona ? 1 : 1 - 0.8 * picked;
          return (
            <div key={i} style={{ display: 'grid', placeItems: 'center', opacity: p * fade, transform: `scale(${(0.5 + 0.5 * p) * (persona ? 1 + 0.25 * picked : 1 - 0.2 * picked)})` }}>
              <Sigil k={persona ? persona.key : `persona-${i}`} color={color} size={78} />
            </div>
          );
        })}
      </div>
    </div>
  );
};

const fmtK = (n: number) => (n >= 1000 ? `${Math.round(n / 1000)}K` : `${n}`);

export const Personas: React.FC = () => {
  const f = useCurrentFrame();
  const tBuild = at('personas', 'builds thirty personas', -4);
  const tPick = at('personas', 'picks the five', -4);
  const tTiles = tPick + 18;
  const tWeight = at('personas', 'each one weighted', -2);
  const kick = useProgress(4, 14);
  const focusIdx = FOCUS.reduce((acc, x, k) => (f >= at('personas', x.phrase, -4) ? k : acc), -1);
  const focusOut = interpolate(f, [tWeight - 4, tWeight + 8], [1, 0], clamp);
  return (
    <AbsoluteFill>
      <PaperBg />
      <Kicker color={C.burgundy} style={{ position: 'absolute', left: 120, top: 170, opacity: kick }}>
        Meanwhile: personas from the real fan base
      </Kicker>
      <div style={{ position: 'absolute', left: 120, top: 280, display: 'flex', flexDirection: 'column', gap: 34 }}>
        {SOURCES.map((s, i) => {
          const st = at('personas', s.phrase, -4);
          const appear = Math.min(st, 10 + i * 6);
          const p = interpolate(f, [appear, appear + 16], [0, 1], { ...clamp, easing: ease });
          const n = interpolate(f, [st, st + 30], [0, s.followers], { ...clamp, easing: ease });
          return (
            <div
              key={s.name}
              style={{
                width: 480,
                padding: '34px 34px',
                borderRadius: 28,
                background: C.white,
                boxShadow: '0 30px 60px -30px rgba(29,16,38,.35)',
                opacity: p,
                transform: `translateX(${(1 - p) * -80}px)`,
                display: 'flex',
                alignItems: 'center',
                gap: 22,
              }}
            >
              <span style={{ width: 22, height: 22, borderRadius: 6, background: s.color }} />
              <div style={{ flex: 1, ...body(600), fontSize: 32, color: C.ink }}>{s.name}</div>
              <div style={{ textAlign: 'right' }}>
                <div style={{ ...display(105, 900), fontSize: 44, color: C.ink, fontVariantNumeric: 'tabular-nums' }}>{f < st ? '—' : fmtK(Math.round(n))}</div>
                <div style={{ ...body(500), fontSize: 18, color: C.inkSoft }}>followers</div>
              </div>
            </div>
          );
        })}
        <div style={{ ...body(500), fontSize: 22, color: C.inkSoft, opacity: interpolate(f, [tBuild, tBuild + 12], [0, 1], clamp) }}>
          Public profiles only. No fan accounts, no private data.
        </div>
      </div>
      <svg width={1920} height={1080} style={{ position: 'absolute', inset: 0 }}>
        {SOURCES.map((s, i) => {
          const p = interpolate(f, [tBuild - 6, tBuild + 14], [0, 1], clamp);
          const y0 = 352 + i * 172;
          return (
            <path
              key={s.name}
              d={`M600 ${y0} C 700 ${y0}, 720 420, 800 420`}
              fill="none"
              stroke={C.lilac}
              strokeWidth={3}
              strokeDasharray="10 10"
              strokeDashoffset={-f * 1.5}
              opacity={p * 0.8}
            />
          );
        })}
      </svg>
      <ThirtyGrid build={tBuild} pick={tPick} out={tTiles} />
      <div style={{ position: 'absolute', left: 820, top: 300, width: 1000, display: 'flex', gap: 14 }}>
        {PERSONAS.map((p, i) => {
          const s = interpolate(f, [tTiles + i * 3, tTiles + i * 3 + 14], [0, 1], { ...clamp, easing: ease });
          const active = focusIdx >= 0 && FOCUS[focusIdx]!.i === i && f < tWeight;
          return (
            <div
              key={p.key}
              style={{
                flex: 1,
                padding: '22px 16px',
                borderRadius: 24,
                background: C.white,
                boxShadow: active ? `0 0 0 4px ${p.color}, 0 30px 60px -30px rgba(29,16,38,.4)` : '0 20px 40px -26px rgba(29,16,38,.35)',
                opacity: s,
                transform: `translateY(${(1 - s) * 40}px) scale(${active ? 1.04 : 1})`,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                gap: 12,
              }}
            >
              <Sigil k={p.key} color={p.color} size={84} />
              <div style={{ ...body(700), fontSize: 24, color: C.ink, textAlign: 'center', lineHeight: 1.15 }}>{p.name}</div>
              <div style={{ ...body(500), fontSize: 20, color: C.inkSoft }}>{p.weight}% of fans</div>
            </div>
          );
        })}
      </div>
      {focusIdx >= 0 && (
        <div style={{ position: 'absolute', left: 820, top: 610, width: 1000, opacity: focusOut }}>
          {FOCUS.map((x, k) => {
            const st = at('personas', x.phrase, -4);
            const p = interpolate(f, [st, st + 12], [0, 1], { ...clamp, easing: ease });
            if (k !== focusIdx) return null;
            const per = PERSONAS[x.i]!;
            return (
              <div
                key={x.phrase}
                style={{
                  padding: '40px 46px',
                  borderRadius: 32,
                  background: C.white,
                  boxShadow: '0 40px 80px -40px rgba(29,16,38,.45)',
                  opacity: p,
                  transform: `translateY(${(1 - p) * 30}px)`,
                  borderLeft: `10px solid ${per.color}`,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 18 }}>
                  <Sigil k={per.key} color={per.color} size={56} />
                  <div style={{ ...display(115, 900), fontSize: 50, color: C.ink }}>{per.name}</div>
                  <div style={{ ...body(500), fontSize: 24, color: C.inkSoft, marginLeft: 'auto' }}>{per.tagline}</div>
                </div>
                <div style={{ ...display(110, 800), fontSize: 40, color: C.ink, marginTop: 26, lineHeight: 1.15 }}>{x.quote}</div>
                <div style={{ ...body(500), fontSize: 22, color: C.inkSoft, marginTop: 18 }}>Evidence: {x.evidence}</div>
              </div>
            );
          })}
        </div>
      )}
      <div style={{ position: 'absolute', left: 820, top: 640, width: 1000 }}>
        {(() => {
          const p = interpolate(f, [tWeight, tWeight + 30], [0, 1], { ...clamp, easing: ease });
          if (p <= 0) return null;
          let acc = 0;
          return (
            <>
              <div style={{ ...display(112, 900), fontSize: 52, color: C.ink, opacity: p, marginBottom: 26 }}>Weighted by share of the fans</div>
              <div style={{ display: 'flex', height: 90, borderRadius: 20, overflow: 'hidden', background: C.paper2 }}>
                {PERSONAS.map((per, i) => {
                  const q = interpolate(f, [tWeight + i * 4, tWeight + i * 4 + 20], [0, 1], { ...clamp, easing: ease });
                  acc += per.weight;
                  return (
                    <div key={per.key} style={{ width: `${per.weight * q}%`, background: per.color, display: 'grid', placeItems: 'center', color: C.white, ...display(105, 900), fontSize: 30 }}>
                      {q > 0.7 ? `${per.weight}%` : ''}
                    </div>
                  );
                })}
              </div>
              <div style={{ display: 'flex', marginTop: 14 }}>
                {PERSONAS.map((per) => (
                  <div key={per.key} style={{ width: `${per.weight}%`, ...body(600), fontSize: 18, color: C.inkSoft, opacity: p }}>
                    {per.name}
                  </div>
                ))}
              </div>
            </>
          );
        })()}
      </div>
      {SOURCES.map((s) => (
        <Sfx key={s.name} name="tick" at={at('personas', s.phrase, -2)} volume={0.4} />
      ))}
      {PERSONAS.map((p, i) => (
        <Sfx key={p.key} name="pop" at={tTiles + i * 3 + 4} volume={0.25} />
      ))}
      <Sfx name="whoosh" at={tPick} volume={0.25} />
    </AbsoluteFill>
  );
};

/* ---------- 8. OmniMix-1 ---------- */

const POOL = ['footage/fan-1.png', 'footage/fan-2.png', 'footage/fan-3.png', 'footage/fan-4.png', 'footage/fan-5.png', 'footage/fan-6.png', 'img/clip-1.webp', 'img/clip-2.webp', 'img/clip-4.webp', 'img/clip-6.webp', 'img/clip-7.webp', 'img/clip-9.webp'];
const LANES = 8;
const PER_LANE = 7;
const LANE_X = 330;
const LANE_TOP = 330;
const LANE_H = 82;
const TILE_W = 196;

export const OmniMix: React.FC = () => {
  const f = useCurrentFrame();
  const tCut = at('omnimix', 'cuts', -8);
  const tEight = at('omnimix', 'eight');
  const tBeat = at('omnimix', 'on the beat');
  const title = useProgress(2, 16);
  const beat = 15; // 120 BPM at 30 fps
  const pulse = (f % beat) / beat;
  const playX = interpolate(f, [tBeat, tBeat + 50], [LANE_X, LANE_X + PER_LANE * (TILE_W + 8)], clamp);
  return (
    <AbsoluteFill>
      <WineBg glow={0.8} />
      <div style={{ position: 'absolute', left: 120, top: 100, display: 'flex', alignItems: 'center', gap: 24, opacity: title, transform: `translateY(${(1 - title) * 30}px)` }}>
        <Mark size={74} />
        <div style={{ ...display(118, 900), fontSize: 92, color: C.blush }}>OmniMix-1</div>
      </div>
      <Kicker style={{ position: 'absolute', left: 120, top: 210, opacity: title }}>
        Our video model edits the clip pool into candidates, on the beat
      </Kicker>
      <svg width={1920} height={60} style={{ position: 'absolute', left: 0, top: LANE_TOP - 70 }}>
        {Array.from({ length: 140 }, (_, i) => {
          const x = LANE_X + i * 10.4;
          const h = 8 + random(`w${i}`) * 34 + (i % 12 < 2 ? 14 : 0);
          const lit = x < playX;
          return <rect key={i} x={x} y={30 - h / 2} width={5} height={h} rx={2.5} fill={lit ? C.rose : C.wine4} />;
        })}
      </svg>
      {Array.from({ length: PER_LANE + 1 }, (_, i) => (
        <div
          key={i}
          style={{
            position: 'absolute',
            left: LANE_X + i * (TILE_W + 8) - 4,
            top: LANE_TOP - 16,
            width: 2,
            height: LANES * LANE_H + 20,
            background: C.rose,
            opacity: 0.12 + (f > tCut ? 0.25 * (1 - pulse) : 0),
          }}
        />
      ))}
      {Array.from({ length: LANES }, (_, L) => {
        const letter = String.fromCharCode(65 + L);
        const lp = interpolate(f, [tEight + L * 2, tEight + L * 2 + 12], [0, 1], { ...clamp, easing: ease });
        return (
          <div key={L} style={{ position: 'absolute', left: 120, top: LANE_TOP + L * LANE_H + 14, ...display(110, 800), fontSize: 30, color: C.blush, opacity: 0.25 + 0.75 * lp }}>
            Video {letter}
          </div>
        );
      })}
      {Array.from({ length: LANES * PER_LANE }, (_, k) => {
        const L = Math.floor(k / PER_LANE);
        const i = k % PER_LANE;
        const t0 = tCut + i * 5 + L * 2;
        const p = interpolate(f, [t0, t0 + 14], [0, 1], { ...clamp, easing: ease });
        if (f < t0) return null;
        const img = POOL[Math.floor(random(`p${k}`) * POOL.length)]!;
        const fromX = 1300 + random(`fx${k}`) * 400;
        const fromY = 80 + random(`fy${k}`) * 120;
        const toX = LANE_X + i * (TILE_W + 8);
        const toY = LANE_TOP + L * LANE_H;
        const lit = toX < playX;
        return (
          <div
            key={k}
            style={{
              position: 'absolute',
              left: fromX + (toX - fromX) * p,
              top: fromY + (toY - fromY) * p,
              width: TILE_W,
              height: LANE_H - 10,
              borderRadius: 10,
              overflow: 'hidden',
              opacity: Math.min(1, p * 3),
              boxShadow: lit ? `0 0 0 3px ${C.rose}` : '0 0 0 1px rgba(255,241,246,.12)',
            }}
          >
            <Img src={staticFile(img)} style={{ width: '100%', height: '100%', objectFit: 'cover', objectPosition: `50% ${Math.floor(random(`o${k}`) * 100)}%` }} />
          </div>
        );
      })}
      {f > tBeat && <div style={{ position: 'absolute', left: playX, top: LANE_TOP - 40, width: 4, height: LANES * LANE_H + 50, background: C.blush, boxShadow: '0 0 20px rgba(255,241,246,.8)' }} />}
      <Grain opacity={0.05} />
      <Sfx name="whoosh" at={tCut} volume={0.3} />
      {Array.from({ length: PER_LANE }, (_, i) => (
        <Sfx key={i} name="tick" at={tCut + i * 5 + 10} volume={0.3} />
      ))}
    </AbsoluteFill>
  );
};

/* ---------- 9. Swarm ---------- */

const SCORES: number[][] = [
  [91, 84, 76, 72, 64, 69, 58, 61],
  [89, 90, 88, 70, 71, 62, 66, 59],
  [63, 52, 41, 58, 49, 55, 47, 44],
  [82, 70, 88, 66, 73, 60, 71, 64],
  [76, 88, 66, 61, 58, 70, 52, 63],
];
const COL_X = 520;
const COL_W = 112;
const ROW_Y = 330;
const ROW_H = 118;

export const Swarm: React.FC = () => {
  const f = useCurrentFrame();
  const tWatch = at('swarm', 'watches', -6);
  const tForty = at('swarm', 'forty verdicts', -4);
  const tScroll = at('swarm', 'scroll away', -4);
  const tFeel = at('swarm', 'feel', -4);
  const tComment = at('swarm', 'comment', -4);
  const title = useProgress(2, 14);
  const filled = (r: number, c: number) => tWatch + (r + c) * 3;
  const verdicts = SCORES.flat().filter((_, k) => f >= filled(Math.floor(k / 8), k % 8) + 8).length;
  const cards = [
    { t: tFeel, p: PERSONAS[0], text: '“that drop at 0:47 with the whole floor jumping. need to be in this crowd”', meta: 'Watched all 3:01 · would share' },
    { t: tComment, p: PERSONAS[1], text: '“sending this to everyone who missed it”', meta: 'Watched all 3:01 · comment' },
  ];
  return (
    <AbsoluteFill>
      <WineBg />
      <div style={{ position: 'absolute', left: 120, top: 96, opacity: title }}>
        <Kicker>The Swarm: five AI fans watch every candidate</Kicker>
        <div style={{ ...display(118, 900), fontSize: 92, color: C.blush, marginTop: 10 }}>
          <span style={{ ...gradientText, fontVariantNumeric: 'tabular-nums' }}>{verdicts}</span> verdicts
        </div>
        <div style={{ ...body(500), fontSize: 26, color: C.blushSoft, marginTop: 4, opacity: interpolate(f, [tForty, tForty + 12], [0, 1], clamp) }}>
          5 personas × 8 candidate edits, one verdict each
        </div>
      </div>
      {Array.from({ length: 8 }, (_, c) => (
        <div key={c} style={{ position: 'absolute', left: COL_X + c * COL_W, top: ROW_Y - 46, width: COL_W - 12, textAlign: 'center', ...display(110, 800), fontSize: 26, color: C.blushSoft, opacity: title }}>
          {String.fromCharCode(65 + c)}
        </div>
      ))}
      {PERSONAS.map((p, r) => (
        <div key={p.key} style={{ position: 'absolute', left: 120, top: ROW_Y + r * ROW_H + 26, display: 'flex', alignItems: 'center', gap: 16, opacity: interpolate(f, [6 + r * 3, 18 + r * 3], [0, 1], clamp) }}>
          <Sigil k={p.key} color={p.color} size={50} />
          <div>
            <div style={{ ...body(700), fontSize: 26, color: C.blush }}>{p.name}</div>
            <div style={{ ...body(500), fontSize: 18, color: C.blushSoft }}>{p.weight}% of fans</div>
          </div>
        </div>
      ))}
      {SCORES.map((row, r) =>
        row.map((v, c) => {
          const t0 = filled(r, c);
          const p = interpolate(f, [t0, t0 + 10], [0, 1], { ...clamp, easing: ease });
          const n = Math.round(interpolate(f, [t0, t0 + 10], [0, v], clamp));
          const alpha = ((v - 35) / 60) * 0.85;
          const hot = r === 2 && c === 2 && f >= tScroll;
          return (
            <div
              key={`${r}${c}`}
              style={{
                position: 'absolute',
                left: COL_X + c * COL_W,
                top: ROW_Y + r * ROW_H,
                width: COL_W - 12,
                height: ROW_H - 14,
                borderRadius: 16,
                background: `color-mix(in srgb, ${PERSONAS[r]!.color} ${Math.round(alpha * 100)}%, ${C.wine2})`,
                display: 'grid',
                placeItems: 'center',
                ...display(105, 900),
                fontSize: 36,
                color: C.white,
                opacity: p,
                transform: `scale(${0.6 + 0.4 * p})`,
                boxShadow: hot ? `0 0 0 4px ${C.danger}` : undefined,
                fontVariantNumeric: 'tabular-nums',
              }}
            >
              {n}
            </div>
          );
        }),
      )}
      {f >= tScroll && (
        <div
          style={{
            position: 'absolute',
            left: 186,
            top: ROW_Y + 2 * ROW_H + 80,
            ...body(700),
            fontSize: 18,
            color: C.wine,
            background: C.danger,
            borderRadius: 999,
            padding: '6px 14px',
            whiteSpace: 'nowrap',
            opacity: interpolate(f, [tScroll, tScroll + 8], [0, 1], clamp),
          }}
        >
          Scrolls away at 0:06
        </div>
      )}
      {cards.map((card, k) => {
        const s = springLike(f, card.t);
        if (f < card.t) return null;
        return (
          <div
            key={k}
            style={{
              position: 'absolute',
              left: 1450,
              top: 300 + k * 290,
              width: 400,
              padding: '28px 30px',
              borderRadius: 28,
              background: C.blush,
              color: C.ink,
              transform: `translateX(${(1 - s) * 120}px) rotate(${k ? 1.5 : -1.5}deg)`,
              opacity: s,
              boxShadow: '0 40px 80px -30px rgba(0,0,0,.6)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <Sigil k={card.p!.key} color={card.p!.color} size={40} />
              <div style={{ ...body(700), fontSize: 22 }}>{card.p!.name}</div>
            </div>
            <div style={{ ...display(108, 800), fontSize: 30, marginTop: 14, lineHeight: 1.15 }}>{card.text}</div>
            <div style={{ ...body(500), fontSize: 18, color: C.inkSoft, marginTop: 12 }}>{card.meta}</div>
          </div>
        );
      })}
      <Grain opacity={0.05} />
      {Array.from({ length: 12 }, (_, i) => (
        <Sfx key={i} name="tick" at={tWatch + i * 3 + 8} volume={0.22} />
      ))}
      <Sfx name="pop" at={tScroll + 2} volume={0.3} />
      <Sfx name="pop" at={tFeel + 2} volume={0.35} />
      <Sfx name="pop" at={tComment + 2} volume={0.35} />
    </AbsoluteFill>
  );
};

/** A spring without hooks, so it can run inside a map. */
function springLike(f: number, start: number): number {
  const x = Math.max(0, f - start) / 14;
  if (x >= 1) return 1;
  return 1 - Math.pow(1 - x, 3) * Math.cos(x * 2.2);
}
