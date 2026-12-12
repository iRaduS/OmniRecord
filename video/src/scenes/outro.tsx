// Scenes 10–13: the FEO score, the pick and the credits, what makes it hard to copy, the close.
import React from 'react';
import { AbsoluteFill, Img, interpolate, staticFile, useCurrentFrame } from 'remotion';
import { C, PERSONAS, body, display, gradientText } from '../brand';
import {
  Chip,
  Cursor,
  Grain,
  Kicker,
  Laptop,
  Lockup,
  PaperBg,
  PhotoBg,
  ScoreDisc,
  ScreenImg,
  Sfx,
  Vignette,
  WineBg,
  Words,
  ease,
  useProgress,
  useSpring,
} from '../kit';
import { at, timesFrom, voEnd } from '../timeline';

const clamp = { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' } as const;
const W2 = 2880;

/* ---------- 10. FEO ---------- */

const RET: Array<[number, number]> = [
  [0, 100],
  [74, 100],
  [74, 79],
  [162, 79],
  [162, 67],
  [174, 67],
  [174, 52],
  [181, 52],
];
const DROPS = [
  { t: 74, p: PERSONAS[2] },
  { t: 162, p: PERSONAS[4] },
  { t: 174, p: PERSONAS[3] },
];
const CW = 820;
const CH = 280;
const cx = (s: number) => (s / 181) * CW;
const cy = (v: number) => CH - ((v - 30) / 70) * CH;

export const Feo: React.FC = () => {
  const f = useCurrentFrame();
  const tScore = at('feo', 'feo score', -6);
  const tFeed = at('feo', 'feed engine', -4);
  const tSeo = at('feo', 'like seo', -2);
  const tRet = at('feo', 'retention curve', -10);
  const tReasons = at('feo', 'reasons', -6);
  const tBox = at('feo', 'no black box', -4);
  const disc = useSpring(tScore - 4, { damping: 13, stiffness: 110 });
  const value = interpolate(f, [tScore, tScore + 34], [0, 84], { ...clamp, easing: ease });
  const draw = interpolate(f, [tRet, tRet + 34], [0, 1], { ...clamp, easing: ease });
  const path = RET.map(([s, v], i) => `${i ? 'L' : 'M'}${cx(s).toFixed(1)} ${cy(v).toFixed(1)}`).join('');
  const why = useSpring(tBox - 6, { damping: 15, stiffness: 140 });
  const parts = [
    { label: 'Absolute', v: 41, color: C.burgundy },
    { label: 'Relative', v: 26, color: C.violet },
    { label: 'Craft', v: 17, color: C.lilac },
  ];
  return (
    <AbsoluteFill>
      <PaperBg />
      <div style={{ position: 'absolute', left: 140, top: 170, transform: `scale(${disc})`, transformOrigin: 'center' }}>
        <ScoreDisc size={470} value={value} />
      </div>
      <div style={{ position: 'absolute', left: 140, top: 690, width: 640 }}>
        <div style={{ ...display(118, 900), fontSize: 84, color: C.ink, opacity: interpolate(f, [tScore, tScore + 12], [0, 1], clamp) }}>FEO score</div>
        <div style={{ ...display(112, 800), fontSize: 44, marginTop: 8, opacity: interpolate(f, [tFeed, tFeed + 12], [0, 1], clamp) }}>
          <span style={gradientText}>Feed Engine Optimization</span>
        </div>
        <div style={{ ...body(500), fontSize: 28, color: C.inkSoft, marginTop: 18, lineHeight: 1.35, opacity: interpolate(f, [tSeo, tSeo + 12], [0, 1], clamp) }}>
          SEO ranks a page for search. FEO ranks a video for the feed of the fans it is for.
        </div>
      </div>
      <div
        style={{
          position: 'absolute',
          left: 900,
          top: 170,
          width: 900,
          padding: '36px 40px 30px',
          borderRadius: 32,
          background: C.white,
          boxShadow: '0 40px 80px -40px rgba(29,16,38,.4)',
          opacity: interpolate(f, [tRet - 6, tRet + 8], [0, 1], clamp),
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
          <div style={{ ...body(700), fontSize: 28, color: C.ink }}>Predicted retention, Video A</div>
          <div style={{ ...body(500), fontSize: 20, color: C.inkSoft }}>Dots mark where a persona scrolls away</div>
        </div>
        <svg width={CW} height={CH + 40} style={{ marginTop: 20, overflow: 'visible' }}>
          <line x1={0} x2={CW} y1={cy(50)} y2={cy(50)} stroke={C.lilac200} strokeDasharray="6 6" />
          <path d={`${path}L${CW} ${CH}L0 ${CH}Z`} fill="url(#retfill)" opacity={draw} />
          <defs>
            <linearGradient id="retfill" x1="0" x2="0" y1="0" y2="1">
              <stop offset="0" stopColor="#F9E3EC" />
              <stop offset="1" stopColor="#FFFFFF" />
            </linearGradient>
          </defs>
          <path d={path} fill="none" stroke={C.burgundy} strokeWidth={5} strokeLinejoin="round" pathLength={1} strokeDasharray={1} strokeDashoffset={1 - draw} />
          {DROPS.map((d, i) => {
            const show = interpolate(f, [tRet + 10 + i * 8, tRet + 18 + i * 8], [0, 1], clamp);
            return (
              <g key={d.t} opacity={show}>
                <circle cx={cx(d.t)} cy={cy(RET.find(([s]) => s === d.t)![1])} r={11} fill={d.p!.color} stroke="#fff" strokeWidth={3} />
              </g>
            );
          })}
          {['0:00', '1:00', '2:00', '3:00'].map((l, i) => (
            <text key={l} x={cx(i * 60)} y={CH + 34} textAnchor={i === 0 ? 'start' : i === 3 ? 'end' : 'middle'} style={{ ...body(500), fontSize: 18 }} fill={C.inkSoft}>
              {l}
            </text>
          ))}
        </svg>
        <div style={{ display: 'flex', gap: 26, marginTop: 6 }}>
          {DROPS.map((d, i) => (
            <div key={d.t} style={{ display: 'flex', alignItems: 'center', gap: 8, ...body(500), fontSize: 19, color: C.inkSoft, opacity: interpolate(f, [tRet + 10 + i * 8, tRet + 18 + i * 8], [0, 1], clamp) }}>
              <span style={{ width: 12, height: 12, borderRadius: '50%', background: d.p!.color }} />
              {d.p!.name} leaves at {Math.floor(d.t / 60)}:{String(d.t % 60).padStart(2, '0')}
            </div>
          ))}
        </div>
      </div>
      <div style={{ position: 'absolute', left: 900, top: 700, width: 900 }}>
        <div style={{ display: 'flex', gap: 8, height: 26 }}>
          {parts.map((p, i) => {
            const q = interpolate(f, [tReasons + i * 5, tReasons + i * 5 + 16], [0, 1], { ...clamp, easing: ease });
            return <div key={p.label} style={{ width: `${(p.v / 84) * 100 * q}%`, background: p.color, borderRadius: 999 }} />;
          })}
        </div>
        <div style={{ display: 'flex', gap: 30, marginTop: 18, opacity: interpolate(f, [tReasons + 6, tReasons + 18], [0, 1], clamp) }}>
          {parts.map((p) => (
            <div key={p.label} style={{ display: 'flex', alignItems: 'center', gap: 10, ...body(600), fontSize: 26, color: C.ink }}>
              <span style={{ width: 14, height: 14, borderRadius: '50%', background: p.color }} />
              {p.label} {p.v}
            </div>
          ))}
          <div style={{ ...body(700), fontSize: 26, color: C.ink, marginLeft: 'auto' }}>= 84</div>
        </div>
      </div>
      {f >= tBox - 6 && (
        <div
          style={{
            position: 'absolute',
            left: 1150,
            top: 820,
            width: 650,
            borderRadius: 22,
            overflow: 'hidden',
            boxShadow: '0 40px 80px -30px rgba(29,16,38,.5), 0 0 0 1px #E5DAF1',
            transform: `translateY(${(1 - why) * 60}px) scale(${0.9 + 0.1 * why})`,
            opacity: why,
            height: 168,
            background: C.white,
          }}
        >
          <ScreenImg src="screens/light/results-why.png" imgW={W2} screenW={650} views={[[0, { x: 1090, y: 488, w: 760 }]]} />
        </div>
      )}
      {f >= tBox && (
        <div style={{ position: 'absolute', left: 900, top: 870, transform: `rotate(-4deg) scale(${why})` }}>
          <Chip size={30} bg={C.ink} fg={C.blush}>
            No black box
          </Chip>
        </div>
      )}
      <Sfx name="whoosh" at={tScore - 4} volume={0.3} />
      {Array.from({ length: 10 }, (_, i) => (
        <Sfx key={i} name="tick" at={tScore + i * 3} volume={0.2} />
      ))}
      <Sfx name="pop" at={tBox} volume={0.35} />
    </AbsoluteFill>
  );
};

/* ---------- 11. Pick and credit ---------- */

const PICK_W = 1300;
const PICK_LEFT = (1920 - PICK_W * 1.16) / 2;
const PICK_TOP = 90;
const PB = Math.round(PICK_W * 0.018);
const PS = { left: PICK_LEFT + (PICK_W * 1.16 - (PICK_W + 2 * PB)) / 2 + PB, top: PICK_TOP + PB * 1.4 };
const PV = 820;
const ps = PICK_W / W2;
const toScreen = (x: number, y: number) => ({ x: PS.left + x * ps, y: PS.top + (y - PV) * ps });

const NAMES = [
  'Ioana Pop', 'Mihai Radu', 'Andreea Popescu', 'Vlad Lungu', 'Elena Nistor', 'Radu Stan', 'Cristina Marin', 'Tudor Toma',
  'Laura Lazar', 'Bogdan Rusu', 'Sofia Florea', 'Dan Sava', 'Ana Ilie', 'Matei Dobre', 'Irina Costache', 'Paul Neagu',
  'Diana Moldovan', 'Andrei Barbu', 'Maria Enache', 'Stefan Ionescu', 'Alexia Voicu', 'Cosmin Dinu', 'Bianca Stoica',
  'Ovidiu Pavel', 'Raluca Ene', 'George Matei', 'Simona Preda', 'Victor Oprea', 'Teodora Gheorghe', 'Luca Marinescu',
  'Carla Dumitru', 'Sergiu Tudor', 'Nadia Lungu',
];

export const Pick: React.FC = () => {
  const f = useCurrentFrame();
  const tClick = at('pick', 'pick the winner', 10);
  const tDl = at('pick', 'download', -4);
  const tCredit = at('pick', 'credit', -8);
  const btn = toScreen(1470, 2329);
  const b0 = toScreen(1069, 2273);
  const b1 = toScreen(1871, 2385);
  const r0 = toScreen(1960, 924);
  const r1 = toScreen(2718, 2497);
  const picked = interpolate(f, [tClick + 2, tClick + 12], [0, 1], clamp);
  const toast = useSpring(tClick + 6, { damping: 15, stiffness: 140 });
  const move = interpolate(f, [tCredit, tCredit + 22], [0, 1], { ...clamp, easing: ease });
  const enter = useSpring(0, { damping: 20, stiffness: 100 });
  const dl = useSpring(tDl, { damping: 14, stiffness: 160 });
  const roll = Math.max(0, f - tCredit - 10) * 2.2;
  return (
    <AbsoluteFill>
      <PaperBg />
      <AbsoluteFill style={{ transform: `translateX(${-move * 560}px) scale(${1 - move * 0.3})`, transformOrigin: '0% 50%', opacity: enter }}>
        <div style={{ position: 'absolute', left: PICK_LEFT, top: PICK_TOP }}>
          <Laptop screenWidth={PICK_W}>
            <ScreenImg src="screens/light/results.png" imgW={W2} screenW={PICK_W} views={[[0, { x: 0, y: PV + 120, w: W2 }], [tClick - 20, { x: 0, y: PV, w: W2 }]]} />
          </Laptop>
        </div>
        <div style={{ position: 'absolute', left: b0.x, top: b0.y, width: b1.x - b0.x, height: b1.y - b0.y, borderRadius: 999, background: `rgba(251,247,255,${0.5 * picked})` }} />
        <div
          style={{
            position: 'absolute',
            left: r0.x,
            top: r0.y,
            width: r1.x - r0.x,
            height: r1.y - r0.y,
            background: `rgba(251,247,255,${0.55 * picked})`,
            backdropFilter: picked ? `blur(${3 * picked}px)` : undefined,
            borderRadius: 18,
          }}
        />
        <div
          style={{
            position: 'absolute',
            left: PS.left + PICK_W - 420,
            top: PS.top + (PICK_W * 10) / 16 - 110,
            width: 390,
            padding: '16px 18px',
            display: 'flex',
            alignItems: 'center',
            gap: 14,
            borderRadius: 16,
            background: C.white,
            boxShadow: '0 20px 40px -16px rgba(29,16,38,.4), 0 0 0 1px #E5DAF1',
            transform: `translateY(${(1 - toast) * 120}px)`,
            opacity: toast,
          }}
        >
          <span style={{ width: 24, height: 24, borderRadius: '50%', background: C.successInk, color: C.white, display: 'grid', placeItems: 'center', fontSize: 15 }}>✓</span>
          <div style={{ flex: 1, ...body(600), fontSize: 22, color: C.ink }}>Video A picked</div>
          <div style={{ ...body(700), fontSize: 18, color: C.white, background: C.burgundy, borderRadius: 999, padding: '8px 16px' }}>Undo</div>
        </div>
        <Cursor
          path={[
            [tClick - 34, 1560, 1010],
            [tClick - 4, btn.x, btn.y],
            [tClick + 30, btn.x + 10, btn.y + 6],
          ]}
          clicks={[tClick]}
          scale={1.2}
        />
        {f >= tDl && (
          <div style={{ position: 'absolute', left: b0.x + 20, top: b1.y + 40, transform: `scale(${dl})`, transformOrigin: 'left top' }}>
            <Chip size={26} bg={C.ink} fg={C.blush} style={{ boxShadow: '0 20px 40px -10px rgba(29,16,38,.5)' }}>
              ↓ selene-arcade-video-a.mp4 · 3:01
            </Chip>
          </div>
        )}
      </AbsoluteFill>
      {move > 0 && (
        <div
          style={{
            position: 'absolute',
            left: 1050,
            top: 0,
            width: 800,
            height: 1080,
            opacity: move,
            transform: `translateX(${(1 - move) * 200}px)`,
            maskImage: 'linear-gradient(180deg, transparent 0, transparent 330px, #000 410px, #000 900px, transparent 1040px)',
            WebkitMaskImage: 'linear-gradient(180deg, transparent 0, transparent 330px, #000 410px, #000 900px, transparent 1040px)',
          }}
        >
          <div style={{ position: 'absolute', top: 400 - roll, left: 0, right: 0, display: 'grid', gridTemplateColumns: '1fr 1fr', rowGap: 26, columnGap: 40 }}>
            {NAMES.map((n, i) => (
              <div key={n} style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
                <span
                  style={{
                    width: 46,
                    height: 46,
                    borderRadius: '50%',
                    background: PERSONAS[i % 5]!.color,
                    color: C.white,
                    display: 'grid',
                    placeItems: 'center',
                    ...body(700),
                    fontSize: 17,
                  }}
                >
                  {n.split(' ').map((x) => x[0]).join('')}
                </span>
                <span style={{ ...body(600), fontSize: 30, color: C.ink }}>{n}</span>
              </div>
            ))}
          </div>
        </div>
      )}
      {move > 0 && (
        <div style={{ position: 'absolute', left: 1050, top: 130, opacity: move }}>
          <div style={{ ...display(118, 900), fontSize: 84, color: C.ink }}>
            Credit <span style={gradientText}>33 fans</span>
          </div>
          <div style={{ ...body(500), fontSize: 28, color: C.inkSoft, marginTop: 8 }}>Every name on every clip in Video A</div>
        </div>
      )}
      <Sfx name="click" at={tClick} volume={0.45} />
      <Sfx name="success" at={tClick + 6} volume={0.4} />
      <Sfx name="whoosh" at={tCredit} volume={0.3} />
      <Sfx name="crowd" at={tCredit + 6} volume={0.25} />
    </AbsoluteFill>
  );
};

/* ---------- 12. Moat ---------- */

const MOAT = [
  { phrase: 'consented', title: 'Consented, first-party footage', sub: 'Every clip has a consent record and a credit list.' },
  { phrase: 'personas come', title: "Personas from each artist's own audience", sub: 'Built from their YouTube, Instagram and TikTok.' },
  { phrase: 'fan data', title: 'Fan data never reaches the AI', sub: 'Names and emails stay inside. Runs on any model, even a local one.' },
  { phrase: 'next', title: 'Every show sharpens the score', sub: 'Next: real post results flow back into FEO.', next: true },
];
const LOOP = ['Show', 'Clips', 'Personas', 'FEO', 'Post'];

export const Moat: React.FC = () => {
  const f = useCurrentFrame();
  const tTitle = at('moat', 'what makes', -4);
  const tNext = at('moat', 'next', -4);
  const title = useSpring(tTitle, { damping: 16, stiffness: 120 });
  const loop = interpolate(f, [tNext, tNext + 24], [0, 1], { ...clamp, easing: ease });
  return (
    <AbsoluteFill>
      <PhotoBg src="footage/drop-jump.png" dim={0.8} blur={5} zoom={[1.1, 1.18]} />
      <Vignette strength={0.6} />
      <div style={{ position: 'absolute', left: 120, top: 100, opacity: title, transform: `translateY(${(1 - title) * 30}px)` }}>
        <Kicker>Why it holds</Kicker>
        <div style={{ ...display(122, 900), fontSize: 108, color: C.blush, marginTop: 6 }}>
          Hard to <span style={gradientText}>copy</span>
        </div>
      </div>
      <div style={{ position: 'absolute', left: 120, top: 330, width: 1150, display: 'flex', flexDirection: 'column', gap: 36 }}>
        {MOAT.map((m, i) => {
          const st = at('moat', m.phrase, -4);
          const p = interpolate(f, [st, st + 16], [0, 1], { ...clamp, easing: ease });
          return (
            <div key={m.title} style={{ display: 'flex', gap: 30, alignItems: 'flex-start', opacity: p, transform: `translateX(${(1 - p) * 70}px)` }}>
              <div
                style={{
                  width: 74,
                  height: 74,
                  borderRadius: '50%',
                  flex: 'none',
                  display: 'grid',
                  placeItems: 'center',
                  background: m.next ? 'transparent' : 'linear-gradient(135deg,#3C5FCB,#943498 45%,#DA677A 75%,#FA9452)',
                  border: m.next ? `3px dashed ${C.rose}` : 'none',
                  color: C.white,
                  ...display(105, 900),
                  fontSize: 34,
                }}
              >
                {i + 1}
              </div>
              <div>
                <div style={{ ...display(98, 880), fontSize: 52, color: C.blush, display: 'flex', alignItems: 'center', gap: 18, whiteSpace: 'nowrap' }}>
                  {m.title}
                  {m.next && (
                    <Chip size={22} bg={C.rose} fg={C.wine}>
                      Next
                    </Chip>
                  )}
                </div>
                <div style={{ ...body(500), fontSize: 28, color: C.blushSoft, marginTop: 6 }}>{m.sub}</div>
              </div>
            </div>
          );
        })}
      </div>
      <div style={{ position: 'absolute', left: 1480, top: 380, width: 440, height: 440, opacity: loop, transform: `scale(${0.8 + 0.2 * loop})` }}>
        <svg width={440} height={440} style={{ position: 'absolute', inset: 0 }}>
          <circle cx={220} cy={220} r={160} fill="none" stroke={C.wine4} strokeWidth={4} />
          <circle
            cx={220}
            cy={220}
            r={160}
            fill="none"
            stroke="url(#loopg)"
            strokeWidth={8}
            strokeLinecap="round"
            pathLength={1}
            strokeDasharray="0.22 0.78"
            strokeDashoffset={-((f - tNext) / 70)}
          />
          <defs>
            <linearGradient id="loopg" x1="0" x2="1">
              <stop offset="0" stopColor="#943498" />
              <stop offset="1" stopColor="#FA9452" />
            </linearGradient>
          </defs>
        </svg>
        {LOOP.map((l, i) => {
          const a = -Math.PI / 2 + (i * 2 * Math.PI) / LOOP.length;
          const x = 220 + Math.cos(a) * 160;
          const y = 220 + Math.sin(a) * 160;
          return (
            <div
              key={l}
              style={{
                position: 'absolute',
                left: x,
                top: y,
                transform: 'translate(-50%,-50%)',
                ...body(700),
                fontSize: 28,
                color: l === 'FEO' ? C.wine : C.blush,
                background: l === 'FEO' ? C.rose : C.wine2,
                border: `2px solid ${C.wine4}`,
                borderRadius: 999,
                padding: '10px 20px',
              }}
            >
              {l}
            </div>
          );
        })}
      </div>
      <Grain opacity={0.06} />
      {MOAT.map((m) => (
        <Sfx key={m.phrase} name="pop" at={at('moat', m.phrase, -2)} volume={0.3} />
      ))}
    </AbsoluteFill>
  );
};

/* ---------- 13. Close ---------- */

export const Close: React.FC = () => {
  const f = useCurrentFrame();
  const t1 = at('close', 'fan footage', -4);
  const t2 = at('close', 'a ready-to-post', -4);
  const tLogo = at('close', 'omnirecord', -6);
  const lines = interpolate(f, [tLogo - 4, tLogo + 12], [1, 0], clamp);
  const logo = useSpring(tLogo, { damping: 13, stiffness: 110 });
  const meta = useProgress(tLogo + 18, 18);
  const { durationInFrames } = { durationInFrames: voEnd('close') + 100 };
  const out = interpolate(f, [durationInFrames - 22, durationInFrames], [1, 0], clamp);
  return (
    <AbsoluteFill style={{ opacity: out }}>
      <WineBg glow={1.2} />
      <AbsoluteFill style={{ opacity: 0.32 * lines + 0.12 }}>
        <PhotoBg src="footage/stage-silhouette.png" dim={0.35} blur={0} zoom={[1.05, 1.12]} />
      </AbsoluteFill>
      <Vignette strength={0.7} />
      <AbsoluteFill style={{ justifyContent: 'center', alignItems: 'center', opacity: lines, transform: `translateY(${(1 - lines) * -40}px)` }}>
        <Words text="Fan footage in." start={0} times={timesFrom('close', 'fan', 3, -3)} style={{ ...display(118, 900), fontSize: 110, color: C.blush, justifyContent: 'center' }} />
        <Words
          text="A ready-to-post video out."
          start={0}
          times={timesFrom('close', 'a', 4, -3)}
          style={{ ...display(118, 900), fontSize: 110, color: C.blush, marginTop: 10, justifyContent: 'center', whiteSpace: 'nowrap' }}
          wordStyle={(_, w) => (w === 'video' ? gradientText : undefined)}
        />
      </AbsoluteFill>
      <AbsoluteFill style={{ justifyContent: 'center', alignItems: 'center' }}>
        <div style={{ transform: `scale(${logo})`, opacity: Math.min(1, logo * 1.5) }}>
          <Lockup size={130} color={C.blush} />
        </div>
        <div style={{ marginTop: 50, textAlign: 'center', opacity: meta, transform: `translateY(${(1 - meta) * 20}px)` }}>
          <div style={{ ...body(600), fontSize: 40, color: C.blush }}>omnirecord.pages.dev</div>
          <div style={{ ...body(500), fontSize: 30, color: C.blushSoft, marginTop: 14 }}>Built for the hackstage.ai Content &amp; Production challenge</div>
        </div>
      </AbsoluteFill>
      <Grain opacity={0.06} />
      <Sfx name="boom" at={tLogo} volume={0.55} />
      {t1 > 0 && t2 > 0 && null}
    </AbsoluteFill>
  );
};
