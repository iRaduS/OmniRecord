// Scenes 4–6: the organizer's event and QR code, the fan page, clips landing live.
import React from 'react';
import QRCode from 'qrcode';
import { AbsoluteFill, Img, interpolate, staticFile, useCurrentFrame } from 'remotion';
import { C, body, display } from '../brand';
import {
  Chip,
  Grain,
  Kicker,
  Laptop,
  PaperBg,
  Phone,
  PhotoBg,
  ScreenImg,
  Sfx,
  SlideStack,
  ease,
  keys,
  useProgress,
  useSpring,
} from '../kit';
import { at, voEnd } from '../timeline';

const W2 = 2880; // dashboard captures: 1440 css px at 2x
const W3 = 1170; // fan page captures: 390 css px at 3x

/* ---------- QR ---------- */

const qr = QRCode.create('https://omnirecord.pages.dev', { errorCorrectionLevel: 'M' });
export const Qr: React.FC<{ size: number; fg?: string; bg?: string }> = ({ size, fg = C.ink, bg = C.white }) => {
  const n = qr.modules.size;
  let d = '';
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) if (qr.modules.get(r, c)) d += `M${c} ${r}h1v1h-1z`;
  return (
    <svg viewBox={`-2 -2 ${n + 4} ${n + 4}`} width={size} height={size} style={{ display: 'block', background: bg, borderRadius: size * 0.06 }} shapeRendering="crispEdges">
      <path d={d} fill={fg} />
    </svg>
  );
};

/* ---------- 4. Event ---------- */

const LAPTOP_W = 1160;

const Card: React.FC<{ start: number; children: React.ReactNode; style?: React.CSSProperties }> = ({ start, children, style }) => {
  const s = useSpring(start, { damping: 14, stiffness: 150 });
  return (
    <div
      style={{
        transform: `translateX(${(1 - s) * 160}px) scale(${0.85 + 0.15 * s})`,
        opacity: Math.min(1, s * 1.5),
        boxShadow: '0 40px 80px -30px rgba(29,16,38,.45)',
        borderRadius: 28,
        overflow: 'hidden',
        position: 'relative',
        ...style,
      }}
    >
      {children}
    </div>
  );
};

export const Event: React.FC = () => {
  const f = useCurrentFrame();
  const tSong = at('event', 'adds the song');
  const tQr = at('event', 'qr code', -6);
  const tScreens = at('event', 'screens');
  const tFlyers = at('event', 'flyers');
  const tBands = at('event', 'wristbands');
  const enter = useSpring(0, { damping: 20, stiffness: 90 });
  const kick = useProgress(4, 14);
  return (
    <AbsoluteFill>
      <PaperBg />
      <Kicker color={C.burgundy} style={{ position: 'absolute', left: 100, top: 52, opacity: kick }}>
        The organizer
      </Kicker>
      <div style={{ position: 'absolute', left: 60, top: 118, perspective: 2400 }}>
        <div style={{ transform: `rotateY(${(1 - enter) * 14}deg) translateX(${(1 - enter) * -120}px)`, transformOrigin: 'left center' }}>
          <Laptop screenWidth={LAPTOP_W}>
            <SlideStack
              width={LAPTOP_W}
              mode="fade"
              items={[
                {
                  at: 0,
                  node: (
                    <ScreenImg
                      src="screens/light/create-event-filled.png"
                      imgW={W2}
                      screenW={LAPTOP_W}
                      views={[
                        [0, { x: 300, y: 0, w: 2280 }],
                        [tSong - 10, { x: 420, y: 500, w: 1900 }],
                      ]}
                    />
                  ),
                },
                {
                  at: tSong,
                  node: (
                    <ScreenImg
                      src="screens/light/overview.png"
                      imgW={W2}
                      screenW={LAPTOP_W}
                      views={[
                        [tSong, { x: 0, y: 240, w: W2 }],
                        [tQr, { x: 0, y: 700, w: W2 }],
                      ]}
                    />
                  ),
                },
                {
                  at: tQr,
                  node: (
                    <ScreenImg
                      src="screens/light/link.png"
                      imgW={W2}
                      screenW={LAPTOP_W}
                      views={[
                        [tQr, { x: 0, y: 0, w: W2 }],
                        [tQr + 26, { x: 120, y: 700, w: 1500 }],
                      ]}
                    />
                  ),
                },
              ]}
            />
          </Laptop>
        </div>
      </div>
      <div style={{ position: 'absolute', left: 1470, top: 120, width: 390, display: 'flex', flexDirection: 'column', gap: 24 }}>
        <Card start={tScreens} style={{ height: 250 }}>
          <Img src={staticFile('footage/stage-silhouette.png')} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
          <div style={{ position: 'absolute', right: 18, bottom: 18, padding: 8, background: C.white, borderRadius: 12 }}>
            <Qr size={96} />
          </div>
          <Chip size={22} style={{ position: 'absolute', left: 16, top: 16 }}>
            Screens
          </Chip>
        </Card>
        <Card start={tFlyers} style={{ height: 250, background: C.wine, padding: 26, display: 'flex', gap: 22, alignItems: 'center' }}>
          <div style={{ flex: 1 }}>
            <div style={{ ...body(600), fontSize: 18, color: C.rose }}>Arena, Bucharest · 12 Dec</div>
            <div style={{ ...display(118, 900), fontSize: 40, color: C.blush, marginTop: 6 }}>Selene Arcade</div>
            <div style={{ ...body(500), fontSize: 20, color: C.blushSoft, marginTop: 10 }}>Filmed it? Scan and send us your clips.</div>
          </div>
          <div style={{ padding: 8, background: C.white, borderRadius: 12 }}>
            <Qr size={120} />
          </div>
          <Chip size={22} style={{ position: 'absolute', left: 16, bottom: 16 }} bg={C.rose}>
            Flyers
          </Chip>
        </Card>
        <Card start={tBands} style={{ height: 120, borderRadius: 60, background: 'linear-gradient(90deg,#7A2440,#943498)', display: 'flex', alignItems: 'center', padding: '0 30px', gap: 20 }}>
          <div style={{ padding: 6, background: C.white, borderRadius: 10 }}>
            <Qr size={74} />
          </div>
          <div style={{ ...display(115, 800), fontSize: 30, color: C.blush }}>Wristbands</div>
        </Card>
      </div>
      <Sfx name="click" at={8} volume={0.3} />
      <Sfx name="whoosh" at={tQr} volume={0.25} />
      <Sfx name="pop" at={tScreens + 4} volume={0.35} />
      <Sfx name="pop" at={tFlyers + 4} volume={0.35} />
      <Sfx name="pop" at={tBands + 4} volume={0.35} />
    </AbsoluteFill>
  );
};

/* ---------- 5. Fan ---------- */

const PHONE_W = 400;
const fanShot = (name: string, views: Array<[number, { x: number; y: number; w: number }]> = [[0, { x: 0, y: 0, w: W3 }]]) => (
  <ScreenImg src={`screens/fan/${name}.png`} imgW={W3} screenW={PHONE_W} views={views} />
);

const Tap: React.FC<{ at: number; x: number; y: number }> = ({ at: t, x, y }) => {
  const f = useCurrentFrame();
  const p = interpolate(f, [t, t + 14], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  if (f < t || p >= 1) return null;
  return (
    <div
      style={{
        position: 'absolute',
        left: x - 50 * p,
        top: y - 50 * p,
        width: 100 * p,
        height: 100 * p,
        borderRadius: '50%',
        background: `rgba(255,241,246,${0.45 * (1 - p)})`,
        border: `3px solid rgba(255,241,246,${1 - p})`,
      }}
    />
  );
};

const POINTS = [
  { phrase: 'friends', title: 'Everyone who filmed gets credit', sub: 'Up to 10 names on one upload' },
  { phrase: 'consent', title: 'Consent on record', sub: 'Versioned text, time, salted IP hash' },
  { phrase: 'ten clips', title: '10 clips × 15 seconds', sub: 'Straight from the camera roll' },
  { phrase: 'too long', title: 'Too long? Caught on the phone', sub: 'Before a single byte uploads' },
];

export const Fan: React.FC = () => {
  const f = useCurrentFrame();
  const t = {
    who: at('fan', 'add the friends', -4),
    consent: at('fan', 'give their consent', -4),
    pick: at('fan', 'send up to', -4),
    reject: at('fan', 'a clip that', -4),
    done: Math.max(at('fan', 'a clip that') + 70, voEnd('fan') - 6),
  };
  const phone = useSpring(0, { damping: 18, stiffness: 100 });
  const kick = useProgress(4, 14);
  const tapY = 82 + 14 + (866 * 600) / 844;
  return (
    <AbsoluteFill>
      <PhotoBg src="footage/crowd-phones.png" dim={0.62} blur={16} zoom={[1.15, 1.25]} />
      <div
        style={{
          position: 'absolute',
          left: 300,
          top: 82,
          transform: `translateY(${(1 - phone) * 500}px) rotate(${(1 - phone) * -8}deg)`,
        }}
      >
        <Phone width={PHONE_W}>
          <SlideStack
            width={PHONE_W}
            items={[
              { at: 0, node: fanShot('1-landing') },
              { at: t.who, node: fanShot('2-who') },
              { at: t.consent, node: fanShot('3-consent') },
              { at: t.pick, node: fanShot('5-picked') },
              {
                at: t.reject,
                node: fanShot('5-rejected', [
                  [t.reject, { x: 0, y: 0, w: W3 }],
                  [t.reject + 30, { x: 20, y: 820, w: 1130 }],
                ]),
              },
              { at: t.done, node: fanShot('9-done') },
            ]}
          />
        </Phone>
      </div>
      {[t.who, t.consent, t.pick, t.done].map((x) => (
        <Tap key={x} at={x - 6} x={300 + 14 + PHONE_W / 2} y={tapY} />
      ))}
      <Kicker style={{ position: 'absolute', left: 900, top: 150, opacity: kick }}>The fan page, from the QR code</Kicker>
      <div style={{ position: 'absolute', left: 900, top: 220, display: 'flex', flexDirection: 'column', gap: 44 }}>
        {POINTS.map((p) => {
          const st = at('fan', p.phrase, -2);
          const s = interpolate(f, [st, st + 14], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease });
          return (
            <div key={p.title} style={{ display: 'flex', gap: 28, alignItems: 'center', opacity: s, transform: `translateX(${(1 - s) * 60}px)` }}>
              <div
                style={{
                  width: 76,
                  height: 76,
                  borderRadius: '50%',
                  flex: 'none',
                  display: 'grid',
                  placeItems: 'center',
                  background: p.phrase === 'too long' ? C.danger : C.success,
                  color: C.wine,
                  ...display(100, 900),
                  fontSize: 40,
                }}
              >
                <svg width={40} height={40} viewBox="0 0 24 24" fill="none" stroke={C.wine} strokeWidth={3.2} strokeLinecap="round" strokeLinejoin="round">
                  <path d={p.phrase === 'too long' ? 'M6 6l12 12M18 6L6 18' : 'M5 12.5l4.5 4.5L19 7.5'} />
                </svg>
              </div>
              <div>
                <div style={{ ...display(112, 900), fontSize: 58, color: C.blush }}>{p.title}</div>
                <div style={{ ...body(500), fontSize: 28, color: C.blushSoft, marginTop: 6 }}>{p.sub}</div>
              </div>
            </div>
          );
        })}
      </div>
      <Grain opacity={0.05} />
      <Sfx name="whoosh" at={2} volume={0.3} />
      {[t.who, t.consent, t.pick, t.done].map((x) => (
        <Sfx key={x} name="click" at={x - 6} volume={0.3} />
      ))}
      <Sfx name="pop" at={t.reject + 6} volume={0.3} />
      <Sfx name="success" at={t.done + 4} volume={0.35} />
    </AbsoluteFill>
  );
};

/* ---------- 6. Live ---------- */

const LIVE_W = 1180;
const SCREEN = { left: 610 + (LIVE_W * 1.16 - (LIVE_W + 2 * Math.round(LIVE_W * 0.018))) / 2 + Math.round(LIVE_W * 0.018), top: 130 + Math.round(LIVE_W * 0.018) * 1.4 };
const LIVE_VIEW_Y = 400;
const sc = LIVE_W / W2;
const tile = (i: number) => ({ x: SCREEN.left + (180 + i * 370) * sc, y: SCREEN.top + (1068 - LIVE_VIEW_Y) * sc, w: 306 * sc, h: 472 * sc });

export const Live: React.FC = () => {
  const f = useCurrentFrame();
  const tLand = at('live', 'land', -10);
  const tLive = at('live', 'live', 0);
  const tChecked = at('live', 'checked');
  const enter = useSpring(0, { damping: 20, stiffness: 100 });
  const toast = useSpring(tLive + 4, { damping: 15, stiffness: 140 });
  const count = Math.round(keys(f, [[tLand + 10, 52], [tLand + 30, 55]]));
  const pulse = 0.5 + 0.5 * Math.sin(f / 5);
  return (
    <AbsoluteFill>
      <PaperBg />
      <div style={{ position: 'absolute', left: 610, top: 130, transform: `translateX(${(1 - enter) * 300}px)`, opacity: enter }}>
        <Laptop screenWidth={LIVE_W}>
          <ScreenImg
            src="screens/light/clips.png"
            imgW={W2}
            screenW={LIVE_W}
            views={[[0, { x: 0, y: LIVE_VIEW_Y, w: W2 }]]}
          />
        </Laptop>
      </div>
      <div
        style={{
          position: 'absolute',
          left: SCREEN.left + 2340 * sc,
          top: SCREEN.top + (790 - LIVE_VIEW_Y) * sc,
          ...display(105, 900),
          fontSize: 30,
          color: C.ink,
          background: C.paper,
          padding: '2px 10px',
          opacity: enter,
        }}
      >
        {count} shown
      </div>
      <div
        style={{
          position: 'absolute',
          left: SCREEN.left + 400 * sc,
          top: SCREEN.top + (800 - LIVE_VIEW_Y) * sc,
          display: 'flex',
          alignItems: 'center',
          gap: 8,
          padding: '6px 14px',
          borderRadius: 999,
          background: '#EDE3FF',
          color: C.violet,
          ...body(700),
          fontSize: 20,
          opacity: enter,
        }}
      >
        <span style={{ width: 10, height: 10, borderRadius: '50%', background: C.violet, opacity: 0.4 + 0.6 * pulse }} />
        Live
      </div>
      <div style={{ position: 'absolute', left: 120, top: 300, transform: `translateX(${(1 - enter) * -200}px)` }}>
        <Phone width={230}>{fanShot('9-done', [[0, { x: 0, y: 0, w: W3 }]])}</Phone>
      </div>
      {['fan-2', 'fan-5', 'fan-6'].map((k, i) => {
        const t0 = tLand + i * 6;
        const p = interpolate(f, [t0, t0 + 22], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease });
        if (f < t0) return null;
        const to = tile(i);
        const from = { x: 120 + 8 + 115 - 40, y: 300 + 8 + 250 - 70, w: 80, h: 140 };
        const x = from.x + (to.x - from.x) * p;
        const y = from.y + (to.y - from.y) * p - Math.sin(p * Math.PI) * 180;
        const w = from.w + (to.w - from.w) * p;
        const h = from.h + (to.h - from.h) * p;
        const ready = f > tChecked + i * 4;
        return (
          <React.Fragment key={k}>
            <div style={{ position: 'absolute', left: x, top: y, width: w, height: h, borderRadius: 10, overflow: 'hidden', boxShadow: `0 ${20 * (1 - p) + 6}px ${30 * (1 - p) + 10}px rgba(29,16,38,.35)` }}>
              <Img src={staticFile(`footage/${k}.png`)} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
            </div>
            {p >= 1 && (
              <div style={{ position: 'absolute', left: to.x + 4, top: to.y + to.h + 12, transform: `scale(${ready ? 1 : 0.9})`, opacity: ready ? 1 : 0.8 }}>
                <Chip size={15} bg={ready ? '#E3F5EA' : '#EDE3FF'} fg={ready ? C.successInk : C.violet} style={{ boxShadow: '0 0 0 1.5px currentColor inset' }}>
                  {ready ? '✓ Ready' : '● Checking'}
                </Chip>
              </div>
            )}
          </React.Fragment>
        );
      })}
      <div
        style={{
          position: 'absolute',
          left: SCREEN.left + LIVE_W - 560,
          top: SCREEN.top + 620,
          width: 520,
          padding: '20px 22px',
          display: 'flex',
          alignItems: 'center',
          gap: 16,
          borderRadius: 18,
          background: C.white,
          boxShadow: '0 24px 50px -16px rgba(29,16,38,.4), 0 0 0 1px #E5DAF1',
          transform: `translateY(${(1 - toast) * 140}px)`,
          opacity: toast,
        }}
      >
        <span style={{ width: 14, height: 14, borderRadius: '50%', background: C.violet }} />
        <div style={{ flex: 1, ...body(600), fontSize: 24, color: C.ink }}>3 new clips for Selene Arcade</div>
        <div style={{ ...body(700), fontSize: 20, color: C.white, background: C.burgundy, borderRadius: 999, padding: '10px 18px' }}>View</div>
      </div>
      <Kicker color={C.burgundy} style={{ position: 'absolute', left: 120, top: 200, opacity: enter }}>
        Live on the dashboard
      </Kicker>
      {[0, 1, 2].map((i) => (
        <Sfx key={i} name="pop" at={tLand + i * 6 + 20} volume={0.35} />
      ))}
      <Sfx name="ping" at={tLive + 4} volume={0.35} />
    </AbsoluteFill>
  );
};
