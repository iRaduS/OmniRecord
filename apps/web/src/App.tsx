import {
  Button,
  Chip,
  FEOScore,
  Lockup,
  Mark,
  PersonaSigil,
  RetentionCurve,
  ScoreBreakdownBar,
  SunsetDisc,
  ThemeToggle,
  cn,
  qrModel,
  type PersonaInfo,
} from '@omnirecord/ui';
import { QrCode, Upload, Clapperboard, Users, Trophy, VideoOff } from 'lucide-react';
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { DEMO_DROPS, DEMO_RETENTION } from './demo';

const ADMIN_URL = import.meta.env.VITE_ADMIN_URL ?? 'http://localhost:5174';

const PERSONAS: PersonaInfo[] = [
  { key: 'rave-kid', name: 'Rave Kid', weight: 0.28, slot: 1 },
  { key: 'superfan', name: 'Superfan', weight: 0.24, slot: 2 },
  { key: 'casual-scroller', name: 'Casual Scroller', weight: 0.21, slot: 3 },
  { key: 'audio-purist', name: 'Audio Purist', weight: 0.15, slot: 4 },
  { key: 'aesthetic-curator', name: 'Aesthetic Curator', weight: 0.12, slot: 5 },
];

/** One section per screen at 1440 × 900 (DESIGN §11). */
function Screen({
  id,
  children,
  className,
  labelledBy,
}: {
  id?: string;
  children: ReactNode;
  className?: string;
  labelledBy: string;
}) {
  return (
    <section
      id={id}
      aria-labelledby={labelledBy}
      className={cn(
        'flex scroll-mt-4 flex-col justify-center py-16 lg:min-h-svh lg:py-20',
        className,
      )}
    >
      <div className="mx-auto flex w-full max-w-[1280px] flex-col gap-10 px-5 md:px-8 xl:px-10">
        {children}
      </div>
    </section>
  );
}

function H2({ id, children, className }: { id: string; children: ReactNode; className?: string }) {
  return (
    <h2
      id={id}
      className={cn(
        'max-w-[22ch] font-display text-[34px] font-extrabold leading-[1.08] tracking-[-0.025em] [font-stretch:115%] [font-variation-settings:"wdth"_115] md:text-[44px] xl:text-[52px]',
        className,
      )}
    >
      {children}
    </h2>
  );
}

const ctaPrimary =
  'inline-flex h-[58px] items-center justify-center rounded-full bg-primary px-[30px] text-[17px] font-semibold text-primary-foreground transition-[background-color,transform] duration-(--duration-fast) hover:bg-primary-hover active:scale-[.98]';
const ctaSecondary =
  'inline-flex h-[58px] items-center justify-center rounded-full bg-card px-[30px] text-[17px] font-semibold text-foreground shadow-[inset_0_0_0_1.5px_var(--foreground)] transition-[background-color,transform] duration-(--duration-fast) hover:bg-muted active:scale-[.98]';

/** Size, entrance delay and where each clip drifts as the hero scrolls away (scroll.css). */
const FRAMES = [
  { w: 118, h: 210, mb: 0, delay: 490, seed: 11, exit: ['-150px', '-20px', '-9deg', 1] },
  { w: 136, h: 242, mb: 34, delay: 370, seed: 12, exit: ['-70px', '-70px', '-4deg', 1] },
  { w: 158, h: 281, mb: 68, delay: 250, seed: 13, exit: ['0px', '-120px', '0deg', 1.12] },
  { w: 136, h: 242, mb: 34, delay: 370, seed: 14, exit: ['70px', '-70px', '4deg', 1] },
  { w: 118, h: 210, mb: 0, delay: 490, seed: 15, exit: ['150px', '-20px', '9deg', 1] },
] as const;

function Hero() {
  return (
    <header className="hero relative isolate overflow-clip lg:min-h-svh">
      <div className="mx-auto flex max-w-[1280px] flex-col gap-8 px-5 pb-16 pt-[26px] md:px-8 xl:px-10">
        <nav aria-label="Main" className="flex flex-wrap items-center justify-between gap-5">
          <a href="#top" className="rounded-full" aria-label="OmniRecord, top of the page">
            <Lockup size={22} />
          </a>
          <div className="flex flex-wrap items-center gap-2 md:gap-7">
            <ul className="m-0 hidden list-none items-center gap-7 p-0 md:flex">
              {[
                ['#how', 'How it works'],
                ['#feo', 'FEO score'],
                ['#who', 'Who it is for'],
              ].map(([href, label]) => (
                <li key={href}>
                  <a
                    href={href}
                    className="inline-flex min-h-11 items-center rounded-full text-sm text-foreground underline-offset-[6px] hover:underline"
                  >
                    {label}
                  </a>
                </li>
              ))}
            </ul>
            <ThemeToggle compact />
            <Button asChild className="hidden sm:inline-flex">
              <a href={ADMIN_URL}>Open dashboard</a>
            </Button>
          </div>
        </nav>
        <section
          id="top"
          aria-labelledby="hero-h1"
          className="flex flex-col gap-[26px] pt-6 lg:pt-[30px]"
        >
          <h1
            id="hero-h1"
            className="max-w-[14ch] animate-swell font-display text-[clamp(44px,6vw,92px)] font-black leading-[1.02] tracking-[-0.03em] [font-stretch:125%]"
          >
            Made by the crowd. Ranked by the fans it is for.
          </h1>
          <div className="relative flex flex-wrap items-end justify-between gap-10 xl:flex-nowrap">
            {/* The sunset disc as a poster shape: cropped by the right edge, behind nothing but the clip row. */}
            <div
              aria-hidden
              className="pointer-events-none absolute -bottom-[260px] right-[calc((100%-100vw)/2-210px)] -z-10 w-[480px] animate-pop md:-bottom-[300px] md:w-[620px] xl:-top-[70px] xl:bottom-auto xl:right-[calc((100%-100vw)/2-170px)] xl:w-[720px]"
              style={{ animationDuration: '1200ms' }}
            >
              <div className="hero-disc">
                <SunsetDisc className="w-full" />
              </div>
            </div>
            <div className="flex max-w-[440px] flex-col gap-[22px] xl:max-w-[420px]">
              <p className="text-lg text-muted-foreground">
                Fans upload clips from a QR code at the show. OmniMix-1 edits them into candidates,
                and AI personas built from your fan base score each one, so you post the edit they
                will actually watch.
              </p>
              <div className="flex flex-wrap gap-3">
                <a href={ADMIN_URL} className={ctaPrimary}>
                  Open dashboard
                </a>
                <a href="#how" className={ctaSecondary}>
                  See how it works
                </a>
              </div>
              <p className="text-sm text-muted-foreground">
                Our answer to the hackstage.ai jackpot challenge:{' '}
                <span className="font-semibold text-foreground">
                  automated content for artists.
                </span>
              </p>
            </div>
            <ol
              aria-label="Fan clips"
              tabIndex={0}
              className="-mx-5 my-0 flex w-[calc(100%+40px)] list-none snap-x snap-mandatory items-end gap-3.5 overflow-x-auto px-5 pb-2 sm:mx-0 sm:w-auto sm:overflow-visible sm:px-0"
            >
              {FRAMES.map((f, i) => (
                <li
                  key={f.seed}
                  aria-hidden
                  className="hero-clip shrink-0 snap-center"
                  style={
                    {
                      width: f.w,
                      height: f.h,
                      marginBottom: f.mb,
                      '--dx': f.exit[0],
                      '--dy': f.exit[1],
                      '--rot': f.exit[2],
                      '--s': f.exit[3],
                    } as CSSProperties
                  }
                >
                  <div
                    className="size-full overflow-hidden rounded-lg shadow-[0_30px_60px_-30px_rgb(29_16_38/0.6)] animate-drift"
                    style={{ animationDelay: `${f.delay}ms` }}
                  >
                    <img
                      src={`/img/clip-${i + 1}.webp`}
                      alt=""
                      width={f.w}
                      height={f.h}
                      className="size-full object-cover"
                      fetchPriority={i === 2 ? 'high' : undefined}
                    />
                  </div>
                </li>
              ))}
            </ol>
          </div>
        </section>
      </div>
    </header>
  );
}

const COMMENTS = [
  { who: 'MI', text: 'send us your videos from last night!!' },
  { who: 'AP', text: 'where do I send my clip? DMs?' },
  { who: 'RS', text: 'my video is 4 minutes, is that ok' },
  { who: 'IT', text: 'can you post the one from the front row' },
];

function Problem() {
  return (
    <Screen id="problem" labelledBy="problem-h2" className="sheet overflow-x-clip bg-card">
      <div className="grid grid-cols-1 items-center gap-12 lg:grid-cols-[1.15fr_1fr]">
        <div className="flex flex-col gap-8">
          <h2
            id="problem-h2"
            className="swell-in font-display text-[clamp(40px,6vw,84px)] font-black leading-[1.02] tracking-[-0.035em] [font-stretch:125%] [font-variation-settings:'wdth'_125]"
          >
            “Send us your videos.”
          </h2>
          <p className="max-w-[46ch] text-lg text-muted-foreground">
            After every concert, artists beg in the comments. What comes back is a pile of DMs
            nobody can use.
          </p>
          <ul className="m-0 flex max-w-[52ch] list-none flex-col gap-3 p-0 text-base">
            <li>
              <strong className="font-semibold">The quality is random.</strong>{' '}
              <span className="text-muted-foreground">
                Portrait, landscape, four minutes long, half of it the back of a head.
              </span>
            </li>
            <li>
              <strong className="font-semibold">Nobody asked for consent.</strong>{' '}
              <span className="text-muted-foreground">
                Who filmed it, and may the artist post it?
              </span>
            </li>
            <li>
              <strong className="font-semibold">Nobody knows which edit works.</strong>{' '}
              <span className="text-muted-foreground">
                Of ten possible cuts, which one will the fans watch to the end?
              </span>
            </li>
          </ul>
        </div>
        <div className="flex flex-col gap-3" aria-label="Comments under an artist's post">
          {COMMENTS.map((c, i) => (
            <div
              key={c.text}
              className={cn(
                'land-in flex items-center gap-3 rounded-lg bg-background p-4 shadow-e1',
                i % 2 === 1 && 'lg:ml-10',
              )}
              style={{ '--i': i } as CSSProperties}
            >
              <span
                aria-hidden
                className="grid size-10 shrink-0 place-items-center rounded-full bg-muted text-xs font-semibold"
              >
                {c.who}
              </span>
              <span className="text-base">{c.text}</span>
            </div>
          ))}
          {/* What actually comes back: a raw phone file in someone's DMs that will not play. */}
          <div
            className="land-in flex flex-col gap-2.5 rounded-lg bg-background p-4 shadow-e1 lg:ml-10"
            style={{ '--i': COMMENTS.length } as CSSProperties}
          >
            <span className="text-xs font-semibold text-muted-foreground">Direct message</span>
            <div className="flex items-center gap-3">
              <span
                aria-hidden
                className="grid h-14 w-10 shrink-0 place-items-center rounded-[10px] bg-wine-800 text-white/80 [&_svg]:size-5"
              >
                <VideoOff />
              </span>
              <span className="flex min-w-0 flex-col gap-0.5">
                <span className="truncate text-base font-medium">IMG_4411.MOV</span>
                <span className="text-sm">
                  <span className="text-muted-foreground tabular">3:58</span>{' '}
                  <span className="font-medium text-destructive">Video unavailable</span>
                </span>
              </span>
            </div>
          </div>
        </div>
      </div>
    </Screen>
  );
}

function MiniQr() {
  const { d, total } = qrModel('https://omnirecord.example/u/k7Q2sV9x');
  return (
    <svg
      viewBox={`0 0 ${total} ${total}`}
      aria-hidden
      shapeRendering="crispEdges"
      className="size-28 rounded-sm bg-white"
    >
      <path d={d} fill="var(--color-lilac-900)" />
    </svg>
  );
}

const STEPS: { title: string; text: string; icon: ReactNode; visual: ReactNode }[] = [
  {
    title: 'Scan',
    text: 'Fans scan the QR code on the screens. No app, no account.',
    icon: <QrCode aria-hidden />,
    visual: <MiniQr />,
  },
  {
    title: 'Upload',
    text: 'Up to 10 clips of 15 seconds, checked on the phone before they upload.',
    icon: <Upload aria-hidden />,
    visual: (
      <div className="flex w-full flex-col gap-2 text-xs">
        <span className="flex items-center justify-between gap-2 rounded-sm bg-background py-1.5 pl-3 pr-1.5 tabular">
          Clip 1, 14 s <Chip tone="success">In</Chip>
        </span>
        <span className="flex items-center justify-between gap-2 rounded-sm bg-background py-1.5 pl-3 pr-1.5 tabular">
          Clip 2, 17 s <Chip tone="danger">Too long</Chip>
        </span>
      </div>
    ),
  },
  {
    title: 'Mix',
    text: 'OmniMix-1 edits the pool into candidate 3-minute videos on the song.',
    icon: <Clapperboard aria-hidden />,
    visual: (
      <div className="flex items-end gap-2">
        {['A', 'B', 'C'].map((l, i) => (
          <span
            key={l}
            className="relative block overflow-hidden rounded-sm"
            style={{ width: 44, height: 78 }}
          >
            <img
              src={`/img/clip-${i + 4}.webp`}
              alt=""
              className="size-full object-cover"
              loading="lazy"
            />
            <span className="absolute bottom-1 left-1 rounded-full bg-white px-1.5 text-xs font-semibold text-lilac-900">
              {l}
            </span>
          </span>
        ))}
      </div>
    ),
  },
  {
    title: 'Swarm',
    text: 'One AI persona per fan-base segment watches every candidate and reacts.',
    icon: <Users aria-hidden />,
    visual: (
      <div className="grid grid-cols-5 gap-1.5">
        {PERSONAS.map((p) => (
          <PersonaSigil key={p.key} personaKey={p.key} slot={p.slot} size={28} />
        ))}
      </div>
    ),
  },
  {
    title: 'Pick',
    text: 'You compare the top 3, pick one and credit every fan who filmed it.',
    icon: <Trophy aria-hidden />,
    visual: (
      <span className="inline-flex h-11 items-center rounded-full bg-primary px-4 text-sm font-semibold text-primary-foreground">
        Pick Video A
      </span>
    ),
  },
];

/**
 * How it works: five cards. At desktop sizes with scroll timelines the section pins, and each card in
 * turn grows and lifts while the others wait (scroll.css). Everywhere else it is the plain grid.
 */
function How() {
  return (
    <section id="how" aria-labelledby="how-h2" className="how-track scroll-mt-4">
      <div className="how-sticky flex flex-col justify-center py-16 lg:min-h-svh lg:py-20">
        <div className="mx-auto flex w-full max-w-[1280px] flex-col gap-10 px-5 md:px-8 xl:px-10">
          <H2 id="how-h2">From the crowd's phones to one post, in five steps</H2>
          <ol className="how-cards m-0 grid list-none gap-4 p-0 [grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr))]">
            {STEPS.map((s, i) => (
              <li
                key={s.title}
                className="how-card flex min-w-0 flex-col gap-4 rounded-lg bg-card p-[22px] shadow-e1"
                style={{ '--i': i } as CSSProperties}
              >
                <div className="flex items-center justify-between">
                  <span className="font-display text-[44px] font-black leading-none font-tall tabular text-primary">
                    {i + 1}
                  </span>
                  <span className="grid size-11 place-items-center rounded-full bg-muted text-foreground [&_svg]:size-5">
                    {s.icon}
                  </span>
                </div>
                <div className="how-card-visual grid h-[140px] place-items-center overflow-hidden rounded-md bg-muted p-3">
                  <div className="how-card-zoom">{s.visual}</div>
                </div>
                <h3 className="font-display text-display-xs font-bold font-wider">{s.title}</h3>
                <p className="text-sm text-muted-foreground">{s.text}</p>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  );
}

/** True once the element has scrolled a fifth of the way into view (and stays true). */
function useSeen<T extends Element>() {
  const ref = useRef<T>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof IntersectionObserver === 'undefined') return setSeen(true);
    const io = new IntersectionObserver(
      ([e]) => {
        if (e?.isIntersecting) {
          setSeen(true);
          io.disconnect();
        }
      },
      { rootMargin: '0px 0px -20% 0px' },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return [ref, seen] as const;
}

const reducedMotion = () =>
  typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;

function Feo() {
  // The disc, its number and the bar play when they arrive, not at page load far above.
  const [scoreRef, seen] = useSeen<HTMLDivElement>();
  const still = reducedMotion();
  const play = seen && !still;
  return (
    <Screen id="feo" labelledBy="feo-h2" className="sheet bg-card">
      <div className="flex flex-col gap-3">
        <H2 id="feo-h2">One number for what the fans would watch, out of 100</H2>
        <p className="max-w-[60ch] text-lg text-muted-foreground">
          The FEO score (Feed Engine Optimization) comes from personas built on the artist's
          audience: how much each one likes the edit, how it ranks against the other cuts of the
          night, and how well it is made.
        </p>
      </div>
      <div className="grid grid-cols-1 items-start gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
        <div
          ref={scoreRef}
          className={cn('flex min-w-0 flex-col gap-7', !seen && !still && 'invisible')}
        >
          <div className="flex flex-wrap items-center gap-5">
            <FEOScore
              key={play ? 'play' : 'rest'}
              value={84}
              rank={1}
              candidateLabel="Video A"
              animate={play}
            />
            <div className="flex flex-col gap-1.5">
              <span className="font-display text-display-sm font-extrabold font-wide tracking-[-0.02em]">
                Video A
              </span>
              <span className="text-sm text-muted-foreground tabular">
                71% would share. 66% watch to the end.
              </span>
            </div>
          </div>
          <ScoreBreakdownBar
            key={play ? 'play' : 'rest'}
            animate={play}
            feo={84}
            parts={{ absolute: 81, relative: 88, craft: 85 }}
            candidateLabel="Video A"
          />
          <dl className="m-0 grid gap-4 sm:grid-cols-3">
            {[
              [
                'Absolute appeal × 0.5',
                'How much each persona likes it, weighted by its share of the fan base.',
                'bg-primary',
              ],
              [
                'Relative rank × 0.3',
                'How it ranks against the other candidates of the same night.',
                'bg-link',
              ],
              [
                'Craft × 0.2',
                "The editor's score for cuts, sound and steady shots.",
                'bg-violet-200 dark:bg-violet-100',
              ],
            ].map(([t, d, c]) => (
              <div key={t} className="flex flex-col gap-1.5">
                <dt className="flex items-center gap-2 text-sm font-semibold">
                  <span aria-hidden className={cn('size-2.5 rounded-full', c)} />
                  {t}
                </dt>
                <dd className="m-0 text-sm text-muted-foreground">{d}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div className="feo-curve flex min-w-0 flex-col gap-4 rounded-lg bg-background p-4 shadow-e1 sm:p-[22px]">
          <RetentionCurve
            title="Predicted retention, Video A"
            retention={DEMO_RETENTION}
            drops={DEMO_DROPS}
            personas={PERSONAS}
            candidateLabel="Video A"
            height={190}
          />
          <ul className="m-0 flex list-none flex-wrap gap-x-4 gap-y-2 p-0" aria-label="Personas">
            {PERSONAS.map((p) => (
              <li key={p.key} className="flex items-center gap-2 text-sm">
                <PersonaSigil personaKey={p.key} slot={p.slot} size={22} />
                {p.name}{' '}
                <span className="text-muted-foreground tabular">{Math.round(p.weight * 100)}%</span>
              </li>
            ))}
          </ul>
          <p className="text-sm text-muted-foreground">
            Every number opens: the formula, each persona's verdict, and where Casual Scroller
            scrolls away.
          </p>
        </div>
      </div>
    </Screen>
  );
}

const WHO = [
  {
    t: 'Record labels',
    d: 'Turn every show on the roster into a post the fan base has already approved.',
    img: '/img/who-1.webp',
  },
  {
    t: 'Festival and concert organizers',
    d: 'One QR code per stage. Consent, credits and the best edit, collected for you.',
    img: '/img/who-2.webp',
  },
  {
    t: 'Artist teams',
    d: 'Stop begging for clips in the comments. Thank the fans who filmed by name.',
    img: '/img/who-3.webp',
  },
];

function Who() {
  return (
    <Screen id="who" labelledBy="who-h2">
      <div className="flex flex-col gap-3">
        <H2 id="who-h2">Teams who post for an artist after every show</H2>
      </div>
      <ul className="m-0 grid list-none gap-4 p-0 [grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))]">
        {WHO.map((w, i) => (
          <li
            key={w.t}
            className="flex min-w-0 flex-col gap-4 rounded-[32px] bg-card p-[18px] shadow-e1"
          >
            <div
              className="unmask h-[220px] overflow-clip rounded-md lg:h-[300px]"
              style={{ '--i': i } as CSSProperties}
            >
              <div className="settle size-full">
                <img
                  src={w.img}
                  alt=""
                  loading="lazy"
                  className="size-full object-cover transition-transform duration-(--duration-slow) ease-out hover:scale-[1.03]"
                />
              </div>
            </div>
            <div className="flex flex-col gap-2.5 px-2 pb-2">
              <h3 className="font-display text-[24px] font-extrabold leading-tight tracking-[-0.02em] [font-stretch:110%] [font-variation-settings:'wdth'_110]">
                {w.t}
              </h3>
              <p className="text-base text-muted-foreground">{w.d}</p>
            </div>
          </li>
        ))}
      </ul>
    </Screen>
  );
}

function Close() {
  return (
    <footer className="flex flex-col lg:min-h-svh">
      <section
        aria-labelledby="close-h2"
        className="close-scene relative isolate flex flex-1 flex-col justify-center overflow-clip bg-burgundy-700 py-20 text-white"
      >
        {/* The disc rises behind the last call to action as the section arrives (scroll.css). */}
        <div
          aria-hidden
          className="pointer-events-none absolute -bottom-[26%] -right-[12%] -z-10 hidden w-[min(50vw,660px)] md:block"
        >
          <div className="sunrise">
            <SunsetDisc className="w-full" />
          </div>
        </div>
        <div className="mx-auto flex w-full max-w-[1280px] flex-col items-start gap-8 px-5 md:px-8 xl:px-10">
          <span className="mark-turn inline-flex">
            <Mark size={64} variant="white" />
          </span>
          <h2
            id="close-h2"
            className="max-w-[16ch] font-display text-[clamp(40px,6vw,84px)] font-black leading-[1.02] tracking-[-0.035em] [font-stretch:125%] [font-variation-settings:'wdth'_125]"
          >
            Your fans already filmed it. Let them pick the edit.
          </h2>
          <p className="max-w-[52ch] text-lg text-burgundy-100">
            OmniRecord is our answer to the hackstage.ai jackpot challenge, automated content for
            artists: the crowd's footage in, a scored, credited post out.
          </p>
          <a
            href={ADMIN_URL}
            className="inline-flex h-[58px] items-center justify-center rounded-full bg-burgundy-300 px-[30px] text-[17px] font-semibold text-wine-950 transition-[background-color,transform] duration-(--duration-fast) hover:bg-burgundy-200 active:scale-[.98]"
          >
            Open dashboard
          </a>
        </div>
      </section>
      <div className="mx-auto flex w-full max-w-[1280px] flex-wrap items-center justify-between gap-4 px-5 py-8 text-sm text-muted-foreground md:px-8 xl:px-10">
        <Lockup size={16} />
        <span>
          hackstage.ai, December 2026. The artist, organisation and fans in the demo are fictional.
        </span>
      </div>
    </footer>
  );
}

export function App() {
  return (
    <>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-full focus:bg-card focus:px-4 focus:py-3 focus:shadow-e2"
      >
        Skip to content
      </a>
      <div aria-hidden className="scroll-progress" />
      <Hero />
      <main id="main">
        <Problem />
        <How />
        <Feo />
        <Who />
      </main>
      <Close />
    </>
  );
}
