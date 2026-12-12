import { Play } from 'lucide-react';
import type { ReactNode } from 'react';
import { ConcertFrame } from '../brand/ConcertFrame';
import type { CriterionKey } from '../brand/geometry';
import { CriteriaRadar } from '../charts/radar';
import { RetentionCurve, type DropEvent } from '../charts/retention';
import { FEOScore, ScoreBreakdownBar, type FeoParts } from '../charts/score';
import type { PersonaInfo } from '../charts/frame';
import { Button } from '../components/button';
import { Chip } from '../components/chip';
import { Formula, Why } from '../components/overlay';
import { cn } from '../lib/cn';
import { fmtTime, pct } from '../lib/format';

export interface CandidateData {
  id: string;
  /** "A", "B", "C"… Letters are names; the rank is shown separately. */
  letter: string;
  rank: number;
  durationS: number;
  feo: number | null;
  parts?: FeoParts;
  shareIntent?: number;
  watchThrough?: number;
  criteria?: Record<CriterionKey, number>;
  retention?: number[];
  drops?: DropEvent[];
  editorNote?: string;
  polarizing?: {
    spread: number;
    high: { name: string; score: number };
    low: { name: string; score: number };
  };
  posterUrl?: string | null;
  seed?: number;
}

function Poster({
  c,
  className,
  small = false,
  onPlay,
}: {
  c: CandidateData;
  className?: string;
  small?: boolean;
  onPlay?: () => void;
}) {
  return (
    <div
      className={cn(
        'relative overflow-hidden bg-wine-950',
        small ? 'rounded-md' : 'rounded-[30px]',
        className,
      )}
    >
      {c.posterUrl ? (
        <img src={c.posterUrl} alt="" className="absolute inset-0 size-full object-cover" />
      ) : (
        <ConcertFrame seed={c.seed ?? c.letter.charCodeAt(0)} className="absolute inset-0" />
      )}
      <button
        type="button"
        onClick={onPlay}
        aria-label={`Play Video ${c.letter}`}
        className={cn(
          'absolute left-1/2 top-1/2 grid -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-white text-lilac-900 shadow-e2 transition-transform duration-(--duration-fast) ease-spring hover:scale-105',
          small ? 'size-12' : 'size-[76px]',
        )}
      >
        <Play
          className={cn('translate-x-[2px] fill-current', small ? 'size-5' : 'size-7')}
          aria-hidden
        />
      </button>
      {!small && (
        <span className="absolute bottom-4 right-4 rounded-full bg-wine-950/70 px-3.5 py-[7px] text-sm text-white tabular">
          {fmtTime(c.durationS)}
        </span>
      )}
    </div>
  );
}

export function PolarizingChip({ c }: { c: CandidateData }) {
  if (!c.polarizing) return null;
  const p = c.polarizing;
  return (
    <Why
      label={`Video ${c.letter} is polarizing. Why?`}
      title={`Why Video ${c.letter} is polarizing`}
      trigger={<Chip tone="soft">Polarizing</Chip>}
      className="rounded-full hover:no-underline"
    >
      <p>Personas disagree by {p.spread} points (over 20 counts as polarizing).</p>
      <Formula>
        Highest: {p.high.name} {p.high.score}. Lowest: {p.low.name} {p.low.score}.
      </Formula>
    </Why>
  );
}

/**
 * The winner CandidateCard (DESIGN §8, results board): big poster, the disc score, breakdown, radar,
 * retention, editor's notes and Pick.
 */
export function WinnerCard({
  c,
  personas,
  onPick,
  onPlay,
  onDropSelect,
  pickLabel,
  picked = false,
  animateScore = false,
  className,
}: {
  c: CandidateData;
  personas: PersonaInfo[];
  onPick?: () => void;
  onPlay?: () => void;
  onDropSelect?: (personaKey: string) => void;
  pickLabel?: string;
  picked?: boolean;
  animateScore?: boolean;
  className?: string;
}) {
  return (
    <article
      aria-label={`Top pick, Video ${c.letter}`}
      className={cn(
        'grid min-w-0 grid-cols-[repeat(auto-fit,minmax(min(300px,100%),1fr))] gap-7 rounded-2xl bg-card p-4 shadow-e3 sm:p-6',
        className,
      )}
    >
      <div className="min-w-0">
        <div className="relative">
          <Poster c={c} className="h-[360px] sm:h-[520px]" onPlay={onPlay} />
          <span className="absolute left-4 top-4 rounded-full bg-white px-3.5 py-[7px] text-sm font-semibold text-lilac-900">
            Top pick, Video {c.letter}
          </span>
        </div>
        {c.criteria ? (
          <div className="flex justify-center pt-[18px]">
            <CriteriaRadar
              values={c.criteria}
              candidateLabel={`Video ${c.letter}`}
              size={250}
              title="What the personas rate"
              className="w-full max-w-[362px]"
            />
          </div>
        ) : null}
      </div>
      <div className="flex min-w-0 flex-col gap-[22px]">
        <div className="flex flex-wrap items-center gap-5 sm:flex-nowrap">
          <FEOScore
            value={c.feo}
            rank={1}
            candidateLabel={`Video ${c.letter}`}
            parts={c.parts}
            animate={animateScore}
          />
          <div className="flex min-w-0 flex-col gap-1.5">
            <span className="font-display text-display-sm font-extrabold font-wide tracking-[-0.02em]">
              FEO score
            </span>
            {c.shareIntent != null && c.watchThrough != null ? (
              <span className="text-sm text-muted-foreground tabular">
                <Why
                  label={`${pct(c.shareIntent / 100)} would share. Why?`}
                  title="Share intent"
                  trigger={<>{Math.round(c.shareIntent)}% would share.</>}
                >
                  <p>
                    The weighted mean of each persona's "would share" score (0–100), weighted by
                    share of fans.
                  </p>
                </Why>{' '}
                <Why
                  label={`${Math.round(c.watchThrough)}% watch to the end. Why?`}
                  title="Watch-through"
                  trigger={<>{Math.round(c.watchThrough)}% watch to the end.</>}
                >
                  <p>
                    The retention curve's value at the last second: the weighted share of personas
                    still watching at {fmtTime(c.durationS)}.
                  </p>
                </Why>
              </span>
            ) : null}
            <PolarizingChip c={c} />
          </div>
        </div>
        {c.feo != null && c.parts ? (
          <ScoreBreakdownBar
            feo={c.feo}
            parts={c.parts}
            candidateLabel={`Video ${c.letter}`}
            animate={animateScore}
          />
        ) : null}
        {c.retention ? (
          <RetentionCurve
            title="Predicted retention"
            retention={c.retention}
            drops={c.drops ?? []}
            personas={personas}
            candidateLabel={`Video ${c.letter}`}
            onDropSelect={onDropSelect}
          />
        ) : null}
        {c.editorNote ? (
          <p className="m-0 rounded-[22px] bg-muted px-[18px] py-4 text-sm leading-normal">
            <strong className="font-semibold">Editor's notes.</strong> {c.editorNote}
          </p>
        ) : null}
        {onPick ? (
          <Button size="lg" className="w-full" onClick={onPick} disabled={picked}>
            {pickLabel ?? `Pick Video ${c.letter}`}
          </Button>
        ) : null}
      </div>
    </article>
  );
}

/** Runner-up CandidateCard: poster, score, mini retention, one-line note, Pick (secondary). */
export function RunnerUpCard({
  c,
  personas,
  onPick,
  onPlay,
  picked = false,
  footer,
  className,
}: {
  c: CandidateData;
  personas: PersonaInfo[];
  onPick?: () => void;
  onPlay?: () => void;
  picked?: boolean;
  footer?: ReactNode;
  className?: string;
}) {
  return (
    <article
      aria-label={`Rank ${c.rank}, Video ${c.letter}`}
      className={cn(
        'grid min-w-0 grid-cols-[minmax(96px,132px)_1fr] gap-[18px] rounded-[32px] bg-card p-[18px] shadow-e1',
        className,
      )}
    >
      <Poster c={c} small className="h-[234px]" onPlay={onPlay} />
      <div className="flex min-w-0 flex-col gap-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-sm font-semibold">
            #{c.rank}, Video {c.letter}
          </span>
          <PolarizingChip c={c} />
        </div>
        <div className="flex items-baseline gap-2">
          <FEOScore
            value={c.feo}
            rank={c.rank}
            size="md"
            candidateLabel={`Video ${c.letter}`}
            parts={c.parts}
          />
          <span className="text-sm text-muted-foreground">FEO</span>
        </div>
        {c.retention ? (
          <RetentionCurve
            compact
            height={70}
            tone="link"
            retention={c.retention}
            drops={c.drops ?? []}
            personas={personas}
            candidateLabel={`Video ${c.letter}`}
          />
        ) : null}
        {c.editorNote ? (
          <p className="text-xs text-muted-foreground">{c.editorNote.split(/(?<=\.)\s/)[0]}</p>
        ) : null}
        {footer}
        {onPick ? (
          <Button variant="secondary" className="mt-auto w-full" onClick={onPick} disabled={picked}>
            Pick Video {c.letter}
          </Button>
        ) : null}
      </div>
    </article>
  );
}

/** "33 fans filmed Video A": the burgundy band that appears after the pick. */
export function CreditsBand({
  fans,
  clips,
  letter,
  action,
}: {
  fans: number;
  clips: number;
  letter: string;
  action: ReactNode;
}) {
  return (
    <section className="flex flex-wrap items-center justify-between gap-[18px] rounded-xl bg-burgundy-700 px-7 py-[26px] text-white">
      <div className="flex flex-col gap-1.5">
        <h2 className="font-display text-[28px] font-extrabold leading-tight font-wider">
          {fans} fans filmed Video {letter}
        </h2>
        <p className="text-base text-burgundy-100">
          {clips} of their clips made the cut. Credit them when you post.
        </p>
      </div>
      {action}
    </section>
  );
}

/** After a pick: "Video A it is. Time to thank 33 fans." with its actions. It rises in once. */
export function PickedBanner({
  letter,
  fans,
  actions,
}: {
  letter: string;
  fans: number;
  actions: ReactNode;
}) {
  return (
    <div
      role="status"
      className="flex animate-pop flex-wrap items-center justify-between gap-3.5 rounded-[30px] bg-lilac-900 px-[22px] py-[18px] text-white dark:bg-popover dark:shadow-[0_0_0_1px_var(--border)]"
    >
      <span className="font-display text-display-xs font-extrabold [font-stretch:110%] [font-variation-settings:'wdth'_110]">
        Video {letter} it is. Time to thank {fans} fans.
      </span>
      <div className="flex flex-wrap gap-2.5">{actions}</div>
    </div>
  );
}
