import { useId } from 'react';
import { MARK_PATH, SunsetGradientDef } from '../brand';
import { Formula, Why } from '../components/overlay';
import { Skeleton } from '../components/feedback';
import { cn } from '../lib/cn';
import { NumberRoll } from '../motion';
import { ChartFrame, DataTable } from './frame';

export interface FeoParts {
  absolute: number;
  relative: number;
  craft: number;
}
export const FEO_WEIGHTS_DEFAULT: FeoParts = { absolute: 0.5, relative: 0.3, craft: 0.2 };

export function feoContributions(parts: FeoParts, weights: FeoParts = FEO_WEIGHTS_DEFAULT) {
  return {
    absolute: weights.absolute * parts.absolute,
    relative: weights.relative * parts.relative,
    craft: weights.craft * parts.craft,
  };
}

/** Round the three contributions so they add up to the FEO score exactly (largest remainder). */
export function roundedContributions(
  feo: number,
  parts: FeoParts,
  weights: FeoParts = FEO_WEIGHTS_DEFAULT,
): FeoParts {
  const c = feoContributions(parts, weights);
  const keys = ['absolute', 'relative', 'craft'] as const;
  const floors = keys.map((k) => Math.floor(c[k]));
  let left = feo - floors.reduce((a, b) => a + b, 0);
  const order = keys.map((k, i) => ({ i, rem: c[k] - floors[i]! })).sort((a, b) => b.rem - a.rem);
  for (const o of order) {
    if (left <= 0) break;
    floors[o.i]! += 1;
    left -= 1;
  }
  return { absolute: floors[0]!, relative: floors[1]!, craft: floors[2]! };
}

/** "84 = 0.5 × 81 absolute + 0.3 × 88 relative + 0.2 × 85 craft" */
export function feoFormula(feo: number, parts: FeoParts, weights: FeoParts = FEO_WEIGHTS_DEFAULT) {
  return `${feo} = ${weights.absolute} × ${parts.absolute} absolute + ${weights.relative} × ${parts.relative} relative + ${weights.craft} × ${parts.craft} craft`;
}

export interface FEOScoreProps {
  /** null while the Swarm is still scoring: a skeleton disc and "Scoring…", never a guessed number. */
  value: number | null;
  candidateLabel: string;
  rank?: number;
  size?: 'xl' | 'lg' | 'md' | 'sm';
  parts?: FeoParts;
  weights?: FeoParts;
  /** Roll from 0 the first time a score resolves; false on revisits. */
  animate?: boolean;
  className?: string;
}

const NUM_SIZE = {
  xl: 'text-score-xl',
  lg: 'text-score-lg',
  md: 'text-score-md',
  sm: 'text-score-sm',
} as const;

/**
 * The FEO score (DESIGN §9): rank 1 gets the sunset disc with the number in its left piece;
 * other ranks get tall numerals (ink in light, rose in dark). Opens the "Why?" formula.
 */
export function FEOScore({
  value,
  candidateLabel,
  rank = 1,
  size,
  parts,
  weights = FEO_WEIGHTS_DEFAULT,
  animate = false,
  className,
}: FEOScoreProps) {
  const gid = useId();
  const disc = rank === 1;
  const s = size ?? (disc ? 'lg' : 'md');
  const label =
    value === null ? `FEO score for ${candidateLabel}: scoring` : `FEO score ${value} out of 100`;

  if (value === null) {
    return (
      <div className={cn('flex items-center gap-3', className)} role="status" aria-label={label}>
        <Skeleton className={cn('rounded-full', disc ? 'size-[168px]' : 'h-16 w-20 rounded-sm')} />
        <span className="text-sm font-medium text-muted-foreground">Scoring…</span>
      </div>
    );
  }

  const number = (
    <NumberRoll
      value={value}
      animateOnMount={animate}
      className={cn(
        'font-display font-tall font-black leading-[0.85]',
        disc ? 'text-[78px]' : NUM_SIZE[s],
      )}
    />
  );

  const visual = disc ? (
    <span className="relative grid size-[168px] shrink-0 place-items-center">
      <svg
        viewBox="0 0 100 100"
        aria-hidden
        className={cn('absolute inset-0 size-full', animate && 'animate-pop')}
      >
        <SunsetGradientDef id={gid} />
        <path fillRule="evenodd" fill={`url(#${CSS.escape(gid)})`} d={MARK_PATH} />
      </svg>
      <span className="relative mr-[34px] text-white [text-shadow:0_2px_18px_rgb(28_11_22/0.35)]">
        {number}
      </span>
    </span>
  ) : (
    <span className="text-foreground dark:text-primary">{number}</span>
  );

  if (!parts) {
    return (
      <span role="img" aria-label={label} className={cn('inline-flex', className)}>
        {visual}
      </span>
    );
  }

  const r = roundedContributions(value, parts, weights);
  return (
    <Why
      label={`${label}. Why ${value}?`}
      className={cn('inline-flex rounded-full', className)}
      title={`Why ${candidateLabel} scores ${value}`}
      trigger={visual}
    >
      <Formula>{feoFormula(value, parts, weights)}</Formula>
      <p>
        Absolute appeal ({parts.absolute}) is the weighted mean of the persona scores. Relative (
        {parts.relative}) ranks it against the other candidates of this render. Craft ({parts.craft}
        ) is the editor's score.
      </p>
      <p className="tabular">
        Contributions: {r.absolute} + {r.relative} + {r.craft} = {value}.
      </p>
    </Why>
  );
}

/**
 * Three segments (absolute burgundy, relative violet, craft violet-200), each labelled with its
 * contribution. Totals equal the FEO score.
 */
export function ScoreBreakdownBar({
  feo,
  parts,
  weights = FEO_WEIGHTS_DEFAULT,
  candidateLabel,
  animate = false,
  className,
}: {
  feo: number;
  parts: FeoParts;
  weights?: FeoParts;
  candidateLabel: string;
  animate?: boolean;
  className?: string;
}) {
  const c = feoContributions(parts, weights);
  const r = roundedContributions(feo, parts, weights);
  const segs = [
    {
      key: 'absolute',
      label: 'Absolute',
      value: c.absolute,
      shown: r.absolute,
      raw: parts.absolute,
      w: weights.absolute,
      cls: 'bg-primary',
    },
    {
      key: 'relative',
      label: 'Relative',
      value: c.relative,
      shown: r.relative,
      raw: parts.relative,
      w: weights.relative,
      cls: 'bg-link',
    },
    {
      key: 'craft',
      label: 'Craft',
      value: c.craft,
      shown: r.craft,
      raw: parts.craft,
      w: weights.craft,
      cls: 'bg-violet-200 dark:bg-violet-100',
    },
  ];
  const summary = `${candidateLabel}'s FEO score ${feo} = absolute ${r.absolute} + relative ${r.relative} + craft ${r.craft}.`;
  return (
    <ChartFrame
      summary={summary}
      className={className}
      hideToggle
      table={
        <DataTable
          caption={summary}
          columns={[
            { key: 'part', label: 'Part' },
            { key: 'score', label: 'Score', numeric: true },
            { key: 'weight', label: 'Weight', numeric: true },
            { key: 'contribution', label: 'Contribution', numeric: true },
          ]}
          rows={segs.map((s) => ({
            part: s.label,
            score: s.raw,
            weight: s.w,
            contribution: s.value.toFixed(1),
          }))}
        />
      }
    >
      <div className="flex flex-col gap-2.5">
        <div className="flex gap-1" aria-hidden>
          {segs.map((s, i) => (
            <div
              key={s.key}
              className={cn('h-3 rounded-[6px] origin-left', s.cls, animate && 'animate-grow')}
              style={{
                flex: `${s.value} 1 0`,
                animationDelay: animate ? `${i * 60}ms` : undefined,
              }}
            />
          ))}
        </div>
        <ul className="m-0 flex list-none flex-wrap gap-x-[18px] gap-y-1 p-0 text-sm text-muted-foreground">
          {segs.map((s) => (
            <li key={s.key} className="flex items-center gap-1.5 tabular">
              <span aria-hidden className={cn('size-2.5 rounded-full', s.cls)} />
              {s.label} {s.shown}
            </li>
          ))}
        </ul>
      </div>
    </ChartFrame>
  );
}
