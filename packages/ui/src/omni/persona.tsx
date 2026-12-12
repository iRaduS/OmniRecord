import { RotateCw, TriangleAlert } from 'lucide-react';
import type { ReactNode } from 'react';
import { PersonaSigil, type PersonaSlot } from '../brand/PersonaSigil';
import { Button } from '../components/button';
import { Chip } from '../components/chip';
import { Slider, Switch } from '../components/controls';
import { Skeleton } from '../components/feedback';
import { Formula, Why } from '../components/overlay';
import { CRITERIA_LABEL, CRITERIA_ORDER, type CriterionKey } from '../brand/geometry';
import { cn } from '../lib/cn';
import { pct } from '../lib/format';

export interface PersonaCardData {
  key: string;
  name: string;
  tagline: string;
  /** 0–1 */
  weight: number;
  /** Share of the fan base from ingestion, 0–1. Shown as "of fans"; falls back to `weight`. */
  fanShare?: number;
  slot: PersonaSlot;
  enabled: boolean;
  hooksThatWork: string[];
  scrollAwayTriggers: string[];
  voiceSamples: string[];
  evidence?: string[];
  attentionSpanSeconds?: number;
  /** The segment's share on each platform, 0–1, when several were read. */
  platformShares?: Record<string, number>;
}

const PLATFORM_LABEL: Record<string, string> = {
  youtube: 'YouTube',
  instagram: 'Instagram',
  tiktok: 'TikTok',
};

function List({ title, items }: { title: string; items: string[] }) {
  if (!items.length) return null;
  return (
    <div className="flex flex-col gap-1.5">
      <h4 className="text-xs font-semibold text-muted-foreground">{title}</h4>
      <ul className="m-0 flex list-none flex-col gap-1 p-0 text-sm">
        {items.slice(0, 3).map((x) => (
          <li key={x} className="text-foreground">
            {x}
          </li>
        ))}
      </ul>
    </div>
  );
}

/**
 * PersonaCard (DESIGN §8): sigil, name, weight, tagline, hooks, scroll-away triggers, voice samples,
 * evidence, enable switch, weight slider. Disabled: 50% with a "Disabled" chip. Changes are optimistic.
 */
export function PersonaCard({
  persona,
  onEnabledChange,
  onWeightCommit,
  canEdit = true,
  className,
}: {
  persona: PersonaCardData;
  onEnabledChange?: (enabled: boolean) => void;
  /** Called when the slider is released or a key step lands; weight in 0–1. */
  onWeightCommit?: (weight: number) => void;
  canEdit?: boolean;
  className?: string;
}) {
  const p = persona;
  return (
    <article
      className={cn('flex min-w-0 flex-col gap-4 rounded-lg bg-card p-[22px] shadow-e1', className)}
    >
      <div
        className={cn(
          'flex items-start gap-3 transition-opacity duration-(--duration-fast)',
          !p.enabled && 'opacity-50',
        )}
      >
        <PersonaSigil personaKey={p.key} slot={p.slot} size={40} />
        <div className="flex min-w-0 flex-1 flex-col">
          <h3 className="font-display text-display-xs font-bold font-wider">{p.name}</h3>
          <p className="text-sm text-muted-foreground tabular">
            {pct(p.fanShare ?? p.weight)} of fans
          </p>
          {p.platformShares ? (
            <p className="text-xs text-muted-foreground tabular">
              {Object.entries(p.platformShares)
                .sort(([, a], [, b]) => b - a)
                .map(([platform, share]) => `${PLATFORM_LABEL[platform] ?? platform} ${pct(share)}`)
                .join(', ')}
            </p>
          ) : null}
        </div>
        {!p.enabled && <Chip tone="neutral">Disabled</Chip>}
      </div>
      <p className={cn('text-sm text-foreground', !p.enabled && 'opacity-50')}>{p.tagline}</p>
      <div className={cn('grid gap-4 sm:grid-cols-2', !p.enabled && 'opacity-50')}>
        <List title="Hooks that work" items={p.hooksThatWork} />
        <List title="Scrolls away when" items={p.scrollAwayTriggers} />
      </div>
      {p.voiceSamples[0] ? (
        <blockquote
          className={cn(
            'm-0 rounded-md bg-muted px-4 py-3 font-display text-[17px] font-bold leading-snug [font-stretch:105%] [font-variation-settings:"wdth"_105]',
            !p.enabled && 'opacity-50',
          )}
        >
          “{p.voiceSamples[0]}”
        </blockquote>
      ) : null}
      {p.evidence?.length ? (
        <p className={cn('text-xs text-muted-foreground', !p.enabled && 'opacity-50')}>
          Evidence: {p.evidence.slice(0, 2).join('; ')}
        </p>
      ) : null}
      {canEdit && (
        <div className="mt-auto flex flex-col gap-2 border-t border-border pt-3">
          <div className="flex min-h-11 items-center justify-between gap-3">
            <label htmlFor={`en-${p.key}`} className="text-sm font-medium">
              Include in the Swarm
            </label>
            <Switch id={`en-${p.key}`} checked={p.enabled} onCheckedChange={onEnabledChange} />
          </div>
          <div className="flex items-center gap-3">
            <span className="w-14 text-sm text-muted-foreground">Weight</span>
            <Slider
              label={`${p.name} weight`}
              min={0}
              max={100}
              step={1}
              disabled={!p.enabled}
              defaultValue={[Math.round(p.weight * 100)]}
              key={Math.round(p.weight * 100)}
              onValueCommit={(v) => onWeightCommit?.((v[0] ?? 0) / 100)}
            />
            <span className="w-10 text-right text-sm font-semibold tabular">
              {Math.round(p.weight * 100)}%
            </span>
          </div>
        </div>
      )}
    </article>
  );
}

export function PersonaCardSkeleton() {
  return (
    <div className="flex flex-col gap-4 rounded-lg bg-card p-[22px] shadow-e1" aria-hidden>
      <div className="flex items-center gap-3">
        <Skeleton className="size-10 rounded-full" />
        <div className="flex flex-1 flex-col gap-2">
          <Skeleton className="h-5 w-32" />
          <Skeleton className="h-4 w-20" />
        </div>
      </div>
      <Skeleton className="h-4 w-full" />
      <Skeleton className="h-4 w-4/5" />
      <Skeleton className="h-16 w-full rounded-md" />
    </div>
  );
}

export interface PersonaScoreParts {
  score: number;
  taste: number;
  watch: number;
  share: number;
  criteria?: Record<CriterionKey, number>;
}

export interface VerdictCardData {
  persona: { key: string; name: string; weight: number; slot: PersonaSlot };
  state: 'done' | 'failed' | 'anomaly' | 'pending';
  /** "watched all 3:01", "scrolled away at 1:14" */
  watchLine?: string;
  comment?: string;
  why?: string;
  error?: string;
  score?: PersonaScoreParts;
}

/**
 * VerdictCard (DESIGN §8): sigil, name, "28% of fans, watched all 3:01", the quote (Anybody 105), why (muted).
 * Failed: danger chip + Retry. Anomaly: warning chip "Score and comment disagree".
 */
export function VerdictCard({
  verdict,
  onRetry,
  retrying,
  candidateLabel,
  className,
  highlight = false,
  footer,
}: {
  verdict: VerdictCardData;
  onRetry?: () => void;
  retrying?: boolean;
  candidateLabel?: string;
  className?: string;
  highlight?: boolean;
  footer?: ReactNode;
}) {
  const v = verdict;
  return (
    <article
      className={cn(
        'flex min-w-0 flex-col gap-3.5 rounded-lg bg-card p-[22px] shadow-e1 transition-shadow duration-(--duration-base)',
        v.state === 'failed' && 'shadow-[inset_0_0_0_1.5px_var(--destructive)]',
        highlight && 'shadow-[0_0_0_3px_var(--ring)]',
        className,
      )}
    >
      <div className="flex items-center gap-3">
        <PersonaSigil personaKey={v.persona.key} slot={v.persona.slot} size={40} />
        <div className="flex min-w-0 flex-1 flex-col">
          <span className="text-sm font-semibold text-foreground">{v.persona.name}</span>
          <span className="text-xs text-muted-foreground tabular">
            {pct(v.persona.weight)} of fans{v.watchLine ? `, ${v.watchLine}` : ''}
          </span>
        </div>
        {v.score && v.state !== 'failed' ? (
          <Why
            label={`${v.persona.name} persona score ${v.score.score}${candidateLabel ? ` for ${candidateLabel}` : ''}. Why?`}
            title={`${v.persona.name}: persona score ${v.score.score}`}
            trigger={
              <span className="font-display text-[28px] font-black leading-none font-tall tabular text-foreground">
                {v.score.score}
              </span>
            }
          >
            <Formula>
              {v.score.score} = 0.5 × {v.score.taste} taste + 0.3 × {v.score.watch} watch + 0.2 ×{' '}
              {v.score.share} share
            </Formula>
            <p>
              Taste is the weighted mean of the eight criteria; watch is the share of the video
              watched; share is how likely they would send it.
            </p>
            {v.score.criteria ? (
              <p className="tabular">
                {CRITERIA_ORDER.map((k) => `${CRITERIA_LABEL[k]} ${v.score!.criteria![k]}`).join(
                  ', ',
                )}
              </p>
            ) : null}
          </Why>
        ) : null}
      </div>
      {v.state === 'pending' && (
        <div className="flex flex-col gap-2" aria-label="Verdict pending">
          <Skeleton className="h-5 w-full" />
          <Skeleton className="h-5 w-3/4" />
        </div>
      )}
      {v.state === 'failed' && (
        <div className="flex flex-wrap items-center gap-3">
          <Chip tone="danger">Verdict failed</Chip>
          {v.error ? <span className="text-xs text-muted-foreground">{v.error}</span> : null}
          {onRetry ? (
            <Button
              variant="secondary"
              size="sm"
              className="ml-auto h-11"
              onClick={onRetry}
              loading={retrying}
              loadingLabel="Retrying verdict"
            >
              <RotateCw aria-hidden />
              Retry
            </Button>
          ) : null}
        </div>
      )}
      {(v.state === 'done' || v.state === 'anomaly') && (
        <>
          {v.comment ? (
            <p
              className="font-display text-display-xs font-bold tracking-[-0.01em] [font-stretch:105%] [font-variation-settings:'wdth'_105] text-foreground"
              style={{ lineHeight: 1.25 }}
            >
              “{v.comment}”
            </p>
          ) : null}
          {v.why ? <p className="text-sm text-muted-foreground">{v.why}</p> : null}
          {v.state === 'anomaly' ? (
            <Chip tone="warning" icon={<TriangleAlert aria-hidden />}>
              Score and comment disagree
            </Chip>
          ) : null}
        </>
      )}
      {footer}
    </article>
  );
}
