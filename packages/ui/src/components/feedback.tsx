import { CircleAlert, LoaderCircle } from 'lucide-react';
import type { CSSProperties, HTMLAttributes, ReactNode } from 'react';
import { Mark } from '../brand/Mark';
import { cn } from '../lib/cn';
import { Button } from './button';

/** Shaped like the content, never longer. Shimmer is off under reduced motion. */
export function Skeleton({ className, style }: { className?: string; style?: CSSProperties }) {
  return (
    <div
      aria-hidden
      className={cn('skeleton-shimmer animate-shimmer rounded-sm bg-muted', className)}
      style={style}
    />
  );
}

/** One sentence and one primary action. Invites, never blames. */
export function EmptyState({
  title,
  children,
  action,
  icon,
  className,
}: {
  title: string;
  children?: ReactNode;
  action?: ReactNode;
  icon?: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        'flex flex-col items-center gap-4 rounded-lg bg-card px-6 py-12 text-center shadow-e1',
        className,
      )}
    >
      {icon ?? <Mark size={48} variant="violet" />}
      <div className="flex max-w-[46ch] flex-col gap-1.5">
        <h3 className="font-display text-display-xs font-bold font-wider">{title}</h3>
        {children ? <p className="text-sm text-muted-foreground">{children}</p> : null}
      </div>
      {action}
    </div>
  );
}

/** What failed, why if known, a retry, and a job id for support. Never "Something went wrong" alone. */
export function ErrorState({
  title,
  reason,
  onRetry,
  retrying,
  jobId,
  className,
  compact = false,
}: {
  title: string;
  reason?: ReactNode;
  onRetry?: () => void;
  retrying?: boolean;
  jobId?: string;
  className?: string;
  compact?: boolean;
}) {
  return (
    <div
      role="alert"
      className={cn(
        'flex gap-3 rounded-lg bg-card shadow-[inset_0_0_0_1.5px_var(--destructive)]',
        compact ? 'items-center p-4' : 'flex-col items-start p-6 sm:flex-row sm:items-center',
        className,
      )}
    >
      <CircleAlert className="size-6 shrink-0 text-destructive" aria-hidden />
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <p className="text-sm font-semibold text-foreground">{title}</p>
        {reason ? <p className="text-sm text-muted-foreground">{reason}</p> : null}
        {jobId ? <p className="text-xs text-muted-foreground tabular">Job {jobId}</p> : null}
      </div>
      {onRetry ? (
        <Button
          variant="secondary"
          size="md"
          onClick={onRetry}
          loading={retrying}
          loadingLabel="Retrying"
        >
          Retry
        </Button>
      ) : null}
    </div>
  );
}

/** Linear progress (admin jobs). role=progressbar with aria-valuenow. */
export function Progress({
  value,
  max = 100,
  label,
  className,
}: {
  value: number | null;
  max?: number;
  label: string;
  className?: string;
}) {
  const pctValue = value === null ? null : Math.max(0, Math.min(100, (value / max) * 100));
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={max}
      aria-valuenow={value ?? undefined}
      className={cn('h-2 w-full overflow-hidden rounded-full bg-muted', className)}
    >
      <div
        className={cn(
          'h-full rounded-full bg-link transition-[width] duration-(--duration-base) ease-out',
          pctValue === null && 'w-1/3 animate-breathe',
        )}
        style={pctValue === null ? undefined : { width: `${pctValue}%` }}
      />
    </div>
  );
}

export function Spinner({ className, label }: { className?: string; label?: string }) {
  return (
    <span
      role={label ? 'status' : undefined}
      className={cn('inline-flex items-center gap-2', className)}
    >
      <LoaderCircle className="size-5 animate-spin text-link" aria-hidden />
      {label ? <span className="text-sm text-muted-foreground">{label}</span> : null}
    </span>
  );
}

/** Initials on a ramp-700 fill, 34–38 px. Members only; fans appear as initials in credits. */
export function Avatar({
  initials,
  size = 38,
  className,
  label,
  ...props
}: HTMLAttributes<HTMLSpanElement> & { initials: string; size?: number; label?: string }) {
  return (
    <span
      role={label ? 'img' : undefined}
      aria-label={label}
      className={cn(
        'inline-grid shrink-0 place-items-center rounded-full bg-burgundy-700 text-xs font-semibold text-white dark:bg-burgundy-300 dark:text-wine-950',
        className,
      )}
      style={{ width: size, height: size }}
      {...props}
    >
      <span aria-hidden={!!label}>{initials}</span>
    </span>
  );
}
