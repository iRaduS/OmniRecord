import { ErrorState, Skeleton } from '@omnirecord/ui';
import { errorMessage } from '../api/client';

export function PageSkeleton() {
  return (
    <div className="flex flex-col gap-6" aria-busy="true" aria-label="Loading">
      <Skeleton className="h-9 w-72" />
      <div className="grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))]">
        <Skeleton className="h-48 rounded-lg" />
        <Skeleton className="h-48 rounded-lg" />
        <Skeleton className="h-48 rounded-lg" />
      </div>
    </div>
  );
}

export function QueryError({
  what,
  error,
  onRetry,
  retrying,
}: {
  what: string;
  error: unknown;
  onRetry: () => void;
  retrying?: boolean;
}) {
  return (
    <ErrorState
      title={`Couldn't load ${what}.`}
      reason={errorMessage(error)}
      onRetry={onRetry}
      retrying={retrying}
    />
  );
}

export function SectionTitle({
  children,
  aside,
}: {
  children: React.ReactNode;
  aside?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4">
      <h2 className="font-display text-display-md font-extrabold tracking-[-0.025em] [font-stretch:115%] [font-variation-settings:'wdth'_115]">
        {children}
      </h2>
      {aside ? <div className="text-sm text-muted-foreground">{aside}</div> : null}
    </div>
  );
}

/** Whether the screen is receiving pushed updates (useLiveEvent); nothing on demo data. */
export function LiveBadge({ status }: { status: 'off' | 'connecting' | 'live' | 'reconnecting' }) {
  if (status === 'off') return null;
  const live = status === 'live';
  return (
    <span
      className="inline-flex items-center gap-2 text-sm text-muted-foreground"
      title={live ? 'New clips appear here as they arrive' : undefined}
    >
      <span className="relative flex size-2.5" aria-hidden>
        {live ? (
          <span className="absolute inline-flex size-full animate-ping rounded-full bg-success opacity-60 motion-reduce:animate-none" />
        ) : null}
        <span
          className={`relative inline-flex size-2.5 rounded-full ${live ? 'bg-success' : 'bg-warning'}`}
        />
      </span>
      {live ? 'Live' : status === 'connecting' ? 'Connecting…' : 'Reconnecting…'}
    </span>
  );
}
