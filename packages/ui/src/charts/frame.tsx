import { Table2, ChartSpline } from 'lucide-react';
import { useEffect, useId, useState, type ReactNode } from 'react';
import { cn } from '../lib/cn';
import type { PersonaSlot } from '../brand/PersonaSigil';

/** What a chart needs to know about a persona: identity, weight and its fixed colour slot. */
export interface PersonaInfo {
  key: string;
  name: string;
  /** 0–1, share of the fan base. */
  weight: number;
  slot: PersonaSlot;
}

/**
 * Track an element's width so SVG text never stretches (no preserveAspectRatio="none" on text).
 * Returns a callback ref: the observer follows the element, so a chart that unmounts (its table view)
 * and mounts again is measured afresh. A detached element reports 0 and is ignored.
 */
export function useElementWidth<T extends HTMLElement>(initial = 320) {
  const [el, setEl] = useState<T | null>(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      const w = entry?.contentRect.width ?? 0;
      if (w > 0) setWidth(Math.max(120, Math.round(w)));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, width] as const;
}

/**
 * Every chart (DESIGN §9): a summary sentence for screen readers, and a "View as table" toggle.
 * The chart is role="img" with the summary as its label; the table is a real <table>.
 */
export function ChartFrame({
  title,
  summary,
  table,
  children,
  className,
  titleClassName,
  footer,
  hideToggle = false,
}: {
  title?: ReactNode;
  summary: string;
  table: ReactNode;
  children: ReactNode;
  className?: string;
  titleClassName?: string;
  /** A note about the chart (a legend line, how to read it). Shown with the chart only, never the table. */
  footer?: ReactNode;
  hideToggle?: boolean;
}) {
  const [asTable, setAsTable] = useState(false);
  const id = useId();
  return (
    <figure className={cn('m-0 flex min-w-0 flex-col gap-2', className)}>
      {(title || !hideToggle) && (
        <div className="flex min-h-11 items-center justify-between gap-3">
          {title ? (
            <figcaption
              id={`${id}-t`}
              className={cn('text-sm font-semibold text-foreground', titleClassName)}
            >
              {title}
            </figcaption>
          ) : (
            <span />
          )}
          {!hideToggle && (
            <button
              type="button"
              aria-pressed={asTable}
              onClick={() => setAsTable((v) => !v)}
              className="inline-flex min-h-11 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-2 text-xs font-semibold text-link hover:underline [&_svg]:size-4"
            >
              {asTable ? <ChartSpline aria-hidden /> : <Table2 aria-hidden />}
              {asTable ? 'View as chart' : 'View as table'}
            </button>
          )}
        </div>
      )}
      {asTable ? (
        <div className="relative overflow-x-auto rounded-sm">{table}</div>
      ) : (
        <div role="group" aria-label={summary} className="min-w-0">
          {children}
        </div>
      )}
      {asTable ? null : footer}
    </figure>
  );
}

/** A compact data table used by every chart's table view. */
export function DataTable({
  caption,
  columns,
  rows,
  className,
}: {
  caption: string;
  columns: { key: string; label: string; numeric?: boolean }[];
  rows: Record<string, ReactNode>[];
  className?: string;
}) {
  return (
    <table className={cn('w-full border-collapse text-sm tabular', className)}>
      <caption className="sr-only">{caption}</caption>
      <thead>
        <tr>
          {columns.map((c) => (
            <th
              key={c.key}
              scope="col"
              className={cn(
                'border-b border-border px-3 py-2 text-xs font-semibold text-muted-foreground',
                c.numeric ? 'text-right' : 'text-left',
              )}
            >
              {c.label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i} className="border-b border-border last:border-0">
            {columns.map((c, j) =>
              j === 0 ? (
                <th
                  key={c.key}
                  scope="row"
                  className="px-3 py-2 text-left font-medium text-foreground"
                >
                  {r[c.key]}
                </th>
              ) : (
                <td
                  key={c.key}
                  className={cn('px-3 py-2 text-foreground', c.numeric && 'text-right')}
                >
                  {r[c.key]}
                </td>
              ),
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Floating tooltip for chart hovers; text in text tokens, never the series colour. */
export function ChartTooltip({
  x,
  y,
  children,
  width,
}: {
  x: number;
  y: number;
  children: ReactNode;
  width: number;
}) {
  const left = Math.min(Math.max(8, x + 12), Math.max(8, width - 200));
  return (
    <div
      role="presentation"
      className="pointer-events-none absolute z-10 w-max max-w-[220px] rounded-sm bg-popover px-3 py-2 text-xs text-popover-foreground shadow-e2 dark:shadow-[0_0_0_1px_var(--border),var(--elev-2)]"
      style={{ left, top: Math.max(0, y - 8), transform: 'translateY(-100%)' }}
    >
      {children}
    </div>
  );
}
