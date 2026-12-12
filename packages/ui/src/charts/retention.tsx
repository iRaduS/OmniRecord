import { useId, useMemo, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { fmt, halfLife, retentionPath } from '../brand/geometry';
import { personaColor } from '../brand/PersonaSigil';
import { fmtTime, pct } from '../lib/format';
import { ChartFrame, ChartTooltip, DataTable, useElementWidth, type PersonaInfo } from './frame';

export interface DropEvent {
  key: string;
  t: number;
}

/**
 * Retention curve (DESIGN §9): a step line of the weighted share still watching each second.
 * y 0–100% with a dotted 50% guide; x labels at 0:00, 1:00, 2:00 and the end. Persona drop dots carry
 * a 2 px ring in the card colour. Crosshair + tooltip on hover; arrow keys step through drop events.
 */
export function RetentionCurve({
  retention,
  drops,
  personas,
  candidateLabel,
  height = 150,
  tone = 'primary',
  compact = false,
  title,
  onDropSelect,
  className,
}: {
  /** retention[t] in 0–1 for t = 0…D seconds. */
  retention: number[];
  drops: DropEvent[];
  personas: PersonaInfo[];
  candidateLabel: string;
  height?: number;
  tone?: 'primary' | 'link';
  /** The mini curve on runner-up cards: no annotations. */
  compact?: boolean;
  title?: string;
  /** A drop opens that verdict. */
  onDropSelect?: (personaKey: string) => void;
  className?: string;
}) {
  const [ref, W] = useElementWidth<HTMLDivElement>(360);
  const gid = useId();
  const H = height;
  const D = Math.max(1, retention.length - 1);
  const { d, area, X, Y } = useMemo(() => retentionPath(retention, W, H), [retention, W, H]);
  const [hoverT, setHoverT] = useState<number | null>(null);
  const [focusDrop, setFocusDrop] = useState<number | null>(null);
  const line = tone === 'primary' ? 'var(--primary)' : 'var(--link)';
  const byKey = new Map(personas.map((p) => [p.key, p]));
  const sortedDrops = [...drops].sort((a, b) => a.t - b.t);
  const rAt = (t: number) => retention[Math.max(0, Math.min(D, Math.round(t)))] ?? 0;
  const end = retention[D] ?? 0;
  const hook = rAt(3);
  const half = halfLife(retention);

  const summaryParts = [`${candidateLabel} keeps ${pct(end)} of viewers to the end`];
  sortedDrops.slice(0, 2).forEach((dr) => {
    const p = byKey.get(dr.key);
    if (p) summaryParts.push(`${p.name} leaves at ${fmtTime(dr.t)}`);
  });
  const summary = `${summaryParts.join('; ')}.`;

  const ticks = [0, 60, 120, 180].filter((t) => t <= D + 1);
  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const t = Math.round(((e.clientX - box.left) / box.width) * D);
    setHoverT(Math.max(0, Math.min(D, t)));
  };
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!sortedDrops.length) return;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      setFocusDrop((i) => {
        const n =
          i === null
            ? 0
            : (i + (e.key === 'ArrowRight' ? 1 : -1) + sortedDrops.length) % sortedDrops.length;
        setHoverT(sortedDrops[n]!.t);
        return n;
      });
    } else if ((e.key === 'Enter' || e.key === ' ') && focusDrop !== null && onDropSelect) {
      e.preventDefault();
      onDropSelect(sortedDrops[focusDrop]!.key);
    } else if (e.key === 'Escape') {
      setFocusDrop(null);
      setHoverT(null);
    }
  };

  const hoverDrop =
    hoverT === null
      ? undefined
      : sortedDrops.find((dr) => Math.abs(dr.t - hoverT) <= Math.max(1, D / 90));
  const live =
    focusDrop !== null && sortedDrops[focusDrop]
      ? `${byKey.get(sortedDrops[focusDrop]!.key)?.name ?? 'A persona'} scrolls away at ${fmtTime(sortedDrops[focusDrop]!.t)}, ${pct(rAt(sortedDrops[focusDrop]!.t))} still watching`
      : '';

  return (
    <ChartFrame
      title={title}
      summary={summary}
      className={className}
      hideToggle={compact && !title}
      footer={
        compact ? null : (
          <span className="text-xs text-muted-foreground">
            Dots mark where a persona scrolls away.
          </span>
        )
      }
      table={
        <DataTable
          caption={summary}
          columns={[
            { key: 'p', label: 'Persona' },
            { key: 'w', label: 'Share of fans', numeric: true },
            { key: 't', label: 'Scrolls away at', numeric: true },
          ]}
          rows={personas.map((p) => {
            const dr = drops.find((x) => x.key === p.key);
            return { p: p.name, w: pct(p.weight), t: dr ? fmtTime(dr.t) : 'Watched to the end' };
          })}
        />
      }
    >
      <div
        ref={ref}
        className="relative w-full rounded-sm"
        tabIndex={sortedDrops.length ? 0 : -1}
        onKeyDown={onKey}
        onBlur={() => {
          setFocusDrop(null);
          setHoverT(null);
        }}
        aria-label={
          sortedDrops.length
            ? `${summary} Use the arrow keys to step through where personas leave.`
            : summary
        }
        role="img"
      >
        <svg
          width={W}
          height={H}
          viewBox={`0 0 ${W} ${H}`}
          className="block overflow-visible"
          data-chart-plot=""
          aria-hidden
        >
          <defs>
            <linearGradient id={gid} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stopColor={line} stopOpacity={tone === 'primary' ? 0.22 : 0.18} />
              <stop offset="1" stopColor={line} stopOpacity={0} />
            </linearGradient>
          </defs>
          <line
            x1={0}
            x2={W}
            y1={Y(0.5)}
            y2={Y(0.5)}
            stroke="var(--border-strong)"
            strokeOpacity={0.6}
            strokeWidth={1}
            strokeDasharray="3 4"
          />
          {ticks.map((t) => (
            <text
              key={t}
              x={fmt(Math.min(X(t), W))}
              y={H - 2}
              fontSize={13}
              className="fill-muted-foreground tabular"
              textAnchor={t === 0 ? 'start' : t === 180 || X(t) > W - 20 ? 'end' : 'middle'}
            >
              {fmtTime(t)}
            </text>
          ))}
          <path d={area} fill={`url(#${CSS.escape(gid)})`} />
          <path d={d} fill="none" stroke={line} strokeWidth={2} strokeLinejoin="round" />
          {!compact && (
            <>
              <circle cx={X(3)} cy={Y(hook)} r={3} fill={line} />
              <text
                x={X(3) + 8}
                y={Math.min(H - 24, Y(hook) + 18)}
                fontSize={13}
                className="fill-muted-foreground tabular"
              >
                {pct(hook)} at 0:03
              </text>
              {half !== null && (
                <>
                  <line
                    x1={X(half)}
                    x2={X(half)}
                    y1={Y(0.5) - 8}
                    y2={Y(0.5) + 8}
                    stroke="var(--foreground)"
                    strokeWidth={1.5}
                  />
                  <text
                    x={X(half) > 150 ? X(half) - 8 : X(half) + 8}
                    y={Y(0.5) + 20}
                    fontSize={13}
                    textAnchor={X(half) > 150 ? 'end' : 'start'}
                    className="fill-muted-foreground tabular"
                  >
                    Half gone at {fmtTime(half)}
                  </text>
                </>
              )}
            </>
          )}
          {hoverT !== null && (
            <line
              x1={X(hoverT)}
              x2={X(hoverT)}
              y1={0}
              y2={H - 16}
              stroke="var(--foreground)"
              strokeOpacity={0.35}
              strokeWidth={1}
            />
          )}
          {sortedDrops.map((dr, i) => {
            const p = byKey.get(dr.key);
            const on = focusDrop === i || hoverDrop === dr;
            return (
              <circle
                key={dr.key}
                cx={X(dr.t)}
                cy={Y(rAt(dr.t + 1))}
                r={on ? 6.5 : 4.5}
                fill={personaColor(p?.slot ?? null)}
                stroke="var(--card)"
                strokeWidth={2}
              />
            );
          })}
          {/* Hover layer: bigger than the marks. */}
          <rect
            x={0}
            y={0}
            width={W}
            height={H - 16}
            fill="transparent"
            onPointerMove={onMove}
            onPointerLeave={() => setHoverT(null)}
            onClick={() => hoverDrop && onDropSelect?.(hoverDrop.key)}
            style={{ cursor: hoverDrop && onDropSelect ? 'pointer' : 'crosshair' }}
          />
        </svg>
        {hoverT !== null && (
          <ChartTooltip x={X(hoverT)} y={Y(rAt(hoverT))} width={W}>
            <span className="block font-semibold tabular">
              {fmtTime(hoverT)}: {pct(rAt(hoverT))} still watching
            </span>
            {hoverDrop && byKey.get(hoverDrop.key) ? (
              <span className="block text-muted-foreground">
                {byKey.get(hoverDrop.key)!.name} scrolls away at {fmtTime(hoverDrop.t)}
              </span>
            ) : null}
          </ChartTooltip>
        )}
      </div>
      <span className="sr-only" aria-live="polite">
        {live}
      </span>
    </ChartFrame>
  );
}
