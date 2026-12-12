import { useState } from 'react';
import {
  CRITERIA_LABEL,
  CRITERIA_ORDER,
  fmt,
  radarGeometry,
  type CriterionKey,
} from '../brand/geometry';
import { cn } from '../lib/cn';
import { ChartFrame, DataTable } from './frame';

/**
 * Criteria radar (DESIGN §9): eight fixed axes clockwise from the top, rings at 25/50/75/100,
 * one candidate per radar (never overlay three; use small multiples). Fill is 14% of the stroke.
 * Hover or focus an axis to read its value.
 */
const PAD = 56;

export function CriteriaRadar({
  values,
  candidateLabel,
  size = 250,
  tone = 'primary',
  title,
  className,
}: {
  values: Record<CriterionKey, number>;
  candidateLabel: string;
  size?: number;
  /** primary for the winner, link (violet) for the others. */
  tone?: 'primary' | 'link';
  title?: string;
  className?: string;
}) {
  const g = radarGeometry(values, size, true);
  const [active, setActive] = useState<CriterionKey | null>(null);
  const stroke = tone === 'primary' ? 'var(--primary)' : 'var(--link)';
  const desc = CRITERIA_ORDER.map((k) => `${CRITERIA_LABEL[k]} ${values[k]}`).join(', ');
  const summary = `Criteria for ${candidateLabel}: ${desc}`;
  return (
    <ChartFrame
      title={title}
      summary={summary}
      className={className}
      table={
        <DataTable
          caption={summary}
          columns={[
            { key: 'c', label: 'Criterion' },
            { key: 'v', label: 'Score', numeric: true },
          ]}
          rows={CRITERIA_ORDER.map((k) => ({ c: CRITERIA_LABEL[k], v: values[k] }))}
        />
      }
    >
      {/* Labels sit outside the reference radius (encore_geometry.radar_svg), so the viewBox pads 56 px each side
          and the whole radar scales down in narrow cards instead of spilling out. */}
      <div
        className="relative mx-auto w-full"
        style={{ maxWidth: size + PAD * 2, aspectRatio: `${size + PAD * 2} / ${size}` }}
      >
        <svg
          viewBox={`${-PAD} 0 ${size + PAD * 2} ${size}`}
          className="absolute inset-0 block size-full"
          aria-hidden
        >
          {g.rings.map((pts, i) => (
            <polygon key={i} points={pts} fill="none" stroke="var(--border)" strokeWidth={1} />
          ))}
          {g.spokes.map((s, i) => (
            <line
              key={i}
              x1={s.x1}
              y1={s.y1}
              x2={fmt(s.x2)}
              y2={fmt(s.y2)}
              stroke="var(--border)"
              strokeWidth={1}
            />
          ))}
          <polygon
            points={g.polygon}
            fill={stroke}
            fillOpacity={0.14}
            stroke={stroke}
            strokeWidth={2}
            strokeLinejoin="round"
          />
          {g.points.map((p) => (
            <circle key={p.key} cx={p.x} cy={p.y} r={active === p.key ? 4.5 : 2.5} fill={stroke} />
          ))}
          {g.labels.map((l) => {
            const p = g.points.find((x) => x.key === l.key)!;
            const on = active === l.key;
            return (
              <text
                key={l.key}
                x={l.x}
                y={l.y}
                fontSize={13}
                textAnchor={l.anchor}
                className={cn(
                  'fill-muted-foreground tabular',
                  on && 'fill-foreground font-semibold',
                )}
              >
                {CRITERIA_LABEL[l.key]}
                {on ? ` ${p.value}` : ''}
              </text>
            );
          })}
        </svg>
        {/* Hit targets larger than the marks: one transparent button per axis label (hover or focus shows the value). */}
        {g.labels.map((l) => {
          const w = 76;
          const x0 =
            (l.anchor === 'start' ? l.x - 6 : l.anchor === 'end' ? l.x - w + 6 : l.x - w / 2) + PAD;
          const total = size + PAD * 2;
          return (
            <button
              key={l.key}
              type="button"
              aria-label={`${CRITERIA_LABEL[l.key]} ${values[l.key]}`}
              onMouseEnter={() => setActive(l.key)}
              onMouseLeave={() => setActive(null)}
              onFocus={() => setActive(l.key)}
              onBlur={() => setActive(null)}
              className="absolute h-8 rounded-full bg-transparent"
              style={{
                left: `${(x0 / total) * 100}%`,
                top: `${((l.y - 20) / size) * 100}%`,
                width: `${(w / total) * 100}%`,
              }}
            />
          );
        })}
      </div>
    </ChartFrame>
  );
}
