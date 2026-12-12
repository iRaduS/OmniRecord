import { useId, type CSSProperties } from 'react';
import { cx as cn } from '../lib/cx';
import { MARK_PATH, MARK_PATH_SMALL, SUNSET_STOPS, discPieces } from './geometry';

export type MarkVariant = 'gradient' | 'white' | 'ink' | 'violet' | 'current';

const FILL: Record<Exclude<MarkVariant, 'gradient'>, string> = {
  white: '#FFFFFF',
  ink: 'var(--color-lilac-900)',
  violet: 'var(--color-violet-500)',
  current: 'currentColor',
};

export interface MarkProps {
  size?: number | string;
  variant?: MarkVariant;
  /** Accessible name. Omit (or pass null) when the mark sits next to the wordmark. */
  label?: string | null;
  className?: string;
  style?: CSSProperties;
}

/** The sliced disc (DESIGN §2). Under 32 px it switches to the favicon cut with the wider gap. */
export function Mark({
  size = 32,
  variant = 'gradient',
  label = null,
  className,
  style,
}: MarkProps) {
  const gid = useId();
  const px = typeof size === 'number' ? size : 64;
  const d = px < 32 ? MARK_PATH_SMALL : MARK_PATH;
  return (
    <svg
      viewBox="0 0 100 100"
      width={size}
      height={size}
      className={cn('block flex-none', className)}
      style={style}
      {...(label ? { role: 'img', 'aria-label': label } : { 'aria-hidden': true })}
    >
      {variant === 'gradient' && <SunsetGradientDef id={gid} />}
      <path
        fillRule="evenodd"
        fill={variant === 'gradient' ? `url(#${CSS.escape(gid)})` : FILL[variant]}
        d={d}
      />
    </svg>
  );
}

export function SunsetGradientDef({
  id,
  x1 = 10,
  y1 = 8,
  x2 = 92,
  y2 = 94,
}: {
  id: string;
  x1?: number;
  y1?: number;
  x2?: number;
  y2?: number;
}) {
  return (
    <defs>
      <linearGradient id={id} x1={x1} y1={y1} x2={x2} y2={y2} gradientUnits="userSpaceOnUse">
        {SUNSET_STOPS.map(([o, c]) => (
          <stop key={o} offset={o} stopColor={c} />
        ))}
      </linearGradient>
    </defs>
  );
}

/** The gradient disc as a poster shape: cropped by its container, the cut always visible. */
export function SunsetDisc({ className, style }: { className?: string; style?: CSSProperties }) {
  const gid = useId();
  return (
    <svg viewBox="0 0 100 100" aria-hidden className={cn('block', className)} style={style}>
      <SunsetGradientDef id={gid} />
      <path fillRule="evenodd" fill={`url(#${CSS.escape(gid)})`} d={discPieces(112, 0.39, 0.06)} />
    </svg>
  );
}
