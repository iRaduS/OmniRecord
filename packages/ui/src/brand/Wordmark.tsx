import type React from 'react';
import { cn } from '../lib/cn';
import { Mark, type MarkVariant } from './Mark';

/** "OmniRecord" in Anybody 800, width 112, tracking −0.02em. Never below 14 px. */
export function Wordmark({
  className,
  style,
}: {
  className?: string;
  style?: React.CSSProperties;
}) {
  return (
    <span
      className={cn(
        'font-display font-wider font-extrabold tracking-[-0.02em] text-foreground',
        className,
      )}
      style={style}
    >
      OmniRecord
    </span>
  );
}

/**
 * Mark + wordmark lockup: the mark at 1.5× the wordmark's cap height, gap 0.3× the mark.
 * `size` is the wordmark's font size in px.
 */
export function Lockup({
  size = 19,
  variant = 'gradient',
  className,
  wordmarkClassName,
}: {
  size?: number;
  variant?: MarkVariant;
  className?: string;
  wordmarkClassName?: string;
}) {
  const capHeight = size * 0.72;
  const mark = Math.round(capHeight * 1.5 * 1.25);
  return (
    <span
      className={cn('inline-flex items-center', className)}
      style={{ gap: Math.round(mark * 0.3) }}
    >
      <Mark size={mark} variant={variant} />
      <Wordmark className={wordmarkClassName} style={{ fontSize: size }} />
    </span>
  );
}
