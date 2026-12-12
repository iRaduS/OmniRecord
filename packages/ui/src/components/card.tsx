import type { HTMLAttributes } from 'react';
import { cn } from '../lib/cn';

/** bg-card rounded-lg shadow-e1. Winner variant: rounded-2xl shadow-e3 (one per screen). Linked cards lift 2 px on hover. */
export function Card({
  variant = 'default',
  interactive = false,
  className,
  ...props
}: HTMLAttributes<HTMLDivElement> & {
  variant?: 'default' | 'winner' | 'sunken' | 'hero';
  interactive?: boolean;
}) {
  return (
    <div
      className={cn(
        'min-w-0 text-card-foreground',
        variant === 'default' && 'rounded-lg bg-card p-[22px] shadow-e1',
        variant === 'winner' && 'rounded-2xl bg-card p-6 shadow-e3',
        variant === 'hero' && 'rounded-xl bg-card p-[26px] shadow-e1',
        variant === 'sunken' && 'rounded-md bg-muted p-[18px]',
        interactive &&
          'transition-[transform,box-shadow] duration-(--duration-base) ease-out hover:-translate-y-0.5 hover:shadow-e2 focus-within:-translate-y-0.5',
        className,
      )}
      {...props}
    />
  );
}

export function CardTitle({ className, ...props }: HTMLAttributes<HTMLHeadingElement>) {
  return (
    <h3
      className={cn(
        'font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]',
        className,
      )}
      {...props}
    />
  );
}
