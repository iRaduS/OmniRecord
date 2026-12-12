import { cva, type VariantProps } from 'class-variance-authority';
import { Check, TriangleAlert, X } from 'lucide-react';
import type { HTMLAttributes, ReactNode } from 'react';
import { cn } from '../lib/cn';

/**
 * Chip / Badge (DESIGN §8). Status colours always ship with an icon and a word.
 * soft = Polarizing; success = Ready ✓; danger = Too long ✗; warning = anomaly; live = Scoring, 31 of 40.
 */
export const chipVariants = cva(
  'inline-flex h-[30px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-3 text-xs font-semibold [&_svg]:size-3.5 [&_svg]:shrink-0',
  {
    variants: {
      tone: {
        soft: 'bg-primary-soft text-primary-soft-foreground',
        success: 'text-success shadow-[inset_0_0_0_1.5px_var(--success)]',
        danger: 'text-destructive shadow-[inset_0_0_0_1.5px_var(--destructive)]',
        warning: 'text-warning shadow-[inset_0_0_0_1.5px_var(--warning)]',
        live: 'bg-link-soft text-foreground',
        neutral: 'bg-muted text-muted-foreground',
        outline: 'text-foreground shadow-[inset_0_0_0_1.5px_var(--border-strong)]',
        solid: 'bg-card text-foreground shadow-e1',
      },
    },
    defaultVariants: { tone: 'neutral' },
  },
);

const ICON: Partial<Record<NonNullable<VariantProps<typeof chipVariants>['tone']>, ReactNode>> = {
  success: <Check aria-hidden strokeWidth={2.5} />,
  danger: <X aria-hidden strokeWidth={2.5} />,
  warning: <TriangleAlert aria-hidden />,
};

export interface ChipProps
  extends HTMLAttributes<HTMLSpanElement>, VariantProps<typeof chipVariants> {
  icon?: ReactNode | false;
}

export function Chip({ tone, icon, className, children, ...props }: ChipProps) {
  const glyph =
    icon === false
      ? null
      : (icon ??
        (tone === 'live' ? (
          <span aria-hidden className="size-2 rounded-full bg-link animate-breathe" />
        ) : (
          ICON[tone ?? 'neutral']
        )));
  return (
    <span className={cn(chipVariants({ tone }), className)} {...props}>
      {glyph}
      {children}
    </span>
  );
}
