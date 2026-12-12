import { cva, type VariantProps } from 'class-variance-authority';
import { LoaderCircle } from 'lucide-react';
import { Slot } from 'radix-ui';
import { forwardRef, type ButtonHTMLAttributes } from 'react';
import { cn } from '../lib/cn';

/**
 * Button (DESIGN §8). Label = verb + object. Pressed scales .98; disabled is 40% and still readable.
 * Loading keeps the width: the label blurs out and a spinner blurs in over it.
 */
export const buttonVariants = cva(
  [
    'relative inline-flex select-none items-center justify-center gap-2 whitespace-nowrap rounded-full font-sans font-semibold',
    'transition-[background-color,color,box-shadow,transform] duration-(--duration-fast) ease-out',
    'active:scale-[.98] disabled:pointer-events-none disabled:opacity-40 aria-disabled:pointer-events-none aria-disabled:opacity-40',
    '[&_svg]:shrink-0',
  ],
  {
    variants: {
      variant: {
        primary: 'bg-primary text-primary-foreground hover:bg-primary-hover',
        secondary:
          'bg-card text-foreground shadow-[inset_0_0_0_1.5px_var(--foreground)] hover:bg-muted',
        ghost: 'bg-transparent text-foreground hover:bg-muted',
        destructive: 'bg-destructive text-destructive-foreground hover:opacity-90',
        link: 'h-auto rounded-sm px-0 text-link underline-offset-4 hover:underline',
      },
      size: {
        sm: 'h-9 px-4 text-sm [&_svg]:size-4',
        md: 'h-[46px] px-[22px] text-sm [&_svg]:size-5',
        lg: 'h-[58px] px-7 text-[17px] [&_svg]:size-6',
        icon: 'size-11 p-0 [&_svg]:size-5',
      },
    },
    compoundVariants: [{ variant: 'link', className: 'h-auto px-0' }],
    defaultVariants: { variant: 'primary', size: 'md' },
  },
);

export interface ButtonProps
  extends ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> {
  asChild?: boolean;
  loading?: boolean;
  /** Announced while loading, e.g. "Picking Video A". */
  loadingLabel?: string;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  {
    className,
    variant,
    size,
    asChild,
    loading = false,
    loadingLabel,
    children,
    disabled,
    ...props
  },
  ref,
) {
  if (asChild) {
    return (
      <Slot.Root ref={ref} className={cn(buttonVariants({ variant, size }), className)} {...props}>
        {children}
      </Slot.Root>
    );
  }
  return (
    <button
      ref={ref}
      type="button"
      className={cn(buttonVariants({ variant, size }), className)}
      disabled={disabled}
      aria-busy={loading || undefined}
      aria-disabled={loading || undefined}
      {...props}
    >
      <span
        className={cn(
          'inline-flex items-center gap-2 transition-[opacity,filter,transform] duration-[180ms] ease-out',
          loading && 'scale-[.6] opacity-0 blur-[6px]',
        )}
      >
        {children}
      </span>
      <span
        aria-hidden={!loading}
        className={cn(
          'absolute inset-0 grid place-items-center transition-[opacity,filter,transform] duration-[180ms] ease-out',
          loading ? 'opacity-100' : 'pointer-events-none scale-[.6] opacity-0 blur-[6px]',
        )}
      >
        <LoaderCircle className="animate-spin" />
        {loading && loadingLabel ? <span className="sr-only">{loadingLabel}</span> : null}
      </span>
    </button>
  );
});

/** Round icon-only button, 44 px target. An aria-label is required. */
export const IconButton = forwardRef<
  HTMLButtonElement,
  Omit<ButtonProps, 'size' | 'aria-label'> & { 'aria-label': string }
>(function IconButton({ className, variant = 'ghost', ...props }, ref) {
  return <Button ref={ref} size="icon" variant={variant} className={className} {...props} />;
});
