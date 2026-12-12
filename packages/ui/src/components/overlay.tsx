import { CircleHelp, X } from 'lucide-react';
import { Dialog as D, Popover as P, Tooltip as T } from 'radix-ui';
import type { ReactNode } from 'react';
import { cn } from '../lib/cn';

/* ---------- Dialog and Sheet: focus trapped and restored, Escape closes, the page behind is staged out. ---------- */

export const Dialog = D.Root;
export const DialogTrigger = D.Trigger;
export const DialogClose = D.Close;

const overlayClass =
  'fixed inset-0 z-50 bg-lilac-950/35 backdrop-blur-[3px] backdrop-saturate-50 data-[state=open]:animate-fade-in dark:bg-black/55';

export function DialogContent({
  title,
  description,
  children,
  className,
  side = 'center',
  hideTitle = false,
}: {
  title: string;
  description?: ReactNode;
  children: ReactNode;
  className?: string;
  /** center: a dialog; bottom: a sheet from the bottom on phones (centred from sm up). */
  side?: 'center' | 'bottom';
  hideTitle?: boolean;
}) {
  return (
    <D.Portal>
      <D.Overlay className={overlayClass} />
      <D.Content
        className={cn(
          'fixed z-50 flex max-h-[92dvh] flex-col gap-4 overflow-y-auto bg-popover p-6 text-popover-foreground shadow-e2 outline-none',
          'data-[state=open]:animate-pop',
          side === 'center' &&
            'left-1/2 top-1/2 w-[min(560px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 rounded-xl',
          side === 'bottom' &&
            'inset-x-0 bottom-0 rounded-t-xl pb-[max(24px,env(safe-area-inset-bottom))] sm:inset-x-auto sm:bottom-auto sm:left-1/2 sm:top-1/2 sm:w-[min(560px,calc(100vw-32px))] sm:-translate-x-1/2 sm:-translate-y-1/2 sm:rounded-xl',
          className,
        )}
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex flex-col gap-1">
            <D.Title
              className={cn(
                'font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]',
                hideTitle && 'sr-only',
              )}
            >
              {title}
            </D.Title>
            {description ? (
              <D.Description className="text-sm text-muted-foreground">{description}</D.Description>
            ) : (
              <D.Description className="sr-only">{title}</D.Description>
            )}
          </div>
          <D.Close
            aria-label="Close"
            className="-mr-2 -mt-2 grid size-11 shrink-0 place-items-center rounded-full text-muted-foreground transition-colors duration-(--duration-fast) hover:bg-muted hover:text-foreground"
          >
            <X className="size-5" aria-hidden />
          </D.Close>
        </div>
        {children}
      </D.Content>
    </D.Portal>
  );
}

/* ---------- Tooltip and Popover ---------- */

export const TooltipProvider = T.Provider;

export function Tooltip({
  content,
  children,
  side = 'top',
}: {
  content: ReactNode;
  children: ReactNode;
  side?: 'top' | 'bottom' | 'left' | 'right';
}) {
  return (
    <T.Root delayDuration={250}>
      <T.Trigger asChild>{children}</T.Trigger>
      <T.Portal>
        <T.Content
          side={side}
          sideOffset={8}
          className="z-50 max-w-[280px] rounded-sm bg-foreground px-3 py-2 text-xs font-medium text-background shadow-e2 data-[state=delayed-open]:animate-fade-in"
        >
          {content}
        </T.Content>
      </T.Portal>
    </T.Root>
  );
}

export const Popover = P.Root;
export const PopoverTrigger = P.Trigger;

export function PopoverContent({
  children,
  className,
  align = 'start',
}: {
  children: ReactNode;
  className?: string;
  align?: 'start' | 'center' | 'end';
}) {
  return (
    <P.Portal>
      <P.Content
        align={align}
        sideOffset={8}
        collisionPadding={16}
        className={cn(
          'z-50 w-[min(360px,calc(100vw-32px))] rounded-md bg-popover p-4 text-sm text-popover-foreground shadow-e2 outline-none data-[state=open]:animate-fade-in dark:shadow-[0_0_0_1px_var(--border),var(--elev-2)]',
          className,
        )}
      >
        {children}
      </P.Content>
    </P.Portal>
  );
}

/**
 * "Why?" on every number (DESIGN §10): a keyboard-reachable popover with the formula and this item's values.
 * Render the number itself as `children` to make the number the trigger, or leave it out for a small "Why?" link.
 */
export function Why({
  label,
  title,
  children,
  trigger,
  className,
}: {
  /** Accessible name of the trigger, e.g. "Why is Video A's FEO score 84?" */
  label: string;
  title: ReactNode;
  children: ReactNode;
  trigger?: ReactNode;
  className?: string;
}) {
  return (
    <P.Root>
      <P.Trigger
        aria-label={trigger ? label : `Why? ${label}`}
        className={cn(
          trigger
            ? 'inline-flex min-h-6 items-center rounded-sm text-left decoration-link decoration-dotted decoration-2 underline-offset-[6px] hover:underline'
            : 'inline-flex min-h-11 items-center gap-1 rounded-full px-1 text-xs font-semibold text-link hover:underline',
          className,
        )}
      >
        {trigger ?? (
          <>
            <CircleHelp className="size-4" aria-hidden />
            Why?
          </>
        )}
      </P.Trigger>
      <PopoverContent>
        <div className="flex flex-col gap-2.5">
          <p className="font-semibold text-foreground">{title}</p>
          <div className="flex flex-col gap-2 text-muted-foreground">{children}</div>
        </div>
      </PopoverContent>
    </P.Root>
  );
}

/** A formula line in monospaced-feeling tabular numerals: "84 = 0.5 × 81 absolute + …". */
export function Formula({ children }: { children: ReactNode }) {
  return (
    <p className="rounded-xs bg-muted px-3 py-2 text-sm font-medium text-foreground tabular">
      {children}
    </p>
  );
}
