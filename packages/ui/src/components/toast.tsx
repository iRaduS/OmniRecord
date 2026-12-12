import { Toaster as Sonner, toast } from 'sonner';
import { useEffect, useState } from 'react';

/**
 * sonner restyled (DESIGN §8): bg-popover, bottom-centre on phones, bottom-right on desktop.
 * Toasts live in an aria-live region; an undo toast lasts 6 s (use toastUndo).
 */
export function Toaster() {
  const [wide, setWide] = useState(
    () => typeof window !== 'undefined' && window.matchMedia('(min-width: 640px)').matches,
  );
  useEffect(() => {
    const mq = window.matchMedia('(min-width: 640px)');
    const on = () => setWide(mq.matches);
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, []);
  return (
    <Sonner
      position={wide ? 'bottom-right' : 'bottom-center'}
      gap={10}
      toastOptions={{
        unstyled: true,
        classNames: {
          toast:
            'flex w-[min(380px,calc(100vw-32px))] items-center gap-3 rounded-md bg-popover p-4 text-sm text-popover-foreground shadow-e2 dark:shadow-[0_0_0_1px_var(--border),var(--elev-2)]',
          title: 'font-semibold',
          description: 'text-muted-foreground',
          icon: '[&_svg]:size-5',
          success: '[&_[data-icon]]:text-success',
          error: '[&_[data-icon]]:text-destructive',
          warning: '[&_[data-icon]]:text-warning',
          actionButton:
            'ml-auto inline-flex h-11 shrink-0 items-center rounded-full bg-primary px-4 text-sm font-semibold text-primary-foreground hover:bg-primary-hover',
          cancelButton:
            'ml-auto inline-flex h-11 items-center rounded-full px-3 text-sm font-semibold text-link',
        },
      }}
    />
  );
}

/** "Video A picked" with an Undo action for 6 s. */
export function toastUndo(message: string, onUndo: () => void) {
  return toast.success(message, { duration: 6000, action: { label: 'Undo', onClick: onUndo } });
}

export { toast };
