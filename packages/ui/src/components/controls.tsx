import { Check, ChevronDown } from 'lucide-react';
import { DropdownMenu as M, Select as S, Slider as SL, Switch as SW, Tabs as TB } from 'radix-ui';
import type { ReactNode } from 'react';
import { cn } from '../lib/cn';

/* ---------- Switch: enable a persona ---------- */
export function Switch({ className, ...props }: React.ComponentProps<typeof SW.Root>) {
  return (
    <SW.Root
      className={cn(
        // 44 px target around a 28 px track.
        'relative inline-flex h-7 w-12 shrink-0 items-center rounded-full bg-border-strong transition-colors duration-(--duration-fast) before:absolute before:-inset-2 data-[state=checked]:bg-primary disabled:opacity-40',
        className,
      )}
      {...props}
    >
      <SW.Thumb className="block size-[22px] translate-x-[3px] rounded-full bg-card shadow-e2 transition-transform duration-(--duration-base) ease-spring data-[state=checked]:translate-x-[23px] dark:data-[state=checked]:bg-wine-950" />
    </SW.Root>
  );
}

/* ---------- Slider: persona weight. Arrow keys step it (non-drag alternative, 2.5.7). ---------- */
export function Slider({
  className,
  label,
  ...props
}: React.ComponentProps<typeof SL.Root> & { label: string }) {
  return (
    <SL.Root
      className={cn('relative flex h-11 w-full touch-none select-none items-center', className)}
      {...props}
    >
      <SL.Track className="relative h-1.5 grow overflow-hidden rounded-full bg-muted shadow-[inset_0_0_0_1px_var(--border-strong)]">
        <SL.Range className="absolute h-full bg-primary" />
      </SL.Track>
      <SL.Thumb
        aria-label={label}
        className="block size-6 rounded-full border-[1.5px] border-primary bg-card shadow-e2 transition-transform duration-(--duration-fast) hover:scale-110"
      />
    </SL.Root>
  );
}

/* ---------- Tabs: pills; active = ink on light, rose on dark. Instant, no animation. ---------- */
export const pillTabClass = cn(
  'inline-flex h-10 shrink-0 items-center whitespace-nowrap rounded-full px-4 text-sm font-medium text-foreground hover:bg-muted',
  'aria-[current=page]:bg-foreground aria-[current=page]:font-semibold aria-[current=page]:text-background aria-[current=page]:hover:bg-foreground',
  'data-[state=active]:bg-foreground data-[state=active]:font-semibold data-[state=active]:text-background',
  'dark:aria-[current=page]:bg-primary dark:aria-[current=page]:text-primary-foreground dark:data-[state=active]:bg-primary dark:data-[state=active]:text-primary-foreground',
);

export const Tabs = TB.Root;
export const TabsContent = TB.Content;
export function TabsList({ className, ...props }: React.ComponentProps<typeof TB.List>) {
  return (
    <TB.List className={cn('-mx-1 flex gap-1.5 overflow-x-auto px-1 py-1', className)} {...props} />
  );
}
export function TabsTrigger({ className, ...props }: React.ComponentProps<typeof TB.Trigger>) {
  return <TB.Trigger className={cn(pillTabClass, className)} {...props} />;
}

/* ---------- Segmented control (ThemeToggle, filters) ---------- */
export function Segmented<T extends string>({
  value,
  onValueChange,
  options,
  label,
  className,
}: {
  value: T;
  onValueChange: (v: T) => void;
  options: { value: T; label: string; icon?: ReactNode }[];
  label: string;
  className?: string;
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className={cn('inline-flex gap-1 rounded-full bg-muted p-1', className)}
    >
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          onClick={() => onValueChange(o.value)}
          onKeyDown={(e) => {
            const i = options.findIndex((x) => x.value === value);
            const step =
              e.key === 'ArrowRight' || e.key === 'ArrowDown'
                ? 1
                : e.key === 'ArrowLeft' || e.key === 'ArrowUp'
                  ? -1
                  : 0;
            if (!step) return;
            e.preventDefault();
            const next = options[(i + step + options.length) % options.length]!;
            onValueChange(next.value);
            (
              e.currentTarget.parentElement?.querySelectorAll('button')[options.indexOf(next)] as
                HTMLButtonElement | undefined
            )?.focus();
          }}
          tabIndex={value === o.value ? 0 : -1}
          className={cn(
            'inline-flex h-9 min-w-11 items-center justify-center gap-1.5 rounded-full px-3 text-sm font-medium text-muted-foreground transition-colors duration-(--duration-fast) hover:text-foreground [&_svg]:size-4',
            'aria-checked:bg-card aria-checked:text-foreground aria-checked:shadow-e1 dark:aria-checked:bg-popover',
          )}
        >
          {o.icon}
          <span>{o.label}</span>
        </button>
      ))}
    </div>
  );
}

/* ---------- Select (keyboard complete via Radix) ---------- */
export function Select({
  value,
  onValueChange,
  options,
  label,
  className,
}: {
  value: string;
  onValueChange: (v: string) => void;
  options: { value: string; label: string }[];
  label: string;
  className?: string;
}) {
  return (
    <S.Root value={value} onValueChange={onValueChange}>
      <S.Trigger
        aria-label={label}
        className={cn(
          'inline-flex h-11 min-w-0 items-center justify-between gap-2 rounded-full bg-card px-4 text-sm font-medium text-foreground shadow-[inset_0_0_0_1.5px_var(--input)] hover:bg-muted',
          className,
        )}
      >
        <S.Value />
        <S.Icon>
          <ChevronDown className="size-4 text-muted-foreground" aria-hidden />
        </S.Icon>
      </S.Trigger>
      <S.Portal>
        <S.Content
          position="popper"
          sideOffset={6}
          className="z-50 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-md bg-popover p-1.5 text-popover-foreground shadow-e2 data-[state=open]:animate-fade-in dark:shadow-[0_0_0_1px_var(--border),var(--elev-2)]"
        >
          <S.Viewport>
            {options.map((o) => (
              <S.Item
                key={o.value}
                value={o.value}
                className="relative flex h-11 cursor-pointer select-none items-center rounded-sm pl-9 pr-3 text-sm outline-none data-[highlighted]:bg-muted"
              >
                <S.ItemIndicator className="absolute left-3">
                  <Check className="size-4" aria-hidden />
                </S.ItemIndicator>
                <S.ItemText>{o.label}</S.ItemText>
              </S.Item>
            ))}
          </S.Viewport>
        </S.Content>
      </S.Portal>
    </S.Root>
  );
}

/* ---------- Dropdown menu (org switcher, row actions) ---------- */
export const Menu = M.Root;
export const MenuTrigger = M.Trigger;
export function MenuContent({
  className,
  align = 'start',
  ...props
}: React.ComponentProps<typeof M.Content>) {
  return (
    <M.Portal>
      <M.Content
        align={align}
        sideOffset={8}
        className={cn(
          'z-50 min-w-[220px] rounded-md bg-popover p-1.5 text-popover-foreground shadow-e2 data-[state=open]:animate-fade-in dark:shadow-[0_0_0_1px_var(--border),var(--elev-2)]',
          className,
        )}
        {...props}
      />
    </M.Portal>
  );
}
export function MenuItem({ className, ...props }: React.ComponentProps<typeof M.Item>) {
  return (
    <M.Item
      className={cn(
        'flex h-11 cursor-pointer select-none items-center gap-2.5 rounded-sm px-3 text-sm outline-none data-[highlighted]:bg-muted [&_svg]:size-4',
        className,
      )}
      {...props}
    />
  );
}
export function MenuLabel({ className, ...props }: React.ComponentProps<typeof M.Label>) {
  return (
    <M.Label className={cn('px-3 pb-1 pt-2 text-xs text-muted-foreground', className)} {...props} />
  );
}
export const MenuSeparator = () => <M.Separator className="my-1 h-px bg-border" />;
export const MenuRadioGroup = M.RadioGroup;
export function MenuRadioItem({
  className,
  children,
  ...props
}: React.ComponentProps<typeof M.RadioItem>) {
  return (
    <M.RadioItem
      className={cn(
        'relative flex h-11 cursor-pointer select-none items-center rounded-sm pl-9 pr-3 text-sm outline-none data-[highlighted]:bg-muted',
        className,
      )}
      {...props}
    >
      <M.ItemIndicator className="absolute left-3">
        <Check className="size-4" aria-hidden />
      </M.ItemIndicator>
      {children}
    </M.RadioItem>
  );
}
