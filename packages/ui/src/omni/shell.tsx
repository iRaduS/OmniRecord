import { Check, ChevronsUpDown } from 'lucide-react';
import type { ReactNode } from 'react';
import { Lockup } from '../brand/Wordmark';
import { Menu, MenuContent, MenuItem, MenuLabel, MenuTrigger } from '../components/controls';
import { Avatar } from '../components/feedback';
import { ThemeToggle } from '../theme/theme';
import { cn } from '../lib/cn';
import { initials } from '../lib/format';

/** TopBar (DESIGN §8): mark + wordmark, org pill, theme toggle, avatar. */
export function TopBar({
  home,
  org,
  user,
  right,
  className,
}: {
  /** The lockup, usually wrapped in a router link by the app. */
  home?: (lockup: ReactNode) => ReactNode;
  org?: ReactNode;
  user?: { name: string };
  right?: ReactNode;
  className?: string;
}) {
  const lockup = <Lockup size={19} />;
  return (
    <header
      className={cn(
        'flex flex-wrap items-center justify-between gap-4 px-5 py-[18px] md:px-8',
        className,
      )}
    >
      <div className="flex min-w-0 items-center gap-[18px]">
        {home ? home(lockup) : lockup}
        {org}
      </div>
      <div className="flex items-center gap-3">
        {right}
        <ThemeToggle compact />
        {user ? (
          <Avatar initials={initials(user.name)} label={`Signed in as ${user.name}`} />
        ) : null}
      </div>
    </header>
  );
}

/** The org pill; a menu when the user belongs to more than one org. */
export function OrgSwitcher({
  orgs,
  currentId,
  onSelect,
}: {
  orgs: { id: string; name: string; role?: string }[];
  currentId: string;
  onSelect: (id: string) => void;
}) {
  const current = orgs.find((o) => o.id === currentId) ?? orgs[0];
  const pill =
    'inline-flex h-11 max-w-[220px] items-center gap-2 truncate rounded-full bg-card px-3.5 text-sm font-medium text-foreground shadow-e1';
  if (!current) return null;
  if (orgs.length < 2) return <span className={pill}>{current.name}</span>;
  return (
    <Menu>
      <MenuTrigger
        className={cn(pill, 'hover:bg-muted')}
        aria-label={`Organisation: ${current.name}. Switch organisation`}
      >
        <span className="truncate">{current.name}</span>
        <ChevronsUpDown className="size-4 shrink-0 text-muted-foreground" aria-hidden />
      </MenuTrigger>
      <MenuContent>
        <MenuLabel>Your organisations</MenuLabel>
        {orgs.map((o) => (
          <MenuItem key={o.id} onSelect={() => onSelect(o.id)}>
            <span className="flex-1 truncate">{o.name}</span>
            {o.role ? <span className="text-xs text-muted-foreground">{o.role}</span> : null}
            {o.id === current.id ? <Check className="text-link" aria-hidden /> : null}
          </MenuItem>
        ))}
      </MenuContent>
    </Menu>
  );
}
