import { cx as cn } from '../lib/cx';
import { sigilPath } from './geometry';

export type PersonaSlot = 1 | 2 | 3 | 4 | 5 | 6 | null;

/** Colour slot by persona order (heaviest weight first). A seventh or later persona folds into a neutral fill. */
export function personaColor(slot: PersonaSlot): string {
  return slot ? `var(--persona-${slot})` : 'var(--muted-foreground)';
}

export interface PersonaSigilProps {
  personaKey: string;
  slot: PersonaSlot;
  size?: 16 | 22 | 26 | 28 | 40 | 56 | number;
  /** Standalone sigils get a label ("Rave Kid sigil"); next to a name they are aria-hidden. */
  label?: string;
  className?: string;
}

/** The brand disc cut at the persona's own angle and offset (gap 0.16 r), filled with its colour (DESIGN §7). */
export function PersonaSigil({ personaKey, slot, size = 26, label, className }: PersonaSigilProps) {
  return (
    <svg
      viewBox="0 0 100 100"
      width={size}
      height={size}
      className={cn('block flex-none', className)}
      {...(label ? { role: 'img', 'aria-label': label } : { 'aria-hidden': true })}
    >
      <path fillRule="evenodd" fill={personaColor(slot)} d={sigilPath(personaKey)} />
    </svg>
  );
}
