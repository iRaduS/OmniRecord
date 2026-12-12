import type { EventSummary } from '@omnirecord/contracts';

export const STATUS_LABEL: Record<EventSummary['status'], string> = {
  draft: 'Draft',
  collecting: 'Collecting',
  rendering: 'Rendering',
  scoring: 'Scoring',
  review: 'Review',
  completed: 'Completed',
  failed: 'Failed',
};

export const STATUS_TONE: Record<
  EventSummary['status'],
  'neutral' | 'live' | 'success' | 'soft' | 'danger' | 'outline'
> = {
  draft: 'neutral',
  collecting: 'outline',
  rendering: 'live',
  scoring: 'live',
  review: 'soft',
  completed: 'success',
  failed: 'danger',
};

export function eventDate(iso: string) {
  return new Date(iso).toLocaleDateString('en-GB', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
  });
}

export const LETTER_OF = (candidateId: string) => candidateId.replace(/^cand-/, '').toUpperCase();
