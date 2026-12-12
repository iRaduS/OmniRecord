/** Video A from the fictional demo (design/reference/encore_geometry.py): who watched until when. */
import { dropEvents, retentionFromWatches } from '@omnirecord/ui';

const WATCHES = [
  { key: 'rave-kid', weight: 0.28, watchedUntilS: [181, 181] },
  { key: 'superfan', weight: 0.24, watchedUntilS: [181, 181] },
  { key: 'casual-scroller', weight: 0.21, watchedUntilS: [74, 96] },
  { key: 'audio-purist', weight: 0.15, watchedUntilS: [181, 166] },
  { key: 'aesthetic-curator', weight: 0.12, watchedUntilS: [142, 181] },
];

export const DEMO_RETENTION = retentionFromWatches(WATCHES, 181);
export const DEMO_DROPS = dropEvents(WATCHES, 181);
