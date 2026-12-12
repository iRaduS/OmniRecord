/**
 * The fan page's slice of the design system: CSS-only components, no Motion, no Radix, no charts
 * (DESIGN §6 and §14, budget ≤ 60 KB gzip).
 */
export { Mark } from '../brand/Mark';
export { MARK_PATH, MARK_PATH_SMALL, discPieces } from '../brand/geometry';
export { cx } from '../lib/cx';
export { fmtSecondsProse, fmtSeconds, initials, plural } from '../lib/format';
export { readDuration } from '../lib/media';
