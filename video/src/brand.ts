// Encore tokens for the video (docs/DESIGN.md §1–7). Geometry comes straight from the design system.
import type { CSSProperties } from 'react';

export { MARK_PATH, SUNSET_STOPS, discPieces, sigilPath } from '../../packages/ui/src/brand/geometry';

export const C = {
  paper: '#FBF7FF',
  paper2: '#F3EBFC',
  lilac200: '#E5DAF1',
  ink: '#1D1026',
  inkSoft: '#5D4F6E',
  wine: '#1C0B16',
  wine2: '#2B1424',
  wine3: '#3A1B31',
  wine4: '#4E2843',
  blush: '#FFF1F6',
  blushSoft: '#D9B9C9',
  rose: '#E48AA6',
  burgundy: '#7A2440',
  violet: '#6D3AE8',
  lilac: '#B58CFF',
  success: '#5BD08A',
  successInk: '#1E7D46',
  danger: '#FF7A6E',
  warning: '#F2B544',
  white: '#FFFFFF',
} as const;

export const SUNSET = 'linear-gradient(120deg, #3C5FCB 0%, #943498 40%, #DA677A 72%, #FA9452 100%)';

export const PERSONAS = [
  { key: 'rave-kid', name: 'Rave Kid', weight: 28, color: '#16A58F', tagline: 'Here for the drop and the crowd going off.' },
  { key: 'superfan', name: 'Superfan', weight: 24, color: '#4F7BF0', tagline: 'Knows every lyric and wants every singalong.' },
  { key: 'casual-scroller', name: 'Casual Scroller', weight: 21, color: '#E2742E', tagline: 'Scrolling fast. Gives a video three seconds.' },
  { key: 'audio-purist', name: 'Audio Purist', weight: 15, color: '#9275F0', tagline: 'Leaves at the first clipped drop.' },
  { key: 'aesthetic-curator', name: 'Aesthetic Curator', weight: 12, color: '#C29317', tagline: 'Saves frames that work as wallpapers.' },
] as const;

export const DISPLAY = '"Anybody Variable", "Anybody", sans-serif';
export const BODY = '"Onest Variable", "Onest", system-ui, sans-serif';

/** The display face at a given width axis and weight: Encore headlines run wide and heavy. */
export const display = (wdth = 125, wght = 900): CSSProperties => ({
  fontFamily: DISPLAY,
  fontWeight: wght,
  fontStretch: `${wdth}%`,
  fontVariationSettings: `"wdth" ${wdth}`,
  letterSpacing: '-0.03em',
  lineHeight: 1.02,
});

export const body = (wght = 450): CSSProperties => ({ fontFamily: BODY, fontWeight: wght });

export const gradientText: CSSProperties = {
  backgroundImage: SUNSET,
  WebkitBackgroundClip: 'text',
  backgroundClip: 'text',
  color: 'transparent',
};
