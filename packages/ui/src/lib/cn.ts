import { clsx, type ClassValue } from 'clsx';
import { extendTailwindMerge } from 'tailwind-merge';

/** tailwind-merge taught Encore's custom type scale, so text-display-* and text-score-* merge as font sizes. */
const twMerge = extendTailwindMerge({
  extend: {
    classGroups: {
      'font-size': [
        {
          text: [
            'display-xs',
            'display-sm',
            'display-md',
            'display-lg',
            'display-xl',
            'display-2xl',
          ],
        },
        { text: ['score-sm', 'score-md', 'score-lg', 'score-xl'] },
      ],
      shadow: [{ shadow: ['e1', 'e2', 'e3'] }],
    },
  },
});

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}
