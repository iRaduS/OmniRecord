import { clsx, type ClassValue } from 'clsx';

/** Joins class names without tailwind-merge: for the brand marks and the fan page's tight bundle. */
export const cx = (...inputs: ClassValue[]) => clsx(inputs);
