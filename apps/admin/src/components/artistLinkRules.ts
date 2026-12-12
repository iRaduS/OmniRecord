import { ArtistLinksInputSchema, type ArtistPlatform } from '@omnirecord/contracts';

export type LinkValues = Record<ArtistPlatform, string>;
export const emptyLinks = (): LinkValues => ({ youtube: '', instagram: '', tiktok: '' });

export const LINK_EXAMPLE: Record<ArtistPlatform, string> = {
  youtube: 'https://www.youtube.com/@artist',
  instagram: 'https://www.instagram.com/artist',
  tiktok: 'https://www.tiktok.com/@artist',
};

/** Same rules as the API (contracts/artist-links): returns an error per platform, or none. */
export function linkErrors(values: LinkValues): Partial<Record<ArtistPlatform, string>> {
  const parsed = ArtistLinksInputSchema.safeParse(values);
  if (parsed.success) return {};
  const out: Partial<Record<ArtistPlatform, string>> = {};
  for (const issue of parsed.error.issues) {
    const key = issue.path[0] as ArtistPlatform;
    out[key] ??= issue.message;
  }
  return out;
}
