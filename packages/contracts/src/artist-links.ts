import { z } from 'zod';

/**
 * An artist's social links: the input of persona ingestion. Stored in `artists.handles` as
 * `{ youtube, instagram, tiktok }` (full https URLs). The admin form and the API validate with the
 * same rules, so a link the form accepts is a link the API accepts.
 */
export const ARTIST_PLATFORMS = ['youtube', 'instagram', 'tiktok'] as const;
export type ArtistPlatform = (typeof ARTIST_PLATFORMS)[number];

export const ARTIST_PLATFORM_LABEL: Record<ArtistPlatform, string> = {
  youtube: 'YouTube',
  instagram: 'Instagram',
  tiktok: 'TikTok',
};

/** Registrable domains accepted per platform; subdomains (www., m., music.) are fine. */
const PLATFORM_DOMAINS: Record<ArtistPlatform, readonly string[]> = {
  youtube: ['youtube.com', 'youtu.be'],
  instagram: ['instagram.com'],
  tiktok: ['tiktok.com'],
};

const EXAMPLE: Record<ArtistPlatform, string> = {
  youtube: 'https://www.youtube.com/@artist',
  instagram: 'https://www.instagram.com/artist',
  tiktok: 'https://www.tiktok.com/@artist',
};

export type ArtistLinkCheck = { ok: true; url: string } | { ok: false; message: string };

/**
 * Checks one link and normalises it: a missing scheme becomes https, the host is lowercased,
 * the fragment is dropped. Pure; the empty string is not a link (callers treat it as "none").
 */
export function checkArtistLink(platform: ArtistPlatform, raw: string): ArtistLinkCheck {
  const label = ARTIST_PLATFORM_LABEL[platform];
  const hint = `Paste the full ${label} link, like ${EXAMPLE[platform]}.`;
  const value = raw.trim();
  if (!value) return { ok: false, message: hint };
  if (value.length > 500) return { ok: false, message: `That ${label} link is too long.` };
  const withScheme = /^[a-z][a-z0-9+.-]*:\/\//i.test(value) ? value : `https://${value}`;
  let url: URL;
  try {
    url = new URL(withScheme);
  } catch {
    return { ok: false, message: hint };
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') return { ok: false, message: hint };
  if (url.username || url.password) return { ok: false, message: hint };
  const host = url.hostname.toLowerCase();
  const onPlatform = PLATFORM_DOMAINS[platform].some((d) => host === d || host.endsWith(`.${d}`));
  if (!onPlatform) return { ok: false, message: `That link isn’t on ${label}. ${hint}` };
  if (url.pathname.replace(/\/+$/, '') === '')
    return { ok: false, message: `Link to the artist's ${label} page, not the home page. ${hint}` };
  url.protocol = 'https:';
  url.hash = '';
  return { ok: true, url: url.toString() };
}

const artistLink = (platform: ArtistPlatform) =>
  z
    .string()
    .nullish()
    .transform((value, ctx) => {
      if (value == null || value.trim() === '') return null;
      const check = checkArtistLink(platform, value);
      if (!check.ok) {
        ctx.addIssue({ code: 'custom', message: check.message });
        return z.NEVER;
      }
      return check.url;
    });

/** Request side: each link optional; blank or null clears it. Output: normalised URL or null. */
export const ArtistLinksInputSchema = z.object({
  youtube: artistLink('youtube'),
  instagram: artistLink('instagram'),
  tiktok: artistLink('tiktok'),
});
export type ArtistLinksInput = z.input<typeof ArtistLinksInputSchema>;

/** Response side, and the shape stored in `artists.handles`. */
export const ArtistLinksSchema = z.object({
  youtube: z.string().nullable(),
  instagram: z.string().nullable(),
  tiktok: z.string().nullable(),
});
export type ArtistLinks = z.infer<typeof ArtistLinksSchema>;

/** Reads `artists.handles` (jsonb, possibly older or partial) into links; unknown keys are dropped. */
export function artistLinksFromHandles(handles: unknown): ArtistLinks {
  const h = (handles && typeof handles === 'object' ? handles : {}) as Record<string, unknown>;
  const pick = (k: ArtistPlatform) => (typeof h[k] === 'string' && h[k] ? (h[k] as string) : null);
  return { youtube: pick('youtube'), instagram: pick('instagram'), tiktok: pick('tiktok') };
}

export function hasArtistLinks(links: ArtistLinks): boolean {
  return ARTIST_PLATFORMS.some((p) => !!links[p]);
}
