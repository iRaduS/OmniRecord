import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  ArtistLinksInputSchema,
  CreateEventBodySchema,
  DEFAULT_PERSONAS,
  LinkActionBodySchema,
  PersonaCardSchema,
  artistLinksFromHandles,
  checkArtistLink,
  hasArtistLinks,
} from '../src';

describe('artist links', () => {
  it('accepts profile links on each platform and normalises them to https', () => {
    const yt = checkArtistLink('youtube', 'youtube.com/@selene');
    assert.deepEqual(yt, { ok: true, url: 'https://youtube.com/@selene' });
    assert.equal(checkArtistLink('youtube', 'https://youtu.be/abc123').ok, true);
    assert.equal(checkArtistLink('youtube', 'https://music.youtube.com/channel/UC1').ok, true);
    assert.equal(checkArtistLink('instagram', 'http://WWW.Instagram.com/selene/').ok, true);
    assert.equal(checkArtistLink('tiktok', 'https://m.tiktok.com/@selene#top').ok, true);
    const ig = checkArtistLink('instagram', 'http://WWW.Instagram.com/selene/');
    assert.equal(ig.ok && ig.url, 'https://www.instagram.com/selene/');
    const tt = checkArtistLink('tiktok', 'https://www.tiktok.com/@selene#top');
    assert.equal(tt.ok && tt.url, 'https://www.tiktok.com/@selene');
  });

  it('rejects links on another platform', () => {
    const r = checkArtistLink('instagram', 'https://www.tiktok.com/@selene');
    assert.equal(r.ok, false);
    assert.match(!r.ok ? r.message : '', /isn't a Instagram link|Instagram/);
  });

  it('rejects look-alike domains', () => {
    assert.equal(checkArtistLink('youtube', 'https://youtube.com.evil.example/@x').ok, false);
    assert.equal(checkArtistLink('youtube', 'https://notyoutube.com/@x').ok, false);
    assert.equal(checkArtistLink('tiktok', 'https://tiktok.co/@x').ok, false);
  });

  it('rejects home pages, other schemes and credentials', () => {
    assert.equal(checkArtistLink('instagram', 'https://instagram.com/').ok, false);
    assert.equal(checkArtistLink('instagram', 'ftp://instagram.com/selene').ok, false);
    assert.equal(checkArtistLink('instagram', 'javascript:alert(1)').ok, false);
    assert.equal(checkArtistLink('instagram', 'https://u:p@instagram.com/selene').ok, false);
    assert.equal(checkArtistLink('instagram', '   ').ok, false);
  });

  it('parses a links object: blanks become null, bad links fail with a message', () => {
    const ok = ArtistLinksInputSchema.parse({ youtube: '', instagram: 'instagram.com/selene' });
    assert.deepEqual(ok, {
      youtube: null,
      instagram: 'https://instagram.com/selene',
      tiktok: null,
    });
    const bad = ArtistLinksInputSchema.safeParse({ tiktok: 'https://instagram.com/selene' });
    assert.equal(bad.success, false);
    assert.deepEqual(bad.error?.issues[0]?.path, ['tiktok']);
  });

  it('reads stored handles defensively', () => {
    const links = artistLinksFromHandles({
      youtube: 'https://youtube.com/@a',
      spotify: 'x',
      tiktok: 3,
    });
    assert.deepEqual(links, { youtube: 'https://youtube.com/@a', instagram: null, tiktok: null });
    assert.equal(hasArtistLinks(links), true);
    assert.equal(hasArtistLinks(artistLinksFromHandles(null)), false);
  });
});

describe('staff bodies', () => {
  const base = {
    title: 'Live at Arena',
    venue: 'Arena',
    city: 'Bucharest',
    startsAt: '2026-12-12T20:00:00Z',
  };

  it('creates an event with a new artist and validates its links', () => {
    const body = CreateEventBodySchema.parse({
      ...base,
      artist: { name: 'Selene Arcade', links: { instagram: 'instagram.com/selene' } },
    });
    assert.equal(body.artist?.links.instagram, 'https://instagram.com/selene');
    assert.equal(
      CreateEventBodySchema.safeParse({
        ...base,
        artist: { name: 'X', links: { youtube: 'https://vimeo.com/x' } },
      }).success,
      false,
    );
  });

  it('needs exactly one of artistId and artist', () => {
    assert.equal(CreateEventBodySchema.safeParse(base).success, false);
    assert.equal(
      CreateEventBodySchema.safeParse({
        ...base,
        artistId: '3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10',
        artist: { name: 'X' },
      }).success,
      false,
    );
  });

  it('accepts only the three link actions', () => {
    assert.equal(LinkActionBodySchema.safeParse({ action: 'pause' }).success, true);
    assert.equal(LinkActionBodySchema.safeParse({ action: 'delete' }).success, false);
  });
});

describe('default personas', () => {
  it('are valid persona cards with unique keys and weights summing to 1', () => {
    for (const p of DEFAULT_PERSONAS) PersonaCardSchema.parse(p);
    assert.equal(new Set(DEFAULT_PERSONAS.map((p) => p.key)).size, DEFAULT_PERSONAS.length);
    const total = DEFAULT_PERSONAS.reduce((s, p) => s + p.weight, 0);
    assert.ok(Math.abs(total - 1) < 1e-9);
  });
});
