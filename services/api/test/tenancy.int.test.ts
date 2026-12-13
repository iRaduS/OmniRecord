/**
 * Cross-tenant and auth integration tests (CLAUDE.md: a cross-tenant test for every org-scoped
 * endpoint). They boot the real app against the Postgres in DATABASE_URL with a fake queue and skip
 * when no database is reachable (CI has none yet). Everything they create is removed afterwards.
 */
import 'reflect-metadata';
import { FastifyAdapter, type NestFastifyApplication } from '@nestjs/platform-fastify';
import { Test } from '@nestjs/testing';
import { Algorithm, hash } from '@node-rs/argon2';
import { PrismaClient } from '@omnirecord/db';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { after, before, describe, it } from 'node:test';
import { AppModule } from '../src/app.module';
import { signAccessToken } from '../src/auth/tokens';
import { encryptSecret, randomSecret, sha256Hex } from '../src/common/crypto';
import { type ApiEnv, loadDotenv, parseApiEnv } from '../src/config/env';
import { QueueService } from '../src/queue/queue.service';

process.env.OMNI_DISABLE_TIMERS = 'true';
process.env.OMNI_DISABLE_CONSUMERS = 'true';
process.env.LOG_LEVEL = 'fatal';
loadDotenv();

let env: ApiEnv | null = null;
let skip: string | false = false;
try {
  env = parseApiEnv();
} catch {
  skip = 'no valid API environment (.env)';
}

const fakeQueue = {
  client: {
    isConnected: () => true,
    publishJob: async () => undefined,
    publishEvent: async () => undefined,
    consumeQueue: () => undefined,
    close: async () => undefined,
  },
  onModuleDestroy: async () => undefined,
};

const run = `t${Date.now().toString(36)}`;
const PASSWORD = `pw-${randomUUID()}`;
const ADD_CLIPS = {
  files: [{ filename: 'a.mp4', mime: 'video/mp4', sizeBytes: 10, clientDurationS: 5 }],
};

interface World {
  userA: string;
  userB: string;
  orgA: string;
  orgB: string;
  artistA: string;
  eventA: string;
  eventB: string;
  linkA: string;
  clipA: string;
  trackA: string;
  /** An organizer upload in event A, with one clip still on its way. */
  organizerSubA: string;
  organizerClipA: string;
  renderA: string;
  candidateA: string;
  personaA: string;
  tokenA: string;
  tokenB: string;
  emailA: string;
  emailB: string;
  inviteA: string;
}

describe('tenancy and auth (integration)', { skip }, () => {
  let app: NestFastifyApplication;
  let prisma: PrismaClient;
  let w: World;

  before(async () => {
    prisma = new PrismaClient({ datasources: { db: { url: env!.DATABASE_URL } } });
    try {
      await prisma.$queryRaw`SELECT 1`;
    } catch {
      skip = 'database not reachable';
      return;
    }
    const moduleRef = await Test.createTestingModule({ imports: [AppModule] })
      .overrideProvider(QueueService)
      .useValue(fakeQueue)
      .compile();
    app = moduleRef.createNestApplication<NestFastifyApplication>(new FastifyAdapter());
    app.setGlobalPrefix('v1');
    await app.init();
    await app.getHttpAdapter().getInstance().ready();
    w = await seed(prisma);
  });

  after(async () => {
    if (w) {
      await prisma.organization.deleteMany({ where: { id: { in: [w.orgA, w.orgB] } } });
      await prisma.job.deleteMany({ where: { orgId: { in: [w.orgA, w.orgB] } } });
      await prisma.auditLog.deleteMany({ where: { orgId: { in: [w.orgA, w.orgB] } } });
      await prisma.user.deleteMany({ where: { id: { in: [w.userA, w.userB] } } });
      await prisma.user.deleteMany({ where: { email: { endsWith: `-${run}@tenancy.test` } } });
    }
    await app?.close();
    await prisma?.$disconnect();
  });

  const call = (method: string, url: string, token?: string, body?: unknown) =>
    app
      .getHttpAdapter()
      .getInstance()
      .inject({
        method: method as 'GET',
        url,
        headers: token ? { authorization: `Bearer ${token}` } : {},
        ...(body !== undefined ? { payload: body as object } : {}),
      });

  /** Every org-scoped endpoint, addressed in org A. */
  const endpoints = (): Array<[string, string, unknown?]> => {
    const o = `/v1/orgs/${w.orgA}`;
    const e = `${o}/events/${w.eventA}`;
    return [
      ['GET', `${o}/members`],
      ['POST', `${o}/members`, { email: w.emailB, role: 'member' }],
      ['GET', `${o}/invitations`],
      ['POST', `${o}/invitations`, { email: `intruder-${run}@tenancy.test`, role: 'member' }],
      ['DELETE', `${o}/invitations/${w.inviteA}`],
      ['PATCH', `${o}/members/${w.userA}`, { role: 'member' }],
      ['DELETE', `${o}/members/${w.userA}`],
      ['GET', `${o}/artists`],
      ['POST', `${o}/artists`, { name: 'Intruder' }],
      ['PATCH', `${o}/artists/${w.artistA}`, { name: 'Hijacked' }],
      ['GET', `${o}/events`],
      [
        'POST',
        `${o}/events`,
        {
          title: 'X',
          venue: 'X',
          city: 'X',
          startsAt: '2026-12-12T20:00:00Z',
          artist: { name: 'X' },
        },
      ],
      ['GET', e],
      ['PATCH', e, { title: 'Hijacked' }],
      ['POST', `${e}/tracks`, { filename: 'a.wav', mime: 'audio/wav', sizeBytes: 10 }],
      ['POST', `${e}/tracks/${w.trackA}/complete`],
      ['DELETE', `${e}/tracks/${w.trackA}`],
      ['GET', `${e}/links`],
      ['POST', `${e}/links`, {}],
      ['GET', `${e}/links/${w.linkA}`],
      ['PATCH', `${e}/links/${w.linkA}`, { action: 'revoke' }],
      ['GET', `${e}/clips`],
      ['GET', `${o}/clips/${w.clipA}/media`],
      ['PATCH', `${o}/clips/${w.clipA}`, { excluded: true }],
      ['POST', `${e}/submissions`, ADD_CLIPS],
      [
        'POST',
        `${e}/submissions/${w.organizerSubA}/complete`,
        { uploadedClipIds: [w.organizerClipA] },
      ],
      ['GET', `${e}/personas`],
      ['POST', `${e}/ingestion`],
      ['PATCH', `${o}/personas/${w.personaA}`, { enabled: false }],
      ['GET', `${e}/jobs`],
      ['GET', `${o}/live`],
      ['POST', `${e}/renders`],
      ['GET', `${e}/renders`],
      ['GET', `${o}/renders/${w.renderA}`],
      ['POST', `${o}/renders/${w.renderA}/retry`],
      ['GET', `${o}/candidates/${w.candidateA}/media`],
      ['POST', `${o}/renders/${w.renderA}/swarm`],
      ['GET', `${o}/renders/${w.renderA}/candidates`],
      ['GET', `${o}/candidates/${w.candidateA}/credits`],
      ['POST', `${e}/selection`, { candidateId: w.candidateA }],
    ];
  };

  it('refuses every org-scoped endpoint without a session (401)', async (t) => {
    if (skip) return t.skip(String(skip));
    for (const [method, url, body] of endpoints()) {
      const res = await call(method, url, undefined, body);
      assert.equal(res.statusCode, 401, `${method} ${url}`);
      assert.equal(res.json().error.code, 'unauthorized');
    }
  });

  it('answers 404 to a member of another org on every endpoint of org A', async (t) => {
    if (skip) return t.skip(String(skip));
    for (const [method, url, body] of endpoints()) {
      const res = await call(method, url, w.tokenB, body);
      assert.equal(res.statusCode, 404, `${method} ${url}: ${res.body}`);
      assert.equal(res.json().error.code, 'not_found');
    }
  });

  it("answers 404 when org A's ids are used through the caller's own org", async (t) => {
    if (skip) return t.skip(String(skip));
    const o = `/v1/orgs/${w.orgB}`;
    const e = `${o}/events/${w.eventA}`;
    const own: Array<[string, string, unknown?]> = [
      ['PATCH', `${o}/artists/${w.artistA}`, { name: 'Hijacked' }],
      ['GET', e],
      ['PATCH', e, { title: 'Hijacked' }],
      ['POST', `${e}/tracks`, { filename: 'a.wav', mime: 'audio/wav', sizeBytes: 10 }],
      ['POST', `${e}/tracks/${w.trackA}/complete`],
      ['DELETE', `${e}/tracks/${w.trackA}`],
      ['GET', `${e}/links`],
      ['POST', `${e}/links`, {}],
      ['GET', `${e}/links/${w.linkA}`],
      ['PATCH', `${e}/links/${w.linkA}`, { action: 'revoke' }],
      ['PATCH', `/v1/orgs/${w.orgB}/events/${w.eventB}/links/${w.linkA}`, { action: 'pause' }],
      ['GET', `${e}/clips`],
      ['GET', `${o}/clips/${w.clipA}/media`],
      ['PATCH', `${o}/clips/${w.clipA}`, { excluded: true }],
      ['POST', `${e}/submissions`, ADD_CLIPS],
      [
        'POST',
        `${e}/submissions/${w.organizerSubA}/complete`,
        { uploadedClipIds: [w.organizerClipA] },
      ],
      [
        'POST',
        `/v1/orgs/${w.orgB}/events/${w.eventB}/submissions/${w.organizerSubA}/complete`,
        { uploadedClipIds: [w.organizerClipA] },
      ],
      ['GET', `${e}/personas`],
      ['POST', `${e}/ingestion`],
      ['PATCH', `${o}/personas/${w.personaA}`, { enabled: false }],
      ['GET', `${e}/jobs`],
      ['POST', `${e}/renders`],
      ['GET', `${e}/renders`],
      ['GET', `${o}/renders/${w.renderA}`],
      ['POST', `${o}/renders/${w.renderA}/retry`],
      ['GET', `${o}/candidates/${w.candidateA}/media`],
      ['POST', `${o}/renders/${w.renderA}/swarm`],
      ['GET', `${o}/renders/${w.renderA}/candidates`],
      ['GET', `${o}/candidates/${w.candidateA}/credits`],
      ['POST', `${e}/selection`, { candidateId: w.candidateA }],
      ['DELETE', `${o}/invitations/${w.inviteA}`],
      [
        'POST',
        `${o}/events`,
        {
          title: 'X',
          venue: 'X',
          city: 'X',
          startsAt: '2026-12-12T20:00:00Z',
          artistId: w.artistA,
        },
      ],
    ];
    for (const [method, url, body] of own) {
      const res = await call(method, url, w.tokenB, body);
      assert.equal(res.statusCode, 404, `${method} ${url}: ${res.body}`);
    }
    const listed = await call('GET', `${o}/events`, w.tokenB);
    assert.deepEqual(
      listed.json().items.map((x: { id: string }) => x.id),
      [w.eventB],
      'only own events are listed',
    );
    const artists = await call('GET', `${o}/artists`, w.tokenB);
    assert.equal(
      artists.json().items.some((a: { id: string }) => a.id === w.artistA),
      false,
    );
  });

  it("leaves org A's data untouched after those attempts", async (t) => {
    if (skip) return t.skip(String(skip));
    const link = await prisma.uploadLink.findUniqueOrThrow({ where: { id: w.linkA } });
    const clip = await prisma.clip.findUniqueOrThrow({ where: { id: w.clipA } });
    const artist = await prisma.artist.findUniqueOrThrow({ where: { id: w.artistA } });
    const persona = await prisma.persona.findUniqueOrThrow({ where: { id: w.personaA } });
    const members = await prisma.membership.count({ where: { orgId: w.orgA } });
    assert.equal(link.status, 'active');
    assert.equal(clip.excluded, false);
    assert.equal(artist.name, `Artist ${run}`);
    assert.equal(persona.enabled, true);
    assert.equal(members, 1);
    assert.equal(await prisma.ingestionRequest.count({ where: { eventId: w.eventA } }), 0);
    assert.equal(await prisma.renderJob.count({ where: { eventId: w.eventA } }), 1);
    assert.equal(await prisma.track.count({ where: { eventId: w.eventA } }), 1, 'song kept');
    const render = await prisma.renderJob.findUniqueOrThrow({ where: { id: w.renderA } });
    assert.equal(render.status, 'failed', 'no retry from another org');
    const invites = await prisma.invitation.findMany({ where: { orgId: w.orgA } });
    assert.deepEqual(
      invites.map((i) => [i.id, i.revokedAt]),
      [[w.inviteA, null]],
      'no invite added or revoked',
    );
    const organizerClip = await prisma.clip.findUniqueOrThrow({ where: { id: w.organizerClipA } });
    assert.equal(organizerClip.status, 'pending_upload', 'no complete from another org');
    assert.equal(await prisma.submission.count({ where: { eventId: w.eventA } }), 2);
    assert.equal(await prisma.clip.count({ where: { eventId: w.eventA } }), 2, 'no clips added');
    assert.equal(
      await prisma.job.count({ where: { orgId: w.orgA, type: 'media.probe' } }),
      0,
      'no probe enqueued',
    );
  });

  it('lets the owner in, and a member only where the role allows', async (t) => {
    if (skip) return t.skip(String(skip));
    const o = `/v1/orgs/${w.orgA}`;
    assert.equal((await call('GET', `${o}/events/${w.eventA}`, w.tokenA)).statusCode, 200);
    await prisma.membership.create({ data: { orgId: w.orgA, userId: w.userB, role: 'member' } });
    try {
      assert.equal((await call('GET', `${o}/events/${w.eventA}`, w.tokenB)).statusCode, 200);
      const denied = await call('PATCH', `${o}/events/${w.eventA}`, w.tokenB, { title: 'No' });
      assert.equal(denied.statusCode, 403);
      assert.equal(denied.json().error.code, 'forbidden');
      const generate = await call('POST', `${o}/events/${w.eventA}/renders`, w.tokenB);
      assert.equal(generate.statusCode, 403);
      assert.equal((await call('GET', `${o}/renders/${w.renderA}`, w.tokenB)).statusCode, 200);
    } finally {
      await prisma.membership.deleteMany({ where: { orgId: w.orgA, userId: w.userB } });
    }
  });

  it('rotates refresh tokens once; reuse revokes the family', async (t) => {
    if (skip) return t.skip(String(skip));
    const origin = env!.APP_ORIGINS[0]!;
    const login = await call('POST', '/v1/auth/login', undefined, {
      email: w.emailA,
      password: PASSWORD,
    });
    assert.equal(login.statusCode, 200);
    const setCookie = String(login.headers['set-cookie']);
    assert.match(setCookie, /HttpOnly/);
    assert.match(setCookie, /SameSite=Strict/);
    const first = /omni_rt=([^;]+)/.exec(setCookie)![1]!;
    const refresh = (cookie: string, o: string | undefined = origin) =>
      app
        .getHttpAdapter()
        .getInstance()
        .inject({
          method: 'POST',
          url: '/v1/auth/refresh',
          headers: { cookie: `omni_rt=${cookie}`, ...(o ? { origin: o } : {}) },
        });
    assert.equal((await refresh(first, 'https://evil.example')).statusCode, 403);
    const second = await refresh(first);
    assert.equal(second.statusCode, 200);
    const next = /omni_rt=([^;]+)/.exec(String(second.headers['set-cookie']))![1]!;
    assert.notEqual(next, first);
    // The first token comes back: someone has a copy. Both are dead now.
    assert.equal((await refresh(first)).statusCode, 401);
    assert.equal((await refresh(next)).statusCode, 401);
  });

  it('a disabled user can neither log in nor refresh', async (t) => {
    if (skip) return t.skip(String(skip));
    const login = await call('POST', '/v1/auth/login', undefined, {
      email: w.emailB,
      password: PASSWORD,
    });
    assert.equal(login.statusCode, 200);
    const cookie = /omni_rt=([^;]+)/.exec(String(login.headers['set-cookie']))![1]!;
    await prisma.user.update({ where: { id: w.userB }, data: { disabledAt: new Date() } });
    try {
      const again = await call('POST', '/v1/auth/login', undefined, {
        email: w.emailB,
        password: PASSWORD,
      });
      assert.equal(again.statusCode, 401);
      const refresh = await app
        .getHttpAdapter()
        .getInstance()
        .inject({
          method: 'POST',
          url: '/v1/auth/refresh',
          headers: { cookie: `omni_rt=${cookie}`, origin: env!.APP_ORIGINS[0]! },
        });
      assert.equal(refresh.statusCode, 401);
    } finally {
      await prisma.user.update({ where: { id: w.userB }, data: { disabledAt: null } });
    }
  });

  it('rejects an artist link on the wrong platform', async (t) => {
    if (skip) return t.skip(String(skip));
    const res = await call('PATCH', `/v1/orgs/${w.orgA}/artists/${w.artistA}`, w.tokenA, {
      links: { youtube: 'https://www.tiktok.com/@someone' },
    });
    assert.equal(res.statusCode, 400);
    assert.match(res.json().error.message, /links\.youtube/);
  });

  it('refuses to start ingestion when the artist has no links', async (t) => {
    if (skip) return t.skip(String(skip));
    await prisma.artist.update({ where: { id: w.artistA }, data: { handles: {} } });
    const res = await call('POST', `/v1/orgs/${w.orgA}/events/${w.eventA}/ingestion`, w.tokenA);
    assert.equal(res.statusCode, 422);
    assert.equal(res.json().error.code, 'artist_links_required');
  });

  it('invites by email: an account joins at once, a new email through the link', async (t) => {
    if (skip) return t.skip(String(skip));
    const o = `/v1/orgs/${w.orgA}`;
    const added = await call('POST', `${o}/invitations`, w.tokenA, {
      email: w.emailB.toUpperCase(),
      role: 'member',
    });
    assert.equal(added.statusCode, 201, added.body);
    assert.equal(added.json().status, 'added');
    assert.equal(added.json().member.userId, w.userB);
    await prisma.membership.deleteMany({ where: { orgId: w.orgA, userId: w.userB } });

    const email = `new-${run}@tenancy.test`;
    const invited = await call('POST', `${o}/invitations`, w.tokenA, { email, role: 'admin' });
    assert.equal(invited.statusCode, 201, invited.body);
    assert.equal(invited.json().status, 'invited');
    const url: string = invited.json().invitation.url;
    assert.ok(url.startsWith(`${env!.PUBLIC_ADMIN_URL.replace(/\/+$/, '')}/invite/`), url);
    const token = url.split('/invite/')[1]!;
    const listed = await call('GET', `${o}/invitations`, w.tokenA);
    assert.ok(listed.json().items.some((i: { email: string }) => i.email === email));

    const preview = await call('GET', `/v1/invitations/${token}`);
    assert.equal(preview.statusCode, 200);
    assert.equal(preview.json().status, 'pending');
    assert.equal(preview.json().orgName, 'Org A');
    assert.equal(preview.json().accountExists, false);

    const other = `other-${run}@tenancy.test`;
    const wrong = await call('POST', '/v1/auth/signup', undefined, {
      email: other,
      password: PASSWORD,
      displayName: 'Other',
      inviteToken: token,
    });
    assert.equal(wrong.statusCode, 403);
    assert.equal(wrong.json().error.code, 'invite_email_mismatch');
    assert.equal(await prisma.user.count({ where: { email: other } }), 0, 'no account left behind');

    const ok = await call('POST', '/v1/auth/signup', undefined, {
      email,
      password: PASSWORD,
      displayName: 'New',
      inviteToken: token,
    });
    assert.equal(ok.statusCode, 201, ok.body);
    const user = await prisma.user.findUniqueOrThrow({
      where: { email },
      include: { memberships: true },
    });
    assert.deepEqual(
      user.memberships.map((m) => [m.orgId, m.role]),
      [[w.orgA, 'admin']],
    );
    assert.equal((await call('GET', `/v1/invitations/${token}`)).json().status, 'accepted');
    await prisma.membership.deleteMany({ where: { userId: user.id } });
  });

  it('a revoked invite no longer works, and an unknown token says so', async (t) => {
    if (skip) return t.skip(String(skip));
    const o = `/v1/orgs/${w.orgA}`;
    const email = `revoked-${run}@tenancy.test`;
    const invited = await call('POST', `${o}/invitations`, w.tokenA, { email, role: 'member' });
    const { id, url } = invited.json().invitation as { id: string; url: string };
    const token = url.split('/invite/')[1]!;
    assert.equal((await call('DELETE', `${o}/invitations/${id}`, w.tokenA)).statusCode, 204);
    assert.equal((await call('GET', `/v1/invitations/${token}`)).json().status, 'revoked');
    const signup = await call('POST', '/v1/auth/signup', undefined, {
      email,
      password: PASSWORD,
      displayName: 'Late',
      inviteToken: token,
    });
    assert.equal(signup.statusCode, 410);
    assert.equal(signup.json().error.code, 'invite_revoked');
    const unknown = await call('GET', `/v1/invitations/${randomSecret(32)}`);
    assert.equal(unknown.statusCode, 404);
    assert.equal(unknown.json().error.code, 'invite_not_found');
    assert.equal((await call('GET', '/v1/invitations/not-a-token')).statusCode, 404);
  });

  it('accepting needs a session with the invited email', async (t) => {
    if (skip) return t.skip(String(skip));
    const token = randomSecret(32);
    const key = Buffer.from(env!.LINK_TOKEN_KEY, 'base64url');
    await prisma.invitation.create({
      data: {
        orgId: w.orgA,
        email: w.emailB,
        role: 'member',
        tokenHash: sha256Hex(token),
        tokenEnc: encryptSecret(key, token),
        expiresAt: new Date(Date.now() + 60_000),
      },
    });
    const url = `/v1/invitations/${token}/accept`;
    assert.equal((await call('POST', url)).statusCode, 401);
    const wrong = await call('POST', url, w.tokenA);
    assert.equal(wrong.statusCode, 403);
    assert.equal(wrong.json().error.code, 'invite_email_mismatch');
    try {
      const ok = await call('POST', url, w.tokenB);
      assert.equal(ok.statusCode, 200, ok.body);
      assert.deepEqual(ok.json(), { orgId: w.orgA, orgName: 'Org A', role: 'member' });
      assert.equal((await call('POST', url, w.tokenB)).json().error.code, 'invite_used');
    } finally {
      await prisma.membership.deleteMany({ where: { orgId: w.orgA, userId: w.userB } });
    }
  });

  it("refuses a fan's live stream without that submission's token", async (t) => {
    if (skip) return t.skip(String(skip));
    const res = await call('GET', `/v1/public/submissions/${randomUUID()}/live`);
    assert.notEqual(res.statusCode, 200);
    assert.ok(res.statusCode >= 400 && res.statusCode < 500, String(res.statusCode));
  });

  it('says whether open sign-up is on', async (t) => {
    if (skip) return t.skip(String(skip));
    const res = await call('GET', '/v1/auth/options');
    assert.deepEqual(res.json(), { signupOpen: env!.ALLOW_SIGNUP });
  });
});

async function seed(prisma: PrismaClient): Promise<World> {
  const passwordHash = await hash(PASSWORD, { algorithm: Algorithm.Argon2id });
  const emailA = `a-${run}@tenancy.test`;
  const emailB = `b-${run}@tenancy.test`;
  const userA = await prisma.user.create({
    data: { email: emailA, displayName: 'A', passwordHash },
  });
  const userB = await prisma.user.create({
    data: { email: emailB, displayName: 'B', passwordHash },
  });
  const orgA = await prisma.organization.create({
    data: {
      name: 'Org A',
      slug: `a-${run}`,
      kind: 'label',
      memberships: { create: { userId: userA.id, role: 'owner' } },
    },
  });
  const orgB = await prisma.organization.create({
    data: {
      name: 'Org B',
      slug: `b-${run}`,
      kind: 'label',
      memberships: { create: { userId: userB.id, role: 'owner' } },
    },
  });
  const artistA = await prisma.artist.create({
    data: {
      orgId: orgA.id,
      name: `Artist ${run}`,
      handles: { instagram: 'https://instagram.com/a' },
    },
  });
  const artistB = await prisma.artist.create({ data: { orgId: orgB.id, name: 'B artist' } });
  const eventA = await prisma.event.create({
    data: { orgId: orgA.id, artistId: artistA.id, title: 'A', venue: 'V', city: 'C' },
  });
  const eventB = await prisma.event.create({
    data: { orgId: orgB.id, artistId: artistB.id, title: 'B', venue: 'V', city: 'C' },
  });
  const trackA = await prisma.track.create({
    data: {
      orgId: orgA.id,
      eventId: eventA.id,
      storageKey: 'k',
      filename: 'a.wav',
      mime: 'audio/wav',
      sizeBytes: 10n,
      status: 'ready',
    },
  });
  const linkA = await prisma.uploadLink.create({
    data: {
      orgId: orgA.id,
      eventId: eventA.id,
      tokenHash: `hash-${run}`,
      tokenEnc: 'v1.x.y.z',
      tokenPrefix: 'xxxx',
    },
  });
  const consent =
    (await prisma.consentVersion.findFirst()) ??
    (await prisma.consentVersion.create({ data: { version: `test-${run}`, text: 'x' } }));
  const submission = await prisma.submission.create({
    data: {
      orgId: orgA.id,
      eventId: eventA.id,
      uploadLinkId: linkA.id,
      consentVersionId: consent.id,
      consentAcceptedAt: new Date(),
      status: 'processing',
      contributors: {
        create: { orgId: orgA.id, name: 'Fan A', email: 'fan@a.test', isPrimary: true },
      },
    },
  });
  const clipA = await prisma.clip.create({
    data: {
      orgId: orgA.id,
      eventId: eventA.id,
      submissionId: submission.id,
      storageKey: 'clip-key',
      filename: 'c.mp4',
      mime: 'video/mp4',
      sizeBytes: 10n,
      status: 'ready',
    },
  });
  const organizerSub = await prisma.submission.create({
    data: {
      orgId: orgA.id,
      eventId: eventA.id,
      source: 'organizer',
      uploadedById: userA.id,
      expiresAt: new Date(Date.now() + 3_600_000),
      clips: {
        create: {
          orgId: orgA.id,
          eventId: eventA.id,
          storageKey: 'organizer-clip-key',
          filename: 'o.mp4',
          mime: 'video/mp4',
          sizeBytes: 10n,
        },
      },
    },
    include: { clips: true },
  });
  const set = await prisma.personaSet.create({
    data: {
      orgId: orgA.id,
      eventId: eventA.id,
      source: 'manual',
      active: true,
      personas: {
        create: {
          orgId: orgA.id,
          key: 'p',
          name: 'P',
          weight: 1,
          card: {
            key: 'p',
            name: 'P',
            tagline: 't',
            weight: 1,
            hooksThatWork: ['a'],
            scrollAwayTriggers: ['b'],
            shareTriggers: ['c'],
            voiceSamples: ['d'],
          },
        },
      },
    },
    include: { personas: true },
  });
  const inviteToken = randomSecret(32);
  const invite = await prisma.invitation.create({
    data: {
      orgId: orgA.id,
      email: `invited-${run}@tenancy.test`,
      role: 'member',
      tokenHash: sha256Hex(inviteToken),
      tokenEnc: encryptSecret(Buffer.from(env!.LINK_TOKEN_KEY, 'base64url'), inviteToken),
      invitedById: userA.id,
      expiresAt: new Date(Date.now() + 86_400_000),
    },
  });
  const nowS = Math.floor(Date.now() / 1000);
  const render = await prisma.renderJob.create({
    data: {
      orgId: orgA.id,
      eventId: eventA.id,
      status: 'failed',
      requestedCandidates: 1,
      targetDurationS: 180,
      aspect: '16:9',
      candidates: {
        create: { orgId: orgA.id, index: 0, storageKey: 'cand.mp4', edlKey: 'cand.edl.json' },
      },
    },
    include: { candidates: true },
  });
  return {
    userA: userA.id,
    userB: userB.id,
    orgA: orgA.id,
    orgB: orgB.id,
    artistA: artistA.id,
    eventA: eventA.id,
    eventB: eventB.id,
    linkA: linkA.id,
    clipA: clipA.id,
    trackA: trackA.id,
    organizerSubA: organizerSub.id,
    organizerClipA: organizerSub.clips[0]!.id,
    renderA: render.id,
    candidateA: render.candidates[0]!.id,
    personaA: set.personas[0]!.id,
    tokenA: signAccessToken(env!.JWT_SECRET, userA.id, nowS),
    tokenB: signAccessToken(env!.JWT_SECRET, userB.id, nowS),
    emailA,
    emailB,
    inviteA: invite.id,
  };
}
