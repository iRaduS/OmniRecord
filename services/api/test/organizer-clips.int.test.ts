/**
 * Clips an org member adds from the dashboard (`POST /orgs/:orgId/events/:eventId/submissions`, then
 * `…/complete`), end to end against the Postgres in DATABASE_URL, with a fake queue and fake storage
 * (no bytes, no RustFS). Cross-tenant checks for these endpoints live in tenancy.int.test.ts. Skips
 * when no database is reachable; everything it creates is removed afterwards.
 */
import 'reflect-metadata';
import { FastifyAdapter, type NestFastifyApplication } from '@nestjs/platform-fastify';
import { Test } from '@nestjs/testing';
import { UPLOAD_LIMITS } from '@omnirecord/contracts';
import { PrismaClient } from '@omnirecord/db';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { after, before, describe, it } from 'node:test';
import { AppModule } from '../src/app.module';
import { signAccessToken } from '../src/auth/tokens';
import { type ApiEnv, loadDotenv, parseApiEnv } from '../src/config/env';
import { QueueService } from '../src/queue/queue.service';
import { ProbeResultsService } from '../src/results/probe.service';
import { StorageService } from '../src/storage/storage.service';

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

const published: string[] = [];
const fakeQueue = {
  client: {
    isConnected: () => true,
    publishJob: async (m: { jobId: string }) => void published.push(m.jobId),
    publishEvent: async () => undefined,
    consumeQueue: () => undefined,
    close: async () => undefined,
  },
  onModuleDestroy: async () => undefined,
};

/** What the browser "uploaded": object key → size. Anything else is missing. */
const objects = new Map<string, number>();
const removed: string[] = [];
const fakeStorage = {
  configured: true,
  check: async () => 'ok' as const,
  presignPut: async (key: string, contentType: string) => ({
    url: `https://s3.test/omnirecord-media/${key}?X-Amz-Signature=fake`,
    headers: { 'Content-Type': contentType },
    expiresAt: new Date(Date.now() + 30 * 60_000),
  }),
  presignGet: async (key: string) => ({
    url: `https://s3.test/omnirecord-media/${key}?get`,
    expiresAt: new Date(Date.now() + 15 * 60_000),
  }),
  head: async (key: string) =>
    objects.has(key) ? { sizeBytes: objects.get(key)!, contentType: null } : null,
  remove: async (keys: Array<string | null | undefined>) =>
    void removed.push(...keys.filter((k): k is string => !!k)),
};

const run = `o${Date.now().toString(36)}`;
const MB = 1024 * 1024;
const file = (name: string, sizeBytes: number) => ({
  filename: name,
  mime: 'video/mp4',
  sizeBytes,
  clientDurationS: 9.5,
});

describe('organizer clip uploads (integration)', { skip }, () => {
  let app: NestFastifyApplication;
  let prisma: PrismaClient;
  let w: { users: string[]; orgId: string; eventId: string; fanSub: string; token: string };
  let memberToken: string;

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
      .overrideProvider(StorageService)
      .useValue(fakeStorage)
      .compile();
    app = moduleRef.createNestApplication<NestFastifyApplication>(new FastifyAdapter());
    app.setGlobalPrefix('v1');
    await app.init();
    await app.getHttpAdapter().getInstance().ready();

    const owner = await prisma.user.create({
      data: { email: `owner-${run}@organizer.test`, displayName: 'Owner', passwordHash: 'x' },
    });
    const member = await prisma.user.create({
      data: { email: `member-${run}@organizer.test`, displayName: 'Ioana Radu', passwordHash: 'x' },
    });
    const org = await prisma.organization.create({
      data: {
        name: 'Organizer org',
        slug: `org-${run}`,
        kind: 'organizer',
        memberships: {
          create: [
            { userId: owner.id, role: 'owner' },
            { userId: member.id, role: 'member' },
          ],
        },
      },
    });
    const artist = await prisma.artist.create({ data: { orgId: org.id, name: 'Artist' } });
    const event = await prisma.event.create({
      data: { orgId: org.id, artistId: artist.id, title: 'Show', venue: 'V', city: 'C' },
    });
    const link = await prisma.uploadLink.create({
      data: {
        orgId: org.id,
        eventId: event.id,
        tokenHash: `hash-${run}`,
        tokenEnc: 'v1.x.y.z',
        tokenPrefix: 'xxxx',
      },
    });
    const consent =
      (await prisma.consentVersion.findFirst()) ??
      (await prisma.consentVersion.create({ data: { version: `test-${run}`, text: 'x' } }));
    const fanSub = await prisma.submission.create({
      data: {
        orgId: org.id,
        eventId: event.id,
        uploadLinkId: link.id,
        consentVersionId: consent.id,
        consentAcceptedAt: new Date(),
        status: 'done',
        contributors: {
          create: { orgId: org.id, name: 'Ana Pop', email: 'ana@fan.test', isPrimary: true },
        },
        clips: {
          create: {
            orgId: org.id,
            eventId: event.id,
            storageKey: 'fan-clip-key',
            filename: 'fan.mov',
            mime: 'video/quicktime',
            sizeBytes: 10n,
            status: 'ready',
          },
        },
      },
    });
    const now = Math.floor(Date.now() / 1000);
    w = {
      users: [owner.id, member.id],
      orgId: org.id,
      eventId: event.id,
      fanSub: fanSub.id,
      token: signAccessToken(env!.JWT_SECRET, owner.id, now),
    };
    memberToken = signAccessToken(env!.JWT_SECRET, member.id, now);
  });

  after(async () => {
    if (w) {
      await prisma.organization.deleteMany({ where: { id: w.orgId } });
      await prisma.job.deleteMany({ where: { orgId: w.orgId } });
      await prisma.auditLog.deleteMany({ where: { orgId: w.orgId } });
      await prisma.user.deleteMany({ where: { id: { in: w.users } } });
    }
    await app?.close();
    await prisma?.$disconnect();
  });

  const call = (method: string, url: string, token: string | undefined, body?: unknown) =>
    app
      .getHttpAdapter()
      .getInstance()
      .inject({
        method: method as 'POST',
        url,
        headers: token ? { authorization: `Bearer ${token}` } : {},
        ...(body !== undefined ? { payload: body as object } : {}),
      });
  const base = () => `/v1/orgs/${w.orgId}/events/${w.eventId}`;

  let submissionId: string;
  let clipIds: string[];
  let keys: string[];

  it('lets any member add clips: an organizer submission with one PUT per file, in order', async (t) => {
    if (skip) return t.skip(String(skip));
    const res = await call('POST', `${base()}/submissions`, memberToken, {
      files: [file('one.mp4', 5 * MB), file('two.mp4', 6 * MB), file('three.mp4', 7 * MB)],
    });
    assert.equal(res.statusCode, 201, res.body);
    const body = res.json() as {
      submissionId: string;
      uploads: { clipId: string; putUrl: string; headers: Record<string, string> }[];
    };
    submissionId = body.submissionId;
    clipIds = body.uploads.map((u) => u.clipId);
    assert.equal(body.uploads.length, 3);
    assert.deepEqual(body.uploads[0]!.headers, { 'Content-Type': 'video/mp4' });

    const sub = await prisma.submission.findUniqueOrThrow({
      where: { id: submissionId },
      include: { clips: { orderBy: { createdAt: 'asc' } }, contributors: true },
    });
    assert.equal(sub.source, 'organizer');
    assert.equal(sub.uploadedById, w.users[1]);
    assert.equal(sub.uploadLinkId, null);
    assert.equal(sub.consentVersionId, null);
    assert.equal(sub.contributors.length, 0);
    assert.equal(sub.status, 'pending_upload');
    assert.ok(sub.expiresAt && sub.expiresAt.getTime() > Date.now());
    const byId = new Map(sub.clips.map((c) => [c.id, c]));
    keys = clipIds.map((id) => byId.get(id)!.storageKey);
    assert.deepEqual(
      clipIds.map((id) => [byId.get(id)!.filename, byId.get(id)!.status]),
      [
        ['one.mp4', 'pending_upload'],
        ['two.mp4', 'pending_upload'],
        ['three.mp4', 'pending_upload'],
      ],
    );
    for (const [i, key] of keys.entries()) {
      assert.equal(
        key,
        `orgs/${w.orgId}/events/${w.eventId}/clips/${clipIds[i]}/original.mp4`,
        'the fan key layout',
      );
      assert.ok(body.uploads[i]!.putUrl.includes(key), 'each PUT is for its own clip');
    }
    const audit = await prisma.auditLog.findFirst({
      where: { orgId: w.orgId, action: 'clips.added', entityId: submissionId },
    });
    assert.equal(audit?.actorId, w.users[1]);
    // Clips still on their way aren't listed yet.
    const listed = await call('GET', `${base()}/clips`, w.token);
    assert.equal(listed.json().total, 1);
  });

  it('completes like a fan: HEAD each object, probe what arrived, reject a mismatch', async (t) => {
    if (skip) return t.skip(String(skip));
    objects.set(keys[0]!, 5 * MB); // arrived
    objects.set(keys[1]!, 1 * MB); // truncated: declared 6 MB
    // keys[2] never arrived
    const res = await call('POST', `${base()}/submissions/${submissionId}/complete`, w.token, {
      uploadedClipIds: clipIds,
    });
    assert.equal(res.statusCode, 200, res.body);
    const status = new Map(
      (res.json().clips as { clipId: string; status: string; rejectReason: string | null }[]).map(
        (c) => [c.clipId, [c.status, c.rejectReason]],
      ),
    );
    assert.deepEqual(status.get(clipIds[0]!), ['probing', null]);
    assert.deepEqual(status.get(clipIds[1]!), ['rejected', 'size_mismatch']);
    assert.deepEqual(status.get(clipIds[2]!), ['pending_upload', null]);
    assert.ok(removed.includes(keys[1]!), 'the truncated object is deleted');

    const jobs = await prisma.job.findMany({ where: { orgId: w.orgId, type: 'media.probe' } });
    assert.equal(jobs.length, 1);
    assert.equal(jobs[0]!.refId, clipIds[0]);
    assert.equal(jobs[0]!.correlationId, `event:${w.eventId}`);
    assert.deepEqual(jobs[0]!.payload, {
      kind: 'clip',
      refId: clipIds[0],
      storageKey: keys[0],
      thumbKey: `orgs/${w.orgId}/events/${w.eventId}/clips/${clipIds[0]}/thumb.jpg`,
      proxyKey: `orgs/${w.orgId}/events/${w.eventId}/clips/${clipIds[0]}/proxy.mp4`,
    });
    assert.deepEqual(published, [jobs[0]!.id], 'row first, then published');
    assert.ok(jobs[0]!.publishedAt);
    const sub = await prisma.submission.findUniqueOrThrow({ where: { id: submissionId } });
    assert.equal(sub.status, 'processing');
  });

  it('is safe to call again, and picks up a file that arrived later', async (t) => {
    if (skip) return t.skip(String(skip));
    const again = await call('POST', `${base()}/submissions/${submissionId}/complete`, w.token, {
      uploadedClipIds: [clipIds[0]],
    });
    assert.equal(again.statusCode, 200);
    assert.equal(published.length, 1, 'no second probe for a clip already received');
    objects.set(keys[2]!, 7 * MB);
    const late = await call('POST', `${base()}/submissions/${submissionId}/complete`, w.token, {
      uploadedClipIds: [clipIds[2]],
    });
    assert.equal(late.statusCode, 200);
    assert.equal(published.length, 2);
  });

  it('lists organizer clips with who added them and no fan contributors', async (t) => {
    if (skip) return t.skip(String(skip));
    const res = await call('GET', `${base()}/clips`, w.token);
    assert.equal(res.statusCode, 200);
    const items = res.json().items as {
      id: string;
      source: string;
      addedBy: string | null;
      contributorInitials: string[];
      status: string;
    }[];
    const fan = items.find((c) => c.source === 'fan')!;
    assert.deepEqual([fan.addedBy, fan.contributorInitials], [null, ['AP']]);
    // One batch shares its created_at, so the list orders it by id; compare by id.
    const mine = items
      .filter((c) => c.source === 'organizer')
      .map((c) => [c.id, c.status, c.addedBy, c.contributorInitials.length])
      .sort((a, b) => String(a[0]).localeCompare(String(b[0])));
    assert.deepEqual(
      mine,
      [
        [clipIds[0], 'probing', 'Ioana Radu', 0],
        [clipIds[1], 'rejected', 'Ioana Radu', 0],
        [clipIds[2], 'probing', 'Ioana Radu', 0],
      ].sort((a, b) => String(a[0]).localeCompare(String(b[0]))),
    );
    // Event counts: every clip, but only fans' visits count as submissions.
    const event = await call('GET', base(), w.token);
    assert.equal(event.json().counts.clips, 4);
    assert.equal(event.json().counts.submissions, 1);
    assert.equal(event.json().counts.contributors, 1);
  });

  it('applies the probe result to an organizer clip exactly like a fan clip', async (t) => {
    if (skip) return t.skip(String(skip));
    const probe = app.get(ProbeResultsService);
    for (const [i, clipId] of [clipIds[0]!, clipIds[2]!].entries()) {
      const job = await prisma.job.findFirstOrThrow({ where: { refId: clipId } });
      await probe.apply({
        status: 'probed',
        facts: {
          jobId: job.id,
          attempt: 1,
          kind: 'clip',
          refId: clipId,
          analyzerRejected: null,
          durationS: i === 0 ? 9.5 : 15.2, // 15.2 s is inside the 0.25 s tolerance
          sizeBytes: null,
          width: 1080,
          height: 1920,
          fps: 30,
          rotation: 0,
          videoCodec: 'h264',
          hasVideo: true,
          hasAudio: true,
          thumbKey: `thumb-${i}`,
          proxyKey: `proxy-${i}`,
        },
      });
    }
    const clips = await prisma.clip.findMany({ where: { id: { in: [clipIds[0]!, clipIds[2]!] } } });
    assert.ok(clips.every((c) => c.status === 'ready'));
    const sub = await prisma.submission.findUniqueOrThrow({ where: { id: submissionId } });
    assert.equal(sub.status, 'done', 'settled once every clip is ready or rejected');
  });

  it('only completes organizer submissions of this event, and not after they expire', async (t) => {
    if (skip) return t.skip(String(skip));
    const fan = await call('POST', `${base()}/submissions/${w.fanSub}/complete`, w.token, {
      uploadedClipIds: [],
    });
    assert.equal(fan.statusCode, 404, "a fan's submission isn't completed from the dashboard");
    const missing = await call('POST', `${base()}/submissions/${randomUUID()}/complete`, w.token, {
      uploadedClipIds: [],
    });
    assert.equal(missing.statusCode, 404);
    const old = await prisma.submission.create({
      data: {
        orgId: w.orgId,
        eventId: w.eventId,
        source: 'organizer',
        uploadedById: w.users[0],
        createdAt: new Date(Date.now() - 2 * 3_600_000),
      },
    });
    const expired = await call('POST', `${base()}/submissions/${old.id}/complete`, w.token, {
      uploadedClipIds: [],
    });
    assert.equal(expired.statusCode, 410);
    assert.equal(expired.json().error.code, 'submission_expired');
  });

  it('validates the files with the fan rules, up to the organizer batch size', async (t) => {
    if (skip) return t.skip(String(skip));
    const many = Array.from({ length: UPLOAD_LIMITS.maxClipsPerOrganizerUpload + 1 }, (_, i) =>
      file(`c${i}.mp4`, MB),
    );
    for (const files of [
      [],
      many,
      [{ ...file('long.mp4', MB), clientDurationS: 16 }],
      [{ ...file('x.avi', MB), mime: 'video/x-msvideo' }],
      [file('huge.mp4', UPLOAD_LIMITS.maxClipBytes + 1)],
    ]) {
      const res = await call('POST', `${base()}/submissions`, w.token, { files });
      assert.equal(res.statusCode, 400, `${files.length} files: ${res.body}`);
      assert.equal(res.json().error.code, 'invalid_request');
    }
    const unknownEvent = await call(
      'POST',
      `/v1/orgs/${w.orgId}/events/${randomUUID()}/submissions`,
      w.token,
      { files: [file('a.mp4', MB)] },
    );
    assert.equal(unknownEvent.statusCode, 404);
  });

  it('keeps a fan submission tied to its link and consent (database CHECK)', async (t) => {
    if (skip) return t.skip(String(skip));
    await assert.rejects(
      prisma.submission.create({ data: { orgId: w.orgId, eventId: w.eventId, source: 'fan' } }),
      /submissions_fan_link_and_consent/,
    );
  });
});
