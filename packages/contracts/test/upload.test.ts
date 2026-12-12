import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  AddClipsBodySchema,
  ClipSchema,
  CompleteAddedClipsBodySchema,
  UPLOAD_LIMITS,
  checkClipFile,
  planClipBatch,
  videoMimeFor,
} from '../src';

const MB = 1024 * 1024;
const ok = { mime: 'video/mp4', sizeBytes: 20 * MB, durationS: 12 };

describe('clip file pre-check', () => {
  it('lets an allowed video of up to 15 seconds through', () => {
    for (const mime of UPLOAD_LIMITS.allowedVideoMimeTypes)
      assert.equal(checkClipFile({ ...ok, mime }), null, mime);
    assert.equal(checkClipFile({ ...ok, durationS: 15 }), null, 'exactly 15 s is fine');
    assert.equal(checkClipFile({ ...ok, sizeBytes: UPLOAD_LIMITS.maxClipBytes }), null);
  });

  it('refuses other types first, whatever else is wrong', () => {
    assert.equal(checkClipFile({ ...ok, mime: 'video/x-m4v' }), 'unsupported_type');
    assert.equal(checkClipFile({ ...ok, mime: '' }), 'unsupported_type');
    assert.equal(
      checkClipFile({ mime: 'image/png', sizeBytes: 999 * MB, durationS: null }),
      'unsupported_type',
    );
  });

  it('refuses files over 200 MB', () => {
    assert.equal(checkClipFile({ ...ok, sizeBytes: UPLOAD_LIMITS.maxClipBytes + 1 }), 'too_large');
  });

  it('refuses files the browser could not read', () => {
    assert.equal(checkClipFile({ ...ok, durationS: null }), 'unreadable');
    assert.equal(checkClipFile({ ...ok, durationS: Number.NaN }), 'unreadable');
    assert.equal(checkClipFile({ ...ok, durationS: Number.POSITIVE_INFINITY }), 'unreadable');
    assert.equal(checkClipFile({ ...ok, durationS: 0 }), 'unreadable');
    assert.equal(checkClipFile({ ...ok, sizeBytes: 0 }), 'unreadable');
  });

  it('refuses clips over 15 seconds, like the request schema (the probe adds its tolerance)', () => {
    assert.equal(checkClipFile({ ...ok, durationS: 15.01 }), 'too_long');
    assert.equal(checkClipFile({ ...ok, durationS: 42 }), 'too_long');
  });
});

describe('clip batch plan', () => {
  it('keeps the order and gives each file its problem', () => {
    const plan = planClipBatch(
      [
        { ...ok, name: 'a' },
        { ...ok, name: 'b', durationS: 20 },
        { ...ok, name: 'c', mime: 'video/avi' },
        { ...ok, name: 'd' },
      ],
      10,
    );
    assert.deepEqual(
      plan.map((p) => [p.file.name, p.problem]),
      [
        ['a', null],
        ['b', 'too_long'],
        ['c', 'unsupported_type'],
        ['d', null],
      ],
    );
  });

  it('marks valid files past the room as too_many; invalid ones take no place', () => {
    const files = [
      { ...ok, name: 'bad', durationS: null },
      { ...ok, name: 'a' },
      { ...ok, name: 'b' },
      { ...ok, name: 'c' },
    ];
    assert.deepEqual(
      planClipBatch(files, 2).map((p) => [p.file.name, p.problem]),
      [
        ['bad', 'unreadable'],
        ['a', null],
        ['b', null],
        ['c', 'too_many'],
      ],
    );
    assert.ok(planClipBatch(files, 0).every((p) => p.problem !== null));
    assert.ok(planClipBatch(files, -3).every((p) => p.problem !== null));
  });

  it('handles an empty pick', () => {
    assert.deepEqual(planClipBatch([], 5), []);
  });
});

describe('video mime', () => {
  it("keeps the browser's type when it is allowed", () => {
    assert.equal(videoMimeFor('video/webm', 'clip.mp4'), 'video/webm');
    assert.equal(videoMimeFor('video/quicktime', 'IMG_1.MOV'), 'video/quicktime');
  });

  it('falls back to the extension, case-insensitive', () => {
    assert.equal(videoMimeFor('', 'IMG_4411.MOV'), 'video/quicktime');
    assert.equal(videoMimeFor('application/octet-stream', 'show.MP4'), 'video/mp4');
    assert.equal(videoMimeFor('', 'a.webm'), 'video/webm');
  });

  it('gives up on anything else', () => {
    assert.equal(videoMimeFor('video/x-msvideo', 'clip.avi'), null);
    assert.equal(videoMimeFor('', 'noextension'), null);
  });
});

describe('organizer clip upload', () => {
  const file = { filename: 'a.mov', mime: 'video/quicktime', sizeBytes: 1000, clientDurationS: 9 };

  it(`takes 1 to ${UPLOAD_LIMITS.maxClipsPerOrganizerUpload} files with the fan file rules`, () => {
    assert.equal(AddClipsBodySchema.safeParse({ files: [file] }).success, true);
    const max = Array.from({ length: UPLOAD_LIMITS.maxClipsPerOrganizerUpload }, () => file);
    assert.equal(AddClipsBodySchema.safeParse({ files: max }).success, true);
    assert.equal(AddClipsBodySchema.safeParse({ files: [...max, file] }).success, false);
    assert.equal(AddClipsBodySchema.safeParse({ files: [] }).success, false);
    for (const bad of [
      { ...file, clientDurationS: 15.1 },
      { ...file, mime: 'video/avi' },
      { ...file, sizeBytes: UPLOAD_LIMITS.maxClipBytes + 1 },
      { ...file, filename: '' },
    ])
      assert.equal(AddClipsBodySchema.safeParse({ files: [bad] }).success, false);
  });

  it('completes with clip UUIDs only', () => {
    const id = '3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10';
    assert.equal(CompleteAddedClipsBodySchema.safeParse({ uploadedClipIds: [id] }).success, true);
    assert.equal(
      CompleteAddedClipsBodySchema.safeParse({ uploadedClipIds: ['clip-1'] }).success,
      false,
    );
  });

  it('reads a clip without a source as a fan clip', () => {
    const clip = ClipSchema.parse({
      id: 'clip-1',
      index: 1,
      filename: 'a.mov',
      durationS: 9,
      status: 'ready',
      rejectReason: null,
      excluded: false,
      contributorInitials: ['AP'],
      thumbUrl: null,
      createdAt: '2026-12-12T20:00:00Z',
    });
    assert.equal(clip.source, 'fan');
    assert.equal(clip.addedBy, null);
  });
});
