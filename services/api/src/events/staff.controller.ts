import { Controller, Delete, Get, HttpCode, Patch, Post } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import {
  AddClipsBodySchema,
  AddedClipsSchema,
  ArtistListSchema,
  ArtistSchema,
  ClipListQuerySchema,
  ClipMediaSchema,
  ClipPageSchema,
  ClipSchema,
  CompleteAddedClipsBodySchema,
  CreateArtistBodySchema,
  CreateEventBodySchema,
  CreateLinkBodySchema,
  EventDetailSchema,
  EventListSchema,
  ExcludeClipBodySchema,
  JobListSchema,
  LinkActionBodySchema,
  PatchArtistBodySchema,
  PatchEventBodySchema,
  PatchPersonaBodySchema,
  PersonaSchema,
  PersonasResponseSchema,
  StartTrackUploadBodySchema,
  SubmissionStatusSchema,
  TrackSchema,
  TrackUploadSchema,
  UploadLinkListSchema,
  UploadLinkSchema,
  artistLinksFromHandles,
  type AddClipsBody,
  type OrgRole,
  type StartTrackUploadBody,
} from '@omnirecord/contracts';
import type { Prisma } from '@omnirecord/db';
import type { z } from 'zod';
import { CurrentOrg, CurrentUser, MinRole, StaffOrg } from '../auth/guards';
import { notFound } from '../common/errors';
import { ApiZodBody, ApiZodResponse, IdParam, ZBody, ZQuery } from '../common/zod';
import { ClipsService } from '../clips/clips.service';
import { eventCorrelation } from '../jobs/lifecycle';
import { JobsService } from '../jobs/jobs.service';
import { LinksService } from '../links/links.service';
import { TrackService } from '../media/track.service';
import { PersonasService } from '../personas/personas.service';
import { LiveService } from '../live/live.service';
import { PrismaService } from '../prisma/prisma.service';
import { SubmissionsService } from '../public/submissions.service';
import { EventsService, compactLinks } from './events.service';

type Org = { orgId: string; role: OrgRole };
type User = { id: string };

/** Org-scoped staff routes. `StaffOrg()` resolves `orgId` from membership; every query filters by it. */
@ApiTags('staff')
@Controller('orgs/:orgId')
@StaffOrg()
export class StaffController {
  constructor(
    private readonly prisma: PrismaService,
    private readonly events: EventsService,
    private readonly track: TrackService,
    private readonly links: LinksService,
    private readonly clips: ClipsService,
    private readonly personas: PersonasService,
    private readonly jobs: JobsService,
    private readonly live: LiveService,
    private readonly submissions: SubmissionsService,
  ) {}

  // ---------- Artists ----------

  @Get('artists')
  @ApiZodResponse(ArtistListSchema)
  async artists(@CurrentOrg() org: Org) {
    const rows = await this.prisma.artist.findMany({
      where: { orgId: org.orgId },
      orderBy: { name: 'asc' },
    });
    return { items: rows.map(toArtist) };
  }

  @Post('artists')
  @MinRole('admin')
  @ApiZodBody(CreateArtistBodySchema)
  @ApiZodResponse(ArtistSchema, 201)
  async createArtist(
    @CurrentOrg() org: Org,
    @ZBody(CreateArtistBodySchema) body: z.output<typeof CreateArtistBodySchema>,
  ) {
    const row = await this.prisma.artist.create({
      data: { orgId: org.orgId, name: body.name, handles: compactLinks(body.links) },
    });
    return toArtist(row);
  }

  /** Name and links. `links` replaces all three; other stored handles are kept. */
  @Patch('artists/:artistId')
  @MinRole('admin')
  @ApiZodBody(PatchArtistBodySchema)
  @ApiZodResponse(ArtistSchema)
  async patchArtist(
    @CurrentOrg() org: Org,
    @IdParam('artistId') artistId: string,
    @ZBody(PatchArtistBodySchema) body: z.output<typeof PatchArtistBodySchema>,
  ) {
    const row = await this.prisma.artist.findFirst({ where: { id: artistId, orgId: org.orgId } });
    if (!row) throw notFound('This artist');
    const stored = { ...((row.handles ?? {}) as Record<string, unknown>) };
    if (body.links) for (const k of ['youtube', 'instagram', 'tiktok'] as const) delete stored[k];
    const handles = body.links ? { ...stored, ...compactLinks(body.links) } : stored;
    const updated = await this.prisma.artist.update({
      where: { id: row.id },
      data: { name: body.name, handles: handles as Prisma.InputJsonValue },
    });
    return toArtist(updated);
  }

  // ---------- Events ----------

  @Get('events')
  @ApiZodResponse(EventListSchema)
  async listEvents(@CurrentOrg() org: Org) {
    return { items: await this.events.list(org.orgId) };
  }

  /** Creates the event (draft). Ingestion is started separately, from the Personas tab. */
  @Post('events')
  @MinRole('admin')
  @ApiZodBody(CreateEventBodySchema)
  @ApiZodResponse(EventDetailSchema, 201)
  async createEvent(
    @CurrentOrg() org: Org,
    @CurrentUser() user: User,
    @ZBody(CreateEventBodySchema) body: z.output<typeof CreateEventBodySchema>,
  ) {
    const event = await this.events.create(org.orgId, user.id, body);
    this.live.emitOrg(org.orgId, ['events']);
    return event;
  }

  @Get('events/:eventId')
  @ApiZodResponse(EventDetailSchema)
  event(@CurrentOrg() org: Org, @IdParam('eventId') eventId: string) {
    return this.events.get(org.orgId, eventId);
  }

  @Patch('events/:eventId')
  @MinRole('admin')
  @ApiZodBody(PatchEventBodySchema)
  @ApiZodResponse(EventDetailSchema)
  patchEvent(
    @CurrentOrg() org: Org,
    @IdParam('eventId') eventId: string,
    @ZBody(PatchEventBodySchema) body: z.output<typeof PatchEventBodySchema>,
  ) {
    return this.events.patch(org.orgId, eventId, body);
  }

  // ---------- Songs ----------

  @Post('events/:eventId/tracks')
  @MinRole('admin')
  @ApiZodBody(StartTrackUploadBodySchema)
  @ApiZodResponse(TrackUploadSchema, 201)
  startTrack(
    @CurrentOrg() org: Org,
    @IdParam('eventId') eventId: string,
    @ZBody(StartTrackUploadBodySchema) body: StartTrackUploadBody,
  ) {
    return this.track.start(org.orgId, eventId, body);
  }

  @Post('events/:eventId/tracks/:trackId/complete')
  @HttpCode(200)
  @MinRole('admin')
  @ApiZodResponse(TrackSchema)
  completeTrack(
    @CurrentOrg() org: Org,
    @IdParam('eventId') eventId: string,
    @IdParam('trackId') trackId: string,
  ) {
    return this.track.complete(org.orgId, eventId, trackId);
  }

  @Delete('events/:eventId/tracks/:trackId')
  @HttpCode(204)
  @MinRole('admin')
  async removeTrack(
    @CurrentOrg() org: Org,
    @IdParam('eventId') eventId: string,
    @IdParam('trackId') trackId: string,
  ): Promise<void> {
    await this.track.remove(org.orgId, eventId, trackId);
  }

  // ---------- Upload links ----------

  @Get('events/:eventId/links')
  @ApiZodResponse(UploadLinkListSchema)
  async listLinks(@CurrentOrg() org: Org, @IdParam('eventId') eventId: string) {
    return { items: await this.links.list(org.orgId, eventId) };
  }

  @Post('events/:eventId/links')
  @MinRole('admin')
  @ApiZodBody(CreateLinkBodySchema)
  @ApiZodResponse(UploadLinkSchema, 201)
  createLink(
    @CurrentOrg() org: Org,
    @CurrentUser() user: User,
    @IdParam('eventId') eventId: string,
    @ZBody(CreateLinkBodySchema) body: z.output<typeof CreateLinkBodySchema>,
  ) {
    return this.links.create(org.orgId, eventId, user.id, body);
  }

  @Get('events/:eventId/links/:linkId')
  @ApiZodResponse(UploadLinkSchema)
  link(
    @CurrentOrg() org: Org,
    @IdParam('eventId') eventId: string,
    @IdParam('linkId') linkId: string,
  ) {
    return this.links.get(org.orgId, eventId, linkId);
  }

  @Patch('events/:eventId/links/:linkId')
  @MinRole('admin')
  @ApiZodBody(LinkActionBodySchema)
  @ApiZodResponse(UploadLinkSchema)
  linkAction(
    @CurrentOrg() org: Org,
    @CurrentUser() user: User,
    @IdParam('eventId') eventId: string,
    @IdParam('linkId') linkId: string,
    @ZBody(LinkActionBodySchema) body: z.output<typeof LinkActionBodySchema>,
  ) {
    return this.links.act(org.orgId, eventId, linkId, user.id, body.action);
  }

  // ---------- Clips ----------

  @Get('events/:eventId/clips')
  @ApiZodResponse(ClipPageSchema)
  listClips(
    @CurrentOrg() org: Org,
    @IdParam('eventId') eventId: string,
    @ZQuery(ClipListQuerySchema) query: z.output<typeof ClipListQuerySchema>,
  ) {
    return this.clips.list(org.orgId, eventId, query);
  }

  /**
   * Clips an org member adds from the dashboard: an organizer submission with one presigned PUT per
   * file (against S3_PUBLIC_ENDPOINT, 30 min). The fan rules apply; no link, consent or contributors.
   */
  @Post('events/:eventId/submissions')
  @ApiZodBody(AddClipsBodySchema)
  @ApiZodResponse(AddedClipsSchema, 201)
  addClips(
    @CurrentOrg() org: Org,
    @CurrentUser() user: User,
    @IdParam('eventId') eventId: string,
    @ZBody(AddClipsBodySchema) body: AddClipsBody,
  ) {
    return this.submissions.createForOrganizer(org.orgId, eventId, user.id, body);
  }

  /** HEAD-verifies the uploaded files and enqueues `media.probe`, like a fan's complete. */
  @Post('events/:eventId/submissions/:submissionId/complete')
  @HttpCode(200)
  @ApiZodBody(CompleteAddedClipsBodySchema)
  @ApiZodResponse(SubmissionStatusSchema)
  completeClips(
    @CurrentOrg() org: Org,
    @IdParam('eventId') eventId: string,
    @IdParam('submissionId') submissionId: string,
    @ZBody(CompleteAddedClipsBodySchema) body: z.output<typeof CompleteAddedClipsBodySchema>,
  ) {
    return this.submissions.completeForOrganizer(
      org.orgId,
      eventId,
      submissionId,
      body.uploadedClipIds,
    );
  }

  @Get('clips/:clipId/media')
  @ApiZodResponse(ClipMediaSchema)
  clipMedia(@CurrentOrg() org: Org, @IdParam('clipId') clipId: string) {
    return this.clips.media(org.orgId, clipId);
  }

  @Patch('clips/:clipId')
  @ApiZodBody(ExcludeClipBodySchema)
  @ApiZodResponse(ClipSchema)
  patchClip(
    @CurrentOrg() org: Org,
    @CurrentUser() user: User,
    @IdParam('clipId') clipId: string,
    @ZBody(ExcludeClipBodySchema) body: z.output<typeof ExcludeClipBodySchema>,
  ) {
    return this.clips.setExcluded(org.orgId, clipId, user.id, body.excluded);
  }

  // ---------- Personas ----------

  @Get('events/:eventId/personas')
  @ApiZodResponse(PersonasResponseSchema)
  personasOf(@CurrentOrg() org: Org, @IdParam('eventId') eventId: string) {
    return this.personas.get(org.orgId, eventId);
  }

  /** Builds (or rebuilds) the personas: enqueues `ingestion.request` with the artist's links. */
  @Post('events/:eventId/ingestion')
  @MinRole('admin')
  @ApiZodResponse(PersonasResponseSchema, 201)
  startIngestion(
    @CurrentOrg() org: Org,
    @CurrentUser() user: User,
    @IdParam('eventId') eventId: string,
  ) {
    return this.personas.start(org.orgId, eventId, user.id);
  }

  @Patch('personas/:personaId')
  @MinRole('admin')
  @ApiZodBody(PatchPersonaBodySchema)
  @ApiZodResponse(PersonaSchema)
  patchPersona(
    @CurrentOrg() org: Org,
    @IdParam('personaId') personaId: string,
    @ZBody(PatchPersonaBodySchema) body: z.output<typeof PatchPersonaBodySchema>,
  ) {
    return this.personas.patchPersona(org.orgId, personaId, body);
  }

  // ---------- Jobs ----------

  @Get('events/:eventId/jobs')
  @ApiZodResponse(JobListSchema)
  async eventJobs(@CurrentOrg() org: Org, @IdParam('eventId') eventId: string) {
    await this.events.find(org.orgId, eventId);
    return { items: await this.jobs.listForCorrelation(org.orgId, eventCorrelation(eventId)) };
  }
}

function toArtist(row: { id: string; name: string; handles: unknown }) {
  return { id: row.id, name: row.name, links: artistLinksFromHandles(row.handles) };
}
