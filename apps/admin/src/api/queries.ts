import { useMutation, useQuery, useQueryClient, type QueryKey } from '@tanstack/react-query';
import { toast, type PersonaChange } from '@omnirecord/ui';
import { z } from 'zod';
import { api, errorMessage } from './client';
import { isLive } from './liveState';
import {
  AddClipsBodySchema,
  AddedClipsSchema,
  AuthOptionsSchema,
  CompleteAddedClipsBodySchema,
  CreateInvitationResultSchema,
  InvitationListSchema,
  MemberListSchema,
  MemberSchema,
  OrgSchema,
  ArtistSchema,
  CandidatesResponseSchema,
  ClipMediaSchema,
  ClipPageSchema,
  CreatedRenderSchema,
  CreditsSchema,
  EventDetailSchema,
  EventListSchema,
  TrackSchema,
  TrackUploadSchema,
  JobListSchema,
  MeSchema,
  PersonaSchema,
  PersonasResponseSchema,
  RenderListSchema,
  RenderProgressSchema,
  SelectionSchema,
  SubmissionStatusSchema,
  UploadLinkListSchema,
  UploadLinkSchema,
  ClipSchema,
  type AddClipsBody,
  type ArtistLinksInput,
  type Clip,
  type CreateEventBody,
  type CreateInvitationBody,
  type OrgRole,
  type PersonasResponse,
} from '@omnirecord/contracts';

export const qk = {
  me: ['me'] as const,
  authOptions: ['auth', 'options'] as const,
  members: (org: string) => ['orgs', org, 'members'] as const,
  invitations: (org: string) => ['orgs', org, 'invitations'] as const,
  events: (org: string) => ['orgs', org, 'events'] as const,
  event: (org: string, ev: string) => ['orgs', org, 'events', ev] as const,
  links: (org: string, ev: string) => ['orgs', org, 'events', ev, 'links'] as const,
  clips: (org: string, ev: string, f: string) => ['orgs', org, 'events', ev, 'clips', f] as const,
  personas: (org: string, ev: string) => ['orgs', org, 'events', ev, 'personas'] as const,
  renders: (org: string, ev: string) => ['orgs', org, 'events', ev, 'renders'] as const,
  render: (org: string, id: string) => ['orgs', org, 'renders', id] as const,
  candidates: (org: string, id: string) => ['orgs', org, 'renders', id, 'candidates'] as const,
  jobs: (org: string, ev: string) => ['orgs', org, 'events', ev, 'jobs'] as const,
};

export const useMe = () =>
  useQuery({ queryKey: qk.me, queryFn: () => api(MeSchema, 'GET', '/me'), staleTime: 60_000 });

export const useEvents = (org: string) =>
  useQuery({
    queryKey: qk.events(org),
    queryFn: () => api(EventListSchema, 'GET', `/orgs/${org}/events`),
    enabled: !!org,
  });

export const useEvent = (org: string, ev: string, live = false) =>
  useQuery({
    queryKey: qk.event(org, ev),
    queryFn: () => api(EventDetailSchema, 'GET', `/orgs/${org}/events/${ev}`),
    refetchInterval: (q) =>
      live ||
      ['rendering', 'scoring'].includes(q.state.data?.status ?? '') ||
      // The song check and personas are pushed by the live stream; poll only while it is down.
      (!isLive(org) &&
        (q.state.data?.tracks.some((t) => t.status === 'probing') ||
          q.state.data?.personaStatus === 'pending'))
        ? 4000
        : false,
  });

export const useLinks = (org: string, ev: string) =>
  useQuery({
    queryKey: qk.links(org, ev),
    queryFn: () => api(UploadLinkListSchema, 'GET', `/orgs/${org}/events/${ev}/links`),
  });

export function useLinkAction(org: string, ev: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (v: { linkId: string; action: 'pause' | 'resume' | 'revoke' }) =>
      api(UploadLinkSchema, 'PATCH', `/orgs/${org}/events/${ev}/links/${v.linkId}`, {
        action: v.action,
      }),
    onSuccess: (link, v) => {
      void qc.invalidateQueries({ queryKey: qk.links(org, ev) });
      void qc.invalidateQueries({ queryKey: qk.event(org, ev) });
      toast.success(
        v.action === 'pause'
          ? 'Link paused'
          : v.action === 'resume'
            ? 'Link live again'
            : 'Link revoked',
      );
      return link;
    },
    onError: (e) => toast.error(errorMessage(e)),
  });
}

export function useCreateLink(org: string, ev: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api(UploadLinkSchema, 'POST', `/orgs/${org}/events/${ev}/links`, {}),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: qk.links(org, ev) });
      void qc.invalidateQueries({ queryKey: qk.event(org, ev) });
      toast.success('New link created');
    },
    onError: (e) => toast.error(errorMessage(e)),
  });
}

export const useClips = (org: string, ev: string, filter: { status: string; excluded: string }) =>
  useQuery({
    queryKey: qk.clips(org, ev, `${filter.status}:${filter.excluded}`),
    queryFn: () => {
      const p = new URLSearchParams();
      if (filter.status !== 'all') p.set('status', filter.status);
      if (filter.excluded !== 'all') p.set('excluded', filter.excluded);
      return api(ClipPageSchema, 'GET', `/orgs/${org}/events/${ev}/clips?${p}`);
    },
    refetchInterval: (q) =>
      !isLive(org) &&
      q.state.data?.items.some((c) => c.status === 'probing' || c.status === 'uploaded')
        ? 5000
        : false,
  });

/** Exclude is optimistic (Doherty threshold): the tile dims at once and rolls back with a toast on error. */
export function useToggleExclude(org: string, ev: string) {
  const qc = useQueryClient();
  const prefix: QueryKey = ['orgs', org, 'events', ev, 'clips'];
  return useMutation({
    mutationFn: (v: { clipId: string; excluded: boolean }) =>
      api(ClipSchema, 'PATCH', `/orgs/${org}/clips/${v.clipId}`, { excluded: v.excluded }),
    onMutate: async (v) => {
      await qc.cancelQueries({ queryKey: prefix });
      const snapshots = qc.getQueriesData<z.infer<typeof ClipPageSchema>>({ queryKey: prefix });
      snapshots.forEach(([key, data]) => {
        if (data)
          qc.setQueryData(key, {
            ...data,
            items: data.items.map((c: Clip) =>
              c.id === v.clipId ? { ...c, excluded: v.excluded } : c,
            ),
          });
      });
      return { snapshots };
    },
    onError: (e, _v, ctx) => {
      ctx?.snapshots.forEach(([key, data]) => qc.setQueryData(key, data));
      toast.error(`Couldn't change the clip. ${errorMessage(e)}`);
    },
    onSettled: () => {
      void qc.invalidateQueries({ queryKey: prefix });
      void qc.invalidateQueries({ queryKey: qk.event(org, ev) });
    },
  });
}

export const usePersonas = (org: string, ev: string) =>
  useQuery({
    queryKey: qk.personas(org, ev),
    queryFn: () => api(PersonasResponseSchema, 'GET', `/orgs/${org}/events/${ev}/personas`),
    refetchInterval: (q) => (!isLive(org) && q.state.data?.status === 'pending' ? 4000 : false),
  });

/** Enable and weight changes are optimistic, with rollback. */
export function useUpdatePersona(org: string, ev: string) {
  const qc = useQueryClient();
  const key = qk.personas(org, ev);
  // One edit can change several personas (personaWeightChanges / personaToggleChanges): the one
  // touched comes first, then the others rebalanced so the included ones add up to 100%.
  return useMutation({
    mutationFn: (changes: PersonaChange[]) =>
      Promise.all(
        changes.map((c) =>
          api(PersonaSchema, 'PATCH', `/orgs/${org}/personas/${c.personaId}`, {
            enabled: c.enabled,
            weight: c.weight,
          }),
        ),
      ),
    onMutate: async (changes) => {
      await qc.cancelQueries({ queryKey: key });
      const prev = qc.getQueryData<PersonasResponse>(key);
      if (prev)
        qc.setQueryData<PersonasResponse>(key, {
          ...prev,
          personas: prev.personas.map((p) => {
            const c = changes.find((x) => x.personaId === p.id);
            return c
              ? {
                  ...p,
                  ...(c.enabled !== undefined ? { enabled: c.enabled } : {}),
                  ...(c.weight !== undefined ? { weight: c.weight } : {}),
                }
              : p;
          }),
        });
      return { prev };
    },
    onError: (e, _v, ctx) => {
      if (ctx?.prev) qc.setQueryData(key, ctx.prev);
      toast.error(`Couldn't save the persona. ${errorMessage(e)}`);
    },
    onSuccess: (_d, [first]) =>
      toast.success(
        first?.enabled === undefined
          ? 'Weights saved'
          : first.enabled
            ? 'Persona included'
            : 'Persona left out',
      ),
    onSettled: () => void qc.invalidateQueries({ queryKey: key }),
  });
}

export const useRenders = (org: string, ev: string) =>
  useQuery({
    queryKey: qk.renders(org, ev),
    queryFn: () => api(RenderListSchema, 'GET', `/orgs/${org}/events/${ev}/renders`),
  });

/** DESIGN §10: every 2 s while rendering or scoring, every 10 s on results, never once completed. */
export const useRender = (
  org: string,
  id: string | null | undefined,
  mode: 'progress' | 'results' = 'progress',
) =>
  useQuery({
    queryKey: qk.render(org, id ?? 'none'),
    queryFn: () => api(RenderProgressSchema, 'GET', `/orgs/${org}/renders/${id}`),
    enabled: !!id,
    refetchInterval: (q) => {
      const s = q.state.data?.status;
      if (s === 'completed' && !swarmBusy(q.state.data)) return mode === 'results' ? 10_000 : false;
      if (s === 'failed' || s === 'cancelled') return false;
      return mode === 'results' ? 10_000 : 2000;
    },
  });

/** The Swarm is measuring, describing, judging or scoring this render. */
export function swarmBusy(p: z.infer<typeof RenderProgressSchema> | undefined): boolean {
  if (!p) return false;
  const swarmSteps = ['analyze', 'perceive', 'swarm', 'score'];
  return (
    p.steps.some((st) => swarmSteps.includes(st.key) && st.status === 'active') ||
    p.swarm.running > 0 ||
    p.swarm.cells.some((c) => c.repeats.some((r) => r.status === 'queued'))
  );
}

/** Run the Swarm on a render's candidates now; again on a scored render replaces its scores. */
export function useStartSwarm(org: string, ev: string, renderId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () =>
      api(RenderProgressSchema, 'POST', `/orgs/${org}/renders/${renderId}/swarm`, {}),
    onSuccess: (data) => {
      qc.setQueryData(qk.render(org, renderId), data);
      void qc.invalidateQueries({ queryKey: qk.event(org, ev) });
      void qc.invalidateQueries({ queryKey: qk.candidates(org, renderId) });
      toast.success('The Swarm is scoring the candidates');
    },
    onError: (e) => toast.error(`The Swarm didn't start. ${errorMessage(e)}`),
  });
}

export const useCandidates = (org: string, id: string | null | undefined, enabled = true) =>
  useQuery({
    queryKey: qk.candidates(org, id ?? 'none'),
    queryFn: () => api(CandidatesResponseSchema, 'GET', `/orgs/${org}/renders/${id}/candidates`),
    enabled: !!id && enabled,
    refetchInterval: 10_000,
  });

export function useGenerate(org: string, ev: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api(CreatedRenderSchema, 'POST', `/orgs/${org}/events/${ev}/renders`, {}),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: qk.event(org, ev) });
      void qc.invalidateQueries({ queryKey: qk.renders(org, ev) });
    },
    onError: (e) => toast.error(errorMessage(e)),
  });
}

export function useRetryRender(org: string, renderId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (v: { evaluation?: string } = {}) =>
      api(
        RenderProgressSchema,
        'POST',
        `/orgs/${org}/renders/${renderId}/retry`,
        v.evaluation ? { cell: v.evaluation } : {},
      ),
    onSuccess: (data) => {
      qc.setQueryData(qk.render(org, renderId), data);
      void qc.invalidateQueries({ queryKey: qk.candidates(org, renderId) });
      toast.success('Retry queued');
    },
    onError: (e) => toast.error(`Retry didn't start. ${errorMessage(e)}`),
  });
}

export function useSelect(org: string, ev: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (candidateId: string) =>
      api(SelectionSchema, 'POST', `/orgs/${org}/events/${ev}/selection`, { candidateId }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: qk.event(org, ev) });
      void qc.invalidateQueries({ queryKey: qk.events(org) });
    },
  });
}

export const fetchCredits = (org: string, candidateId: string) =>
  api(CreditsSchema, 'GET', `/orgs/${org}/candidates/${candidateId}/credits`);

export const useJobs = (org: string, ev: string) =>
  useQuery({
    queryKey: qk.jobs(org, ev),
    queryFn: () => api(JobListSchema, 'GET', `/orgs/${org}/events/${ev}/jobs`),
    refetchInterval: (q) =>
      !isLive(org) &&
      q.state.data?.items.some((j) => j.status === 'running' || j.status === 'queued')
        ? 3000
        : false,
  });

/* ---------- Event setup: create, artist links, the song, personas ---------- */

export function useCreateEvent(org: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: CreateEventBody) =>
      api(EventDetailSchema, 'POST', `/orgs/${org}/events`, body),
    onSuccess: (event) => {
      qc.setQueryData(qk.event(org, event.id), event);
      void qc.invalidateQueries({ queryKey: qk.events(org) });
      toast.success('Event created');
    },
  });
}

export function useSaveArtistLinks(org: string, ev: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (v: { artistId: string; links: ArtistLinksInput }) =>
      api(ArtistSchema, 'PATCH', `/orgs/${org}/artists/${v.artistId}`, { links: v.links }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: qk.event(org, ev) });
      toast.success('Links saved');
    },
  });
}

/** The Personas button: starts (or restarts) ingestion with the artist's links. */
export function useBuildPersonas(org: string, ev: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () =>
      api(PersonasResponseSchema, 'POST', `/orgs/${org}/events/${ev}/ingestion`, {}),
    onSuccess: (data) => {
      qc.setQueryData(qk.personas(org, ev), data);
      void qc.invalidateQueries({ queryKey: qk.event(org, ev) });
      void qc.invalidateQueries({ queryKey: qk.jobs(org, ev) });
      toast.success('Building personas');
    },
    onError: (e) => toast.error(`Couldn't start the personas. ${errorMessage(e)}`),
  });
}

export const startTrackUpload = (
  org: string,
  ev: string,
  body: { filename: string; mime: string; sizeBytes: number },
) => api(TrackUploadSchema, 'POST', `/orgs/${org}/events/${ev}/tracks`, body);

export const completeTrackUpload = (org: string, ev: string, trackId: string) =>
  api(TrackSchema, 'POST', `/orgs/${org}/events/${ev}/tracks/${trackId}/complete`, {});

export const removeTrack = (org: string, ev: string, trackId: string) =>
  api(z.null(), 'DELETE', `/orgs/${org}/events/${ev}/tracks/${trackId}`);

/**
 * Clips the organizer adds: an organizer submission with one presigned PUT per file (in order), then
 * `complete` per file once it is in storage. Request bodies go through the same schemas as the API's.
 */
export const addClips = (org: string, ev: string, body: AddClipsBody) =>
  api(
    AddedClipsSchema,
    'POST',
    `/orgs/${org}/events/${ev}/submissions`,
    AddClipsBodySchema.parse(body),
  );

export const completeAddedClips = (
  org: string,
  ev: string,
  submissionId: string,
  uploadedClipIds: string[],
) =>
  api(
    SubmissionStatusSchema,
    'POST',
    `/orgs/${org}/events/${ev}/submissions/${submissionId}/complete`,
    CompleteAddedClipsBodySchema.parse({ uploadedClipIds }),
  );

export const useClipMedia = (org: string, clipId: string | null) =>
  useQuery({
    queryKey: ['orgs', org, 'clips', clipId ?? 'none', 'media'],
    queryFn: () => api(ClipMediaSchema, 'GET', `/orgs/${org}/clips/${clipId}/media`),
    enabled: !!clipId,
    staleTime: 10 * 60_000,
  });

/* ---------- Organisations, members and invites ---------- */

export const useAuthOptions = () =>
  useQuery({
    queryKey: qk.authOptions,
    queryFn: () => api(AuthOptionsSchema, 'GET', '/auth/options'),
    staleTime: 300_000,
  });

export function useCreateOrg() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: { name: string; kind: 'organizer' | 'label' | 'artist_team' }) =>
      api(OrgSchema, 'POST', '/orgs', body),
    onSuccess: (org) => {
      localStorage.setItem('omni-org', org.id);
      void qc.invalidateQueries({ queryKey: qk.me });
      toast.success(`${org.name} created`);
    },
  });
}

export const useMembers = (org: string) =>
  useQuery({
    queryKey: qk.members(org),
    queryFn: () => api(MemberListSchema, 'GET', `/orgs/${org}/members`),
    enabled: !!org,
  });

export const useInvitations = (org: string, enabled: boolean) =>
  useQuery({
    queryKey: qk.invitations(org),
    queryFn: () => api(InvitationListSchema, 'GET', `/orgs/${org}/invitations`),
    enabled: !!org && enabled,
  });

/** Someone with an account is added at once; anyone else gets an invite link to send. */
export function useInvite(org: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: CreateInvitationBody) =>
      api(CreateInvitationResultSchema, 'POST', `/orgs/${org}/invitations`, body),
    onSuccess: (res) => {
      void qc.invalidateQueries({ queryKey: qk.members(org) });
      void qc.invalidateQueries({ queryKey: qk.invitations(org) });
      if (res.status === 'added') toast.success(`${res.member.displayName} added`);
      else toast.success('Invite ready: send them the link');
    },
  });
}

export function useRevokeInvite(org: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api(z.null(), 'DELETE', `/orgs/${org}/invitations/${id}`),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: qk.invitations(org) });
      toast.success('Invite cancelled');
    },
    onError: (e) => toast.error(errorMessage(e)),
  });
}

export function useChangeRole(org: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (v: { userId: string; role: OrgRole }) =>
      api(MemberSchema, 'PATCH', `/orgs/${org}/members/${v.userId}`, { role: v.role }),
    onSuccess: (m) => {
      void qc.invalidateQueries({ queryKey: qk.members(org) });
      void qc.invalidateQueries({ queryKey: qk.me });
      toast.success(`${m.displayName} is now ${m.role === 'admin' ? 'an' : 'a'} ${m.role}`);
    },
    onError: (e) => toast.error(errorMessage(e)),
  });
}

export function useRemoveMember(org: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (userId: string) => api(z.null(), 'DELETE', `/orgs/${org}/members/${userId}`),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: qk.members(org) });
      void qc.invalidateQueries({ queryKey: qk.me });
      toast.success('Removed from the organisation');
    },
    onError: (e) => toast.error(errorMessage(e)),
  });
}
