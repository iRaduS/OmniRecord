import { hasArtistLinks, type PersonasResponse } from '@omnirecord/contracts';
import {
  Button,
  Chip,
  EmptyState,
  ErrorState,
  PersonaCard,
  PersonaCardSkeleton,
  Why,
  type PersonaSlot,
} from '@omnirecord/ui';
import { LoaderCircle } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useBuildPersonas, useMe, usePersonas, useUpdatePersona } from '../api/queries';
import { ArtistLinksDialog } from '../components/ArtistLinks';
import { QueryError, SectionTitle } from '../components/states';
import { useEventCtx } from './EventLayout';

const PLATFORM: Record<string, string> = {
  instagram: 'Instagram',
  tiktok: 'TikTok',
  youtube: 'YouTube',
  spotify: 'Spotify',
  facebook: 'Facebook',
  x: 'X',
};
const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 });
const COUNTRY = new Intl.DisplayNames(['en'], { type: 'region' });

function Bars({ title, rows }: { title: string; rows: { label: string; share: number }[] }) {
  const max = Math.max(...rows.map((r) => r.share), 0.01);
  return (
    <div className="flex flex-col gap-3 rounded-lg bg-card p-[22px] shadow-e1">
      <h3 className="text-sm font-semibold">{title}</h3>
      <table className="w-full text-sm tabular">
        <caption className="sr-only">{title}</caption>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label}>
              <th
                scope="row"
                className="w-24 py-1.5 pr-3 text-left font-normal text-muted-foreground"
              >
                {r.label}
              </th>
              <td className="py-1.5" aria-hidden>
                <span
                  className="block h-2 rounded-full bg-link"
                  style={{ width: `${(r.share / max) * 100}%` }}
                />
              </td>
              <td className="w-14 py-1.5 pl-3 text-right font-medium">
                {Math.round(r.share * 100)}%
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Facts({ facts }: { facts: NonNullable<PersonasResponse['facts']> }) {
  return (
    <section aria-labelledby="facts-h" className="flex flex-col gap-4">
      <h2
        id="facts-h"
        className="font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]"
      >
        The fan base
      </h2>
      {facts.followers ? (
        <dl className="m-0 grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(160px,100%),1fr))]">
          {Object.entries(facts.followers).map(([k, v]) => (
            <div key={k} className="flex flex-col gap-1 rounded-lg bg-card p-[22px] shadow-e1">
              <dt className="text-sm text-muted-foreground">{PLATFORM[k] ?? k} followers</dt>
              <dd className="m-0 font-display text-score-sm font-black leading-none font-tall tabular">
                {compact.format(v)}
              </dd>
            </div>
          ))}
        </dl>
      ) : null}
      <div className="grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))]">
        {facts.topCountries ? (
          <Bars
            title="Top countries"
            rows={facts.topCountries.map((c) => ({
              label: COUNTRY.of(c.code) ?? c.code,
              share: c.share,
            }))}
          />
        ) : null}
        {facts.ageBuckets ? (
          <Bars
            title="Age"
            rows={facts.ageBuckets.map((a) => ({ label: a.range, share: a.share }))}
          />
        ) : null}
        {facts.topContent ? (
          <div className="flex flex-col gap-3 rounded-lg bg-card p-[22px] shadow-e1">
            <h3 className="text-sm font-semibold">Their top posts</h3>
            <ol className="m-0 flex list-decimal flex-col gap-2 pl-5 text-sm">
              {facts.topContent.map((t) => (
                <li key={t.url}>
                  {t.format}
                  {t.views ? (
                    <span className="text-muted-foreground tabular">
                      {' '}
                      , {compact.format(t.views)} views
                    </span>
                  ) : null}
                </li>
              ))}
            </ol>
          </div>
        ) : null}
      </div>
      <p className="text-xs text-muted-foreground">
        Collected{' '}
        {new Date(facts.collectedAt).toLocaleDateString('en-GB', {
          day: 'numeric',
          month: 'short',
          year: 'numeric',
        })}{' '}
        from public profiles.
      </p>
    </section>
  );
}

const fmtDay = (iso: string) =>
  new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });

export default function PersonasPage() {
  const { orgId, eventId, event } = useEventCtx();
  const q = usePersonas(orgId, eventId);
  const update = useUpdatePersona(orgId, eventId);
  const build = useBuildPersonas(orgId, eventId);
  const me = useMe();
  const role = me.data?.memberships.find((m) => m.orgId === orgId)?.role;
  const canEdit = role === 'owner' || role === 'admin';
  const [editing, setEditing] = useState(false);
  // Cards pop in only when they arrive while the page is open (pending → ready), never on a revisit.
  const wasPending = useRef(false);
  const arrived = useRef(false);
  useEffect(() => {
    if (q.data?.status === 'pending') wasPending.current = true;
    else if (q.data && wasPending.current) arrived.current = true;
  }, [q.data]);
  if (q.isError)
    return <QueryError what="the personas" error={q.error} onRetry={() => void q.refetch()} />;

  const data: PersonasResponse | undefined = q.data;
  const status = data?.status;
  const pending = q.isPending || status === 'pending' || build.isPending;
  const hasLinks = hasArtistLinks(event.artist.links);
  const failedRequest = data?.request?.status === 'failed' ? data.request : null;
  const personas = data?.personas ?? [];
  const total = personas.filter((p) => p.enabled).reduce((s, p) => s + p.weight, 0);
  const start = () => build.mutate();

  const editLinks = canEdit ? (
    <Button variant="ghost" onClick={() => setEditing(true)}>
      Edit links
    </Button>
  ) : null;

  /** One button, one name through the flow: Build personas → Building personas → Run again. */
  const buildButton = (variant: 'primary' | 'secondary', label: string) =>
    pending ? (
      <Button variant={variant} disabled aria-describedby="pers-status">
        <LoaderCircle className="animate-spin" aria-hidden />
        Building personas
      </Button>
    ) : (
      <Button
        variant={variant}
        disabled={!canEdit || !hasLinks}
        title={
          !canEdit
            ? 'Only admins and owners build personas'
            : !hasLinks
              ? "Add the artist's links first"
              : undefined
        }
        onClick={start}
      >
        {label}
      </Button>
    );

  let body: React.ReactNode;
  if (!q.isPending && status === 'none' && !personas.length) {
    body = hasLinks ? (
      <EmptyState
        title="Build the personas"
        action={
          <div className="flex flex-wrap justify-center gap-3">
            {buildButton('primary', 'Build personas')}
            {editLinks}
          </div>
        }
      >
        The Swarm reads {event.artist.name}'s public {linkNames(event.artist.links)} and sketches
        the fan base as personas. It takes a few minutes.
      </EmptyState>
    ) : (
      <EmptyState
        title="Add the artist's profiles first"
        action={canEdit ? <Button onClick={() => setEditing(true)}>Add links</Button> : undefined}
      >
        Personas are built from public profiles. Add a YouTube, Instagram or TikTok link for{' '}
        {event.artist.name}.
      </EmptyState>
    );
  } else if (!q.isPending && status === 'failed' && !personas.length) {
    body = (
      <div className="flex flex-col gap-4">
        <ErrorState
          title="The personas couldn't be built."
          reason={failedRequest?.error?.message ?? 'Ingestion failed without a reason.'}
        />
        <div className="flex flex-wrap gap-3">
          {buildButton('primary', 'Try again')}
          {editLinks}
        </div>
      </div>
    );
  } else if (pending && !personas.length) {
    body = (
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr))]">
          {[0, 1, 2].map((i) => (
            <PersonaCardSkeleton key={i} />
          ))}
        </div>
      </div>
    );
  } else {
    body = (
      <ul className="m-0 grid list-none gap-4 p-0 [grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr))]">
        {personas.map((p, i) => (
          <li
            key={p.id}
            className={
              arrived.current || wasPending.current ? 'flex min-w-0 animate-pop-in' : 'flex min-w-0'
            }
            style={
              arrived.current || wasPending.current ? { animationDelay: `${i * 60}ms` } : undefined
            }
          >
            <PersonaCard
              className="w-full"
              persona={{ ...p, slot: (i < 6 ? i + 1 : null) as PersonaSlot }}
              onEnabledChange={(enabled) => update.mutate({ personaId: p.id, enabled })}
              onWeightCommit={(weight) => update.mutate({ personaId: p.id, weight })}
            />
          </li>
        ))}
      </ul>
    );
  }

  const showToolbar = !!data && (personas.length > 0 || status === 'pending');
  return (
    <div className="flex flex-col gap-[30px]">
      {data?.facts ? <Facts facts={data.facts} /> : null}
      <section aria-labelledby="pers-h" className="flex flex-col gap-4">
        <SectionTitle
          aside={
            data && personas.length && !pending ? (
              <span className="inline-flex flex-wrap items-center gap-2">
                {status === 'fallback' ? <Chip tone="warning">Default personas</Chip> : null}
                <Why
                  label={`Weights add up to ${Math.round(total * 100)}%. Why?`}
                  title="Persona weights"
                >
                  <p>
                    Each weight is that segment's share of the fan base, from ingestion. The Swarm
                    normalises the enabled personas to 100% before scoring.
                  </p>
                  <p className="tabular">Enabled now: {Math.round(total * 100)}%.</p>
                </Why>
              </span>
            ) : undefined
          }
        >
          <span id="pers-h">Personas</span>
        </SectionTitle>
        {showToolbar ? (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p
              id="pers-status"
              role="status"
              className="max-w-[70ch] text-sm text-muted-foreground"
            >
              {pending
                ? personas.length
                  ? `Rebuilding from ${event.artist.name}'s profiles. These personas stay until the new ones arrive.`
                  : `Reading ${event.artist.name}'s profiles… Personas appear here as soon as ingestion sends them.`
                : status === 'fallback'
                  ? failedRequest
                    ? `Ingestion failed: ${failedRequest.error?.message ?? 'no reason given'} The Swarm uses default personas: scores still compare candidates fairly, but they speak for a generic audience.`
                    : "The fan-base data didn't arrive, so the Swarm uses default personas. Scores still compare candidates fairly, but they speak for a generic audience."
                  : failedRequest
                    ? `The last run failed: ${failedRequest.error?.message ?? 'no reason given'} These personas are from an earlier run.`
                    : data?.request?.completedAt
                      ? `Built ${fmtDay(data.request.completedAt)} from ${linkNames(event.artist.links)}.`
                      : null}
            </p>
            <div className="flex flex-wrap gap-3">
              {buildButton('secondary', failedRequest ? 'Try again' : 'Run again')}
              {editLinks}
            </div>
          </div>
        ) : null}
        {body}
      </section>
      <ArtistLinksDialog
        orgId={orgId}
        eventId={eventId}
        artist={event.artist}
        open={editing}
        onOpenChange={setEditing}
      />
    </div>
  );
}

function linkNames(links: {
  youtube: string | null;
  instagram: string | null;
  tiktok: string | null;
}) {
  const names = [
    links.youtube ? 'YouTube' : null,
    links.instagram ? 'Instagram' : null,
    links.tiktok ? 'TikTok' : null,
  ].filter(Boolean) as string[];
  if (!names.length) return 'profiles';
  const list =
    names.length === 1
      ? names[0]
      : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
  return `${list} ${names.length === 1 ? 'profile' : 'profiles'}`;
}
