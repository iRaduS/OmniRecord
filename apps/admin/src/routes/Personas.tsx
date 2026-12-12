import { Chip, PersonaCard, PersonaCardSkeleton, Why, type PersonaSlot } from '@omnirecord/ui';
import { useEffect, useRef } from 'react';
import { usePersonas, useUpdatePersona } from '../api/queries';
import type { PersonasResponse } from '@omnirecord/contracts';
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

export default function PersonasPage() {
  const { orgId, eventId } = useEventCtx();
  const q = usePersonas(orgId, eventId);
  const update = useUpdatePersona(orgId, eventId);
  // Cards pop in only when they arrive while the page is open (pending → ready), never on a revisit.
  const wasPending = useRef(false);
  const arrived = useRef(false);
  useEffect(() => {
    if (q.data?.status === 'pending') wasPending.current = true;
    else if (q.data && wasPending.current) arrived.current = true;
  }, [q.data]);
  if (q.isError)
    return <QueryError what="the personas" error={q.error} onRetry={() => void q.refetch()} />;
  const pending = q.isPending || q.data.status === 'pending';
  const total = q.data?.personas.filter((p) => p.enabled).reduce((s, p) => s + p.weight, 0) ?? 0;
  return (
    <div className="flex flex-col gap-[30px]">
      {q.data?.facts ? <Facts facts={q.data.facts} /> : null}
      <section aria-labelledby="pers-h" className="flex flex-col gap-4">
        <SectionTitle
          aside={
            q.data && !pending ? (
              <span className="inline-flex flex-wrap items-center gap-2">
                {q.data.status === 'fallback' ? <Chip tone="warning">Default personas</Chip> : null}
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
        {q.data?.status === 'fallback' ? (
          <p className="max-w-[70ch] text-sm text-muted-foreground">
            The fan-base data didn't arrive, so the Swarm uses default personas. Scores still
            compare candidates fairly, but they speak for a generic audience.
          </p>
        ) : null}
        {pending ? (
          <div className="flex flex-col gap-4" role="status">
            <p className="text-sm text-muted-foreground">
              Reading the fan base… Personas appear here as soon as ingestion sends them.
            </p>
            <div className="grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr))]">
              {[0, 1, 2].map((i) => (
                <PersonaCardSkeleton key={i} />
              ))}
            </div>
          </div>
        ) : (
          <ul className="m-0 grid list-none gap-4 p-0 [grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr))]">
            {q.data.personas.map((p, i) => (
              <li
                key={p.id}
                className={
                  arrived.current || wasPending.current
                    ? 'flex min-w-0 animate-pop-in'
                    : 'flex min-w-0'
                }
                style={
                  arrived.current || wasPending.current
                    ? { animationDelay: `${i * 60}ms` }
                    : undefined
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
        )}
      </section>
    </div>
  );
}
