import { RotateCw, X } from 'lucide-react';
import { PersonaSigil, personaColor } from '../brand/PersonaSigil';
import { Tooltip } from '../components/overlay';
import { cn } from '../lib/cn';
import { pct } from '../lib/format';
import { ChartFrame, DataTable, type PersonaInfo } from './frame';

export type VerdictState = 'queued' | 'running' | 'done' | 'failed' | 'anomaly';

export interface SwarmCell {
  personaKey: string;
  candidateId: string;
  /** One entry per repeat (R); repeats stack inside the cell as thin bars. */
  repeats: { state: VerdictState; score?: number | null; error?: string | null }[];
}

const STATE_WORD: Record<VerdictState, string> = {
  queued: 'queued',
  running: 'watching now',
  done: 'done',
  failed: 'failed',
  anomaly: 'done, score and comment disagree',
};

/**
 * The Swarm grid (DESIGN §10): personas × candidates, one cell per verdict.
 * queued = muted; running = violet outline breathing; done = persona colour, pops in;
 * failed = danger outline + ✗; anomaly = warning dot. Every state comes from the API.
 */
export function SwarmGrid({
  personas,
  candidates,
  cells,
  quorum = 0.8,
  onRetry,
  className,
}: {
  personas: PersonaInfo[];
  candidates: { id: string; label: string }[];
  cells: SwarmCell[];
  quorum?: number;
  onRetry?: (personaKey: string, candidateId: string) => void;
  className?: string;
}) {
  const index = new Map(cells.map((c) => [`${c.personaKey}:${c.candidateId}`, c]));
  const all = cells.flatMap((c) => c.repeats);
  const total = Math.max(all.length, personas.length * candidates.length);
  const done = all.filter((r) => r.state === 'done' || r.state === 'anomaly').length;
  const failed = all.filter((r) => r.state === 'failed').length;
  const running = all.filter((r) => r.state === 'running').length;
  const summary = `${done} of ${total} verdicts from ${personas.length} personas on ${candidates.length} candidates. ${running} running, ${failed} failed. Quorum is ${pct(quorum)}.`;

  return (
    <ChartFrame
      summary={summary}
      className={className}
      title={
        <span className="flex flex-col gap-2">
          <span className="tabular">
            {done} of {total} verdicts
          </span>
          <QuorumMeter done={done} total={total} quorum={quorum} />
        </span>
      }
      table={
        <DataTable
          caption={summary}
          columns={[
            { key: 'p', label: 'Persona' },
            ...candidates.map((c) => ({ key: c.id, label: c.label, numeric: true })),
          ]}
          rows={personas.map((p) => ({
            p: `${p.name} (${pct(p.weight)})`,
            ...Object.fromEntries(
              candidates.map((c) => {
                const cell = index.get(`${p.key}:${c.id}`);
                return [
                  c.id,
                  cell
                    ? cell.repeats
                        .map((r) =>
                          (r.state === 'done' || r.state === 'anomaly') && r.score != null
                            ? `${r.score}`
                            : STATE_WORD[r.state],
                        )
                        .join(', ')
                    : 'queued',
                ];
              }),
            ),
          }))}
        />
      }
    >
      <div className="relative overflow-x-auto pb-1">
        <table className="w-full border-separate border-spacing-1.5 text-sm">
          <caption className="sr-only">Verdicts by persona and candidate</caption>
          <thead>
            <tr>
              <th className="w-[1%]">
                <span className="sr-only">Persona</span>
              </th>
              {candidates.map((c) => (
                <th
                  key={c.id}
                  scope="col"
                  className="min-w-11 text-center text-xs font-semibold text-muted-foreground"
                >
                  <span aria-hidden>{c.label.split(' ').pop()}</span>
                  <span className="sr-only">{c.label}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {personas.map((p) => (
              <tr key={p.key}>
                <th scope="row" className="whitespace-nowrap pr-3 text-left font-medium">
                  <span className="flex items-center gap-2">
                    <PersonaSigil personaKey={p.key} slot={p.slot} size={22} />
                    <span className="text-sm text-foreground">{p.name}</span>
                    <span className="text-xs text-muted-foreground tabular">{pct(p.weight)}</span>
                  </span>
                </th>
                {candidates.map((c) => {
                  const cell = index.get(`${p.key}:${c.id}`);
                  const repeats = cell?.repeats ?? [{ state: 'queued' as const }];
                  return (
                    <td key={c.id} className="p-0">
                      <Cell
                        persona={p}
                        candidate={c.label}
                        repeats={repeats}
                        onRetry={onRetry ? () => onRetry(p.key, c.id) : undefined}
                      />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </ChartFrame>
  );
}

function Cell({
  persona,
  candidate,
  repeats,
  onRetry,
}: {
  persona: PersonaInfo;
  candidate: string;
  repeats: SwarmCell['repeats'];
  onRetry?: () => void;
}) {
  const failed = repeats.some((r) => r.state === 'failed');
  const describe = repeats
    .map((r, i) => {
      const n = repeats.length > 1 ? `Repeat ${i + 1}: ` : '';
      const score =
        (r.state === 'done' || r.state === 'anomaly') && r.score != null
          ? `, persona score ${r.score}`
          : '';
      const err = r.state === 'failed' && r.error ? `, ${r.error}` : '';
      return `${n}${STATE_WORD[r.state]}${score}${err}`;
    })
    .join('. ');
  const label = `${persona.name} on ${candidate}: ${describe}`;
  const box = (
    <span className="relative flex h-11 min-w-11 flex-col gap-0.5 overflow-visible rounded-xs">
      {repeats.map((r, i) => (
        <span
          key={i}
          className={cn(
            'relative min-h-0 flex-1 rounded-xs',
            r.state === 'queued' && 'bg-muted shadow-[inset_0_0_0_1px_var(--border)]',
            r.state === 'running' &&
              'animate-breathe bg-link-soft shadow-[inset_0_0_0_1.5px_var(--link)]',
            (r.state === 'done' || r.state === 'anomaly') && 'animate-pop-in',
            r.state === 'failed' &&
              'grid place-items-center bg-card shadow-[inset_0_0_0_1.5px_var(--destructive)]',
          )}
          style={
            r.state === 'done' || r.state === 'anomaly'
              ? { background: personaColor(persona.slot) }
              : undefined
          }
        >
          {r.state === 'failed' && i === 0 ? (
            <X className="size-4 text-destructive" strokeWidth={2.5} aria-hidden />
          ) : null}
          {r.state === 'anomaly' ? (
            <span
              className="absolute -right-1 -top-1 size-2.5 rounded-full bg-warning ring-2 ring-card"
              aria-hidden
            />
          ) : null}
        </span>
      ))}
    </span>
  );
  if (failed && onRetry) {
    return (
      <Tooltip content={`${label}. Retry this verdict.`}>
        <button
          type="button"
          onClick={onRetry}
          aria-label={`${label}. Retry`}
          className="group relative block w-full rounded-xs"
        >
          {box}
          <span className="absolute -bottom-1 -right-1 grid size-5 place-items-center rounded-full bg-card text-destructive shadow-e2 opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100">
            <RotateCw className="size-3" aria-hidden />
          </span>
        </button>
      </Tooltip>
    );
  }
  return (
    <Tooltip content={label}>
      <span tabIndex={0} role="img" aria-label={label} className="block rounded-xs">
        {box}
      </span>
    </Tooltip>
  );
}

/** "31 of 40", with the quorum marker at 80%. */
export function QuorumMeter({
  done,
  total,
  quorum,
}: {
  done: number;
  total: number;
  quorum: number;
}) {
  const v = total ? done / total : 0;
  return (
    <span
      role="progressbar"
      aria-label={`Verdicts, quorum at ${pct(quorum)}`}
      aria-valuemin={0}
      aria-valuemax={total}
      aria-valuenow={done}
      aria-valuetext={`${done} of ${total} verdicts`}
      className="relative block h-2 w-full min-w-[160px] max-w-[320px] rounded-full bg-muted"
    >
      <span
        className="block h-full rounded-full bg-link transition-[width] duration-(--duration-base) ease-out"
        style={{ width: `${v * 100}%` }}
      />
      <span
        aria-hidden
        className="absolute -top-1 h-4 w-0.5 rounded-full bg-foreground"
        style={{ left: `${quorum * 100}%` }}
        title={`Quorum ${pct(quorum)}`}
      />
    </span>
  );
}
