import { Mark, cx } from '@omnirecord/ui/upload';
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { flushSync } from 'react-dom';
import {
  ApiFailure,
  completeSubmission,
  createSubmission,
  getLink,
  getSubmission,
  putFile,
  retryClip,
  USE_FIXTURES,
  watchSubmission,
} from './api';
import { readDuration, readThumb } from './duration';
import {
  CreateSubmissionBodySchema,
  UPLOAD_LIMITS,
  type LinkInfo,
  type PresignedPut,
  type SubmissionStatus,
} from '@omnirecord/contracts';

/* ---------------- Model ---------------- */

type Phase =
  | 'picked'
  | 'invalid'
  | 'queued'
  | 'uploading'
  | 'retrying'
  | 'failed'
  | 'checking'
  | 'ready'
  | 'rejected'
  | 'lost';
interface Clip {
  id: string;
  file: File | null;
  name: string;
  durationS: number | null;
  thumb: string | null;
  phase: Phase;
  progress: number;
  reason?: string;
  serverId?: string;
  retryIn?: number;
}
interface Person {
  name: string;
  email: string;
}
type Step = 'loading' | 'closed' | 'event' | 'who' | 'consent' | 'pick' | 'sending' | 'thanks';
/** Screen order, so a step change knows whether it slides forward or back. */
const ORDER: Step[] = ['loading', 'closed', 'event', 'who', 'consent', 'pick', 'sending', 'thanks'];

const MAX = UPLOAD_LIMITS.maxClipSeconds;
const token = decodeURIComponent(location.pathname.match(/^\/u\/([^/]+)/)?.[1] ?? '');
const storeKey = `omni-upload:${token}`;
const secs = (s: number) => Math.round(s);

function rejectText(reason: string | null, durationS: number | null): string {
  switch (reason) {
    case 'too_long':
      return `${secs(durationS ?? MAX + 1)} seconds. Trim it to ${MAX} in your camera, then add it again.`;
    case 'too_large':
      return 'Over 200 MB. Record a shorter clip or pick a lower quality, then add it again.';
    case 'no_video_stream':
      return 'This file has no video in it. Pick another clip.';
    case 'upload_missing':
    case 'size_mismatch':
      return "The upload didn't finish. Send it again.";
    default:
      return "We couldn't read this file. Pick another clip.";
  }
}

const emailOk = (e: string) => /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(e.trim());
let uid = 0;
const nextId = () => `c${++uid}`;

/* ---------------- Small parts (CSS only) ---------------- */

function Shell({
  children,
  action,
  top,
  cover,
}: {
  children: ReactNode;
  action?: ReactNode;
  top?: ReactNode;
  /** The event's own photo: replaces the disc as the screen's ground (event card and thank-you). */
  cover?: string | null;
}) {
  return (
    <div className="relative mx-auto flex min-h-dvh w-full max-w-[480px] flex-col overflow-clip">
      {cover ? (
        <div
          aria-hidden
          className="vt-cover pointer-events-none absolute inset-x-0 top-0 h-[52dvh] max-h-[460px] overflow-clip"
        >
          {/* The photo settles in on arrival, then drifts and dims as the fan scrolls to the form. */}
          <div className="cover-drift size-full">
            <img
              src={cover}
              alt=""
              className="cover-settle size-full object-cover"
              fetchPriority="high"
            />
          </div>
          <div className="absolute inset-0 bg-gradient-to-b from-background/10 via-background/65 via-55% to-background" />
          <div className="cover-dim absolute inset-0 bg-background" />
        </div>
      ) : (
        <div
          aria-hidden
          className="vt-disc pointer-events-none absolute -right-[170px] -top-[150px] w-[400px] opacity-90"
        >
          <div className="disc-turn">
            <Mark size="100%" />
          </div>
        </div>
      )}
      {top}
      <main
        className={cx(
          'relative flex flex-1 flex-col gap-[22px] px-5 pb-6',
          cover ? 'pt-[min(34dvh,300px)]' : 'pt-[60px]',
        )}
      >
        {children}
      </main>
      {action ? (
        <div className="vt-action sticky bottom-0 z-10 flex flex-col gap-2.5 bg-gradient-to-t from-background from-70% to-transparent px-5 pb-[max(34px,env(safe-area-inset-bottom))] pt-5">
          {action}
        </div>
      ) : null}
    </div>
  );
}

/** A spinner for buttons and rows; the label next to it says what is happening. */
function Spinner() {
  return (
    <svg
      viewBox="0 0 24 24"
      className="size-5 animate-spin motion-reduce:animate-none"
      aria-hidden
      fill="none"
    >
      <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity={0.3} strokeWidth={3} />
      <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth={3} strokeLinecap="round" />
    </svg>
  );
}

function Primary({
  children,
  busy = false,
  ...p
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { busy?: boolean }) {
  return (
    <button
      type="button"
      {...p}
      disabled={p.disabled || busy}
      aria-busy={busy || undefined}
      className={cx(
        'inline-flex h-[58px] w-full items-center justify-center gap-2.5 rounded-full bg-primary px-[30px] text-[17px] font-semibold text-primary-foreground transition-[background-color,transform] duration-(--duration-fast) hover:bg-primary-hover active:scale-[.98] disabled:opacity-40',
        busy && 'cursor-progress disabled:opacity-80',
        p.className,
      )}
    >
      {busy ? <Spinner /> : null}
      {children}
    </button>
  );
}

function Secondary({ children, ...p }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      {...p}
      className={cx(
        'inline-flex h-[46px] flex-1 items-center justify-center rounded-full bg-popover px-[22px] text-sm font-semibold text-foreground transition-[background-color,transform] duration-(--duration-fast) hover:bg-wine-700 active:scale-[.98]',
        p.className,
      )}
    >
      {children}
    </button>
  );
}

function Title({ children, id }: { children: ReactNode; id?: string }) {
  return (
    <h1
      id={id}
      tabIndex={-1}
      className="max-w-[11ch] font-display text-[40px] font-black leading-[1.04] tracking-[-0.03em] outline-none [font-stretch:125%] [font-variation-settings:'wdth'_125]"
    >
      {children}
    </h1>
  );
}

function TextField({
  label,
  value,
  onChange,
  type = 'text',
  error,
  hint,
  autoComplete,
  id,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  type?: string;
  error?: string;
  hint?: string;
  autoComplete?: string;
  id: string;
}) {
  const describedBy =
    [hint ? `${id}-h` : '', error ? `${id}-e` : ''].filter(Boolean).join(' ') || undefined;
  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={id} className="text-sm font-semibold">
        {label}
      </label>
      <input
        id={id}
        type={type}
        value={value}
        autoComplete={autoComplete}
        onChange={(e) => onChange(e.target.value)}
        aria-invalid={!!error || undefined}
        aria-describedby={describedBy}
        className="h-[52px] w-full rounded-sm border-[1.5px] border-input bg-card px-4 text-base text-foreground focus-visible:border-ring aria-invalid:border-destructive"
      />
      {hint ? (
        <p id={`${id}-h`} className="text-xs text-muted-foreground">
          {hint}
        </p>
      ) : null}
      {error ? (
        <p id={`${id}-e`} className="text-sm font-medium text-destructive">
          {error}
        </p>
      ) : null}
    </div>
  );
}

/** The disc ring around the thumbnail: a conic fill of the upload progress (DESIGN §8). */
function DiscRing({ clip }: { clip: Clip }) {
  const p =
    clip.phase === 'ready' || clip.phase === 'checking'
      ? 1
      : clip.phase === 'uploading' || clip.phase === 'retrying'
        ? clip.progress
        : 0;
  const filled = clip.phase === 'ready';
  return (
    <div
      role={clip.phase === 'uploading' ? 'progressbar' : undefined}
      aria-label={clip.phase === 'uploading' ? `Sending ${clip.name}` : undefined}
      aria-valuenow={clip.phase === 'uploading' ? Math.round(p * 100) : undefined}
      aria-valuemin={clip.phase === 'uploading' ? 0 : undefined}
      aria-valuemax={clip.phase === 'uploading' ? 100 : undefined}
      className="relative grid size-16 shrink-0 place-items-center rounded-full"
      style={{
        background: filled
          ? 'var(--primary)'
          : `conic-gradient(var(--primary) ${p * 360}deg, var(--popover) ${p * 360}deg)`,
      }}
    >
      <div
        className={cx(
          'size-[54px] overflow-hidden rounded-full bg-wine-800',
          (clip.phase === 'rejected' || clip.phase === 'invalid') && 'opacity-50',
        )}
      >
        {clip.thumb ? (
          <img src={clip.thumb} alt="" className="size-full object-cover" />
        ) : (
          <Mark size="100%" variant="current" className="text-wine-600" />
        )}
      </div>
      {clip.phase === 'ready' ? (
        <span
          aria-hidden
          className="pointer-events-none absolute inset-0 animate-pulse-ring rounded-full border-2 border-primary"
        />
      ) : null}
      {(clip.phase === 'picked' && clip.durationS === null) || clip.phase === 'queued' ? (
        <span
          aria-hidden
          className="pointer-events-none absolute inset-0 animate-spin rounded-full border-[3px] border-transparent border-t-primary motion-reduce:animate-none"
        />
      ) : null}
      {clip.phase === 'ready' ? (
        <span className="absolute -bottom-1 -right-1 grid size-[26px] animate-pop-in place-items-center rounded-full bg-primary text-primary-foreground shadow-[0_0_0_3px_var(--card)]">
          <svg
            viewBox="0 0 24 24"
            className="size-4"
            aria-hidden
            fill="none"
            stroke="currentColor"
            strokeWidth={3}
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path
              d="M5 12.5l4.5 4.5L19 7.5"
              pathLength={24}
              strokeDasharray={24}
              className="animate-draw"
            />
          </svg>
        </span>
      ) : null}
      {clip.phase === 'rejected' || clip.phase === 'invalid' || clip.phase === 'failed' ? (
        <span className="absolute -bottom-1 -right-1 grid size-[26px] animate-pop-in place-items-center rounded-full bg-destructive text-destructive-foreground shadow-[0_0_0_3px_var(--card)]">
          <svg
            viewBox="0 0 24 24"
            className="size-4"
            aria-hidden
            fill="none"
            stroke="currentColor"
            strokeWidth={3}
            strokeLinecap="round"
          >
            <path d="M7 7l10 10M17 7L7 17" />
          </svg>
        </span>
      ) : null}
    </div>
  );
}

function statusLine(c: Clip): { text: string; tone: 'muted' | 'ok' | 'bad' } {
  switch (c.phase) {
    case 'picked':
      return c.durationS === null
        ? { text: 'Checking the length…', tone: 'muted' }
        : { text: 'Ready to send', tone: 'muted' };
    case 'queued':
      return { text: 'Waiting to send', tone: 'muted' };
    case 'uploading':
      return { text: `Sending, ${Math.round(c.progress * 100)}%`, tone: 'muted' };
    case 'retrying':
      return {
        text: c.retryIn ? `Connection dropped. Trying again in ${c.retryIn} s` : 'Trying again…',
        tone: 'muted',
      };
    case 'failed':
      return { text: c.reason ?? "Didn't upload.", tone: 'bad' };
    case 'checking':
      return { text: 'Checking…', tone: 'muted' };
    case 'ready':
      return { text: 'In. Thank you!', tone: 'ok' };
    case 'lost':
      return { text: 'The upload stopped when the page closed. Add it again.', tone: 'bad' };
    default:
      return { text: c.reason ?? rejectText(null, c.durationS), tone: 'bad' };
  }
}

function UploadRow({ c, index, actions }: { c: Clip; index: number; actions?: ReactNode }) {
  const s = statusLine(c);
  const label = `Clip ${index}${c.durationS ? `, ${secs(c.durationS)} seconds` : ''}`;
  return (
    <li
      className={cx(
        'flex flex-col gap-3.5 rounded-[30px] bg-card p-4',
        (c.phase === 'rejected' || c.phase === 'invalid') && 'animate-shake',
      )}
    >
      <div className="flex items-center gap-4">
        <DiscRing clip={c} />
        <div className="flex min-w-0 flex-col gap-1">
          <span className="text-base font-semibold">{label}</span>
          <span
            className={cx(
              'text-sm',
              s.tone === 'ok' && 'text-primary',
              s.tone === 'bad' && 'text-destructive',
              s.tone === 'muted' && 'text-muted-foreground',
            )}
          >
            {s.text}
          </span>
        </div>
      </div>
      {actions ? <div className="flex gap-2.5">{actions}</div> : null}
    </li>
  );
}

function OfflineBanner() {
  const [online, setOnline] = useState(navigator.onLine);
  useEffect(() => {
    const on = () => setOnline(true);
    const off = () => setOnline(false);
    addEventListener('online', on);
    addEventListener('offline', off);
    return () => {
      removeEventListener('online', on);
      removeEventListener('offline', off);
    };
  }, []);
  return (
    <div role="status" aria-live="polite" className={cx('sticky top-0 z-20', online && 'sr-only')}>
      {online ? null : (
        <p className="bg-warning px-5 py-3 text-sm font-semibold text-wine-950">
          No connection. Your clips will continue when it's back.
        </p>
      )}
    </div>
  );
}

/* ---------------- The flow ---------------- */

interface Saved {
  people: Person[];
  consented: boolean;
  submission?: {
    id: string;
    token: string;
    clips: { serverId: string; name: string; durationS: number | null }[];
  };
}

export function App() {
  const [step, setStepNow] = useState<Step>(token ? 'loading' : 'closed');
  const stepRef = useRef(step);
  stepRef.current = step;
  /** Screens slide into each other where the browser has view transitions and motion is welcome. */
  const setStep = (next: Step) => {
    const from = stepRef.current;
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (next === from || still || !('startViewTransition' in document)) return setStepNow(next);
    document.documentElement.dataset.nav =
      ORDER.indexOf(next) < ORDER.indexOf(from) ? 'back' : 'forward';
    document.startViewTransition(() => flushSync(() => setStepNow(next)));
  };
  const [info, setInfo] = useState<LinkInfo | null>(null);
  const [closedReason, setClosedReason] = useState(
    'Scan the QR code at the venue to add your clips.',
  );
  const saved = useRef<Saved>(
    JSON.parse(sessionStorage.getItem(storeKey) ?? 'null') ?? {
      people: [{ name: '', email: '' }],
      consented: false,
    },
  );
  const [people, setPeople] = useState<Person[]>(saved.current.people);
  const [peopleErr, setPeopleErr] = useState<Record<string, string>>({});
  const [consented, setConsented] = useState(false);
  const [consentErr, setConsentErr] = useState('');
  const [clips, setClips] = useState<Clip[]>([]);
  const [sendErr, setSendErr] = useState('');
  const sub = useRef<Saved['submission'] | null>(saved.current.submission ?? null);
  const fileInput = useRef<HTMLInputElement>(null);
  const replaceFor = useRef<string | null>(null);
  const abort = useRef(new AbortController());
  const heading = useRef<string>('');

  const persist = useCallback((patch: Partial<Saved>) => {
    saved.current = { ...saved.current, ...patch };
    sessionStorage.setItem(storeKey, JSON.stringify(saved.current));
  }, []);
  const patchClip = (id: string, p: Partial<Clip>) =>
    setClips((cs) => cs.map((c) => (c.id === id ? { ...c, ...p } : c)));

  // Move focus to each new screen's heading so screen readers hear the step change.
  useEffect(() => {
    if (heading.current !== step) {
      heading.current = step;
      document.getElementById('screen-title')?.focus();
    }
  }, [step]);

  useEffect(() => {
    if (!token) return;
    getLink(token)
      .then((d) => {
        setInfo(d);
        if (sub.current) {
          // A reload during an upload: show the server's view of what arrived.
          setClips(
            sub.current.clips.map((c) => ({
              id: nextId(),
              file: null,
              name: c.name,
              durationS: c.durationS,
              thumb: null,
              phase: 'checking',
              progress: 1,
              serverId: c.serverId,
            })),
          );
          setStep('sending');
        } else setStep('event');
      })
      .catch((e: unknown) => {
        setClosedReason(
          e instanceof ApiFailure ? e.message : 'This upload link could not be opened.',
        );
        setStep('closed');
      });
  }, []);

  /* ----- pick ----- */
  const addFiles = async (files: FileList | null) => {
    if (!files?.length || !info) return;
    const room = info.limits.maxClips - clips.filter((c) => c.phase !== 'invalid').length;
    const list = Array.from(files).slice(0, Math.max(0, room));
    const fresh: Clip[] = list.map((f) => ({
      id: nextId(),
      file: f,
      name: f.name,
      durationS: null,
      thumb: null,
      phase: 'picked',
      progress: 0,
    }));
    setClips((cs) => [...cs, ...fresh]);
    await Promise.all(
      fresh.map(async (c) => {
        const f = c.file!;
        const [d, thumb] = await Promise.all([readDuration(f), readThumb(f)]);
        let phase: Phase = 'picked';
        let reason: string | undefined;
        if (!(UPLOAD_LIMITS.allowedVideoMimeTypes as readonly string[]).includes(f.type)) {
          phase = 'invalid';
          reason = 'Only MP4, MOV and WebM videos work. Pick another clip.';
        } else if (f.size > info.limits.maxClipBytes) {
          phase = 'invalid';
          reason = rejectText('too_large', d);
        } else if (d === null) {
          phase = 'invalid';
          reason = rejectText('unreadable', null);
        } else if (d > info.limits.maxClipSeconds) {
          phase = 'invalid';
          reason = rejectText('too_long', d);
        }
        patchClip(c.id, { durationS: d, thumb, phase, reason });
      }),
    );
  };

  /* ----- upload engine ----- */
  const waitOnline = () =>
    navigator.onLine
      ? Promise.resolve()
      : new Promise<void>((r) => addEventListener('online', () => r(), { once: true }));

  const uploadOne = async (c: Clip, target: PresignedPut, s: NonNullable<Saved['submission']>) => {
    let t = target;
    for (let attempt = 0; ; attempt++) {
      try {
        await waitOnline();
        patchClip(c.id, { phase: 'uploading', progress: 0, retryIn: undefined });
        await putFile(t, c.file!, (p) => patchClip(c.id, { progress: p }), abort.current.signal);
        patchClip(c.id, { phase: 'checking', progress: 1 });
        return true;
      } catch (e) {
        const retryable = !(e instanceof ApiFailure) || e.retryable;
        if (!retryable || attempt >= 3) {
          patchClip(c.id, {
            phase: 'failed',
            reason: "Didn't upload. Check your connection and send it again.",
          });
          return false;
        }
        const delay = 2 ** attempt * 2;
        for (let left = delay; left > 0; left--) {
          patchClip(c.id, { phase: 'retrying', retryIn: left });
          await new Promise((r) => setTimeout(r, 1000));
        }
        await waitOnline();
        try {
          t = await retryClip(s.id, s.token, c.serverId!);
        } catch {
          /* keep the old URL and try again */
        }
      }
    }
  };

  /** Applies the server's view of each clip; true once every clip is settled. */
  const applyStatus = useCallback((st: SubmissionStatus): boolean => {
    setClips((cs) =>
      cs.map((c) => {
        const srv = st.clips.find((x) => x.clipId === c.serverId);
        if (!srv || c.phase === 'uploading' || c.phase === 'retrying' || c.phase === 'failed')
          return c;
        if (srv.status === 'ready')
          return { ...c, phase: 'ready', durationS: srv.durationS ?? c.durationS };
        if (srv.status === 'rejected')
          return {
            ...c,
            phase: 'rejected',
            reason: rejectText(srv.rejectReason, srv.durationS ?? c.durationS),
          };
        if (srv.status === 'pending_upload' && !c.file) return { ...c, phase: 'lost' };
        return c;
      }),
    );
    return st.clips.every(
      (x) => x.status === 'ready' || x.status === 'rejected' || x.status === 'pending_upload',
    );
  }, []);

  /** The fallback when live updates can't open: ask every 2 s for up to 3 minutes. */
  const poll = useCallback(async () => {
    const s = sub.current;
    if (!s) return;
    for (let i = 0; i < 90; i++) {
      try {
        if (applyStatus(await getSubmission(s.id, s.token))) return;
      } catch {
        await new Promise((r) => setTimeout(r, 3000));
        continue;
      }
      await new Promise((r) => setTimeout(r, 2000));
    }
  }, [applyStatus]);

  /**
   * Follows the clips until they are all checked: the server pushes a change the moment the
   * analyzer accepts or rejects one, and the page reads the status then. Falls back to polling.
   */
  const follow = useCallback(async () => {
    const s = sub.current;
    if (!s) return;
    const done = new AbortController();
    const giveUp = setTimeout(() => done.abort(), 5 * 60_000);
    const refresh = async () => {
      try {
        if (applyStatus(await getSubmission(s.id, s.token))) done.abort();
      } catch {
        /* the next change, or the fallback, reads it */
      }
    };
    await refresh();
    let streamed = false;
    if (!done.signal.aborted && !USE_FIXTURES) {
      try {
        await watchSubmission(s.id, s.token, () => void refresh(), done.signal);
        streamed = true;
      } catch {
        streamed = done.signal.aborted;
      }
    }
    clearTimeout(giveUp);
    if (!done.signal.aborted && !streamed) await poll();
  }, [applyStatus, poll]);

  useEffect(() => {
    if (step === 'sending' && sub.current && clips.every((c) => c.phase === 'checking'))
      void follow();
    // Only on entering the screen after a reload.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step]);

  const send = async () => {
    if (!info) return;
    const good = clips.filter((c) => c.phase === 'picked');
    const body = {
      contributors: people.map((p, i) => ({
        name: p.name.trim(),
        email: p.email.trim(),
        isPrimary: i === 0,
      })),
      consent: { version: info.consent.version, accepted: true as const },
      files: good.map((c) => ({
        filename: c.name,
        mime: c.file!.type,
        sizeBytes: c.file!.size,
        clientDurationS: Math.round((c.durationS ?? 0) * 100) / 100,
      })),
    };
    const parsed = CreateSubmissionBodySchema.safeParse(body);
    if (!parsed.success) {
      setSendErr('Something in your details needs a fix. Go back and check your names and emails.');
      return;
    }
    setSendErr('');
    setClips((cs) =>
      cs.filter((c) => c.phase !== 'invalid').map((c) => ({ ...c, phase: 'queued' })),
    );
    setStep('sending');
    let created;
    try {
      created = await createSubmission(token, parsed.data);
    } catch (e) {
      setSendErr(e instanceof ApiFailure ? e.message : 'Sending failed. Try again.');
      setClips((cs) => cs.map((c) => ({ ...c, phase: 'picked' })));
      setStep('pick');
      return;
    }
    const s = {
      id: created.submissionId,
      token: created.submissionToken,
      clips: good.map((c, i) => ({
        serverId: created.uploads[i]!.clipId,
        name: c.name,
        durationS: c.durationS,
      })),
    };
    sub.current = s;
    persist({ submission: s });
    const pairs = good.map((c, i) => ({
      c: { ...c, serverId: created.uploads[i]!.clipId },
      t: created.uploads[i]!,
    }));
    setClips((cs) =>
      cs.map((c) => ({ ...c, serverId: pairs.find((p) => p.c.id === c.id)?.c.serverId })),
    );
    // Two at a time: fast on good Wi-Fi, gentle on a crowded venue network.
    const results: boolean[] = [];
    const queue = [...pairs];
    await Promise.all(
      [0, 1].map(async () => {
        while (queue.length) {
          const p = queue.shift()!;
          results.push(await uploadOne(p.c, p.t, s));
        }
      }),
    );
    const uploaded = pairs.filter((_, i) => results[i] !== false).map((p) => p.c.serverId!);
    try {
      await completeSubmission(s.id, s.token, uploaded);
    } catch {
      /* following the clips below reads the truth either way */
    }
    void follow();
  };

  const resend = async (c: Clip, file?: File) => {
    const s = sub.current;
    if (!s || !c.serverId) return;
    const f = file ?? c.file;
    if (!f) return;
    const d = file ? await readDuration(file) : c.durationS;
    if (d !== null && d > MAX) {
      patchClip(c.id, {
        phase: 'invalid',
        durationS: d,
        reason: rejectText('too_long', d),
        file: f,
      });
      return;
    }
    const clip = { ...c, file: f, durationS: d };
    patchClip(c.id, {
      file: f,
      durationS: d,
      phase: 'queued',
      reason: undefined,
      thumb: file ? await readThumb(file) : c.thumb,
    });
    try {
      const t = await retryClip(
        s.id,
        s.token,
        c.serverId,
        file ? { filename: file.name, mime: file.type, sizeBytes: file.size } : undefined,
      );
      if (await uploadOne(clip, t, s)) {
        await completeSubmission(s.id, s.token, [c.serverId]);
        void follow();
      }
    } catch (e) {
      patchClip(c.id, {
        phase: 'failed',
        reason: e instanceof ApiFailure ? e.message : "Didn't upload. Send it again.",
      });
    }
  };

  /* ----- screens ----- */
  const fileField = (
    <input
      ref={fileInput}
      type="file"
      accept="video/mp4,video/quicktime,video/webm,video/*"
      multiple
      className="sr-only"
      tabIndex={-1}
      aria-hidden
      onChange={(e) => {
        const target = replaceFor.current;
        if (target && e.target.files?.[0]) {
          const c = clips.find((x) => x.id === target);
          if (c) void resend(c, e.target.files[0]);
        } else void addFiles(e.target.files);
        replaceFor.current = null;
        e.target.value = '';
      }}
    />
  );

  const credited = (() => {
    const names = people.map((p) => p.name.trim().split(/\s+/)[0]).filter(Boolean);
    if (names.length <= 1) return 'You are credited on every clip.';
    const others = names.slice(1);
    return `You, ${others.length > 1 ? `${others.slice(0, -1).join(', ')} and ${others[others.length - 1]}` : others[0]} are credited on every clip.`;
  })();

  const when = (() => {
    if (!info) return '';
    const d = new Date(info.event.startsAt);
    const today = new Date().toDateString() === d.toDateString();
    return `${info.event.venue}, ${info.event.city}, ${today ? 'tonight' : d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })}`;
  })();

  if (step === 'loading')
    return (
      <Shell>
        <div
          className="h-4 w-48 animate-shimmer rounded-sm bg-muted skeleton-shimmer"
          aria-hidden
        />
        <div
          className="h-24 w-64 animate-shimmer rounded-sm bg-muted skeleton-shimmer"
          aria-hidden
        />
        <p role="status" className="sr-only">
          Opening the upload page
        </p>
      </Shell>
    );

  if (step === 'closed' || !info)
    return (
      <Shell>
        <Title id="screen-title">Uploads are closed here</Title>
        <p className="text-base text-muted-foreground">{closedReason}</p>
      </Shell>
    );

  if (step === 'event')
    return (
      <Shell
        cover={info.event.coverUrl}
        action={<Primary onClick={() => setStep('who')}>Add your clips</Primary>}
      >
        <span className="text-sm font-medium text-foreground">{when}</span>
        <Title id="screen-title">You filmed {info.event.artist}</Title>
        <p className="text-base text-muted-foreground">
          Send up to {info.limits.maxClips} clips of {MAX} seconds. Everyone who filmed with you is
          credited if a clip makes the artist's next post.
        </p>
      </Shell>
    );

  if (step === 'who') {
    const submitWho = () => {
      const errs: Record<string, string> = {};
      people.forEach((p, i) => {
        if (!p.name.trim())
          errs[`n${i}`] =
            i === 0
              ? 'Add your name so we can credit you.'
              : 'Add their name so we can credit them.';
        if (!emailOk(p.email)) errs[`e${i}`] = 'Add an email like name@example.com.';
      });
      setPeopleErr(errs);
      if (Object.keys(errs).length) {
        document.getElementById(Object.keys(errs)[0]!)?.focus();
        return;
      }
      persist({ people });
      setStep('consent');
    };
    return (
      <Shell
        action={
          <>
            {Object.keys(peopleErr).length ? (
              <p className="text-sm font-medium text-destructive" role="alert">
                {Object.keys(peopleErr).length === 1
                  ? 'One field needs a fix.'
                  : `${Object.keys(peopleErr).length} fields need a fix.`}
              </p>
            ) : null}
            <Primary onClick={submitWho}>Continue</Primary>
          </>
        }
      >
        <Title id="screen-title">Who's filming?</Title>
        <p className="text-base text-muted-foreground">
          Everyone you add is credited on every clip.
        </p>
        {people.map((p, i) => (
          <fieldset key={i} className="m-0 flex flex-col gap-4 rounded-[30px] border-0 bg-card p-4">
            <legend className="sr-only">{i === 0 ? 'You' : `Friend ${i}`}</legend>
            {i > 0 ? (
              <div className="flex items-center justify-between">
                <span className="text-sm font-semibold text-muted-foreground">Friend {i}</span>
                <button
                  type="button"
                  onClick={() => setPeople((ps) => ps.filter((_, j) => j !== i))}
                  className="min-h-11 rounded-full px-3 text-sm font-semibold text-link"
                >
                  Remove
                </button>
              </div>
            ) : null}
            <TextField
              id={`n${i}`}
              label={i === 0 ? 'Your name' : 'Their name'}
              value={p.name}
              autoComplete={i === 0 ? 'name' : 'off'}
              error={peopleErr[`n${i}`]}
              onChange={(v) =>
                setPeople((ps) => ps.map((x, j) => (j === i ? { ...x, name: v } : x)))
              }
            />
            <TextField
              id={`e${i}`}
              type="email"
              label={i === 0 ? 'Your email' : 'Their email'}
              value={p.email}
              autoComplete={i === 0 ? 'email' : 'off'}
              hint={
                i === 0
                  ? 'Only to credit you and reach you about your clips. Never shown publicly.'
                  : undefined
              }
              error={peopleErr[`e${i}`]}
              onChange={(v) =>
                setPeople((ps) => ps.map((x, j) => (j === i ? { ...x, email: v } : x)))
              }
            />
          </fieldset>
        ))}
        {people.length < UPLOAD_LIMITS.maxContributorsPerSubmission ? (
          <Secondary
            className="flex-none"
            onClick={() => setPeople((ps) => [...ps, { name: '', email: '' }])}
          >
            Add a friend
          </Secondary>
        ) : null}
      </Shell>
    );
  }

  if (step === 'consent')
    return (
      <Shell
        action={
          <>
            <label
              htmlFor="consent"
              className="flex min-h-11 cursor-pointer items-start gap-3 py-2.5 text-sm font-medium"
            >
              <input
                id="consent"
                type="checkbox"
                checked={consented}
                onChange={(e) => {
                  setConsented(e.target.checked);
                  if (e.target.checked) setConsentErr('');
                }}
                aria-invalid={!!consentErr || undefined}
                aria-describedby={consentErr ? 'consent-e' : undefined}
                className="mt-[-1px] size-6 shrink-0 cursor-pointer appearance-none rounded-xs border-[1.5px] border-input bg-card bg-center bg-no-repeat checked:border-primary checked:bg-primary checked:bg-[url('data:image/svg+xml,%3Csvg%20xmlns=%22http://www.w3.org/2000/svg%22%20viewBox=%220%200%2024%2024%22%20fill=%22none%22%20stroke=%22%231C0B16%22%20stroke-width=%223%22%20stroke-linecap=%22round%22%20stroke-linejoin=%22round%22%3E%3Cpath%20d=%22M5%2012.5l4.5%204.5L19%207.5%22/%3E%3C/svg%3E')]"
              />
              <span>
                I agree that {info.event.artist}'s team may use my clips as described above.
              </span>
            </label>
            {consentErr ? (
              <p id="consent-e" className="text-sm font-medium text-destructive" role="alert">
                {consentErr}
              </p>
            ) : null}
            <Primary
              onClick={() => {
                if (!consented) {
                  setConsentErr(
                    'Tick the box to agree. Your clips are only used with your consent.',
                  );
                  document.getElementById('consent')?.focus();
                  return;
                }
                persist({ consented: true });
                setStep('pick');
              }}
            >
              I agree
            </Primary>
          </>
        }
      >
        <Title id="screen-title">Your clips, your call</Title>
        <section
          aria-label="Consent text"
          className="flex max-h-[44dvh] flex-col gap-3 overflow-y-auto rounded-[30px] bg-card p-5"
          tabIndex={0}
        >
          <p className="text-base leading-relaxed">{info.consent.text}</p>
          <p className="text-xs text-muted-foreground">Version {info.consent.version}</p>
        </section>
      </Shell>
    );

  if (step === 'pick') {
    const ok = clips.filter((c) => c.phase === 'picked');
    const checking = clips.some((c) => c.phase === 'picked' && c.durationS === null);
    const count = clips.filter((c) => c.phase !== 'invalid').length;
    return (
      <Shell
        action={
          <>
            {sendErr ? (
              <p className="text-sm font-medium text-destructive" role="alert">
                {sendErr}
              </p>
            ) : null}
            <Primary busy={checking} disabled={!ok.length} onClick={() => void send()}>
              {checking
                ? `Checking your ${ok.length === 1 ? 'clip' : 'clips'}…`
                : ok.length
                  ? `Send ${ok.length} ${ok.length === 1 ? 'clip' : 'clips'}`
                  : 'Send clips'}
            </Primary>
          </>
        }
      >
        {fileField}
        <div className="flex items-end justify-between gap-4">
          <Title id="screen-title">Add your clips</Title>
          <span
            className="font-display text-[44px] font-black leading-none font-tall tabular"
            aria-label={`${count} of ${info.limits.maxClips} clips`}
          >
            {count}
            <span className="text-muted-foreground">/{info.limits.maxClips}</span>
          </span>
        </div>
        <p className="text-base text-muted-foreground">
          Up to {MAX} seconds each. Longer clips are caught here, before anything uploads.
        </p>
        {count < info.limits.maxClips ? (
          <button
            type="button"
            onClick={() => fileInput.current?.click()}
            className="flex h-[120px] w-full flex-col items-center justify-center gap-2 rounded-[30px] border-2 border-dashed border-border-strong bg-card text-base font-semibold transition-colors duration-(--duration-fast) hover:border-primary"
          >
            <svg
              viewBox="0 0 24 24"
              className="size-7 text-primary"
              aria-hidden
              fill="none"
              stroke="currentColor"
              strokeWidth={2}
              strokeLinecap="round"
            >
              <path d="M12 5v14M5 12h14" />
            </svg>
            Choose clips
          </button>
        ) : null}
        <ul className="m-0 flex list-none flex-col gap-3 p-0" aria-live="polite">
          {clips.map((c, i) => (
            <UploadRow
              key={c.id}
              c={c}
              index={i + 1}
              actions={
                c.phase === 'invalid' || c.phase === 'picked' ? (
                  <Secondary onClick={() => setClips((cs) => cs.filter((x) => x.id !== c.id))}>
                    Remove
                  </Secondary>
                ) : undefined
              }
            />
          ))}
        </ul>
      </Shell>
    );
  }

  if (step === 'sending') {
    const busy = clips.some((c) =>
      ['queued', 'uploading', 'retrying', 'checking'].includes(c.phase),
    );
    const ready = clips.filter((c) => c.phase === 'ready').length;
    const overall = clips.length
      ? clips.reduce(
          (sum, c) =>
            sum +
            (c.phase === 'ready' || c.phase === 'checking'
              ? 1
              : c.phase === 'uploading' || c.phase === 'retrying'
                ? c.progress
                : 0),
          0,
        ) / clips.length
      : 0;
    return (
      <Shell
        top={<OfflineBanner />}
        action={
          busy ? (
            <p className="text-center text-sm text-muted-foreground">
              Keep this page open while it uploads.
            </p>
          ) : (
            <Primary
              onClick={() => {
                if (ready) return setStep('thanks');
                sub.current = null;
                persist({ submission: undefined });
                setClips([]);
                setStep('pick');
              }}
            >
              {ready ? 'Done' : 'Pick clips again'}
            </Primary>
          )
        }
      >
        {fileField}
        <span className="text-sm text-muted-foreground">{when}</span>
        <Title id="screen-title">
          {busy
            ? 'Sending your clips'
            : ready
              ? `${ready} ${ready === 1 ? 'clip is' : 'clips are'} in`
              : 'Your clips need a fix'}
        </Title>
        <span className="text-sm text-muted-foreground">{credited}</span>
        {/* The whole batch as one sunset meter; each row below carries its own announced progress. */}
        <div aria-hidden className="h-2 overflow-hidden rounded-full bg-popover">
          <div
            className="h-full origin-left rounded-full bg-sunset transition-[scale] duration-500 ease-out"
            style={{ scale: `${overall} 1` }}
          />
        </div>
        <ul className="m-0 flex list-none flex-col gap-3 p-0" aria-live="polite">
          {clips.map((c, i) => (
            <UploadRow
              key={c.id}
              c={c}
              index={i + 1}
              actions={
                c.phase === 'rejected' || c.phase === 'invalid' || c.phase === 'lost' ? (
                  <>
                    <Secondary
                      onClick={() => {
                        replaceFor.current = c.id;
                        fileInput.current?.click();
                      }}
                    >
                      Replace clip
                    </Secondary>
                    <Secondary onClick={() => setClips((cs) => cs.filter((x) => x.id !== c.id))}>
                      Remove
                    </Secondary>
                  </>
                ) : c.phase === 'failed' ? (
                  <Secondary onClick={() => void resend(c)}>Send it again</Secondary>
                ) : undefined
              }
            />
          ))}
        </ul>
      </Shell>
    );
  }

  const landed = clips.filter((c) => c.phase === 'ready');
  return (
    <Shell
      cover={info.event.coverUrl}
      action={
        <Primary
          onClick={() => {
            sub.current = null;
            persist({ submission: undefined });
            setClips([]);
            setStep('pick');
          }}
        >
          Add more clips
        </Primary>
      }
    >
      {landed.length ? (
        <ul aria-hidden className="m-0 flex list-none items-end p-0 pl-2">
          {landed.slice(0, 5).map((c, i, all) => (
            <li
              key={c.id}
              className="-ml-3 h-[104px] w-[60px] animate-pop-in overflow-hidden rounded-[14px] bg-wine-800 shadow-[0_0_0_3px_var(--background),0_18px_30px_-16px_rgb(0_0_0/0.7)]"
              style={{
                animationDelay: `${120 + i * 90}ms`,
                rotate: `${(i - (all.length - 1) / 2) * 5}deg`,
              }}
            >
              {c.thumb ? (
                <img src={c.thumb} alt="" className="size-full object-cover" />
              ) : (
                <Mark size="100%" variant="current" className="text-wine-600" />
              )}
            </li>
          ))}
        </ul>
      ) : null}
      <Title id="screen-title">You filmed {info.event.artist}.</Title>
      <p className="animate-fade-in text-lg [animation-delay:380ms]">
        Your clips may end up in the artist's next post.
      </p>
      <p className="text-base text-muted-foreground">
        {credited} We'll write to you if your clips are picked.
      </p>
    </Shell>
  );
}
