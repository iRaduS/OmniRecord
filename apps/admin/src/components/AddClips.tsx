import { UPLOAD_LIMITS } from '@omnirecord/contracts';
import { Button, Progress, cn, fmtSeconds, type ButtonProps } from '@omnirecord/ui';
import { Check, CircleAlert, LoaderCircle, Plus, RotateCcw } from 'lucide-react';
import { useRef } from 'react';
import type { ClipUpload } from './useClipUploads';

const ACCEPT = 'video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm';
const MB = 1024 * 1024;

/** "Add clips": a multi-file picker for the team's own clips (the fan rules apply). */
export function AddClipsButton({
  onFiles,
  variant = 'secondary',
  label = 'Add clips',
}: {
  onFiles: (files: File[]) => void;
  variant?: ButtonProps['variant'];
  label?: string;
}) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        multiple
        className="sr-only"
        tabIndex={-1}
        aria-hidden
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          e.target.value = '';
          if (files.length) onFiles(files);
        }}
      />
      <Button
        variant={variant}
        size="sm"
        className="h-11"
        onClick={() => input.current?.click()}
        title={`MP4, MOV or WebM, up to ${UPLOAD_LIMITS.maxClipSeconds} seconds and 200 MB each`}
      >
        <Plus aria-hidden />
        {label}
      </Button>
    </>
  );
}

const PHASE_TEXT: Partial<Record<ClipUpload['phase'], string>> = {
  reading: 'Reading the file…',
  queued: 'Waiting to upload',
  sent: 'Uploaded. It shows below while it is checked.',
};

/** Per-file progress and errors for the clips being added; stays until cleared. */
export function ClipUploadPanel({
  items,
  busy,
  onRetry,
  onClear,
}: {
  items: ClipUpload[];
  busy: boolean;
  onRetry: (key: string) => void;
  onClear: () => void;
}) {
  if (!items.length) return null;
  const sent = items.filter((x) => x.phase === 'sent').length;
  const problems = items.filter((x) => ['invalid', 'rejected', 'failed'].includes(x.phase)).length;
  const title = busy
    ? `Adding ${items.length} ${items.length === 1 ? 'clip' : 'clips'}: ${sent} uploaded`
    : `${sent} of ${items.length} ${items.length === 1 ? 'clip' : 'clips'} added`;
  return (
    <section
      aria-labelledby="add-clips-title"
      className="flex flex-col gap-2 rounded-lg bg-card p-[22px] shadow-e1"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-col gap-0.5">
          <h3 id="add-clips-title" className="text-sm font-semibold" aria-live="polite">
            {title}
          </h3>
          <p className="text-sm text-muted-foreground">
            {problems
              ? `${problems} ${problems === 1 ? 'needs' : 'need'} your attention. Each clip is checked like a fan's: at most ${UPLOAD_LIMITS.maxClipSeconds} seconds and 200 MB.`
              : 'Each clip is checked like a fan’s, then joins the pool for the next render.'}
          </p>
        </div>
        {!busy ? (
          <Button variant="ghost" size="sm" className="h-11" onClick={onClear}>
            Clear
          </Button>
        ) : null}
      </div>
      <ul className="m-0 flex list-none flex-col p-0">
        {items.map((it) => (
          <UploadRow key={it.key} item={it} onRetry={() => onRetry(it.key)} />
        ))}
      </ul>
    </section>
  );
}

function UploadRow({ item, onRetry }: { item: ClipUpload; onRetry: () => void }) {
  const bad = item.phase === 'invalid' || item.phase === 'rejected' || item.phase === 'failed';
  const working = item.phase === 'reading' || item.phase === 'queued' || item.phase === 'uploading';
  const meta = [
    item.durationS ? fmtSeconds(item.durationS) : null,
    item.file.size < MB
      ? `${Math.max(1, Math.round(item.file.size / 1024))} KB`
      : `${(item.file.size / MB).toFixed(1)} MB`,
  ]
    .filter(Boolean)
    .join(', ');
  return (
    <li className="flex flex-wrap items-center gap-3 border-t border-border py-3 first:border-t-0">
      <span
        className={cn(
          'grid size-8 shrink-0 place-items-center rounded-full',
          item.phase === 'sent' && 'bg-success text-card',
          working && 'bg-link-soft text-link',
          bad && 'text-destructive shadow-[inset_0_0_0_1.5px_var(--destructive)]',
        )}
        aria-hidden
      >
        {item.phase === 'sent' ? (
          <Check className="size-4" strokeWidth={2.5} />
        ) : bad ? (
          <CircleAlert className="size-4" />
        ) : (
          <LoaderCircle className="size-4 animate-spin" />
        )}
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <span className="flex min-w-0 items-baseline gap-2 text-sm">
          <span className="truncate font-semibold">{item.file.name}</span>
          <span className="shrink-0 text-muted-foreground tabular">{meta}</span>
        </span>
        {item.phase === 'uploading' ? (
          <span className="flex items-center gap-3">
            <Progress
              value={Math.round(item.progress * 100)}
              label={`Uploading ${item.file.name}`}
              className="max-w-[320px]"
            />
            <span className="text-xs text-muted-foreground tabular">
              {Math.round(item.progress * 100)}%
            </span>
          </span>
        ) : (
          <span className={cn('text-sm', bad ? 'text-destructive' : 'text-muted-foreground')}>
            {item.message ?? PHASE_TEXT[item.phase]}
          </span>
        )}
      </div>
      {item.phase === 'failed' ? (
        <Button variant="secondary" size="sm" className="h-11" onClick={onRetry}>
          <RotateCcw aria-hidden />
          Retry
        </Button>
      ) : null}
    </li>
  );
}
