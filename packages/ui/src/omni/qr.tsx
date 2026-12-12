import { Check, Copy, Download, Pause, Play, Ban } from 'lucide-react';
import QRCode from 'qrcode';
import { useMemo, useState } from 'react';
import { MARK_PATH_SMALL, SUNSET_STOPS } from '../brand/geometry';
import { Button } from '../components/button';
import { Chip } from '../components/chip';
import { cn } from '../lib/cn';

const INK = '#1D1026';
const QUIET = 4;

/** QR geometry: level H, quiet zone of four modules, a clear centre for the mark (≤ 20% of the area). */
export function qrModel(url: string) {
  const qr = QRCode.create(url, { errorCorrectionLevel: 'H' });
  const n = qr.modules.size;
  const total = n + QUIET * 2;
  // Clear a centre square ~ 22% of the code's side (≈ 5% of the area) for the mark.
  const hole = Math.max(5, Math.round(n * 0.22) | 1);
  const h0 = Math.floor((n - hole) / 2);
  let d = '';
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const inHole = x >= h0 && x < h0 + hole && y >= h0 && y < h0 + hole;
      if (!inHole && qr.modules.get(y, x)) d += `M${x + QUIET} ${y + QUIET}h1v1h-1z`;
    }
  }
  return { d, total, hole, h0: h0 + QUIET };
}

export function qrSvgString(url: string): string {
  const { d, total, hole, h0 } = qrModel(url);
  const m = hole - 1;
  const stops = SUNSET_STOPS.map(([o, c]) => `<stop offset="${o}" stop-color="${c}"/>`).join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${total} ${total}" shape-rendering="crispEdges"><rect width="${total}" height="${total}" fill="#FFFFFF"/><path fill="${INK}" d="${d}"/><svg x="${h0 + 0.5}" y="${h0 + 0.5}" width="${m}" height="${m}" viewBox="0 0 100 100" shape-rendering="geometricPrecision"><defs><linearGradient id="g" x1="10" y1="8" x2="92" y2="94" gradientUnits="userSpaceOnUse">${stops}</linearGradient></defs><path fill="url(#g)" fill-rule="evenodd" d="${MARK_PATH_SMALL}"/></svg></svg>`;
}

function download(name: string, href: string) {
  const a = document.createElement('a');
  a.href = href;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export function downloadQrSvg(url: string, name = 'omnirecord-upload-qr.svg') {
  const blob = new Blob([qrSvgString(url)], { type: 'image/svg+xml' });
  const href = URL.createObjectURL(blob);
  download(name, href);
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}

/** 2048 px PNG for screens: the SVG rasterised on a canvas. */
export async function downloadQrPng(url: string, name = 'omnirecord-upload-qr.png', size = 2048) {
  const svg = new Blob([qrSvgString(url)], { type: 'image/svg+xml' });
  const href = URL.createObjectURL(svg);
  const img = new Image();
  img.decoding = 'async';
  await new Promise<void>((res, rej) => {
    img.onload = () => res();
    img.onerror = () => rej(new Error('QR image failed to load'));
    img.src = href;
  });
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable');
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, 0, 0, size, size);
  URL.revokeObjectURL(href);
  const png = await new Promise<Blob | null>((res) => canvas.toBlob(res, 'image/png'));
  if (!png) throw new Error('PNG export failed');
  const out = URL.createObjectURL(png);
  download(name, out);
  setTimeout(() => URL.revokeObjectURL(out), 1000);
}

export type LinkState = 'active' | 'paused' | 'revoked';

/**
 * QRCard (DESIGN §8): QR, short URL, copy, Download SVG / PNG, link window, pause / revoke.
 * Paused: dimmed with a "Paused" chip. Revoked: struck through, and a new link is offered.
 */
export function QRCard({
  url,
  state,
  windowText,
  onPause,
  onResume,
  onRevoke,
  onNewLink,
  busy,
  canEdit = true,
  className,
}: {
  url: string;
  state: LinkState;
  windowText?: string;
  onPause?: () => void;
  onResume?: () => void;
  onRevoke?: () => void;
  onNewLink?: () => void;
  busy?: 'pause' | 'resume' | 'revoke' | 'new' | null;
  canEdit?: boolean;
  className?: string;
}) {
  const model = useMemo(() => qrModel(url), [url]);
  const [copied, setCopied] = useState(false);
  const short = url.replace(/^https?:\/\//, '');
  const copy = async () => {
    await navigator.clipboard.writeText(url);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };
  const m = model.hole - 1;
  return (
    <section
      aria-label="Upload link"
      className={cn(
        'grid gap-7 rounded-xl bg-card p-[26px] shadow-e1 md:grid-cols-[minmax(0,340px)_1fr]',
        className,
      )}
    >
      <div
        className={cn(
          'relative transition-opacity duration-(--duration-fast)',
          state !== 'active' && 'opacity-40',
        )}
      >
        <svg
          role="img"
          aria-label={`QR code for ${short}`}
          viewBox={`0 0 ${model.total} ${model.total}`}
          shapeRendering="crispEdges"
          className="block aspect-square w-full rounded-md bg-white"
        >
          <path fill={INK} d={model.d} />
          <svg
            x={model.h0 + 0.5}
            y={model.h0 + 0.5}
            width={m}
            height={m}
            viewBox="0 0 100 100"
            shapeRendering="geometricPrecision"
            aria-hidden
          >
            <defs>
              <linearGradient
                id="qr-mark"
                x1="10"
                y1="8"
                x2="92"
                y2="94"
                gradientUnits="userSpaceOnUse"
              >
                {SUNSET_STOPS.map(([o, c]) => (
                  <stop key={o} offset={o} stopColor={c} />
                ))}
              </linearGradient>
            </defs>
            <path fill="url(#qr-mark)" fillRule="evenodd" d={MARK_PATH_SMALL} />
          </svg>
        </svg>
        {state === 'revoked' && (
          <span
            aria-hidden
            className="absolute left-[-4%] top-1/2 h-1 w-[108%] -rotate-[22deg] rounded-full bg-destructive"
          />
        )}
      </div>
      <div className="flex min-w-0 flex-col gap-5">
        <div className="flex flex-wrap items-center gap-2">
          {state === 'active' && <Chip tone="success">Live</Chip>}
          {state === 'paused' && (
            <Chip tone="warning" icon={<Pause aria-hidden />}>
              Paused
            </Chip>
          )}
          {state === 'revoked' && <Chip tone="danger">Revoked</Chip>}
          {windowText ? <span className="text-sm text-muted-foreground">{windowText}</span> : null}
        </div>
        <div className="flex flex-col gap-2">
          <span className="text-sm text-muted-foreground">Fans scan the code or open</span>
          <span
            className={cn(
              'break-all font-display text-display-xs font-bold font-wider',
              state === 'revoked' && 'line-through decoration-destructive decoration-2',
            )}
          >
            {short}
          </span>
        </div>
        <div className="flex flex-wrap gap-2.5">
          <Button
            variant="secondary"
            onClick={copy}
            disabled={state === 'revoked'}
            aria-live="polite"
          >
            <span className="relative grid size-5 place-items-center">
              <Copy
                aria-hidden
                className={cn(
                  'absolute transition-[opacity,filter,transform] duration-[180ms]',
                  copied && 'scale-[.6] opacity-0 blur-[6px]',
                )}
              />
              <Check
                aria-hidden
                className={cn(
                  'absolute text-success transition-[opacity,filter,transform] duration-[180ms]',
                  !copied && 'scale-[.6] opacity-0 blur-[6px]',
                )}
              />
            </span>
            {copied ? 'Link copied' : 'Copy link'}
          </Button>
          <Button
            variant="secondary"
            onClick={() => downloadQrSvg(url)}
            disabled={state === 'revoked'}
          >
            <Download aria-hidden />
            Download SVG
          </Button>
          <Button
            variant="secondary"
            onClick={() => void downloadQrPng(url)}
            disabled={state === 'revoked'}
          >
            <Download aria-hidden />
            Download PNG
          </Button>
        </div>
        {canEdit && (
          <div className="mt-auto flex flex-wrap gap-2.5 border-t border-border pt-4">
            {state === 'active' && onPause && (
              <Button
                variant="ghost"
                onClick={onPause}
                loading={busy === 'pause'}
                loadingLabel="Pausing link"
              >
                <Pause aria-hidden />
                Pause link
              </Button>
            )}
            {state === 'paused' && onResume && (
              <Button
                variant="primary"
                onClick={onResume}
                loading={busy === 'resume'}
                loadingLabel="Resuming link"
              >
                <Play aria-hidden />
                Resume link
              </Button>
            )}
            {state !== 'revoked' && onRevoke && (
              <Button
                variant="ghost"
                className="text-destructive hover:bg-muted"
                onClick={onRevoke}
                loading={busy === 'revoke'}
                loadingLabel="Revoking link"
              >
                <Ban aria-hidden />
                Revoke link
              </Button>
            )}
            {state === 'revoked' && onNewLink && (
              <Button
                onClick={onNewLink}
                loading={busy === 'new'}
                loadingLabel="Creating a new link"
              >
                Create a new link
              </Button>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
