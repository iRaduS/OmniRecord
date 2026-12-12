const ADMIN_URL = import.meta.env.VITE_ADMIN_URL ?? 'http://localhost:5174';

/** Placeholder until the identity from docs/DESIGN.md lands. */
export function App() {
  return (
    <main className="flex min-h-dvh flex-col items-center justify-center gap-6 p-8 text-center">
      <h1 className="text-4xl font-semibold tracking-tight">OmniRecord</h1>
      <p className="max-w-md text-balance text-neutral-600">
        Fans film the show. OmniRecord turns their clips into the artist&apos;s next post.
      </p>
      <a className="rounded-md border px-4 py-2 font-medium" href={ADMIN_URL}>
        Open dashboard
      </a>
    </main>
  );
}
