import { useQuery } from '@tanstack/react-query';

const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:3000';

interface Readiness {
  status: 'ready' | 'not_ready';
  checks: Record<string, string>;
}

async function fetchReadiness(): Promise<Readiness> {
  const response = await fetch(`${API_URL}/v1/health/ready`);
  return (await response.json()) as Readiness;
}

/** Placeholder until the dashboard screens and the identity from docs/DESIGN.md land. */
export function App() {
  const readiness = useQuery({
    queryKey: ['health', 'ready'],
    queryFn: fetchReadiness,
    refetchInterval: 10_000,
  });

  return (
    <main className="mx-auto flex min-h-dvh max-w-xl flex-col justify-center gap-6 p-8">
      <h1 className="text-3xl font-semibold tracking-tight">OmniRecord Dashboard</h1>
      <section aria-live="polite" className="rounded-lg border p-4">
        <h2 className="mb-2 font-medium">API status</h2>
        {readiness.isPending && <p>Checking {API_URL}…</p>}
        {readiness.isError && <p>API unreachable at {API_URL}.</p>}
        {readiness.data && (
          <ul className="space-y-1 font-mono text-sm">
            <li>status: {readiness.data.status}</li>
            {Object.entries(readiness.data.checks).map(([name, state]) => (
              <li key={name}>
                {name}: {state}
              </li>
            ))}
          </ul>
        )}
      </section>
    </main>
  );
}
