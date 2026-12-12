import { Button } from '@omnirecord/ui';
import { Navigate } from 'react-router-dom';
import { ApiFailure, isDemo, setDemo } from '../api/client';
import { useMe } from '../api/queries';
import { QueryError } from '../components/states';

export function OrgHome() {
  const me = useMe();
  if (me.isPending) return <div className="min-h-dvh" aria-busy="true" />;
  if (me.isError)
    return (
      <main className="mx-auto max-w-xl p-8">
        <div className="flex flex-col items-start gap-4">
          <QueryError what="your account" error={me.error} onRetry={() => void me.refetch()} />
          {!isDemo() && me.error instanceof ApiFailure && me.error.code === 'network' ? (
            <Button
              variant="secondary"
              onClick={() => {
                setDemo(true);
                window.location.assign('/');
              }}
            >
              Use demo data instead
            </Button>
          ) : null}
        </div>
      </main>
    );
  const first = me.data.memberships[0];
  if (!first)
    return (
      <main className="mx-auto max-w-xl p-8">
        <p>You are not in an organisation yet. Ask an admin to add you.</p>
      </main>
    );
  const saved = localStorage.getItem('omni-org');
  const org = me.data.memberships.find((m) => m.orgId === saved) ?? first;
  return <Navigate to={`/o/${org.orgId}`} replace />;
}
