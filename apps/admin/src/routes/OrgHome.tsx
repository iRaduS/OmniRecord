import { Button, Lockup } from '@omnirecord/ui';
import { Navigate } from 'react-router-dom';
import { ApiFailure, isDemo, setDemo } from '../api/client';
import { useMe } from '../api/queries';
import { CreateOrgForm } from '../components/CreateOrg';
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
      <main className="grid min-h-dvh place-items-center px-5 py-10">
        <div className="flex w-full max-w-[480px] flex-col gap-8">
          <Lockup size={24} />
          <div className="flex flex-col gap-5 rounded-xl bg-card p-[26px] shadow-e1">
            <div className="flex flex-col gap-1">
              <h1 className="font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]">
                Create your organisation
              </h1>
              <p className="text-sm text-muted-foreground">
                Welcome, {me.data.user.displayName}. Events, links and results live in an
                organisation. Create one and invite your team, or open the invite link someone sent
                you to join theirs.
              </p>
            </div>
            <CreateOrgForm />
          </div>
        </div>
      </main>
    );
  const saved = localStorage.getItem('omni-org');
  const org = me.data.memberships.find((m) => m.orgId === saved) ?? first;
  return <Navigate to={`/o/${org.orgId}`} replace />;
}
