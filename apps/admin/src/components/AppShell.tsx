import { OrgSwitcher, Switch, TopBar } from '@omnirecord/ui';
import { LogOut, Plus, Users } from 'lucide-react';
import { z } from 'zod';
import { useState, type ReactNode } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useQueryClient } from '@tanstack/react-query';
import { api, isDemo, setAccessToken, setDemo } from '../api/client';
import { useMe } from '../api/queries';
import { CreateOrgDialog } from './CreateOrg';

/**
 * Top bar (mark + wordmark, org pill, theme toggle, avatar) and the 1360 px container. The org pill
 * switches orgs and leads to Members and Create organisation.
 */
export function AppShell({ orgId, children }: { orgId: string; children: ReactNode }) {
  const me = useMe();
  const nav = useNavigate();
  const qc = useQueryClient();
  const signOut = async () => {
    await api(z.null(), 'POST', '/auth/logout').catch(() => null);
    setAccessToken(null);
    localStorage.removeItem('omni-org');
    qc.clear();
    nav('/login', { replace: true });
  };
  const [creatingOrg, setCreatingOrg] = useState(false);
  const orgs =
    me.data?.memberships.map((m) => ({ id: m.orgId, name: m.orgName, role: m.role })) ?? [];
  return (
    <div className="min-h-dvh">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-full focus:bg-card focus:px-4 focus:py-3 focus:shadow-e2"
      >
        Skip to content
      </a>
      <TopBar
        home={(l) => (
          <Link to={`/o/${orgId}`} className="rounded-full" aria-label="OmniRecord, all events">
            {l}
          </Link>
        )}
        org={
          orgs.length ? (
            <OrgSwitcher
              orgs={orgs}
              currentId={orgId}
              onSelect={(id) => {
                localStorage.setItem('omni-org', id);
                nav(`/o/${id}`);
              }}
              actions={[
                {
                  label: 'Members',
                  icon: <Users aria-hidden />,
                  onSelect: () => nav(`/o/${orgId}/members`),
                },
                {
                  label: 'Create organisation',
                  icon: <Plus aria-hidden />,
                  onSelect: () => setCreatingOrg(true),
                },
                ...(isDemo()
                  ? []
                  : [
                      {
                        label: 'Sign out',
                        icon: <LogOut aria-hidden />,
                        onSelect: () => void signOut(),
                      },
                    ]),
              ]}
            />
          ) : null
        }
        right={<DemoToggle />}
        user={me.data ? { name: me.data.user.displayName } : undefined}
      />
      <main
        id="main"
        className="mx-auto flex max-w-[1360px] flex-col gap-[30px] px-5 pb-20 pt-3 md:px-8 xl:px-10"
      >
        {children}
      </main>
      <CreateOrgDialog open={creatingOrg} onOpenChange={setCreatingOrg} />
    </div>
  );
}

/**
 * Demo data on or off, for this browser. Switching clears every cached answer and starts again from the
 * top, so screens never mix demo and real data. Off with no API session leads to sign-in.
 */
function DemoToggle() {
  const qc = useQueryClient();
  const on = isDemo();
  return (
    <label className="flex min-h-11 cursor-pointer items-center gap-2.5 rounded-full px-1 text-sm font-medium">
      <span className="hidden sm:inline">Demo data</span>
      <span className="sr-only sm:hidden">Demo data</span>
      <Switch
        checked={on}
        aria-label="Demo data"
        onCheckedChange={(v) => {
          setDemo(v);
          qc.clear();
          // A full reload resets the in-memory session, so the sign-in check runs again for the new source.
          window.location.assign('/');
        }}
      />
    </label>
  );
}
